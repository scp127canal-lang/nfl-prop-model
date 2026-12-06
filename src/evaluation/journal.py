"""Bet journal (``data/bet_journal.csv``) and closing-line value tracking against Circa.

* :func:`append_pick` stores a pick logged from the Auto-Screener with the price actually taken
  (Draftea / Novibet / ...), the model and fair probabilities and the Circa quote at log time.
* :func:`closing_circa` finds Circa's last pre-kickoff quote for the same selection in
  ``raw_odds`` (``snapshot_ts_utc < commence_time_utc``), devigged per book (rule 5). Before
  kickoff it is the *current* Circa price (``close_status = "live"``); afterwards it is the close.
* CLV % = EV of the taken price if Circa's no-vig closing probability is true
  (``devig.clv_pct``); only computed when Circa closed the *same* line (else the line move is
  reported in ``close_line``).
* :func:`settle` grades finished picks from ``schedules`` scores and ``player_weekly``.

The CSV path can be overridden with ``NFL_BET_JOURNAL``. Writing happens only from a button
callback; nothing here makes an HTTP call.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import duckdb
import numpy as np
import pandas as pd

from src.evaluation import backtest as bt
from src.evaluation import devig as dv
from src.models import ev_calculator as evc
from src.models import game_sim as gs

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_JOURNAL_PATH = PROJECT_ROOT / "data" / "bet_journal.csv"
JOURNAL_COLUMNS = ["pick_id", "logged_at_utc", "game_id", "event_id", "game", "commence_time_utc", "home_team",
                   "away_team", "market_key", "market_category", "selection", "outcome_name", "outcome_description",
                   "gsis_id", "line", "book", "taken_american", "model_prob", "fair_prob", "edge_pct",
                   "circa_line_at_log", "circa_american_at_log", "selection_key"]
EXTRA_SETTLE = {"rush_reception_yds": ("rushing_yards", "receiving_yards"), "anytime_td": ("rushing_tds", "receiving_tds")}


def journal_path() -> Path:
    return Path(os.getenv("NFL_BET_JOURNAL") or DEFAULT_JOURNAL_PATH)


def load_journal(path: Path | None = None) -> pd.DataFrame:
    path = Path(path or journal_path())
    if not path.exists():
        return pd.DataFrame(columns=JOURNAL_COLUMNS)
    df = pd.read_csv(path, dtype={"gsis_id": object, "selection_key": object, "event_id": object})
    for c in JOURNAL_COLUMNS:
        if c not in df:
            df[c] = np.nan
    return df[JOURNAL_COLUMNS]


def _val(row: Mapping[str, Any], key: str) -> Any:
    v = row.get(key)
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else v


def make_pick(row: Mapping[str, Any], taken_american: float, book: str = "draftea",
              now: datetime | None = None) -> dict[str, Any]:
    """Journal record from a priced scanner row (``price_markets`` / ``apply_bankroll`` output)."""
    now = now or datetime.now(timezone.utc)
    rec = {c: _val(row, c) for c in JOURNAL_COLUMNS}
    rec.update({"pick_id": uuid.uuid4().hex[:12], "logged_at_utc": now.isoformat(timespec="seconds"),
                "book": book, "taken_american": float(taken_american),
                "circa_line_at_log": _val(row, "circa_line"), "circa_american_at_log": _val(row, "circa_american"),
                "commence_time_utc": str(pd.Timestamp(row["commence_time_utc"]))})
    return rec


def append_pick(pick: Mapping[str, Any], path: Path | None = None) -> bool:
    """Append ``pick``; returns False (nothing written) if that selection is already logged at that price."""
    path = Path(path or journal_path())
    j = load_journal(path)
    dup = (j["selection_key"] == pick.get("selection_key")) & np.isclose(
        pd.to_numeric(j["taken_american"], errors="coerce").fillna(np.nan), float(pick["taken_american"]))
    if len(j) and dup.any():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([{c: pick.get(c) for c in JOURNAL_COLUMNS}])
    row.to_csv(path, mode="a", header=not path.exists() or path.stat().st_size == 0, index=False)
    return True


# ======================================================================================
# Closing line (Circa) and CLV
# ======================================================================================
def circa_last_quotes(con: duckdb.DuckDBPyConnection, event_ids: list[str]) -> pd.DataFrame:
    """Circa's latest pre-kickoff snapshot per (event, market) for ``event_ids``."""
    if not event_ids or not bt.gs_table_exists(con, "raw_odds"):
        return pd.DataFrame()
    books = ", ".join(f"'{b}'" for b in evc.CIRCA_BOOKS)
    q = f"""SELECT * FROM raw_odds WHERE bookmaker_key IN ({books}) AND snapshot_ts_utc < commence_time_utc
            AND event_id IN ({','.join('?' * len(event_ids))})
            QUALIFY snapshot_ts_utc = MAX(snapshot_ts_utc) OVER (PARTITION BY event_id, bookmaker_key, market_key)"""
    return con.execute(q, event_ids).df()


def closing_circa(con: duckdb.DuckDBPyConnection, journal: pd.DataFrame, method: str = "shin",
                  now: datetime | None = None) -> pd.DataFrame:
    """Journal + ``close_line``, ``close_american``, ``close_fair_prob``, ``close_status``, ``clv_pct``."""
    j = journal.copy()
    for c in ("close_line", "close_american", "close_fair_prob", "clv_pct"):
        j[c] = np.nan
    j["close_status"] = None
    if j.empty:
        return j
    quotes = evc.circa_quotes(circa_last_quotes(con, j["event_id"].dropna().astype(str).unique().tolist()), method)
    probe = j[["event_id", "market_key", "outcome_name", "outcome_description", "line",
                                  "selection_key"]].copy()
    probe["event_id"] = probe["event_id"].astype(str)
    att = evc.attach_circa(probe, quotes)
    j["close_line"], j["close_american"], j["close_fair_prob"] = (att["circa_line"].to_numpy(), att["circa_american"].to_numpy(),
                                                                   att["circa_fair_prob"].to_numpy())
    now = pd.Timestamp(now or datetime.now(timezone.utc))
    now = now.tz_convert("UTC").tz_localize(None) if now.tzinfo else now
    kick = pd.to_datetime(j["commence_time_utc"], utc=True).dt.tz_localize(None)
    has = j["close_american"].notna()
    j.loc[has, "close_status"] = np.where(kick[has] <= now, "closing", "live")
    line = pd.to_numeric(j["line"], errors="coerce")
    same = has & ((line.isna() & j["close_line"].isna()) | ((line - j["close_line"]).abs() < 1e-9))
    dec = dv.american_to_decimal(pd.to_numeric(j["taken_american"], errors="coerce").to_numpy(float))
    clv = dv.clv_pct(dec, j["close_fair_prob"].to_numpy(float))
    j["clv_pct"] = np.where(same, clv, np.nan)
    return j


# ======================================================================================
# Settlement
# ======================================================================================
def _grade(p_win: float, p_push: float) -> str:
    if p_push > 0.5 or abs(p_win - 0.5) < 1e-6:
        return "push"
    return "win" if p_win > 0.5 else "loss"


def settle(con: duckdb.DuckDBPyConnection, journal: pd.DataFrame) -> pd.DataFrame:
    """Journal + ``outcome`` (win / loss / push / pending) and flat 1-unit ``profit``."""
    j = journal.copy()
    j["outcome"] = "pending"
    if j.empty:
        j["profit"] = []
        return j
    gids = j["game_id"].dropna().astype(str).unique().tolist()
    scores = con.execute(f"""SELECT game_id, home_score, away_score FROM schedules
                             WHERE game_id IN ({','.join('?' * len(gids))}) AND home_score IS NOT NULL""",
                         gids).df().set_index("game_id") if gids else pd.DataFrame()
    pw = pd.DataFrame()
    if bt.gs_table_exists(con, "player_weekly") and gids:
        pw = con.execute(f"SELECT * FROM player_weekly WHERE game_id IN ({','.join('?' * len(gids))})", gids).df()
    for i, r in j.iterrows():
        gid = str(r["game_id"])
        if gid not in scores.index:
            continue
        mk = evc.base_market(str(r["market_key"]))
        line = None if pd.isna(r["line"]) else float(r["line"])
        name = str(r["outcome_name"])
        if mk in ("h2h", "spreads", "totals", "team_totals"):
            h, a = (np.array([float(scores.at[gid, c])]) for c in ("home_score", "away_score"))
            try:
                p_win, p_push = bt.game_market_prob(h, a, mk, name, line, r["home_team"], r["away_team"],
                                                    None if pd.isna(r["outcome_description"]) else r["outcome_description"])
            except (ValueError, TypeError):
                continue
            j.at[i, "outcome"] = _grade(p_win, p_push)
            continue
        stat = gs.MARKET_STATS.get(mk)
        rows = pw[pw["gsis_id"] == r["gsis_id"]] if len(pw) else pw
        if stat is None or rows.empty:
            j.at[i, "outcome"] = "void" if stat is not None and not pw.empty else "pending"
            continue
        if stat in EXTRA_SETTLE:
            actual = float(sum(rows[c].fillna(0).sum() for c in EXTRA_SETTLE[stat] if c in rows))
        elif stat in bt.SETTLE_COLUMNS and bt.SETTLE_COLUMNS[stat] in rows:
            actual = float(rows[bt.SETTLE_COLUMNS[stat]].fillna(0).sum())
        else:
            continue
        if name in ("Yes", "No"):
            yes = actual > (line if line is not None and line > 0.5 else 0.5)
            j.at[i, "outcome"] = "win" if yes == (name == "Yes") else "loss"
        elif line is not None:
            j.at[i, "outcome"] = bt._settle(actual, line, name)
    dec = dv.american_to_decimal(pd.to_numeric(j["taken_american"], errors="coerce").to_numpy(float))
    j["profit"] = np.select([j["outcome"] == "win", j["outcome"] == "loss"], [dec - 1.0, -1.0], 0.0)
    return j


def journal_report(con: duckdb.DuckDBPyConnection, journal: pd.DataFrame, method: str = "shin",
                   now: datetime | None = None) -> pd.DataFrame:
    return settle(con, closing_circa(con, journal, method, now))


def summary_by_market(report: pd.DataFrame) -> pd.DataFrame:
    """Picks, settled record, hit rate, flat ROI and CLV per market category (+ an "All" row)."""
    cols = ["market_category", "picks", "settled", "wins", "hit_rate", "roi_pct", "clv_n", "avg_clv_pct",
            "beat_close_pct"]
    if report is None or report.empty:
        return pd.DataFrame(columns=cols)

    def agg(g: pd.DataFrame) -> dict[str, Any]:
        graded = g[g["outcome"].isin(["win", "loss"])]
        settled = g[g["outcome"].isin(["win", "loss", "push"])]
        clv = g["clv_pct"].dropna()
        return {"picks": len(g), "settled": len(settled), "wins": int((graded["outcome"] == "win").sum()),
                "hit_rate": (graded["outcome"] == "win").mean() if len(graded) else np.nan,
                "roi_pct": 100 * settled["profit"].sum() / len(settled) if len(settled) else np.nan,
                "clv_n": len(clv), "avg_clv_pct": clv.mean() if len(clv) else np.nan,
                "beat_close_pct": 100 * (clv > 0).mean() if len(clv) else np.nan}
    rows = [{"market_category": k, **agg(g)} for k, g in report.groupby("market_category")]
    rows.append({"market_category": "All", **agg(report)})
    return pd.DataFrame(rows)[cols]
