"""Session state, DuckDB access and cached computations for the Streamlit app.

Rerun safety (CLAUDE.md rule 2)
-------------------------------
* Nothing in this module makes an HTTP call at import or on a normal rerun. The only live path is
  :func:`pull_live_odds_callback`, wired exclusively to the sidebar ``"Pull Live Odds"`` button's
  ``on_click``. Under pytest the underlying ``OddsClient`` refuses live calls anyway (rule 1).
* DuckDB is opened read-only and only for the duration of a query, so CLI jobs can still write.
  Every read and every simulation is memoised with ``st.cache_data`` / ``st.cache_resource``,
  keyed on the database file's version (mtime + size) so a write invalidates stale results.

The heavy lifting lives in plain functions taking a connection (``price_markets``,
``line_shop_matrix``, ``equity_curve`` ...) so it can be unit-tested without Streamlit.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import duckdb
import httpx
import numpy as np
import pandas as pd
import streamlit as st

from src.evaluation import backtest as bt
from src.evaluation import devig as dv
from src.evaluation import journal as jr
from src.evaluation import snapshot_clv as sc
from src.features import player_usage as pu
from src.ingestion import live_injuries as li
from src.ingestion import odds_client as oc
from src.ingestion import weather_client as wc
from src.models import ev_calculator as evc
from src.models import game_sim as gs
from src.models import market_lines as ml
from src.models import parlay as pl
from src.models import snap_sim as ss
from src.utils import entity_resolution as er
from src.utils.secrets import get_secret

logger = logging.getLogger(__name__)

GAME_MARKETS = {"h2h", "spreads", "totals", "alternate_spreads", "alternate_totals", "team_totals",
                "alternate_team_totals"}
TD_STATS = {"anytime_td", "first_td"}
STAT_LABELS = {
    "pass_yds": "Passing yards", "pass_attempts": "Pass attempts", "pass_completions": "Completions",
    "pass_tds": "Passing TDs", "pass_interceptions": "Interceptions", "rush_yds": "Rushing yards",
    "rush_attempts": "Rush attempts", "rush_longest": "Longest rush", "receptions": "Receptions",
    "reception_yds": "Receiving yards", "reception_longest": "Longest reception", "targets": "Targets",
    "anytime_td": "Touchdowns", "first_td": "First TD", "rec_tds": "Receiving TDs", "rush_tds": "Rushing TDs",
    "rush_reception_yds": "Rush + receiving yards",
}
STAT_ORDER = ["pass_yds", "pass_completions", "pass_attempts", "pass_tds", "pass_interceptions", "reception_yds",
              "receptions", "targets", "rush_yds", "rush_attempts", "rush_reception_yds", "anytime_td", "reception_longest",
              "rush_longest", "first_td"]
# Player Sim market pills: headline markets per position first, then any other simulated stat
STAT_PILL_LABELS = {"pass_yds": "Passing Yds", "pass_tds": "Pass TDs", "rush_yds": "Rushing Yds",
                    "reception_yds": "Receiving Yds", "receptions": "Receptions", "anytime_td": "Anytime TD"}
POSITION_MARKETS = {
    "QB": ["pass_yds", "pass_tds", "rush_yds", "anytime_td"],
    "RB": ["rush_yds", "reception_yds", "receptions", "anytime_td"],
    "FB": ["rush_yds", "reception_yds", "receptions", "anytime_td"],
    "WR": ["reception_yds", "receptions", "rush_yds", "anytime_td"],
    "TE": ["reception_yds", "receptions", "anytime_td"],
}


def stat_pill_options(position: str, useful: Sequence[str]) -> list[str]:
    """Market pills for a player: the position's headline markets the simulator produced (and that
    are not ~always zero), then every other useful simulated stat in ``STAT_ORDER`` order."""
    useful = list(useful)
    head = [s for s in POSITION_MARKETS.get(position, list(STAT_PILL_LABELS)) if s in useful]
    return head + [s for s in useful if s not in head]


def stat_pill_label(stat: str) -> str:
    return STAT_PILL_LABELS.get(stat) or STAT_LABELS.get(stat, stat)


MARKET_GROUP_LABELS = {"main": "Main (ML / spread / total)", "team_totals": "Team totals",
                       "alternates": "Alternate lines", "player_props": "Player props"}
SHARP_AUTO = "auto"


# ======================================================================================
# Paths, connections, cache keys
# ======================================================================================
DEPLOY_DB_PATH = oc.PROJECT_ROOT / "data" / "deploy_model.duckdb"


def db_path() -> Path:
    """``NFL_DB_PATH`` override -> full local ``nfl_model.duckdb`` -> compact ``deploy_model.duckdb``.

    The full DB is gitignored, so on Streamlit Community Cloud only the deploy DB exists."""
    if os.getenv("NFL_DB_PATH"):
        return Path(os.environ["NFL_DB_PATH"])
    full = Path(oc.DEFAULT_DB_PATH)
    return full if full.exists() or not DEPLOY_DB_PATH.exists() else DEPLOY_DB_PATH


def raw_dir() -> Path:
    return Path(os.getenv("NFL_RAW_ODDS_DIR") or oc.DEFAULT_RAW_DIR)


def db_version(path: Path | None = None) -> str:
    """Cache key that changes whenever the database file (or its WAL) is written."""
    path = path or db_path()
    parts = []
    for p in (path, path.with_name(path.name + ".wal")):
        if p.exists():
            s = p.stat()
            parts.append(f"{s.st_mtime_ns}:{s.st_size}")
    return "|".join(parts) or "missing"


@contextmanager
def connect(path: Path | None = None) -> Iterator[duckdb.DuckDBPyConnection]:
    """Short-lived read-only connection (never held across reruns)."""
    path = path or db_path()
    if not path.exists():
        raise FileNotFoundError(f"DuckDB not found at {path}; run src.ingestion.nfl_data first")
    con = duckdb.connect(str(path), read_only=True)
    try:
        yield con
    finally:
        con.close()


def table_exists(con: duckdb.DuckDBPyConnection, table: str) -> bool:
    return bt.gs_table_exists(con, table)


# ======================================================================================
# Settings / session state
# ======================================================================================
@dataclass(frozen=True)
class Settings:
    bankroll: float = dv.DEFAULT_BANKROLL
    kelly: float = dv.DEFAULT_KELLY_FRACTION
    min_edge_pct: float = 2.5
    sharp_book: str = SHARP_AUTO
    devig_method: str = "shin"
    max_stake_pct: float = dv.DEFAULT_MAX_STAKE_PCT
    n_trials: int = gs.N_TRIALS
    seed: int = 11

    def sharp_priority(self) -> tuple[str, ...]:
        if self.sharp_book == SHARP_AUTO:
            return tuple(dv.SHARP_BOOKS)
        return (self.sharp_book,) + tuple(b for b in dv.SHARP_BOOKS if b != self.sharp_book)


SESSION_DEFAULTS: dict[str, Any] = {
    "bankroll": dv.DEFAULT_BANKROLL, "kelly": dv.DEFAULT_KELLY_FRACTION, "min_edge_pct": 2.5,
    "sharp_book": SHARP_AUTO, "devig_method": "shin", "last_pull": None, "pull_error": None,
    "live_calls": 0, "qb_staged": {}, "qb_eff": gs.BACKUP_QB_EFFICIENCY, "qb_att_share": 1.0,
    "depth_applied": None, "sim_runs": 0, "weather": {}, "weather_fetched_at": None,
    "live_injuries": None, "live_injuries_at": None, "live_injury_errors": [], "auto_out_seen": [],
}


def init_session_state() -> None:
    for k, v in SESSION_DEFAULTS.items():
        st.session_state.setdefault(k, v)


def settings_from_session() -> Settings:
    s = st.session_state
    return Settings(bankroll=float(s["bankroll"]), kelly=float(s["kelly"]), min_edge_pct=float(s["min_edge_pct"]),
                    sharp_book=s["sharp_book"], devig_method=s["devig_method"])


# ======================================================================================
# Injury & depth-chart overrides (global: scanner + player sim)
# ======================================================================================
DEFAULT_OUT_STATUSES = ("Out", "Doubtful", "IR")
DEPTH_SLATE_DAYS = 14   # horizon for "each team's next game"


def depth_players(con: duckdb.DuckDBPyConnection, today: pd.Timestamp | None = None,
                  days: int = DEPTH_SLATE_DAYS, unplayed_only: bool = True) -> pd.DataFrame:
    """Every skill player (incl. roster-only backups) of the upcoming slate: each team's next
    unplayed game from yesterday through ``days`` ahead (so a team coming off a Thursday game is
    still listed), one row per player. ``default_out`` marks players listed
    Out / Doubtful / IR (or otherwise out per the roster), the multiselect's preloaded value."""
    cols = ["gsis_id", "player_name", "position", "team", "game_id", "game", "game_date", "injury_status", "is_out",
            "roster_only", "depth_rank", "qual_games", "default_out", "label"]
    if not table_exists(con, "player_features"):
        return pd.DataFrame(columns=cols)
    today = (today or pd.Timestamp.now()).normalize()
    have = {r[0] for r in con.execute("DESCRIBE player_features").fetchall()}
    opt = {"roster_only": "FALSE", "depth_rank": "NULL::DOUBLE", "qual_games": "prior_games"}
    extra = ", ".join(f"{c if c in have else d} AS {c}" for c, d in opt.items())
    sched_cols = {r[0] for r in con.execute("DESCRIBE schedules").fetchall()}
    unplayed = "AND home_score IS NULL" if unplayed_only and "home_score" in sched_cols else ""
    df = con.execute(f"""
        WITH tg AS (SELECT game_id, game_date, home_team AS team FROM schedules WHERE TRUE {unplayed}
                    UNION ALL SELECT game_id, game_date, away_team FROM schedules WHERE TRUE {unplayed}),
             nxt AS (SELECT team, game_id FROM tg WHERE game_date BETWEEN ? AND ?
                     QUALIFY ROW_NUMBER() OVER (PARTITION BY team ORDER BY game_date, game_id) = 1)
        SELECT f.gsis_id, f.player_name, f.position, f.team, f.game_id, s.away_team || ' @ ' || s.home_team AS game,
               f.game_date, f.injury_status, f.is_out, {extra}
        FROM player_features f JOIN nxt USING (team, game_id) JOIN schedules s ON s.game_id = f.game_id
        WHERE f.eligible AND f.position IN ('QB', 'RB', 'FB', 'WR', 'TE')
        QUALIFY ROW_NUMBER() OVER (PARTITION BY f.gsis_id ORDER BY f.game_date) = 1""",
                     [(today - pd.Timedelta(days=1)).date(), (today + pd.Timedelta(days=days)).date()]).df()
    df = _with_fallback_teams(con, df, today, days, unplayed, extra)
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["is_out"] = df["is_out"].fillna(False).astype(bool)
    df["default_out"] = df["is_out"] | df["injury_status"].isin(DEFAULT_OUT_STATUSES)
    status = df["injury_status"].fillna("").astype(str)
    df["label"] = (df["player_name"].astype(str) + " (" + df["position"] + ", " + df["team"] + ")"
                   + np.where(status != "", " · " + status, "")
                   + np.where(df["roster_only"].fillna(False).astype(bool), " · depth", ""))
    order = {"QB": 0, "RB": 1, "WR": 2, "TE": 3, "FB": 4}
    df = df.assign(_o=df["position"].map(order)).sort_values(["team", "_o", "depth_rank", "player_name"])
    return df.drop(columns="_o").reset_index(drop=True)[cols]


def _with_fallback_teams(con: duckdb.DuckDBPyConnection, df: pd.DataFrame, today: pd.Timestamp, days: int,
                        unplayed: str, extra: str) -> pd.DataFrame:
    """Add slate teams whose upcoming game has no ``player_features`` rows yet, using their last
    available week (``game_sim.player_feature_rows``)."""
    slate = con.execute(f"""
        WITH tg AS (SELECT game_id, game_date, home_team AS team, away_team || ' @ ' || home_team AS game
                    FROM schedules WHERE TRUE {unplayed}
                    UNION ALL SELECT game_id, game_date, away_team, away_team || ' @ ' || home_team
                    FROM schedules WHERE TRUE {unplayed})
        SELECT team, game_id, game FROM tg WHERE game_date BETWEEN ? AND ?
        QUALIFY ROW_NUMBER() OVER (PARTITION BY team ORDER BY game_date, game_id) = 1""",
                        [(today - pd.Timedelta(days=1)).date(), (today + pd.Timedelta(days=days)).date()]).df()
    missing = slate[~slate["team"].isin(set(df["team"]))]
    parts = [df]
    for gid, g in missing.groupby("game_id"):
        fb = gs.player_feature_rows(con, gid, "gsis_id, player_name, position, team, game_id, game_date, "
                                              f"injury_status, is_out, {extra}")
        fb = fb[fb["features_fallback"] & fb["team"].isin(set(g["team"]))
                & fb["position"].isin(["QB", "RB", "FB", "WR", "TE"])]
        if not fb.empty:
            parts.append(fb.assign(game=g["game"].iloc[0])[df.columns])
    parts = [p for p in parts if not p.empty]
    if len(parts) <= 1:
        return parts[0] if parts else df
    out = pd.concat(parts, ignore_index=True)
    return out.drop_duplicates("gsis_id", keep="first").reset_index(drop=True)


def depth_spec(inactive: Sequence[str], default_out: Sequence[str], starting_qbs: dict[str, str],
               qb_efficiency: float, qb_attempt_share: float) -> dict[str, Any]:
    """Canonical (JSON-able, order-free) spec for ``game_sim.simulate_game(depth=...)``.

    Players listed out by default but cleared by the user are re-activated explicitly."""
    inactive = sorted(set(inactive))
    return {"inactive": inactive, "reactivate": sorted(set(default_out) - set(inactive)),
            "starting_qbs": {t: q for t, q in sorted(starting_qbs.items()) if q},
            "qb_efficiency": round(float(qb_efficiency), 4), "qb_attempt_share": round(float(qb_attempt_share), 4)}


def depth_json(spec: dict[str, Any] | None) -> str:
    return json.dumps(spec, sort_keys=True) if spec is not None else "null"


def staged_depth_spec(players: pd.DataFrame) -> dict[str, Any]:
    s = st.session_state
    default_out = players.loc[players["default_out"], "gsis_id"].tolist() if not players.empty else []
    return depth_spec(s.get("depth_inactive", default_out), default_out, s.get("qb_staged", {}),
                      s.get("qb_eff", gs.BACKUP_QB_EFFICIENCY), s.get("qb_att_share", 1.0))


def applied_depth_spec() -> dict[str, Any]:
    """The applied depth spec, plus the QBs of the official active rosters (``live_qbs``) when the
    live rosters were read, so a team the filters leave without a QB starts one of them."""
    spec = st.session_state.get("depth_applied")
    spec = dict(spec) if spec is not None else depth_spec([], [], {}, gs.BACKUP_QB_EFFICIENCY, 1.0)
    qbs = li.live_qbs(st.session_state.get("live_rosters"))
    if qbs:
        spec["live_qbs"] = qbs
    return spec


def manual_depth_ids(spec: dict[str, Any] | None) -> set[str]:
    """Players the user brought in by hand (starting-QB picks, re-activated players): never
    hidden by the scanner's history filter."""
    if not spec:
        return set()
    return set(spec.get("starting_qbs", {}).values()) | set(spec.get("reactivate", []))


# ======================================================================================
# Live injuries (ESPN / Sleeper, free): auto Out / IR / Suspended / Inactive
# ======================================================================================
def merge_live_injuries(players: pd.DataFrame, injuries: pd.DataFrame | None) -> pd.DataFrame:
    """Slate players + live designation (``live_status``, ``live_source``, ``auto_out``).

    ``auto_out`` players (live Out / IR / Suspended / Inactive / PUP) join ``default_out``, so
    they are preloaded in the Inactive multiselect and excluded from every simulation."""
    p = players.copy()
    for c in ("live_status", "live_source"):
        p[c] = pd.Series([None] * len(p), index=p.index, dtype=object)
    p["auto_out"] = False
    if p.empty or injuries is None or len(injuries) == 0:
        return p
    m = li.match_to_players(injuries, p).set_index("gsis_id")
    if m.empty:
        return p
    p["live_status"] = p["gsis_id"].map(m["live_status"]).astype(object)
    p["live_source"] = p["gsis_id"].map(m["live_source"]).astype(object)
    p["auto_out"] = p["gsis_id"].map(m["auto_out"]).fillna(False).astype(bool)
    p["default_out"] = p["default_out"].astype(bool) | p["auto_out"]
    show = p["live_status"].notna() & (p["live_status"] != "Active") & (p["live_status"] != p["injury_status"])
    p.loc[show, "label"] = (p.loc[show, "label"] + " · live: " + p.loc[show, "live_status"].astype(str)
                            + " (" + p.loc[show, "live_source"].astype(str) + ")")
    return p


ROSTER_STATUS_LABEL = {"DEV": "Practice squad", "RES": "IR", "SUS": "Suspended", "INA": "Inactive"}


def merge_live_rosters(players: pd.DataFrame, rosters: pd.DataFrame | None) -> pd.DataFrame:
    """Apply the official ESPN rosters (``live_injuries.fetch_live_rosters``) to slate players: a
    player of a team that was read who is not on its active roster (practice squad / IR /
    suspended there, or not listed at all: ``"Fuera del roster actual"``) becomes an ``auto_out``,
    so he is preloaded in the Inactive multiselect and the simulator hands his share to the active
    teammates. Players already out keep their status."""
    p = players.copy()
    if p.empty or rosters is None or len(rosters) == 0:
        return p
    for c in ("live_status", "live_source"):
        if c not in p:
            p[c] = pd.Series([None] * len(p), index=p.index, dtype=object)
    if "auto_out" not in p:
        p["auto_out"] = False
    idx = li.roster_index(rosters)
    norm = p["player_name"].map(er.normalize_name)
    labels = []
    for team, n in zip(p["team"], norm):
        if team not in idx["by_team"] or n in idx["by_team"][team]:
            labels.append(None)
        else:
            labels.append(ROSTER_STATUS_LABEL.get(idx["status"].get((team, n)), pu.LIVE_OFF_LABEL))
    lab = pd.Series(labels, index=p.index, dtype=object)
    already = p["auto_out"].astype(bool) | p.get("is_out", pd.Series(False, index=p.index)).fillna(False).astype(bool)
    hit = lab.notna() & ~already
    p.loc[hit, "live_status"] = lab[hit]
    p.loc[hit, "live_source"] = "ESPN roster"
    p.loc[hit, "auto_out"] = True
    p["default_out"] = p["default_out"].astype(bool) | hit
    if "label" in p:
        p.loc[hit, "label"] = p.loc[hit, "label"] + " · " + lab[hit] + " (ESPN)"
    return p


def slate_players(version: str) -> pd.DataFrame:
    """Depth-panel players with the session's latest live injury designations and official
    rosters merged in."""
    p = merge_live_injuries(cached_depth_players(version), st.session_state.get("live_injuries"))
    return merge_live_rosters(p, st.session_state.get("live_rosters"))


def refresh_live_injuries(force: bool = False, apply: bool = False) -> list[str]:
    """Fetch live injuries (15-min cache; ``force`` bypasses it) and stage newly detected outs.

    Players detected out for the first time are added to the Inactive multiselect; players the
    user already re-activated by hand stay active. ``apply`` also makes the staged spec the
    applied one (Pull Live Odds). Returns the newly detected gsis_ids. Network failures never raise."""
    s = st.session_state
    if force:
        li.get_live_injuries.clear()
    try:
        res = li.get_live_injuries()
    except Exception as exc:  # noqa: BLE001 - optional data, never block the app
        logger.exception("live injuries failed")
        res = {"injuries": None, "fetched_at": None, "sources": [], "errors": [type(exc).__name__]}
    if res.get("fetched_at") and res.get("sources"):
        s["live_injuries"] = res["injuries"]
        s["live_injuries_at"] = res["fetched_at"]
        s["live_injury_sources"] = list(res["sources"])
    s["live_injury_errors"] = list(res.get("errors") or [])
    if force:
        li.get_live_rosters.clear()
    try:
        ros = li.get_live_rosters()
    except Exception as exc:  # noqa: BLE001 - optional data, never block the app
        logger.exception("live rosters failed")
        ros = {"rosters": None, "teams": [], "errors": [type(exc).__name__]}
    if ros.get("teams"):
        s["live_rosters"] = ros["rosters"]
        s["live_rosters_at"] = ros.get("fetched_at")
    s["live_injuries_checked"] = True
    try:
        players = slate_players(db_version())
    except Exception:  # noqa: BLE001 - e.g. missing database
        logger.exception("slate players unavailable")
        return []
    seen = set(s.get("auto_out_seen") or [])
    new = [i for i in players.loc[players["auto_out"], "gsis_id"] if i not in seen]
    s["auto_out_seen"] = sorted(seen | set(new))
    if new and "depth_inactive" in s:
        s["depth_inactive"] = list(dict.fromkeys(list(s["depth_inactive"]) + new))
    if apply and s.get("depth_applied") is not None:
        s["depth_applied"] = staged_depth_spec(players)
    return new


def auto_out_by_game(players: pd.DataFrame, applied: dict[str, Any] | None = None) -> dict[str, list[str]]:
    """Game label -> "Name (POS, TEAM · Status)" for live auto-outs (still inactive in ``applied``)."""
    if players.empty or "auto_out" not in players:
        return {}
    d = players[players["auto_out"]]
    if applied is not None:
        d = d[d["gsis_id"].isin(set(applied.get("inactive", [])))]
    out: dict[str, list[str]] = {}
    for r in d.sort_values(["game", "team", "player_name"]).itertuples(index=False):
        out.setdefault(str(r.game), []).append(f"{r.player_name} ({r.position}, {r.team} · {r.live_status})")
    return out


# ======================================================================================
# Game weather (Open-Meteo; fetched only from the Re-run button callback)
# ======================================================================================
def game_weather_inputs(con: duckdb.DuckDBPyConnection, game_ids: Sequence[str] | None = None,
                        today: pd.Timestamp | None = None,
                        days: int = wc.FORECAST_HORIZON_DAYS) -> pd.DataFrame:
    """Home team, UTC kickoff, roof and neutral-site flag per game (unplayed games within the
    forecast horizon when ``game_ids`` is None)."""
    out_cols = ["game_id", "home_team", "kickoff_utc", "roof", "neutral_site"]
    cols = {r[0] for r in con.execute("DESCRIBE schedules").fetchall()}

    def pick(c: str, default: str = "NULL") -> str:
        return c if c in cols else f"{default} AS {c}"
    q = (f"SELECT game_id, home_team, game_date, {pick('gameday', 'CAST(game_date AS VARCHAR)')}, "
         f"{pick('gametime')}, {pick('roof')}, {pick('location')} FROM schedules")
    if game_ids is not None:
        if not game_ids:
            return pd.DataFrame(columns=out_cols)
        df = con.execute(q + f" WHERE game_id IN ({','.join('?' * len(game_ids))})", list(game_ids)).df()
    else:
        today = (today or pd.Timestamp.now()).normalize()
        unplayed = " AND home_score IS NULL" if "home_score" in cols else ""
        df = con.execute(q + f" WHERE game_date BETWEEN ? AND ?{unplayed}",
                         [(today - pd.Timedelta(days=1)).date(), (today + pd.Timedelta(days=days)).date()]).df()
    if df.empty:
        return pd.DataFrame(columns=out_cols)
    df["kickoff_utc"] = [wc.kickoff_utc(d, t) for d, t in zip(df["gameday"], df["gametime"])]
    df["neutral_site"] = df["location"].astype(str).str.lower().eq("neutral")
    df["roof"] = df["roof"].astype(object).where(df["roof"].notna(), None)
    return df[out_cols]


def controlled_weather(con: duckdb.DuckDBPyConnection, game_id: str) -> dict[str, Any] | None:
    """Dome / closed-roof weather for ``game_id`` without any HTTP call; None if outdoor."""
    g = game_weather_inputs(con, [game_id])
    if g.empty:
        return None
    r = g.iloc[0]
    if r["neutral_site"] or not wc.is_controlled(r["home_team"], r["roof"]):
        return None
    return dict(wc.DOME_WEATHER)


def fetch_slate_weather(con: duckdb.DuckDBPyConnection, today: pd.Timestamp | None = None) -> dict[str, dict]:
    """Weather for every unplayed game in the forecast horizon (domes need no request)."""
    out = {}
    for r in game_weather_inputs(con, today=today).itertuples(index=False):
        if r.kickoff_utc is None:
            continue
        out[r.game_id] = wc.get_game_weather(r.home_team, r.kickoff_utc, r.roof, bool(r.neutral_site))
    return out


def game_weather(version: str, game_id: str) -> dict[str, Any] | None:
    """Weather used for ``game_id``: the last fetched forecast, else dome weather, else None
    (outdoor game not fetched yet -> no weather adjustment)."""
    w = st.session_state.get("weather", {}).get(game_id)
    return w if w is not None else cached_controlled_weather(version, game_id)


def weather_json(weather: dict | None) -> str:
    return json.dumps(weather, sort_keys=True, default=str) if weather else "null"


def clear_simulation_caches() -> None:
    cached_price_markets.clear()
    cached_simulation.clear()
    cached_players.clear()


def rerun_simulations_callback(spec: dict[str, Any] | None = None) -> None:
    """``on_click`` of "Re-run Match Simulations": refresh live injuries (ESPN / Sleeper, free),
    apply the staged injury / depth overrides and recompute every 10k-trial simulation (scanner +
    player sim). Never calls the Odds API."""
    new_outs = refresh_live_injuries(force=True)
    if spec is None or new_outs:
        spec = staged_depth_spec(slate_players(db_version()))
    st.session_state["depth_applied"] = spec
    st.session_state["sim_runs"] = st.session_state.get("sim_runs", 0) + 1
    try:    # live weather: only here, on the explicit button click (rule 2)
        with connect() as con:
            st.session_state["weather"] = fetch_slate_weather(con)
        st.session_state["weather_fetched_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    except Exception:  # noqa: BLE001 - weather is optional; never block the re-run
        logger.exception("weather refresh failed")
    clear_simulation_caches()


# ======================================================================================
# Odds snapshots
# ======================================================================================
def latest_odds(con: duckdb.DuckDBPyConnection, include_started: bool = False,
                now: datetime | None = None) -> pd.DataFrame:
    """Every pre-kickoff quote of the latest pull of each (event, market) from ``raw_odds`` plus ``game_id``. What
    that pull no longer brings (a book that took its line down, a player out) is gone, not kept from an older one."""
    if not table_exists(con, "raw_odds"):
        return pd.DataFrame()
    now = (now or datetime.now(timezone.utc)).replace(tzinfo=None)
    df = con.execute("""
        SELECT * FROM raw_odds r
        WHERE snapshot_ts_utc < commence_time_utc
        QUALIFY snapshot_ts_utc = MAX(snapshot_ts_utc) OVER (PARTITION BY event_id, market_key)""").df()
    if df.empty:
        return df
    if not include_started:
        df = df[pd.to_datetime(df["commence_time_utc"]) > pd.Timestamp(now)]
    emap = bt.map_events_to_games(con)
    df = df.merge(emap, on="event_id", how="left")
    df["home_abbr"] = df["home_team"].map(er.team_to_abbr)
    df["away_abbr"] = df["away_team"].map(er.team_to_abbr)
    df["game"] = df["away_abbr"].fillna(df["away_team"]) + " @ " + df["home_abbr"].fillna(df["home_team"])
    df["base_market"] = df["market_key"].str.removesuffix("_alternate")
    return df.reset_index(drop=True)


def make_resolver(con: duckdb.DuckDBPyConnection) -> er.PlayerResolver:
    """Entity resolver (rule 4) that works on a read-only DB: candidates and reviewed mappings
    are copied into an in-memory cache table, so nothing is written to the main database."""
    mem = duckdb.connect(":memory:")
    resolver = er.PlayerResolver(mem, candidates=er.load_candidates(con))
    if table_exists(con, "player_id_map"):
        mem.register("_pim", con.execute("SELECT * FROM player_id_map").df())
        mem.execute("INSERT INTO player_id_map SELECT * FROM _pim")
        mem.unregister("_pim")
    return resolver


def resolve_player_rows(odds: pd.DataFrame, resolver: er.PlayerResolver) -> tuple[pd.Series, list[str]]:
    """gsis_id for every player-prop row (NaN when unmatched) and the list of unmatched names."""
    ids = pd.Series(np.nan, index=odds.index, dtype=object)
    unmatched: set[str] = set()
    props = odds[odds["is_player_prop"].astype(bool) & odds["outcome_description"].notna()]
    for (name, home, away, mk), idx in props.groupby(
            ["outcome_description", "home_team", "away_team", "base_market"]).groups.items():
        res = resolver.resolve(name, [home, away], mk)
        if res.matched:
            ids.loc[idx] = res.gsis_id
        else:
            unmatched.add(name)
    return ids, sorted(unmatched)


# ======================================================================================
# Model pricing
# ======================================================================================
def td_predictions(con: duckdb.DuckDBPyConnection, game_ids: Sequence[str]) -> pd.DataFrame:
    if not game_ids or not table_exists(con, "td_predictions"):
        return pd.DataFrame(columns=["game_id", "gsis_id", "p_anytime_td", "p_first_td"])
    q = f"SELECT game_id, gsis_id, p_anytime_td, p_first_td FROM td_predictions WHERE game_id IN ({','.join('?' * len(game_ids))})"
    return con.execute(q, list(game_ids)).df()


def _p_over(x: np.ndarray, line: float) -> tuple[float, float]:
    return bt.p_over(x, line)


def simulate_for_game(con: duckdb.DuckDBPyConnection, game_id: str, n_trials: int, seed: int,
                      overrides: dict | None = None, depth: dict | None = None, weather: dict | None = None
                      ) -> tuple[gs.SimResult | None, tuple[np.ndarray, np.ndarray] | None]:
    """(player SimResult or None, (home_pts, away_pts) or None). Game model trained < game date."""
    home, away = con.execute("SELECT home_team, away_team FROM schedules WHERE game_id = ?", [game_id]).fetchall()[0]
    try:
        sim = gs.simulate_game(game_id, overrides, con=con, n_trials=n_trials, seed=seed, depth=depth,
                               weather=weather)
        return sim, (sim.teams[home]["points"], sim.teams[away]["points"])
    except ValueError as exc:
        logger.info("player sim unavailable for %s (%s); scores only", game_id, exc)
    try:
        params, _ = gs.game_inputs(con, game_id)
    except ValueError as exc:
        logger.warning("no game model inputs for %s: %s", game_id, exc)
        return None, None
    _, _, pts = gs.simulate_points(params, n_trials, np.random.default_rng(seed))
    return None, (pts[home], pts[away])


def player_history(sim: gs.SimResult | None) -> dict[str, tuple[float, bool]]:
    """gsis_id -> (games with >20% snaps before this game, cold-start flag) from the sim inputs."""
    if sim is None or "qual_games" not in sim.players:
        return {}
    cold = sim.players["cold_start"] if "cold_start" in sim.players else sim.players["qual_games"] < gs.COLD_START_GAMES
    return {pid: (float(q), bool(c)) for pid, q, c in zip(sim.players["gsis_id"], sim.players["qual_games"], cold)}


MARKET_BLEND_MIN_WEIGHT = 0.35   # model weight for a player with 0 qualifying games


def blend_thin_history(out: pd.DataFrame, min_games: int = gs.COLD_START_GAMES,
                       w_min: float = MARKET_BLEND_MIN_WEIGHT) -> pd.DataFrame:
    """Shrink player-prop probabilities of thin-history players (< ``min_games`` qualifying
    games: rookies, backups) toward the devigged market line.

    The simulator already blends their usage with a positional role prior; the remaining
    uncertainty is large, so p = w * model + (1 - w) * fair with w = w_min + (1 - w_min) * games /
    min_games. Avoids e.g. -800 "fair" Unders on a promoted backup. Game markets are untouched."""
    o = out.copy()
    hist = pd.to_numeric(o["hist_games"], errors="coerce")
    thin = o["market_key"].str.startswith("player_") & hist.notna() & (hist < min_games) & o["fair_prob"].notna()
    w = (w_min + (1 - w_min) * np.clip(hist / min_games, 0.0, 1.0)).where(thin, 1.0)
    o["market_blend_weight"] = w.astype(float)
    p = (w * o["model_prob"] + (1 - w) * o["fair_prob"]).clip(bt.EPS, 1 - bt.EPS)
    o["model_prob"] = p
    o["model_p_win"] = p * (1 - o["model_p_push"].clip(0, 0.999))
    return o


def price_markets(con: duckdb.DuckDBPyConnection, sharp_priority: Sequence[str] = dv.SHARP_BOOKS,
                  devig_method: str = "shin", n_trials: int = gs.N_TRIALS, seed: int = 11,
                  include_started: bool = False, now: datetime | None = None,
                  depth: dict | None = None, weather: dict[str, dict] | None = None) -> tuple[pd.DataFrame, dict]:
    """Every quoted selection with devigged fair probability, best price and model probability.

    Fair probabilities always come from :func:`devig.fair_probabilities` (sharp book first,
    consensus fallback, rule 5); player names go through the entity resolver (rule 4).
    ``depth`` is the dashboard's injury / depth-chart spec (``depth_spec``): inactive players'
    props are skipped, every game is simulated with it, and TD-model probabilities are scaled by
    the simulated change for teams it affects. ``weather`` maps game_id -> weather dict
    (``weather_client``); a game without an entry gets dome weather if it has a roof, else none.
    """
    diag: dict[str, Any] = {"unmatched_players": [], "unsupported_markets": {}, "games_without_model": [],
                            "inactive_players": 0, "roster_rejected": {}}
    inactive = set((depth or {}).get("inactive", []))
    manual = manual_depth_ids(depth)
    odds = latest_odds(con, include_started, now)
    if odds.empty:
        return pd.DataFrame(), diag
    odds = odds[odds["game_id"].notna()].copy()
    diag["unmapped_events"] = int(odds["game_id"].isna().sum())
    if odds["is_player_prop"].astype(bool).any():
        odds["gsis_id"], diag["unmatched_players"] = resolve_player_rows(odds, make_resolver(con))
    else:
        odds["gsis_id"] = np.nan
    fair = dv.fair_probabilities(odds, devig_method, sharp_priority)
    if fair.empty:
        return pd.DataFrame(), diag
    meta = odds.drop_duplicates("event_id").set_index("event_id")[
        ["game_id", "game", "home_team", "away_team", "home_abbr", "away_abbr", "commence_time_utc"]]
    fair = fair.join(meta, on="event_id")
    keys = dv.add_group_keys(odds)[["selection_key", "gsis_id"]].drop_duplicates("selection_key")
    fair = fair.merge(keys, on="selection_key", how="left")
    tdp = td_predictions(con, fair["game_id"].dropna().unique().tolist())

    rows = []
    for gid, g in fair.groupby("game_id", sort=False):
        w = (weather or {}).get(gid) or controlled_weather(con, gid)
        sim, scores = simulate_for_game(con, gid, n_trials, seed, depth=depth, weather=w)
        if scores is None:
            diag["games_without_model"].append(gid)
            continue
        hist_depth = player_history(sim)
        home_t, away_t = con.execute("SELECT home_team, away_team FROM schedules WHERE game_id = ?",
                                     [gid]).fetchall()[0]
        roster = evc.game_roster(sim.players if sim is not None else None, home_t, away_t)
        base_sim: list[gs.SimResult | None] = []      # lazily simulated without overrides (TD scaling)
        for r in g.itertuples(index=False):
            mk, name = r.market_key, r.outcome_name
            point = None if pd.isna(r.outcome_point) else float(r.outcome_point)
            p_win = p_push = None
            label, side = name, name
            if mk in GAME_MARKETS:
                if mk in ("spreads", "alternate_spreads", "totals", "alternate_totals", "team_totals",
                          "alternate_team_totals") and point is None:
                    continue
                p_win, p_push = bt.game_market_prob(scores[0], scores[1], mk, name, point, r.home_team,
                                                    r.away_team, r.outcome_description)
                if mk in ("team_totals", "alternate_team_totals"):
                    label = er.team_to_abbr(r.outcome_description) or r.outcome_description
                elif mk in ("h2h", "spreads", "alternate_spreads"):
                    label = er.team_to_abbr(name) or name
                    side = "ML" if mk == "h2h" else ""
                else:
                    label = r.game
            else:
                base = mk.removesuffix("_alternate")
                stat = gs.MARKET_STATS.get(base)
                label = r.outcome_description
                pid = r.gsis_id
                if stat is None or not isinstance(pid, str):
                    key = "unmatched_player" if stat is not None else base
                    diag["unsupported_markets"][key] = diag["unsupported_markets"].get(key, 0) + 1
                    continue
                if pid in inactive:
                    diag["inactive_players"] += 1
                    continue
                why = evc.roster_check(pid, roster, home_t, away_t)     # strict per-game roster
                if why is not None:
                    diag["roster_rejected"][why] = diag["roster_rejected"].get(why, 0) + 1
                    continue
                if stat in TD_STATS:
                    tp = tdp[(tdp["game_id"] == gid) & (tdp["gsis_id"] == pid)]
                    if len(tp) and sim is not None and (depth is not None or w) and _depth_touches(sim, pid):
                        if not base_sim:
                            base_sim.append(simulate_for_game(con, gid, n_trials, seed)[0])
                        p_yes = float(tp[f"p_{stat}"].iloc[0]) * _td_ratio(sim, base_sim[0], pid, stat)
                        p_yes = float(np.clip(p_yes, bt.EPS, 1 - bt.EPS))
                    elif len(tp):
                        p_yes = float(tp[f"p_{stat}"].iloc[0])
                    elif sim is not None and pid in sim.stats:
                        p_yes = sim.prob_at_least(pid, stat, 1)
                    else:
                        continue
                    if point is not None and point > 0.5 and sim is not None and pid in sim.stats:
                        p_yes = sim.prob_over(pid, stat, point)    # "2+ TDs" style lines
                    p_win, p_push = (p_yes if name in ("Yes", "Over") else 1 - p_yes), 0.0
                else:
                    if sim is None or pid not in sim.stats or point is None or stat not in sim.stats[pid]:
                        diag["unsupported_markets"][base] = diag["unsupported_markets"].get(base, 0) + 1
                        continue
                    over, push = _p_over(sim.get(pid, stat), point)
                    p_win, p_push = (over if name == "Over" else max(1 - over - push, bt.EPS)), push
            rows.append({
                "game_id": gid, "game": r.game, "commence_time_utc": r.commence_time_utc, "event_id": r.event_id,
                "market_key": mk, "market_category": bt.market_category(mk.removesuffix("_alternate")),
                "is_alternate": "alternate" in mk, "selection": label, "side": side, "line": point,
                "outcome_name": name, "outcome_description": r.outcome_description,
                "home_team": r.home_team, "away_team": r.away_team,
                "roster_valid": True if mk not in GAME_MARKETS else None,
                "gsis_id": r.gsis_id if isinstance(r.gsis_id, str) else None,
                "best_book": r.best_book, "best_american": r.best_price_american,
                "best_decimal": r.best_price_decimal, "fair_prob": r.fair_prob, "fair_source": r.fair_source,
                "devig_method": r.devig_method, "n_books": r.n_books, "model_p_win": float(p_win),
                "model_p_push": float(p_push), "selection_key": r.selection_key,
                "hist_games": hist_depth.get(r.gsis_id, (np.nan, False))[0] if isinstance(r.gsis_id, str) else np.nan,
                "cold_start": bool(hist_depth.get(r.gsis_id, (np.nan, False))[1]) if isinstance(r.gsis_id, str) else False,
                "manual_depth": isinstance(r.gsis_id, str) and r.gsis_id in manual})
    out = pd.DataFrame(rows)
    if out.empty:
        return out, diag
    out["model_prob"] = (out["model_p_win"] / (1 - out["model_p_push"].clip(0, 0.999))).clip(bt.EPS, 1 - bt.EPS)
    out = blend_thin_history(out)
    out = evc.attach_circa(out, evc.circa_quotes(odds, devig_method))
    out = evc.market_shrinkage(out)     # liquid markets: pull > 10 pp edges toward the no-vig line
    out["fair_american"] = dv.decimal_to_american(1 / out["fair_prob"].clip(bt.EPS, 1 - bt.EPS))
    out["model_american"] = dv.decimal_to_american(1 / out["model_prob"])
    return out, diag


def _depth_touches(sim: gs.SimResult, gsis_id: str) -> bool:
    """Did the depth overrides change this player's team (outs, QB swap, efficiency)?"""
    pl = sim.players.set_index("gsis_id")
    if gsis_id not in pl.index:
        return False
    adj = sim.adjustments.get(pl.at[gsis_id, "team"], {})
    wf = adj.get("weather") or {}
    if any(abs(float(wf.get(k, 1.0)) - 1.0) > 1e-9 for k in ("wind_pass_efficiency", "wet_cold", "pass_rate")):
        return True
    return (abs(adj.get("pass_efficiency", 1.0) - 1.0) > 1e-9 or abs(adj.get("qb_attempt_share", 1.0) - 1.0) > 1e-9
            or bool(adj.get("changed_players")))


def _td_ratio(sim: gs.SimResult, base: gs.SimResult | None, gsis_id: str, stat: str) -> float:
    """Simulated TD probability with / without the depth overrides (clipped to [0.25, 3])."""
    if base is None or gsis_id not in sim.stats or gsis_id not in base.stats:
        return 1.0
    return float(np.clip(sim.prob_at_least(gsis_id, stat, 1) / base.prob_at_least(gsis_id, stat, 1), 0.25, 3.0))


def apply_bankroll(priced: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """EV %, edge %, fractional-Kelly stake and the +EV flag (cheap; reruns on every slider move)."""
    if priced.empty:
        return priced.assign(ev_pct=[], edge_pct=[], kelly_stake=[], is_bet=[])
    c = priced.copy()
    p, push, d = c["model_p_win"].to_numpy(float), c["model_p_push"].to_numpy(float), c["best_decimal"].to_numpy(float)
    c["ev_pct"] = dv.ev_pct(p, d, push)
    c["edge_pct"] = dv.edge_pct(c["model_prob"].to_numpy(float), c["fair_prob"].to_numpy(float))
    c["kelly_stake"] = dv.kelly_stake(p, d, settings.bankroll, settings.kelly, push, settings.max_stake_pct)
    c["is_bet"] = (c["ev_pct"] > 0) & (c["edge_pct"] >= settings.min_edge_pct) & (c["kelly_stake"] > 0)
    return c


SCANNER_COLUMNS = {"game": "Game", "selection": "Player/Team", "market_key": "Market", "side": "Side",
                   "line": "Line", "best_book": "Best Book", "best_american": "Best Odds",
                   "fair_american": "Sharp No-Vig Fair", "model_american": "Model Fair", "edge_pct": "Edge %",
                   "ev_pct": "EV %", "kelly_stake": "Kelly Stake $", "hist_games": "Hist. Games",
                   "fair_source": "Fair Source", "n_books": "Books"}
DEFAULT_MIN_EDGE_PCT = 2.5
DEFAULT_MAX_EDGE_PCT = 15.0
DEFAULT_MIN_HIST_GAMES = 5
DEFAULT_MIN_BOOKS = 3


def filter_evaluated(evaluated: pd.DataFrame, positive_only: bool = True, categories: Sequence[str] | None = None,
                     games: Sequence[str] | None = None, books: Sequence[str] | None = None,
                     include_alternates: bool = True, max_edge_pct: float | None = None,
                     min_hist_games: int | None = None, min_books: int | None = None) -> pd.DataFrame:
    """Row filter behind the scanner table and its KPIs.

    ``max_edge_pct`` drops selections whose edge exceeds the cap (edges that large are almost
    always model error, e.g. thin-history players, not market error). ``min_hist_games`` drops
    player props for players with fewer games above 20% snap share; game markets are unaffected,
    and so are players the user brought in by hand (``manual_depth``: starting-QB pick or
    re-activated). ``min_books`` drops selections quoted by fewer books.
    """
    d = evaluated
    if d.empty:
        return d
    if positive_only:
        d = d[d["is_bet"]]
    if categories:
        d = d[d["market_category"].isin(categories)]
    if games:
        d = d[d["game"].isin(games)]
    if books:
        d = d[d["best_book"].isin(books)]
    if not include_alternates:
        d = d[~d["is_alternate"]]
    if max_edge_pct is not None:
        d = d[d["edge_pct"] <= max_edge_pct]
    if min_hist_games:
        hist = d["hist_games"] if "hist_games" in d else pd.Series(np.nan, index=d.index)
        is_prop = d["market_key"].str.startswith("player_")
        manual = d["manual_depth"].fillna(False).astype(bool) if "manual_depth" in d else False
        d = d[~is_prop | (hist.fillna(0) >= min_hist_games) | manual]
    if min_books:
        d = d[d["n_books"].fillna(0) >= min_books]
    return d


def format_scanner(d: pd.DataFrame) -> pd.DataFrame:
    if d.empty:
        return pd.DataFrame(columns=list(SCANNER_COLUMNS.values()))
    d = d.copy()
    if "hist_games" not in d:
        d["hist_games"] = np.nan
    return d.sort_values("edge_pct", ascending=False)[list(SCANNER_COLUMNS)].rename(columns=SCANNER_COLUMNS)


def scanner_table(evaluated: pd.DataFrame, positive_only: bool = True, categories: Sequence[str] | None = None,
                  games: Sequence[str] | None = None, books: Sequence[str] | None = None,
                  include_alternates: bool = True, max_edge_pct: float | None = None,
                  min_hist_games: int | None = None, min_books: int | None = None) -> pd.DataFrame:
    return format_scanner(filter_evaluated(evaluated, positive_only, categories, games, books, include_alternates,
                                           max_edge_pct, min_hist_games, min_books))


# ======================================================================================
# Parlay builder & bet journal
# ======================================================================================
PARLAY_LEG_KEYS = ("game_id", "market_key", "outcome_name", "outcome_description", "line", "gsis_id", "model_prob",
                   "home_team", "away_team", "selection_key")


def parlay_legs(rows: pd.DataFrame, labels: Sequence[str]) -> list[dict[str, Any]]:
    """JSON-able legs from scanner rows (``labels`` = the screener's "Jugada" text)."""
    legs = []
    for (_, r), label in zip(rows.iterrows(), labels):
        leg = {k: (None if k not in r or (isinstance(r[k], float) and np.isnan(r[k])) else r[k])
               for k in PARLAY_LEG_KEYS}
        leg["model_prob"] = float(leg["model_prob"])
        leg["line"] = None if leg["line"] is None else float(leg["line"])
        leg["label"] = str(label)
        legs.append(leg)
    return legs


def parlay_outcomes(con: duckdb.DuckDBPyConnection, legs: Sequence[dict[str, Any]], n_trials: int, seed: int,
                    depth: dict | None = None, weather: dict[str, dict] | None = None) -> list[np.ndarray | None]:
    """Per-trial win indicators for every leg; legs of one game share that game's simulation."""
    sims: dict[str, tuple] = {}
    out = []
    for leg in legs:
        gid = leg["game_id"]
        if gid not in sims:
            w = (weather or {}).get(gid) or controlled_weather(con, gid)
            sims[gid] = simulate_for_game(con, gid, n_trials, seed, depth=depth, weather=w)
        sim, scores = sims[gid]
        out.append(pl.leg_indicator(leg, sim, scores))
    return out


def log_pick_callback(row: dict[str, Any], odds_key: str, book_key: str = "log_book") -> None:
    """``on_click`` of "Log Pick": append the pick (price from the card's input) to the journal."""
    taken = st.session_state.get(odds_key)
    if taken is None or abs(float(taken)) < 100:
        st.session_state["journal_msg"] = ("error", "Momio inválido: usa formato americano (≥ +100 o ≤ -100).")
        return
    pick = jr.make_pick(row, float(taken), book=str(st.session_state.get(book_key) or "draftea"))
    try:
        ok = jr.append_pick(pick)
    except OSError as exc:
        st.session_state["journal_msg"] = ("error", f"No se pudo escribir la bitácora: {exc}")
        return
    st.session_state["journal_msg"] = (("success", f"Pick registrado: {row.get('selection')} @ {int(taken):+d}") if ok
                                       else ("warning", "Ese pick ya estaba registrado a ese momio."))


def journal_version() -> str:
    p = jr.journal_path()
    if not p.exists():
        return "missing"
    s = p.stat()
    return f"{s.st_mtime_ns}:{s.st_size}"


# ======================================================================================
# Line shopping
# ======================================================================================
def selection_label(df: pd.DataFrame) -> pd.Series:
    desc = df["outcome_description"].fillna("").astype(str)
    total_like = (df["market_key"].str.contains("total") | df["market_key"].str.startswith("player_")).to_numpy()
    pts = pd.to_numeric(df["outcome_point"], errors="coerce").to_numpy(float)
    pt = pd.Series(["" if np.isnan(v) else (f" {v:g}" if tl else f" {v:+g}") for v, tl in zip(pts, total_like)],
                   index=df.index)
    return (desc.where(desc == "", desc + " ") + df["outcome_name"].astype(str) + pt).str.strip()


def line_shop_matrix(odds: pd.DataFrame, event_id: str, market_key: str, method: str = "shin",
                     sharp_priority: Sequence[str] = dv.SHARP_BOOKS, stale_minutes: float = 30.0,
                     off_market_pp: float = 3.0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(American price matrix [selection x book], flag matrix, per-book detail).

    Flags: ``best`` (best price for the selection), ``off`` (that book's own no-vig probability is
    >= ``off_market_pp`` points from the fair line), ``stale`` (book's market updated
    >= ``stale_minutes`` before the freshest book). A cell can be e.g. ``"best off"``.
    """
    d = odds[(odds["event_id"] == event_id) & (odds["market_key"] == market_key)].copy()
    if d.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    per_book = dv.devig_book_groups(d, method)
    fair = dv.fair_probabilities(d, method, sharp_priority).set_index("selection_key")
    per_book["fair_prob"] = per_book["selection_key"].map(fair["fair_prob"])
    per_book["label"] = selection_label(per_book)
    upd = pd.to_datetime(per_book["market_last_update_utc"].fillna(per_book["bookmaker_last_update_utc"]))
    per_book["lag_min"] = (upd.max() - upd).dt.total_seconds() / 60
    per_book["off_pp"] = 100 * (per_book["fair_prob_book"] - per_book["fair_prob"])
    order = per_book.drop_duplicates("label").sort_values(["outcome_description", "outcome_point", "outcome_name"],
                                                          na_position="first")["label"].tolist()
    books = sorted(per_book["bookmaker_key"].unique(), key=lambda b: (b not in sharp_priority, b))
    price = per_book.pivot_table(index="label", columns="bookmaker_key", values="price_american", aggfunc="last")
    price = price.reindex(index=order, columns=books)
    best = per_book.groupby("label")["price_decimal"].transform("max") == per_book["price_decimal"]
    per_book["flag"] = (np.where(best, "best ", "") + np.where(per_book["off_pp"].abs() >= off_market_pp, "off ", "")
                        + np.where(per_book["lag_min"] >= stale_minutes, "stale", "")).astype(str)
    per_book["flag"] = per_book["flag"].str.strip()
    flags = per_book.pivot_table(index="label", columns="bookmaker_key", values="flag", aggfunc="last")
    flags = flags.reindex(index=order, columns=books).fillna("")
    fair_by_label = per_book.dropna(subset=["fair_prob"]).drop_duplicates("label").set_index("label")["fair_prob"]
    price.insert(0, "Fair (no-vig)", fair_by_label.reindex(order).map(
        lambda p: float(dv.decimal_to_american(1 / p)) if pd.notna(p) else np.nan).to_numpy())
    flags.insert(0, "Fair (no-vig)", "fair")
    detail = per_book[["bookmaker_key", "label", "price_american", "fair_prob_book", "fair_prob", "off_pp",
                       "lag_min", "flag"]].sort_values(["label", "bookmaker_key"])
    return price, flags, detail


# ======================================================================================
# Player explorer
# ======================================================================================
def explorer_games(con: duckdb.DuckDBPyConnection, include_past: bool = False,
                   today: pd.Timestamp | None = None) -> pd.DataFrame:
    """Games that have player features (simulatable), upcoming first, with their current market lines
    (:func:`market_lines.current_lines`)."""
    today = (today or pd.Timestamp.now()).normalize()
    df = con.execute("""
        SELECT s.game_id, s.season, s.week, s.game_date, s.home_team, s.away_team, s.home_score
        FROM schedules s WHERE s.game_id IN (SELECT DISTINCT game_id FROM player_features)
           -- unplayed game whose week isn't built yet: simulatable from each team's last available week
           OR (s.home_score IS NULL
               AND EXISTS (SELECT 1 FROM player_features f WHERE f.team = s.home_team AND f.game_date < s.game_date)
               AND EXISTS (SELECT 1 FROM player_features f WHERE f.team = s.away_team AND f.game_date < s.game_date)
               AND EXISTS (SELECT 1 FROM team_features t WHERE t.team = s.home_team AND t.game_date < s.game_date)
               AND EXISTS (SELECT 1 FROM team_features t WHERE t.team = s.away_team AND t.game_date < s.game_date))
        ORDER BY s.game_date, s.game_id""").df()
    df = df.merge(ml.current_lines(con)[["game_id", "spread_line", "total_line"]], on="game_id", how="left")
    df["game_date"] = pd.to_datetime(df["game_date"])
    if not include_past:
        df = df[df["game_date"] >= today - pd.Timedelta(days=1)]
    else:
        df = df.sort_values("game_date", ascending=False)
    df["label"] = (df["away_team"] + " @ " + df["home_team"] + "  ·  " + df["game_date"].dt.strftime("%a %b %d")
                   + "  (wk " + df["week"].astype(str) + ")")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Matchup simulation card (Player Sim): starters side by side + automatic insights
# --------------------------------------------------------------------------------------
MATCHUP_ROLES = (("QB", "QB", None), ("RB1", "RB", "carry_share"), ("WR1", "WR", "target_share"),
                 ("WR2", "WR", "target_share"), ("TE1", "TE", "target_share"))
MATCHUP_COLUMNS = ["Rol", "Jugador", "Pase", "Carrera", "Rec", "TD pase", "TD"]


def _mean(sim: gs.SimResult, pid: str, stat: str) -> float:
    s = sim.stats.get(pid, {})
    return float(np.mean(sim.sample(pid, stat))) if stat in s else 0.0     # given that he plays


def matchup_starters(sim: gs.SimResult, team: str) -> pd.DataFrame:
    """Active QB, RB1, WR1, WR2 and TE1 of ``team`` with their mean projections (yards and TDs).

    QB = the simulated starter; the others rank the team's simulated players by carry / target share.
    ``TD pase`` is the QB's passing TDs, ``TD`` the player's own rushing + receiving TDs."""
    p = sim.players
    p = p[(p["team"] == team) & p["active"].astype(bool) & p["gsis_id"].isin(list(sim.stats))]
    rows, used = [], set()
    for role, pos, share in MATCHUP_ROLES:
        if share is None:
            g = p[p["is_starting_qb"].astype(bool)]
        else:
            g = p[(p["position"] == pos) & ~p["gsis_id"].isin(used)].sort_values(share, ascending=False)
        if g.empty:
            continue
        r = g.iloc[0]
        pid = str(r["gsis_id"])
        used.add(pid)
        rows.append({"Rol": role, "Jugador": str(r["player_name"]), "Pase": _mean(sim, pid, "pass_yds"),
                     "Carrera": _mean(sim, pid, "rush_yds"), "Rec": _mean(sim, pid, "reception_yds"),
                     "TD pase": _mean(sim, pid, "pass_tds"),
                     "TD": _mean(sim, pid, "rush_tds") + _mean(sim, pid, "rec_tds"), "gsis_id": pid})
    return pd.DataFrame(rows, columns=MATCHUP_COLUMNS + ["gsis_id"])


def _short(name: Any) -> str:
    return str(name or "").strip() or "—"


def _pct(x: Any) -> str:
    return f"{100 * float(x):.1f}%"


def _ok(*xs: Any) -> bool:
    try:
        return all(x is not None and np.isfinite(float(x)) for x in xs)
    except (TypeError, ValueError):
        return False


def pressure_insight(sim: gs.SimResult, offense: str) -> tuple[float, str] | None:
    """(score, text) on the opposing pass rush against ``offense``'s starting QB."""
    s = sim.scheme.get(offense) or {}
    if (not s.get("usable") or not _ok(s.get("hit_sack_rate"), s.get("league_hit_sack_rate"))
            or float(s["league_hit_sack_rate"]) <= 0):
        return None
    names = sim.players.set_index("gsis_id")["player_name"]
    qb = _short(names.get(s.get("qb"))) if s.get("qb") else f"el QB de {offense}"
    f = float(s.get("qb_pressure_factor") or 1.0)
    rel = float(s["hit_sack_rate"]) / float(s["league_hit_sack_rate"]) - 1
    lado = "más" if rel >= 0 else "menos"
    text = (f"**Presión:** la defensa de {s['defense']} llega al QB (sack o golpe) en {_pct(s['hit_sack_rate'])} de los "
            f"dropbacks en sus últimos {int(s.get('scheme_games') or 0)} partidos ({abs(100 * rel):.0f}% {lado} que la "
            f"liga, {_pct(s['league_hit_sack_rate'])}).")
    if _ok(s.get("blitz_rate"), s.get("league_blitz_rate")):
        text += f" Blitz (5+ rushers) {_pct(s['blitz_rate'])} vs {_pct(s['league_blitz_rate'])} de la liga."
    if _ok(s.get("qb_pressured_ypd"), s.get("qb_clean_ypd")):
        text += (f" {qb} promedia {float(s['qb_pressured_ypd']):.1f} yds por dropback bajo presión y "
                 f"{float(s['qb_clean_ypd']):.1f} sin ella")
        text += (f": su pase va x{f:.2f} por esquema." if s.get("applied")
                 else f" (impacto estimado x{f:.2f}; el ajuste de esquema está apagado en el modelo).")
    return 100 * abs(f - 1) + 10 * abs(rel), text


def depth_insight(sim: gs.SimResult, offense: str) -> tuple[float, str] | None:
    """(score, text) on the receiver whose short / deep profile fits the opposing defense best or worst."""
    s = sim.scheme.get(offense) or {}
    rec = s.get("receivers") or {}
    active = set(sim.players.loc[sim.players["active"].astype(bool), "gsis_id"]) & set(sim.stats)
    rec = {k: v for k, v in rec.items() if k in active and _ok(v.get("depth"), v.get("deep_share"))}
    if not s.get("usable") or not rec or not _ok(s.get("deep_ypa_ratio"), s.get("short_ypa_ratio")):
        return None
    shares = sim.players.set_index("gsis_id")["target_share"]
    top = sorted(rec, key=lambda k: float(shares.get(k, 0.0)), reverse=True)[:4]   # receivers who matter
    pid = max(top, key=lambda k: abs(float(rec[k]["depth"]) - 1))
    r = rec[pid]
    name = _short(sim.players.set_index("gsis_id")["player_name"].get(pid))
    deep, short = float(s["deep_ypa_ratio"]) - 1, float(s["short_ypa_ratio"]) - 1
    verb = lambda x: f"{abs(100 * x):.0f}% {'más' if x >= 0 else 'menos'}"  # noqa: E731
    text = (f"**Profundidad:** {s['defense']} permite {verb(deep)} yardas por intento que la liga en pases de "
            f"{gs._tr.DEEP_AIR_YARDS}+ air yards y {verb(short)} en pases cortos. {name} recibe {_pct(r['deep_share'])} de sus "
            f"targets en profundidad → x{float(r['depth']):.2f} en eficiencia")
    text += "." if s.get("applied") else " (estimado; ajuste de esquema apagado)."
    return 100 * abs(float(r["depth"]) - 1), text


def absence_insight(sim: gs.SimResult, team: str) -> tuple[float, str] | None:
    """(score, text) on ``team``'s biggest absence and who absorbs his volume."""
    p = sim.players[sim.players["team"] == team].copy()
    if p.empty:
        return None
    for c in ("target_share_if_active", "carry_share_if_active"):
        p[c] = pd.to_numeric(p.get(c), errors="coerce").fillna(0.0)
    p["vol"] = p["target_share_if_active"] + p["carry_share_if_active"]
    out = p[~p["active"].astype(bool) & (p["position"] != "QB")].sort_values("vol", ascending=False)
    if out.empty or float(out["vol"].iloc[0]) < 0.08:
        return None
    o = out.iloc[0]
    act = p[p["active"].astype(bool)].copy()
    col = "target_share" if o["target_share_if_active"] >= o["carry_share_if_active"] else "carry_share"
    act["gain"] = act[col] - act[f"{col}_if_active"]
    unit = "targets" if col == "target_share" else "acarreos"
    text = (f"**Volumen por bajas:** {team} juega sin {_short(o['player_name'])} ({o['position']}, "
            f"{_pct(o[f'{col}_if_active'])} de los {unit} cuando juega).")
    if not act.empty and float(act["gain"].max()) > 0.005:
        g = act.sort_values("gain", ascending=False).iloc[0]
        text += (f" El mayor beneficiado es {_short(g['player_name'])}: {_pct(g[col])} de los {unit} "
                 f"(+{100 * float(g['gain']):.1f} pp).")
    return 100 * float(o["vol"]) / 2, text


def pace_insight(sim: gs.SimResult, away: str, home: str) -> tuple[float, str] | None:
    """(score, text) on the market total vs a neutral game and the projected volume."""
    pa, ph = sim.inputs.get(away), sim.inputs.get(home)
    if pa is None or ph is None or pa.market_total is None:
        return None
    total = float(pa.market_total)
    diff = total - gs.PACE_NEUTRAL_TOTAL
    pts = {t: float(np.mean(sim.teams[t]["points"])) for t in (away, home) if t in sim.teams}
    tono = "partido de ritmo alto" if diff >= 2 else "partido de ritmo bajo" if diff <= -2 else "ritmo neutral"
    text = (f"**Ritmo:** total implícito {total:g} ({diff:+.1f} vs {gs.PACE_NEUTRAL_TOTAL:g} de referencia), {tono}. "
            f"Volumen proyectado: {away} {pa.pred_plays:.0f} jugadas ({100 * pa.pred_pass_rate:.0f}% pase) y "
            f"{home} {ph.pred_plays:.0f} ({100 * ph.pred_pass_rate:.0f}% pase)")
    if len(pts) == 2:
        text += f"; marcador medio {away} {pts[away]:.1f} – {pts[home]:.1f} {home}."
    else:
        text += "."
    return 2 * abs(diff), text


def favorite_insight(sim: gs.SimResult, away: str, home: str) -> tuple[float, str] | None:
    if not {away, home} <= set(sim.teams):
        return None
    b = sim.scoreboard(away, home, top=1)
    fav, p = (home, b["p_home"]) if b["p_home"] >= b["p_away"] else (away, b["p_away"])
    margin = abs(b["home_mean"] - b["away_mean"])
    return 0.5 * abs(p - 0.5) * 10, (f"**Favorito:** {fav} gana {_pct(p)} de las {b['n_trials']:,} simulaciones, "
                                     f"por {margin:.1f} puntos de media.")


def matchup_insights(sim: gs.SimResult, away: str, home: str, n: int = 3) -> list[str]:
    """Up to ``n`` short Spanish insights from this simulation, strongest first, one per kind
    (pass rush, target depth, absences, pace, favorite): everything comes from the sim's own inputs."""
    kinds: dict[str, list[tuple[float, str]]] = {}
    for team in (away, home):
        for kind, fn in (("presion", pressure_insight), ("profundidad", depth_insight), ("bajas", absence_insight)):
            r = fn(sim, team)
            if r:
                kinds.setdefault(kind, []).append(r)
    for kind, fn in (("ritmo", pace_insight), ("favorito", favorite_insight)):
        r = fn(sim, away, home)
        if r:
            kinds.setdefault(kind, []).append(r)
    best = sorted((max(v, key=lambda x: x[0]) for v in kinds.values()), key=lambda x: x[0], reverse=True)
    return [t for _, t in best[:n]]


def usage_overrides(player: pd.Series, target_share: float, carry_share: float, snap_share: float,
                    tol: float = 1e-3) -> dict[str, dict[str, float]]:
    """Override dict for ``simulate_game``. Snap share scales opportunity: shares are multiplied
    by ``snap_share / baseline snap share`` (teammates are rescaled by the simulator). ``tol``
    exceeds the sliders' 3-decimal rounding, so an untouched slider is never an override."""
    base_snap = float(player.get("snap_share_ewm5") or 0.0)
    ratio = snap_share / base_snap if base_snap > tol else 1.0
    t, c = target_share * ratio, carry_share * ratio
    ov: dict[str, float] = {}
    if abs(t - float(player["target_share"])) > tol:
        ov["target_share"] = float(np.clip(t, 0.0, 0.95))
    if abs(c - float(player["carry_share"])) > tol:
        ov["carry_share"] = float(np.clip(c, 0.0, 0.95))
    return {player["gsis_id"]: ov} if ov else {}


def player_book_lines(odds: pd.DataFrame, game_id: str, gsis_id: str, stat: str,
                      resolver: er.PlayerResolver | None = None) -> pd.DataFrame:
    """Every book's main and alternate line for ``gsis_id``'s ``stat`` in this game."""
    cols = ["bookmaker_key", "market_key", "line", "Over", "Under", "is_alternate"]
    if odds.empty or "game_id" not in odds:
        return pd.DataFrame(columns=cols)
    d = odds[(odds["game_id"] == game_id) & odds["is_player_prop"].astype(bool)].copy()
    d = d[d["base_market"].map(gs.MARKET_STATS.get) == stat]
    if d.empty:
        return pd.DataFrame(columns=cols)
    if "gsis_id" not in d:
        if resolver is None:
            raise ValueError("resolver required to map player names to gsis_id")
        d["gsis_id"], _ = resolve_player_rows(d, resolver)
    d = d[d["gsis_id"] == gsis_id]
    if d.empty:
        return pd.DataFrame(columns=cols)
    d["line"] = pd.to_numeric(d["outcome_point"], errors="coerce").fillna(0.5)
    d["side"] = d["outcome_name"].replace({"Yes": "Over", "No": "Under"})
    out = d.pivot_table(index=["bookmaker_key", "market_key", "line"], columns="side", values="price_american",
                        aggfunc="last").reset_index()
    for side in ("Over", "Under"):
        if side not in out:
            out[side] = np.nan
    out["is_alternate"] = out["market_key"].str.endswith("_alternate")
    return out[cols].sort_values(["line", "bookmaker_key"]).reset_index(drop=True)


def main_line_fair_prob(lines: pd.DataFrame, line: float, method: str = "shin",
                        sharp_priority: Sequence[str] = dv.SHARP_BOOKS) -> tuple[float, str | None]:
    """Devigged market P(over) at ``line`` (rule 5): the first sharp book quoting both sides there,
    else the median across books. ``(nan, None)`` when no book prices both sides of that line."""
    if lines is None or lines.empty:
        return float("nan"), None
    d = lines[(lines["line"] == line) & ~lines["is_alternate"].astype(bool)].dropna(subset=["Over", "Under"])
    if d.empty:
        return float("nan"), None
    fair = {str(r.bookmaker_key): float(dv.devig_american([r.Over, r.Under], method)[0]) for r in d.itertuples()}
    for book in sharp_priority:
        if book in fair:
            return fair[book], book
    return float(np.median(list(fair.values()))), "consensus"


ALL_PLAYERS = "Todos los jugadores"
_SIDE_SUFFIXES = (" Over", " Under", " Yes", " No")


def shop_player_name(label: str) -> str:
    """Line-shop row label ("Name Over 4.5", "Name Yes") -> player name."""
    for suffix in _SIDE_SUFFIXES:
        i = label.rfind(suffix)
        if i > 0 and (i + len(suffix) == len(label) or label[i + len(suffix)] == " "):
            return label[:i]
    return label


def shop_players(price_index: Sequence[str]) -> list[str]:
    """Dropdown options for the Line Shopper: every player quoted in the market, alphabetical."""
    return sorted({shop_player_name(str(lbl)) for lbl in price_index})


def line_probabilities(x: np.ndarray, lines: Sequence[float]) -> pd.DataFrame:
    rows = []
    for ln in sorted(set(float(v) for v in lines)):
        over, push = bt.p_over(x, ln)
        under = max(1 - over - push, bt.EPS)
        rows.append({"line": ln, "p_over": over, "p_push": push, "p_under": under,
                     "fair_over": float(dv.decimal_to_american(1 / (over / (1 - push)))) if push < 1 else np.nan,
                     "fair_under": float(dv.decimal_to_american(1 / (under / (1 - push)))) if push < 1 else np.nan})
    return pd.DataFrame(rows)


# ======================================================================================
# Backtest
# ======================================================================================
def backtest_runs(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    if not table_exists(con, "backtest_results"):
        return pd.DataFrame(columns=["run_id", "created_at_utc", "config"])
    return con.execute("""SELECT run_id, MAX(created_at_utc) AS created_at_utc, ANY_VALUE(config) AS config
                          FROM backtest_results GROUP BY run_id ORDER BY 2 DESC""").df()


def load_backtest(con: duckdb.DuckDBPyConnection, run_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    res = con.execute("SELECT * FROM backtest_results WHERE run_id = ?", [run_id]).df()
    if not table_exists(con, "backtest_bets"):
        return res, pd.DataFrame()
    bets = con.execute("""SELECT b.*, s.game_date FROM backtest_bets b LEFT JOIN schedules s USING (game_id)
                          WHERE b.run_id = ?""", [run_id]).df()
    bets["game_date"] = pd.to_datetime(bets["game_date"])
    return res, bets


def run_bankroll(results: pd.DataFrame, default: float = dv.DEFAULT_BANKROLL) -> float:
    try:
        return float(json.loads(results["config"].dropna().iloc[0]).get("bankroll", default))
    except (IndexError, ValueError, TypeError, AttributeError):
        return default


def equity_curve(bets: pd.DataFrame, bankroll: float, by_category: bool = True) -> pd.DataFrame:
    """Bankroll after each betting day (stakes sized on the fixed starting bankroll, as in the backtest)."""
    b = bets[bets["is_bet"].astype(bool)].dropna(subset=["game_date"])
    if b.empty:
        return pd.DataFrame(columns=["game_date", "series", "bankroll", "n_bets"])
    parts = [b.assign(series="All markets")]
    if by_category:
        parts.append(b.assign(series=b["market_category"]))
    d = pd.concat(parts)
    daily = d.groupby(["series", "game_date"]).agg(profit=("profit", "sum"), n=("profit", "size")).reset_index()
    daily = daily.sort_values(["series", "game_date"])
    daily["bankroll"] = bankroll + daily.groupby("series")["profit"].cumsum()
    daily["n_bets"] = daily.groupby("series")["n"].cumsum()
    return daily[["game_date", "series", "bankroll", "n_bets"]]


def calibration_table(bets: pd.DataFrame, categories: Sequence[str] | None = None, n_bins: int = 10) -> pd.DataFrame:
    """Reliability curve (model and market) on settled, non-push predictions."""
    d = bets[bets["outcome"].isin(["win", "loss"])]
    if categories:
        d = d[d["market_category"].isin(categories)]
    if d.empty:
        return pd.DataFrame(columns=["source", "bin", "mean_pred", "observed", "n"])
    y = (d["outcome"] == "win").astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    out = []
    for source, col in (("Model", "model_prob"), ("Market (devigged)", "fair_prob")):
        p = d[col].astype(float)
        b = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
        g = pd.DataFrame({"p": p.to_numpy(), "y": y.to_numpy(), "bin": b}).groupby("bin")
        t = g.agg(mean_pred=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index()
        out.append(t.assign(source=source))
    return pd.concat(out, ignore_index=True)[["source", "bin", "mean_pred", "observed", "n"]]


def clv_summary(bets: pd.DataFrame) -> pd.DataFrame:
    b = bets[bets["is_bet"].astype(bool) & bets["clv_pct"].notna()]
    if b.empty:
        return pd.DataFrame(columns=["market_category", "n_bets", "avg_clv_pct", "median_clv_pct", "beat_close_pct"])
    return (b.groupby("market_category")["clv_pct"]
            .agg(n_bets="size", avg_clv_pct="mean", median_clv_pct="median",
                 beat_close_pct=lambda s: 100 * (s > 0).mean()).reset_index())


def roi_by_market(results: pd.DataFrame) -> pd.DataFrame:
    r = results[(results["scope"] == "all") & (results["n_bets"] > 0)]
    return r[["market_category", "n_bets", "staked", "profit", "roi_pct", "flat_roi_pct", "hit_rate",
              "avg_edge_pct", "avg_clv_pct"]].sort_values("roi_pct", ascending=False)


# ======================================================================================
# Live odds pull (button callback only)
# ======================================================================================
def app_password() -> str:
    """Optional dashboard password (``APP_PASSWORD`` in env/.env or ``st.secrets``); "" = no gate."""
    oc.load_dotenv(oc.PROJECT_ROOT / ".env")
    return get_secret("APP_PASSWORD")


def check_password(candidate: str) -> bool:
    expected = app_password()
    return not expected or hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


def is_authenticated() -> bool:
    return not app_password() or bool(st.session_state.get("authenticated"))


def api_key_configured() -> bool:
    try:
        oc.load_api_key()
        return True
    except RuntimeError:
        return False


def last_known_quota(directory: Path | None = None) -> dict[str, Any]:
    """Remaining credits as recorded in the newest cached payload (zero-credit: reads disk only)."""
    directory = directory or raw_dir()
    files = sorted(Path(directory).glob("*.json"), reverse=True) if Path(directory).exists() else []
    for p in files:
        try:
            w = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        q = w.get("quota") or {}
        if q.get("remaining") is not None:
            return {**q, "as_of": w.get("fetched_at_utc"), "n_files": len(files)}
    return {"remaining": None, "used": None, "last": None, "as_of": None, "n_files": len(files)}


def selected_markets(groups: Sequence[str]) -> list[str]:
    return oc.resolve_markets(list(groups)) if groups else []


def estimate_pull_cost(groups: Sequence[str], regions: Sequence[str], max_events: int) -> int:
    """Upper-bound credits: events x markets x regions (events listing itself costs 0)."""
    markets = selected_markets(groups)
    return max_events * oc.estimate_event_cost(markets, regions) if markets else 0


# built from the odds and kept in session_state: the generated infographics and the props chosen for them
ODDS_SESSION_KEYS = ("prop_cards", "prop_picks", "prop_picks_kept")


def _clear_caches() -> None:
    """New odds: forget every cached read, simulation, replay and generated infographic, so the whole app is
    rebuilt from them. What does not depend on odds (What-If players, chosen game, injuries) stays, and so do the
    infographics when the pull failed (the app still asks to redo them if any odds did change)."""
    st.cache_data.clear()
    if st.session_state.get("pull_error"):
        return
    for k in ODDS_SESSION_KEYS:
        st.session_state.pop(k, None)


def pull_live_odds_callback(groups: Sequence[str], regions: Sequence[str], max_events: int,
                            cache_ttl_minutes: int = 15) -> None:
    """``on_click`` of the "Pull Live Odds" button: the app's ONLY live HTTP path (rules 1-2).

    Re-uses fresh cached payloads (``cache_ttl``), caps spend at the displayed estimate and logs
    ``x-requests-remaining`` / ``x-requests-last`` (done inside ``odds_client``)."""
    from datetime import timedelta

    if not is_authenticated():          # defence in depth: the button is only rendered after login
        st.session_state["pull_error"] = "not authenticated"
        return

    st.session_state["pull_error"] = None
    st.session_state["live_calls"] = st.session_state.get("live_calls", 0) + 1
    markets = selected_markets(groups)
    budget = estimate_pull_cost(groups, regions, max_events)
    try:
        summary = asyncio.run(oc.run_live(oc.load_api_key(), markets=markets, regions=list(regions),
                                          max_events=max_events, max_credits=max(budget, 1),
                                          cache_ttl=timedelta(minutes=cache_ttl_minutes),
                                          raw_dir=raw_dir(), db_path=db_path()))
        st.session_state["last_pull"] = {
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "events": summary.events_seen,
            "fetched": len(summary.fetched), "from_cache": len(summary.reused_from_cache),
            "skipped": len(summary.skipped), "rows": summary.rows_ingested, "credits_spent": summary.credits_spent,
            "remaining": summary.quota.get("remaining"), "last": summary.quota.get("last")}
    except Exception as exc:  # noqa: BLE001 - surface any failure in the UI, never crash the rerun
        logger.exception("live odds pull failed")
        st.session_state["pull_error"] = oc.redact(str(exc))
    _clear_caches()
    refresh_live_injuries(force=True, apply=True)   # free feeds: new outs are applied with the fresh odds


def load_cached_odds_callback() -> None:
    """Zero-credit: ingest the latest cached payload per event from data/raw_odds/."""
    st.session_state["pull_error"] = None
    try:
        s = oc.run_dry(raw_dir=raw_dir(), db_path=db_path())
        st.session_state["last_pull"] = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                         "events": s.events_seen, "fetched": 0, "from_cache": s.events_seen,
                                         "skipped": 0, "rows": s.rows_ingested, "credits_spent": 0,
                                         "remaining": last_known_quota().get("remaining"), "last": 0}
    except Exception as exc:  # noqa: BLE001
        logger.exception("cached ingest failed")
        st.session_state["pull_error"] = str(exc)
    _clear_caches()


# ======================================================================================
# Streamlit-cached wrappers (keyed on db version)
# ======================================================================================
@st.cache_data(show_spinner=False, ttl=600)
def cached_latest_odds(version: str, include_started: bool) -> pd.DataFrame:
    with connect() as con:
        return latest_odds(con, include_started)


@st.cache_data(show_spinner="Simulating games & pricing every market…", ttl=600)
def cached_price_markets(version: str, sharp_priority: tuple[str, ...], devig_method: str, n_trials: int,
                         seed: int, include_started: bool, depth: str = "null",
                         weather: str = "null") -> tuple[pd.DataFrame, dict]:
    with connect() as con:
        return price_markets(con, sharp_priority, devig_method, n_trials, seed, include_started,
                             depth=json.loads(depth), weather=json.loads(weather))


@st.cache_data(show_spinner="Simulating parlay correlation…", max_entries=32)
def cached_parlay_outcomes(version: str, legs_json: str, n_trials: int, seed: int, depth: str = "null",
                           weather: str = "null") -> list[np.ndarray | None]:
    with connect() as con:
        return parlay_outcomes(con, json.loads(legs_json), n_trials, seed, depth=json.loads(depth),
                               weather=json.loads(weather))


@st.cache_data(show_spinner=False, ttl=300)
def cached_journal_report(version: str, journal_ver: str, devig_method: str) -> pd.DataFrame:
    journal = jr.load_journal()
    if journal.empty:
        return journal
    with connect() as con:
        return jr.journal_report(con, journal, devig_method)


@st.cache_data(show_spinner=False, ttl=300)
def cached_snapshot_clv(version: str) -> pd.DataFrame:
    """Per-selection open/close CLV from ``odds_snapshots`` (one snapshot per Pull Live Odds).

    Never raises: a missing DB, a DB without the table (e.g. an older ``deploy_model.duckdb``) or an
    unreadable/old-schema table all yield an empty frame with the CLV columns."""
    try:
        with connect() as con:
            if not table_exists(con, sc.SNAPSHOT_TABLE):
                return pd.DataFrame(columns=sc.CLV_COLUMNS)
            return sc.selection_clv(sc.load_snapshots(con))
    except (FileNotFoundError, duckdb.Error, KeyError) as exc:
        logger.warning("odds_snapshots unavailable for CLV: %s", exc)
        return pd.DataFrame(columns=sc.CLV_COLUMNS)


@st.cache_data(show_spinner=False)
def cached_controlled_weather(version: str, game_id: str) -> dict | None:
    with connect() as con:
        return controlled_weather(con, game_id)


@st.cache_data(show_spinner=False, ttl=600)
def cached_depth_players(version: str) -> pd.DataFrame:
    with connect() as con:
        return depth_players(con)


@st.cache_data(show_spinner=False)
def cached_explorer_games(version: str, include_past: bool) -> pd.DataFrame:
    with connect() as con:
        return explorer_games(con, include_past)


@st.cache_data(show_spinner=False)
def cached_players(version: str, game_id: str) -> pd.DataFrame:
    with connect() as con:
        return gs.load_players(con, game_id)


@st.cache_resource(show_spinner=False, max_entries=16)
def cached_game_model(version: str, game_date: str, kind: str = "ridge") -> gs.GameModel:
    with connect() as con:
        gd = gs.build_game_dataset(con)
    return gs.GameModel(kind=kind).fit(gd[pd.to_datetime(gd["game_date"]) < pd.Timestamp(game_date)])


@st.cache_data(show_spinner="Running Monte Carlo…", max_entries=48)
def cached_simulation(version: str, game_id: str, overrides_json: str, n_trials: int, seed: int,
                      depth: str = "null", weather: str = "null") -> gs.SimResult:
    with connect() as con:
        gdate = con.execute("SELECT game_date FROM schedules WHERE game_id = ?", [game_id]).fetchall()[0][0]
        model = cached_game_model(version, str(gdate))
        return gs.simulate_game(game_id, json.loads(overrides_json) or None, con=con, model=model,
                                n_trials=n_trials, seed=seed, depth=json.loads(depth),
                                weather=json.loads(weather))


SNAP_SCENARIOS = {"🎯 Simulación Típica": "typical", "⚡ Simulación Dinámica": "dynamic", "🔀 Simulación Alternativa": "alternative",
                  "🎲 Simulación Aleatoria": "random"}
SNAP_SCENARIO_HELP = {
    "typical": f"Hasta {ss.MEDIAN_CANDIDATES:,} partidos desde la semilla fija sha256(game_id_typical): se queda con el primero que gana el "
               f"favorito del modelo con el marcador a ±{ss.SCORE_BAND:.0f} puntos y cada titular a ±{ss.YARDS_BAND:.0f} yardas (y ±{ss.PASS_TD_BAND:.0f} TD de pase) "
               "de su mediana del Monte Carlo. Si ninguno lo cumple, vuelve a sortear el último cuarto de los mejores y, si tampoco, elige el de menor "
               "desviación máxima. Siempre es el mismo partido.",
    "dynamic": f"Semilla fija sha256(game_id_dynamic): de {ss.DYNAMIC_CANDIDATES} partidos, el más cercano al marcador y ritmo medianos, sin "
               "ajustar a ningún jugador; los dos receptores titulares pueden correr jet sweeps. Siempre es el mismo partido.",
    "alternative": "Semilla fija sha256(game_id_alternative): una sorpresa, el underdog gana con un marcador cercano "
                   "al inverso del típico. Siempre es el mismo partido.",
    "random": "Un partido cualquiera de la distribución; «Generar Nueva Aleatoria» sortea otro sin tocar los demás.",
}
THREAD_SCENARIOS = {k: v for k, v in SNAP_SCENARIOS.items() if v in ("typical", "dynamic")}      # games an X thread can describe


def official_returners(version: str, game_id: str) -> str:
    """ESPN's punt / kick returners of an upcoming game's two teams as JSON (part of :func:`cached_snap_game`'s key,
    so the replay changes when the depth chart does). ``{}`` for played games (today's chart says nothing about
    them) and when ESPN does not answer; an answer with errors is asked again after ``RETURNERS_RETRY_S``."""
    teams = upcoming_teams(version, game_id)
    if not teams:
        return "{}"
    res = li.get_live_returners(teams)
    if res["errors"] and res["fetched_at"] and li.live_enabled():
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(res["fetched_at"])).total_seconds()
        if age > li.RETURNERS_RETRY_S:
            li.get_live_returners.clear(teams)
            res = li.get_live_returners(teams)
    return json.dumps(res["returners"], sort_keys=True)


@st.cache_data(show_spinner=False)
def upcoming_teams(version: str, game_id: str) -> tuple[str, ...]:
    """(away, home) while the game has not been played, else ``()``."""
    with connect() as con:
        cols = {r[0] for r in con.execute("DESCRIBE schedules").fetchall()}
        open_ = "home_score IS NULL" if "home_score" in cols else "TRUE"
        row = con.execute(f"SELECT away_team, home_team FROM schedules WHERE game_id = ? AND {open_}", [game_id]).fetchone()
    return tuple(map(str, row)) if row else ()


@st.cache_data(show_spinner="Simulando el partido jugada por jugada…", max_entries=24)
def cached_snap_game(version: str, game_id: str, scenario: str, random_seed: int | None, n_trials: int, seed: int,
                     depth: str = "null", weather: str = "null", excluded: str = "[]", returners: str = "{}") -> ss.SnapGame:
    """One snap-by-snap game (``snap_sim``) from the same prepared inputs as the Monte Carlo sim
    (depth overrides and weather included). ``typical`` / ``dynamic`` / ``alternative`` use their fixed
    sha256(game_id) seeds and ignore ``random_seed`` (pass None so the cache key never depends on it);
    ``random`` plays ``random_seed`` (``session_state["snap_random_seed"]``).

    ``returners``: :func:`official_returners`; without them each team's latest in the box scores.

    ``excluded`` (JSON list of gsis ids): the What-If players; ``depth`` must already make them
    inactive (:func:`what_if_spec`), so the Monte Carlo run (and with it ``summary_10k``) and the
    snap-by-snap inputs are both re-simulated without them; they are also passed to
    ``simulate_snap_by_snap`` as a guarantee and for the replay's badge (by name)."""
    sim = cached_simulation(version, game_id, "{}", n_trials, seed, depth, weather)
    with connect() as con:
        gdate, home, away = con.execute(
            "SELECT game_date, home_team, away_team FROM schedules WHERE game_id = ?", [game_id]).fetchall()[0]
        spread, _ = ml.current_line(con, game_id)
        model = cached_game_model(version, str(gdate))
        prepared = gs.prepare_game(game_id, con=con, model=model, depth=json.loads(depth), weather=json.loads(weather))
        own, kick_own, kickers = (f(con, [str(away), str(home)], gdate) for f in (ss.punt_returners, ss.kick_return_men, ss.place_kickers))
        official = ss.official_returners(con, json.loads(returners))
        formations = ss.team_formations(con, game_id, [str(away), str(home)])
        played = ss.season_players(con, game_id, [str(away), str(home)])
    inputs = ss.snap_inputs(prepared, str(away), str(home), sim,
                            spread, own, kickers, formations, played, kick_own, official)
    names = dict(zip(prepared.players["gsis_id"].astype(str), prepared.players["player_name"]))
    out = [names.get(str(x), str(x)) for x in json.loads(excluded)]
    return ss.simulate_snap_by_snap(inputs, seed=int(random_seed) if scenario == "random" else None,
                                    scenario=scenario, excluded_players=out)


SNAP_TAB = "🏈 Snap-by-Snap Sim"
THREAD_TAB = "📱 X / Twitter Thread Studio"


SNAP_GAME_KEY, SNAP_OUT_KEY = "selected_game_id", "what_if_out_players"


def selected_game_id() -> str | None:
    return st.session_state.get(SNAP_GAME_KEY)


def _drop_out_widgets() -> None:
    for k in [k for k in st.session_state if str(k).startswith(("snap_out_away_", "snap_out_home_"))]:
        del st.session_state[k]


def sync_snap_game(game_id: str) -> None:
    """Select the game the Snap-by-Snap tab replays (``session_state["selected_game_id"]``, shared by
    the Player Sim selector, the replay's own selector and the buttons that open the replay). A new
    game clears the What-If exclusions of the previous one."""
    gid = str(game_id)
    if st.session_state.get(SNAP_GAME_KEY) != gid:
        st.session_state.pop(SNAP_OUT_KEY, None)
        _drop_out_widgets()
    st.session_state[SNAP_GAME_KEY] = gid


def on_snap_game_select() -> None:
    """``on_change`` of the replay tab's 'Seleccionar Partido' selector."""
    if st.session_state.get("snap_game_select") is not None:
        sync_snap_game(st.session_state["snap_game_select"])


def snap_out(game_id: str) -> list[str]:
    """gsis ids the replay of ``game_id`` is simulated without (the applied What-If exclusions)."""
    if st.session_state.get(SNAP_GAME_KEY) != str(game_id):
        return []
    return [str(x) for x in st.session_state.get(SNAP_OUT_KEY) or []]


def apply_snap_out(game_id: str) -> None:
    """'⚡ Aplicar Bajas y Re-simular Partido': the two multiselects become the applied exclusions."""
    gid = str(game_id)
    picked = list(st.session_state.get(f"snap_out_away_{gid}") or []) + list(st.session_state.get(f"snap_out_home_{gid}") or [])
    st.session_state[SNAP_GAME_KEY] = gid
    st.session_state[SNAP_OUT_KEY] = [str(x) for x in picked]


def restore_snap_rosters() -> None:
    """'🔄 Restaurar Plantillas Completas': no exclusions, empty multiselects."""
    st.session_state.pop(SNAP_OUT_KEY, None)
    _drop_out_widgets()


def sync_snap_from_explorer() -> None:
    """``on_change`` of the Player Sim game selector: the replay follows the newly picked game."""
    if st.session_state.get("exp_game") is not None:
        sync_snap_game(st.session_state["exp_game"])


def sync_snap_from_thread() -> None:
    """``on_change`` of the Thread Studio game selector."""
    if st.session_state.get("thread_game") is not None:
        sync_snap_game(st.session_state["thread_game"])


def open_snap_tab(game_id: str) -> None:
    """'Ver Simulación Snap-by-Snap' callback: sync the game and switch the main tabs to the replay
    (callbacks run before the script, so the tab widget picks the new value up on this rerun)."""
    sync_snap_game(game_id)
    st.session_state["main_tabs"] = SNAP_TAB


# ======================================================================================
# What-If (same game without one or more players)
# ======================================================================================
WHATIF_TAB = "🧪 Simulador What-If (Sin Jugadores)"
WHATIF_TRIALS = 10_000
WHATIF_MARKET_STATS = tuple(sorted(set(gs.WHAT_IF_MARKET_STAT.values())))


def what_if_spec(base_players: pd.DataFrame, depth: dict[str, Any] | None, out_ids: Sequence[str]) -> dict[str, Any]:
    """Depth spec of the what-if: the sidebar spec plus ``out_ids`` inactive, with the backup QB
    named as starter when the excluded list holds a starting QB."""
    return gs.what_if_depth(depth, list(out_ids), gs.what_if_backup_qbs(base_players, list(out_ids)))


def run_what_if(game_id: str, out_ids: Sequence[str]) -> None:
    """'⚡ Correr 10,000 Simulaciones What-If' callback: remember which scenario to show (the two
    simulations themselves are cached by :func:`cached_simulation`)."""
    st.session_state["wi_result"] = {"game_id": str(game_id), "out": [str(x) for x in out_ids]}


def open_snap_with_out(game_id: str, out_ids: Sequence[str]) -> None:
    """'🏈 Ver Simulación Snap-by-Snap con estas Bajas' callback: open the replay tab on that game with
    those players applied as exclusions (the replay's multiselects start from them)."""
    open_snap_tab(game_id)
    _drop_out_widgets()
    st.session_state[SNAP_OUT_KEY] = [str(x) for x in out_ids]


def game_main_lines(odds: pd.DataFrame, game_id: str, resolver: er.PlayerResolver | None = None,
                    stats: Sequence[str] = WHATIF_MARKET_STATS, method: str = "shin",
                    sharp_priority: Sequence[str] = dv.SHARP_BOOKS) -> pd.DataFrame:
    """One main (non-alternate) market line per player and stat in a game: the line quoted by the
    most books (ties: the lower), with its devigged market P(over) (:func:`main_line_fair_prob`,
    sharp book first). Columns gsis_id, stat, line, market_prob, book."""
    cols = ["gsis_id", "stat", "line", "market_prob", "book"]
    if odds.empty or "game_id" not in odds:
        return pd.DataFrame(columns=cols)
    d = odds[(odds["game_id"] == game_id) & odds["is_player_prop"].astype(bool)].copy()
    d["stat"] = d["base_market"].map(gs.MARKET_STATS.get)
    d = d[d["stat"].isin(list(stats))]
    if d.empty:
        return pd.DataFrame(columns=cols)
    if "gsis_id" not in d:
        if resolver is None:
            raise ValueError("resolver required to map player names to gsis_id")
        d["gsis_id"], _ = resolve_player_rows(d, resolver)
    d = d.dropna(subset=["gsis_id"])
    rows = []
    for (pid, stat), g in d.groupby(["gsis_id", "stat"]):
        lines = player_book_lines(g, game_id, pid, stat)
        main = lines[~lines["is_alternate"].astype(bool)].dropna(subset=["Over", "Under"])
        if main.empty:
            continue
        counts = main.groupby("line")["bookmaker_key"].nunique()
        line = float(counts[counts == counts.max()].index.min())
        prob, book = main_line_fair_prob(lines, line, method, sharp_priority)
        rows.append({"gsis_id": pid, "stat": stat, "line": line, "market_prob": prob, "book": book})
    return pd.DataFrame(rows, columns=cols)


@st.cache_data(show_spinner=False)
def cached_game_main_lines(version: str, game_id: str, method: str, sharp_priority: tuple[str, ...]) -> pd.DataFrame:
    odds = cached_latest_odds(version, True)
    if odds.empty:
        return game_main_lines(odds, game_id)
    with connect() as con:
        return game_main_lines(odds, game_id, make_resolver(con), method=method, sharp_priority=sharp_priority)


def thread_out(game_id: str) -> list[str]:
    """What-If players the Thread Studio writes about: the replay's applied exclusions, else the last
    What-If run of this game."""
    out = snap_out(game_id)
    res = st.session_state.get("wi_result") or {}
    return out or ([str(x) for x in res.get("out", [])] if res.get("game_id") == str(game_id) else [])


def open_thread_replay(game_id: str, out_ids: Sequence[str], scenario: str = "typical") -> None:
    """'🎬 Abrir el replay' callback: the replay tab on the very game the thread describes."""
    open_snap_with_out(game_id, out_ids)
    st.session_state["snap_scenario"] = next(k for k, v in SNAP_SCENARIOS.items() if v == scenario)


@st.cache_data(show_spinner=False, ttl=86400, max_entries=64)
def _logo_bytes(url: str) -> bytes:
    r = httpx.get(url, timeout=6.0, follow_redirects=True)
    r.raise_for_status()
    return r.content


def logo_bytes(url: str) -> bytes | None:
    """Logo image from ESPN's CDN, None if it cannot be loaded (failures are not cached)."""
    try:
        return _logo_bytes(url)
    except Exception as exc:  # noqa: BLE001 - the card falls back to the abbreviation
        logger.warning("logo unavailable (%s): %s", url, type(exc).__name__)
        return None


@st.cache_data(show_spinner=False, max_entries=32)
def cached_rush_defense(version: str, game_id: str) -> dict[str, dict[str, float]]:
    from src.app import social_studio
    with connect() as con:
        return social_studio.rush_defense(con, game_id)


@st.cache_data(show_spinner=False, max_entries=512)
def cached_prop_lean(version: str, game_id: str, gsis_id: str, stat: str) -> str:
    from src.app import social_studio
    with connect() as con:
        return social_studio.prop_lean(con, game_id, gsis_id, stat)


@st.cache_data(show_spinner=False, max_entries=512)
def cached_recent_values(version: str, game_id: str, gsis_id: str, stat: str) -> list[float]:
    """The player's last games before ``game_id`` in ``stat``, newest first."""
    from src.app import social_studio
    with connect() as con:
        return social_studio.prop_history(con, gsis_id, stat, game_id)["value"].head(social_studio.HIT_GAMES).tolist()


def prop_pool(evaluated: pd.DataFrame, defaults: int = 4, lean: Callable[[str, str, str], str] | None = None
              ) -> tuple[pd.DataFrame, list[str]]:
    """(props the infographics can draw, recommended selection keys). ``evaluated``: ``apply_bankroll`` output.

    The pool holds main lines only, one line per player, market and side (the one most books quote), plus the
    recommended ones, by edge and one per player: +EV picks under the Auto-Screener's games / books filters whose
    edge is realistic to post (``PUBLISH_EDGE_PCT``, also for the raw simulated probability the card prints) and
    whose matchup backs the side. ``lean(game_id, gsis_id, stat)``: ``social_studio.matchup_lean``; without it
    nothing is recommended. Fewer than ``defaults`` when not enough qualify; the rest stays available by hand."""
    from src.app import social_studio as so
    if evaluated.empty:
        return evaluated.assign(stat=[], pick_side=[], label=[]), []
    d = evaluated.assign(stat=evaluated["market_key"].map(gs.MARKET_STATS),
                         pick_side=evaluated["outcome_name"].map({"Over": "Over", "Yes": "Over", "Under": "Under"}))
    d = d[d["stat"].isin(list(so.PROP_CARD_STATS)) & d["pick_side"].notna() & d["gsis_id"].notna() & ~d["is_alternate"].astype(bool)]
    d = d.assign(line=d["line"].fillna(0.5)).drop_duplicates("selection_key")
    rec = filter_evaluated(d, True, include_alternates=False, max_edge_pct=so.PUBLISH_EDGE_PCT[1],
                           min_hist_games=DEFAULT_MIN_HIST_GAMES, min_books=DEFAULT_MIN_BOOKS)
    raw = 100 * (rec["raw_model_prob"].fillna(rec["model_prob"]) - rec["fair_prob"]) if "raw_model_prob" in rec else rec["edge_pct"]
    rec = rec[rec["edge_pct"].map(so.in_publish_band).astype(bool) & raw.map(so.in_publish_band).astype(bool)]
    keep, seen = [], set()
    for i, r in rec.sort_values("edge_pct", ascending=False).iterrows():
        if lean is None or len(keep) >= defaults:
            break
        if r["gsis_id"] not in seen and lean(r["game_id"], r["gsis_id"], r["stat"]) == r["pick_side"].lower():
            keep.append(i)
            seen.add(r["gsis_id"])
    rec = rec.loc[keep]
    main = d.sort_values(["n_books", "edge_pct"], ascending=False).drop_duplicates(["game_id", "gsis_id", "stat", "pick_side"])
    pool = pd.concat([rec, main]).drop_duplicates("selection_key")
    pool["label"] = [f"{r.selection} {r.pick_side[0]}{r.line:g} {so.PROP_CARD_STATS[r.stat][1]} ({r.best_american:+.0f}) · {r.game} · "
                     f"edge {r.edge_pct:+.1f}%" for r in pool.itertuples()]
    return pool.reset_index(drop=True), rec["selection_key"].tolist()


def what_if_lines(main_lines: pd.DataFrame, players: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """gsis_id -> the main line of the player's position market (:data:`gs.WHAT_IF_MARKET_STAT`)."""
    if main_lines is None or main_lines.empty:
        return {}
    pos = dict(zip(players["gsis_id"], players["position"]))
    out: dict[str, dict[str, Any]] = {}
    for r in main_lines.itertuples():
        want = gs.WHAT_IF_MARKET_STAT.get(pos.get(r.gsis_id, ""))
        if want == r.stat:
            out[str(r.gsis_id)] = {"stat": r.stat, "line": float(r.line), "market_prob": float(r.market_prob),
                                   "book": r.book}
    return out


def snap_random_seed() -> int:
    """The random scenario's seed (drawn once per session, kept in ``session_state``)."""
    if "snap_random_seed" not in st.session_state:
        st.session_state["snap_random_seed"] = ss.new_random_seed()
    return int(st.session_state["snap_random_seed"])


def new_snap_random() -> None:
    """'Generar Nueva Aleatoria' callback: a new random seed; the fixed scenarios are untouched."""
    st.session_state["snap_random_seed"] = ss.new_random_seed()


@st.cache_data(show_spinner=False)
def cached_player_lines(version: str, game_id: str, gsis_id: str, stat: str) -> pd.DataFrame:
    odds = cached_latest_odds(version, True)
    if odds.empty:
        return player_book_lines(odds, game_id, gsis_id, stat)
    with connect() as con:
        return player_book_lines(odds, game_id, gsis_id, stat, make_resolver(con))


@st.cache_data(show_spinner=False)
def cached_backtest_runs(version: str) -> pd.DataFrame:
    with connect() as con:
        return backtest_runs(con)


@st.cache_data(show_spinner="Loading backtest…")
def cached_backtest(version: str, run_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    with connect() as con:
        return load_backtest(con, run_id)


@st.cache_data(show_spinner=False)
def cached_bookmakers(version: str) -> list[str]:
    odds = cached_latest_odds(version, True)
    return sorted(odds["bookmaker_key"].unique()) if not odds.empty else []
