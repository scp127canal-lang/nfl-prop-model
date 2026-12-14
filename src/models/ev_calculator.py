"""+EV helpers shared by the scanner: per-game roster validation, the Circa reference price,
the minimum acceptable price at a retail book (Draftea) and the Auto-Screener rules.

Roster validation
-----------------
A player prop is priced only if the resolved ``gsis_id`` is in *this game's* simulated player
pool (``SimResult.players``), plays for the event's home or away team, is active after the
injury / depth overrides, and -- for QBs -- is the starting QB. Anything else (a name resolved to
a player of another team, an inactive player, a backup QB) is rejected with a reason, so neither
TD-model nor simulation probabilities can leak onto the wrong player.

Circa reference
---------------
``circasports`` (or ``circa``) quotes are devigged per book (rule 5) and attached to every
priced selection: same line when Circa hangs it, otherwise Circa's nearest line on the same
player / team / side. The alignment flag compares the model's side with Circa's no-vig price
(same line) or with the direction Circa's line has moved (different line).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.evaluation import devig as dv

CIRCA_BOOKS: tuple[str, ...] = ("circasports", "circa")
ALIGNED_LABEL = "✅ Alineado con Circa"
REVIEW_LABEL = "⚠️ Revisar movimiento de línea"
ROSTER_REASONS = ("not_in_game_roster", "wrong_team", "inactive", "backup_qb")


# ======================================================================================
# Roster validation
# ======================================================================================
def game_roster(players: pd.DataFrame | None, home: str | None, away: str | None) -> pd.DataFrame:
    """The game's player pool indexed by gsis_id with ``team``, ``position``, ``active``,
    ``is_starting_qb`` and ``valid`` (on home/away, active, starter if QB)."""
    cols = ["team", "position", "active", "is_starting_qb", "valid"]
    if players is None or players.empty:
        return pd.DataFrame(columns=cols)
    p = players.drop_duplicates("gsis_id").set_index("gsis_id")
    out = pd.DataFrame(index=p.index)
    out["team"] = p["team"]
    out["position"] = p["position"]
    out["active"] = p["active"].fillna(False).astype(bool) if "active" in p else True
    out["is_starting_qb"] = p["is_starting_qb"].fillna(False).astype(bool) if "is_starting_qb" in p else False
    teams = {t for t in (home, away) if t}
    out["valid"] = (out["team"].isin(teams) & out["active"]
                    & ((out["position"] != "QB") | out["is_starting_qb"]))
    return out[cols]


def roster_check(gsis_id: str | None, roster: pd.DataFrame, home: str | None, away: str | None) -> str | None:
    """None when the player may be priced for this game, else the rejection reason."""
    if not isinstance(gsis_id, str) or gsis_id not in roster.index:
        return "not_in_game_roster"
    r = roster.loc[gsis_id]
    if r["team"] not in {home, away}:
        return "wrong_team"
    if r["position"] == "QB" and not bool(r["is_starting_qb"]):
        return "backup_qb"
    if not bool(r["active"]):
        return "inactive"
    return None


# ======================================================================================
# Draftea minimum price
# ======================================================================================
def min_acceptable_decimal(model_prob, min_edge_pct: float = 3.0) -> np.ndarray:
    """Lowest decimal price whose implied probability is at least ``min_edge_pct`` points below
    the model probability: 1 / (p - edge). NaN when p <= edge (no price is good enough... except
    impossible ones)."""
    p = np.asarray(model_prob, dtype=float) - min_edge_pct / 100.0
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(p > 0, 1.0 / p, np.nan)


def min_acceptable_american(model_prob, min_edge_pct: float = 3.0) -> np.ndarray:
    """:func:`min_acceptable_decimal` as American odds, rounded toward the *better* price (ceil)
    so the quoted threshold never gives back part of the required edge."""
    d = min_acceptable_decimal(model_prob, min_edge_pct)
    out = np.full(d.shape, np.nan)
    ok = np.isfinite(d) & (d > 1)
    am = dv.decimal_to_american(np.where(ok, d, 2.0))
    out[ok] = np.ceil(np.asarray(am, float)[ok] - 1e-9)
    out[ok & (out > -100) & (out < 100)] = 100.0       # no American odds strictly inside (-100, +100)
    return out


# ======================================================================================
# Circa reference
# ======================================================================================
def base_market(market_key: str) -> str:
    mk = market_key.removesuffix("_alternate")
    return mk.removeprefix("alternate_")


def circa_quotes(odds: pd.DataFrame, method: str = "shin", books: Sequence[str] = CIRCA_BOOKS) -> pd.DataFrame:
    """Every Circa selection with its American price and per-book no-vig probability."""
    cols = ["event_id", "base_market", "outcome_description", "outcome_name", "outcome_point",
            "circa_american", "circa_fair_prob", "selection_key"]
    if odds is None or odds.empty:
        return pd.DataFrame(columns=cols)
    c = odds[odds["bookmaker_key"].isin(books)]
    if c.empty:
        return pd.DataFrame(columns=cols)
    first = next(b for b in books if b in set(c["bookmaker_key"]))
    c = dv.devig_book_groups(c[c["bookmaker_key"] == first], method)
    c = c.drop_duplicates("selection_key", keep="last")
    c["base_market"] = c["market_key"].map(base_market)
    c = c.rename(columns={"price_american": "circa_american", "fair_prob_book": "circa_fair_prob"})
    if "outcome_description" not in c:
        c["outcome_description"] = None
    return c[cols].reset_index(drop=True)


def _text(v: Any) -> str:
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)


def attach_circa(priced: pd.DataFrame, circa: pd.DataFrame) -> pd.DataFrame:
    """Add ``circa_line``, ``circa_american``, ``circa_fair_prob`` to priced selections.

    ``priced`` needs ``event_id``, ``market_key``, ``outcome_name``, ``outcome_description``,
    ``line`` and ``selection_key``. Exact selection first, else Circa's nearest line on the same
    (event, base market, player/team, side)."""
    out = priced.copy()
    for c in ("circa_line", "circa_american", "circa_fair_prob"):
        out[c] = np.nan
    if out.empty or circa is None or circa.empty:
        return out
    exact = circa.set_index("selection_key")
    groups: dict[tuple, pd.DataFrame] = {
        k: g for k, g in circa.groupby(
            [circa["event_id"], circa["base_market"], circa["outcome_description"].map(_text),
             circa["outcome_name"].map(_text)], sort=False)}
    lines, prices, probs = [], [], []
    for r in out.itertuples(index=False):
        hit = None
        if r.selection_key in exact.index:
            hit = exact.loc[r.selection_key]
            hit = hit.iloc[-1] if isinstance(hit, pd.DataFrame) else hit
        else:
            g = groups.get((r.event_id, base_market(r.market_key), _text(r.outcome_description),
                            _text(r.outcome_name)))
            if g is not None:
                pts = pd.to_numeric(g["outcome_point"], errors="coerce")
                if pd.isna(r.line) or pts.isna().all():
                    hit = g.iloc[0]
                else:
                    hit = g.loc[(pts - float(r.line)).abs().idxmin()]
        if hit is None:
            lines.append(np.nan), prices.append(np.nan), probs.append(np.nan)
            continue
        pt = pd.to_numeric(pd.Series([hit["outcome_point"]]), errors="coerce").iloc[0]
        lines.append(float(pt) if pd.notna(pt) else np.nan)
        prices.append(float(hit["circa_american"]))
        probs.append(float(hit["circa_fair_prob"]))
    out["circa_line"], out["circa_american"], out["circa_fair_prob"] = lines, prices, probs
    return out


def higher_line_is_better(market_key: str, outcome_name: str) -> bool | None:
    """Does a higher point favour this side? Spreads / Under: yes; Over: no; no line: None."""
    mk = base_market(market_key)
    if mk in ("spreads",):
        return True
    if outcome_name in ("Under", "No"):
        return True
    if outcome_name in ("Over", "Yes"):
        return False
    return None


def circa_alignment(model_prob: float, line: float | None, circa_line: float | None,
                    circa_fair_prob: float | None, market_key: str, outcome_name: str) -> str | None:
    """✅ when Circa agrees with the model's side, ⚠️ otherwise; None without a Circa quote."""
    if circa_fair_prob is None or pd.isna(circa_fair_prob):
        return None
    same = (line is None or pd.isna(line)) and (circa_line is None or pd.isna(circa_line))
    same = same or (line is not None and circa_line is not None and not pd.isna(line) and not pd.isna(circa_line)
                    and abs(float(line) - float(circa_line)) < 1e-9)
    if same:
        return ALIGNED_LABEL if model_prob >= float(circa_fair_prob) else REVIEW_LABEL
    up = higher_line_is_better(market_key, outcome_name)
    if up is None or line is None or circa_line is None or pd.isna(line) or pd.isna(circa_line):
        return REVIEW_LABEL
    better = (float(line) - float(circa_line)) * (1 if up else -1) > 0   # our line beats Circa's
    return ALIGNED_LABEL if better else REVIEW_LABEL


# ======================================================================================
# Bayesian market shrinkage (liquid markets)
# ======================================================================================
SHRINK_MIN_BOOKS = 7              # "liquid" market
SHRINK_TRIGGER_EDGE_PCT = 10.0    # |model - no-vig market| above this triggers the shrink
SHRINK_MARKET_WEIGHT = 0.55       # p_cal = w * p_market + (1 - w) * p_model
DEVIATION_FLAG_EDGE_PCT = 12.0    # still this far from the market after shrinking -> warning
DEVIATION_LABEL = "⚠️ Posible Desviación Contextual"


def _same_line(a, b) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) < 1e-9)


def market_shrinkage(priced: pd.DataFrame, min_books: int = SHRINK_MIN_BOOKS,
                     trigger_edge_pct: float = SHRINK_TRIGGER_EDGE_PCT, market_weight: float = SHRINK_MARKET_WEIGHT,
                     flag_edge_pct: float = DEVIATION_FLAG_EDGE_PCT) -> pd.DataFrame:
    """Shrink extreme model probabilities toward the no-vig market in liquid markets.

    The anchor ``p_market`` is Circa's no-vig probability when Circa hangs the same line
    (``circa_fair_prob``), else the devigged ``fair_prob``. When ``n_books >= min_books`` and
    ``|model_prob - p_market| > trigger_edge_pct`` (both sides of a market are treated alike, so
    Over and Under stay complementary): ``p_cal = market_weight * p_market + (1 - market_weight)
    * model_prob``. ``model_p_win`` and ``model_american`` follow; ``edge_pct`` is recomputed
    downstream from the new ``model_prob``. Adds ``raw_model_prob``, ``market_shrunk``,
    ``shrink_anchor_prob`` and ``calibration_flag`` (:data:`DEVIATION_LABEL` when a shrunk row is
    still more than ``flag_edge_pct`` from the anchor)."""
    o = priced.copy()
    o["raw_model_prob"] = o["model_prob"] if "model_prob" in o else np.nan
    o["market_shrunk"] = False
    o["shrink_anchor_prob"] = np.nan
    o["calibration_flag"] = None
    if o.empty or "model_prob" not in o:
        return o
    fair = pd.to_numeric(o["fair_prob"], errors="coerce") if "fair_prob" in o else pd.Series(np.nan, index=o.index)
    if "circa_fair_prob" in o:
        circa = pd.to_numeric(o["circa_fair_prob"], errors="coerce")
        same = _same_line(o["line"], o["circa_line"]) if "circa_line" in o else np.ones(len(o), bool)
        anchor = circa.where(circa.notna() & same, fair)
    else:
        anchor = fair
    p = o["model_prob"].astype(float)
    books = pd.to_numeric(o.get("n_books"), errors="coerce").fillna(0)
    hit = anchor.notna() & (books >= min_books) & (100 * (p - anchor).abs() > trigger_edge_pct)
    p_cal = (market_weight * anchor + (1 - market_weight) * p).clip(1e-6, 1 - 1e-6)
    o["shrink_anchor_prob"] = anchor
    o.loc[hit, "model_prob"] = p_cal[hit]
    o["market_shrunk"] = hit
    if "model_p_win" in o:
        push = o["model_p_push"].clip(0, 0.999) if "model_p_push" in o else 0.0
        o.loc[hit, "model_p_win"] = (o["model_prob"] * (1 - push))[hit]
    if "model_american" in o:
        o.loc[hit, "model_american"] = dv.decimal_to_american(1 / o.loc[hit, "model_prob"].to_numpy(float))
    flag = hit & (100 * (o["model_prob"] - anchor) > flag_edge_pct)
    o["calibration_flag"] = np.where(flag, DEVIATION_LABEL, None)
    return o


# ======================================================================================
# Auto-Screener
# ======================================================================================
@dataclass(frozen=True)
class ScreenerRules:
    min_edge_pct: float = 3.0
    max_edge_pct: float = 14.5
    min_hist_games: int = 10
    min_books: int = 4
    min_books_game_lines: int = 6           # spreads / totals
    game_line_categories: tuple[str, ...] = ("spread", "total")
    require_circa: bool = True
    draftea_min_edge_pct: float = 3.0
    timezone: str = "America/Mexico_City"


SCREENER_COLUMNS = ["Partido & Hora", "Jugada", "Línea", "Prob. Modelo (Fair)", "Línea & Momio Circa",
                    "Edge %", "Momio Mínimo Aceptable en Draftea", "Señal Circa", "Alerta", "Libros"]
MARKET_LABELS = {
    "player_pass_yds": "Yardas por pase", "player_pass_tds": "TD de pase", "player_pass_attempts": "Intentos de pase",
    "player_pass_completions": "Pases completos", "player_pass_interceptions": "Intercepciones",
    "player_rush_yds": "Yardas por tierra", "player_rush_attempts": "Acarreos", "player_receptions": "Recepciones",
    "player_reception_yds": "Yardas por recepción", "player_anytime_td": "Anota TD", "player_1st_td": "Primer TD",
    "player_rush_longest": "Acarreo más largo", "player_reception_longest": "Recepción más larga",
    "player_pass_rush_yds": "Yardas pase + tierra", "player_rush_reception_yds": "Yardas tierra + recepción",
}


def play_label(r: pd.Series) -> str:
    mk = base_market(str(r["market_key"]))
    side = str(r.get("outcome_name") or r.get("side") or "")
    sel = str(r["selection"])
    if mk == "h2h":
        return f"{sel} ML"
    if mk == "spreads":
        return f"{sel} {float(r['line']):+g}" if pd.notna(r["line"]) else sel
    if mk == "totals":
        return f"{'Más' if side == 'Over' else 'Menos'} de {float(r['line']):g} (Total)"
    if mk == "team_totals":
        return f"{sel} {'Más' if side == 'Over' else 'Menos'} de {float(r['line']):g} (Total equipo)"
    side_es = {"Over": "Más de", "Under": "Menos de", "Yes": "Sí", "No": "No"}.get(side, side)
    line = f" {float(r['line']):g}" if pd.notna(r["line"]) and side in ("Over", "Under") else ""
    return f"{sel} — {MARKET_LABELS.get(mk, mk.removeprefix('player_'))}: {side_es}{line}"


def screen(ev: pd.DataFrame, rules: ScreenerRules = ScreenerRules()) -> pd.DataFrame:
    """Rows of ``ev`` (``apply_bankroll`` output) that pass every Auto-Screener rule, best edge first."""
    if ev is None or ev.empty:
        return pd.DataFrame(columns=list(ev.columns) if ev is not None else [])
    d = ev
    d = d[(d["edge_pct"] >= rules.min_edge_pct) & (d["edge_pct"] <= rules.max_edge_pct)]
    is_prop = d["market_key"].str.startswith("player_")
    valid = d["roster_valid"].fillna(False).astype(bool) if "roster_valid" in d else pd.Series(True, index=d.index)
    hist = pd.to_numeric(d["hist_games"], errors="coerce").fillna(0) if "hist_games" in d else 0
    d = d[~is_prop | (valid & (hist >= rules.min_hist_games))]
    game_line = d["market_category"].isin(rules.game_line_categories)
    need = np.where(game_line, rules.min_books_game_lines, rules.min_books)
    d = d[d["n_books"].fillna(0).to_numpy() >= need]
    if rules.require_circa:
        d = d[d["circa_american"].notna()] if "circa_american" in d else d.iloc[0:0]
    return d.sort_values("edge_pct", ascending=False)


_DIAS = ("Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom")
_MESES = ("Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic")


def fmt_kickoff_es(ts: pd.Timestamp) -> str:
    return f"{_DIAS[ts.weekday()]} {ts.day:02d} {_MESES[ts.month - 1]} {ts:%H:%M}"


def format_screener(d: pd.DataFrame, rules: ScreenerRules = ScreenerRules()) -> pd.DataFrame:
    if d is None or d.empty:
        return pd.DataFrame(columns=SCREENER_COLUMNS)
    d = d.copy()
    kick = pd.to_datetime(d["commence_time_utc"], utc=True).dt.tz_convert(rules.timezone)
    fmt_am = lambda v: "—" if pd.isna(v) else (f"+{int(v)}" if v > 0 else str(int(v)))  # noqa: E731
    min_am = min_acceptable_american(d["model_prob"].to_numpy(float), rules.draftea_min_edge_pct)
    name_col = d["outcome_name"] if "outcome_name" in d else d["side"]
    signal = [circa_alignment(p, ln, cl, cf, mk, nm) for p, ln, cl, cf, mk, nm in
              zip(d["model_prob"], d["line"], d["circa_line"], d["circa_fair_prob"], d["market_key"], name_col)]
    return pd.DataFrame({
        "Partido & Hora": d["game"].astype(str) + " · " + kick.map(fmt_kickoff_es),
        "Jugada": [play_label(r) for _, r in d.iterrows()],
        "Línea": d["line"].to_numpy(float),
        "Prob. Modelo (Fair)": [f"{p:.1%} ({fmt_am(round(float(a)))})" for p, a in zip(d["model_prob"], d["model_american"])],
        "Línea & Momio Circa": [("" if pd.isna(cl) else f"{cl:g} @ ") + fmt_am(ca) + f" · sin vig {cf:.1%}"
                                for cl, ca, cf in zip(d["circa_line"], d["circa_american"], d["circa_fair_prob"])],
        "Edge %": d["edge_pct"].to_numpy(float),
        "Momio Mínimo Aceptable en Draftea": [fmt_am(v) for v in min_am],
        "Señal Circa": signal,
        "Alerta": (d["calibration_flag"].where(d["calibration_flag"].notna(), "") if "calibration_flag" in d
                   else pd.Series("", index=d.index)).to_numpy(object),
        "Libros": d["n_books"].astype(int).to_numpy(),
    })[SCREENER_COLUMNS].reset_index(drop=True)
