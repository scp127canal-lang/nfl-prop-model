"""Out-of-sample check of the latest weeks: ``simulate_game`` and ``simulate_snap_by_snap`` against real results.

Every completed game is simulated with what was known before its kickoff (the walk-forward setup of
:mod:`src.evaluation.audit`: game model trained on strictly earlier dates, as-of ``player_features``,
that week's injury report, closing spread / total, recorded weather) and scored at three levels:

* **game**: mean / median projected points of each side vs the final score, MAE of the margin and the
  total, Brier score of the home win probability, for the Monte Carlo run and for the snap-by-snap engine
  (``snap_games`` full games per matchup plus the "typical" game the replay shows);
* **player**: the audit's player-stat rows (bias %, bias pp, MAE, CRPS) with a finer role,
  ``QB`` / ``RB1`` / ``RB2`` / ``WR1`` / ``WR2`` / ``WR3+`` / ``TE1`` / ``TE2+`` (pre-game share ranks
  among the simulated actives), the P10 / P90 of the simulation and whether the result fell inside;
* **coherence**: the snap engine's per-player means next to the Monte Carlo means on the same rows.

``scripts/evaluate_recent_slate.py`` is the CLI.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.evaluation import audit as au
from src.models import game_sim as gs
from src.models import snap_sim as ss

logger = logging.getLogger(__name__)

ROLES = ("QB", "RB1", "RB2", "WR1", "WR2", "WR3+", "TE1", "TE2+")
SNAP_STAT = {"pass_yds": ("pass_yds",), "pass_tds": ("pass_td",), "rush_attempts": ("car",),
             "rush_yds": ("rush_yds",), "receptions": ("rec",), "reception_yds": ("rec_yds",),
             "anytime_td": ("rush_td", "rec_td")}


# ======================================================================================
# Roles and scoring helpers (pure, unit tested)
# ======================================================================================
def player_roles(players: pd.DataFrame) -> dict[str, str]:
    """gsis_id -> role among the simulated actives, from the pre-game shares: the starting QB, RBs / FBs
    ranked by own carry share, WRs and TEs by own target share. Backup QBs get ``QB2``."""
    p = players[players["active"].astype(bool)].copy()
    for c in ("target_share_own", "carry_share_own"):
        p[c] = pd.to_numeric(p[c], errors="coerce").fillna(0.0)
    out: dict[str, str] = {}
    for _, g in p.groupby("team"):
        for pid, s in g[g["position"] == "QB"][["gsis_id", "is_starting_qb"]].itertuples(index=False):
            out[str(pid)] = "QB" if bool(s) else "QB2"
        rb = g[g["position"].isin(["RB", "FB"])].sort_values("carry_share_own", ascending=False, kind="stable")
        for i, pid in enumerate(rb["gsis_id"]):
            out[str(pid)] = "RB1" if i == 0 else "RB2" if i == 1 else "RB3+"
        for pos, top in (("WR", 2), ("TE", 1)):
            d = g[g["position"] == pos].sort_values("target_share_own", ascending=False, kind="stable")
            for i, pid in enumerate(d["gsis_id"]):
                out[str(pid)] = f"{pos}{i + 1}" if i < top else f"{pos}{top + 1}+"
    return out


def interval_hit(x: np.ndarray, y: float, lo: float = 0.10, hi: float = 0.90) -> tuple[float, float, bool]:
    """(P10, P90, P10 <= y <= P90) of the sample ``x``."""
    a, b = np.quantile(np.asarray(x, float), [lo, hi])
    return float(a), float(b), bool(a <= y <= b)


def win_prob(home_pts: np.ndarray, away_pts: np.ndarray) -> float:
    """P(home wins), ties split."""
    h, a = np.asarray(home_pts, float), np.asarray(away_pts, float)
    return float((h > a).mean() + 0.5 * (h == a).mean())


def game_row(source: str, home_pts: np.ndarray, away_pts: np.ndarray, actual_home: float, actual_away: float
             ) -> dict[str, Any]:
    """One game's projection from a sample of scores (``source``: ``montecarlo`` / ``snap``)."""
    h, a = np.asarray(home_pts, float), np.asarray(away_pts, float)
    p = win_prob(h, a)
    won = 1.0 if actual_home > actual_away else 0.0 if actual_home < actual_away else 0.5
    margin, total = h - a, h + a
    return {"source": source, "home_mean": h.mean(), "away_mean": a.mean(), "home_median": float(np.median(h)),
            "away_median": float(np.median(a)), "margin_mean": margin.mean(), "total_mean": total.mean(),
            "margin_median": float(np.median(margin)), "total_median": float(np.median(total)),
            "p_home": p, "home_won": won, "brier": (p - won) ** 2,
            "crps_margin": au.crps(margin, actual_home - actual_away), "crps_total": au.crps(total, actual_home + actual_away)}


def game_metrics(games: pd.DataFrame, by: Sequence[str] = ("source",)) -> pd.DataFrame:
    """MAE of margin / total (mean and median projection), bias of the total, Brier, CRPS, winner hit rate."""
    d = games.assign(real_margin=games["home_score"] - games["away_score"],
                     real_total=games["home_score"] + games["away_score"])
    d = d.assign(e_margin=(d["margin_mean"] - d["real_margin"]).abs(), e_total=(d["total_mean"] - d["real_total"]).abs(),
                 e_margin_med=(d["margin_median"] - d["real_margin"]).abs(),
                 e_total_med=(d["total_median"] - d["real_total"]).abs(),
                 e_pts=((d["home_mean"] - d["home_score"]).abs() + (d["away_mean"] - d["away_score"]).abs()) / 2,
                 hit=((d["p_home"] > 0.5) & (d["home_won"] == 1)) | ((d["p_home"] < 0.5) & (d["home_won"] == 0)))
    g = d.groupby(list(by), observed=True)
    return pd.DataFrame({"n": g.size(), "mae_pts_team": g["e_pts"].mean(), "mae_margin": g["e_margin"].mean(),
                         "mae_margin_med": g["e_margin_med"].mean(), "mae_total": g["e_total"].mean(),
                         "mae_total_med": g["e_total_med"].mean(),
                         "bias_total": g["total_mean"].mean() - g["real_total"].mean(),
                         "brier": g["brier"].mean(), "crps_margin": g["crps_margin"].mean(),
                         "crps_total": g["crps_total"].mean(), "acierto_ganador": 100 * g["hit"].mean()}).reset_index()


def snap_player_samples(boxes: Sequence[Mapping[str, Mapping[str, Sequence[int]]]]) -> dict[str, dict[str, np.ndarray]]:
    """gsis_id -> market -> per-game values over snap-by-snap box scores (a player missing from a game's
    box recorded nothing in it: 0)."""
    n = len(boxes)
    ids = sorted({pid for b in boxes for side in b.values() for pid in side})
    raw = {pid: np.zeros((n, len(ss.BOX_FIELDS))) for pid in ids}
    for i, b in enumerate(boxes):
        for side in b.values():
            for pid, row in side.items():
                raw[pid][i] = row
    out: dict[str, dict[str, np.ndarray]] = {}
    for pid, m in raw.items():
        col = {f: m[:, k] for k, f in enumerate(ss.BOX_FIELDS)}
        out[pid] = {stat: sum(col[f] for f in fields) for stat, fields in SNAP_STAT.items()}
        out[pid]["anytime_td"] = (out[pid]["anytime_td"] > 0).astype(float)
    return out


# ======================================================================================
# One game
# ======================================================================================
def evaluate_game(con, g: Mapping[str, Any], model: gs.GameModel, n_trials: int, seed: int, snap_games: int,
                  calibration: Mapping[str, float] | None = None, adjustments: Mapping[str, bool] | None = None,
                  typical: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(player-stat rows, game rows) of one completed game."""
    weather = au.recorded_weather(g)
    sim = gs.simulate_game(g["game_id"], con=con, model=model, n_trials=n_trials, seed=seed, depth={},
                           weather=weather, calibration=calibration, adjustments=adjustments)
    home, away = g["home_team"], g["away_team"]
    meta = {"game_id": g["game_id"], "season": g["season"], "week": g["week"], "home_team": home, "away_team": away,
            "home_score": float(g["home_score"]), "away_score": float(g["away_score"])}
    games = [{**meta, **game_row("montecarlo", sim.teams[home]["points"], sim.teams[away]["points"],
                                 meta["home_score"], meta["away_score"])}]

    snap: dict[str, dict[str, np.ndarray]] = {}
    if snap_games or typical:
        prepared = gs.prepare_game(g["game_id"], con=con, model=model, depth={}, weather=weather,
                                   calibration=calibration, adjustments=adjustments)
        spread = g.get("spread_line")
        inp = ss.snap_inputs(prepared, away, home, sim, None if spread is None or pd.isna(spread) else float(spread),
                              formations=ss.team_formations(con, g["game_id"], [away, home]),
                              played=ss.season_players(con, g["game_id"], [away, home]))
        ss.calibrate(inp, seed=ss.scenario_seed(g["game_id"], "calibration") % (2**31))
        if snap_games:
            base = seed * 1_000
            runs = [ss._Game(inp, base + i, record=False).run() for i in range(snap_games)]
            games.append({**meta, **game_row("snap", [r.score["home"] for r in runs], [r.score["away"] for r in runs],
                                             meta["home_score"], meta["away_score"])})
            snap = snap_player_samples([r.box for r in runs])
        if typical:
            t = ss.simulate_snap_by_snap(inp, scenario="typical", calibrate_points=False)
            games.append({**meta, **game_row("snap_tipico", [t.home_score], [t.away_score],
                                             meta["home_score"], meta["away_score"])})

    act = con.execute("SELECT * FROM player_weekly WHERE game_id = ?", [g["game_id"]]).df()
    played = {r[0] for r in con.execute("SELECT gsis_id FROM snaps WHERE game_id = ?", [g["game_id"]]).fetchall()}
    starters = {home: g["home_qb_id"], away: g["away_qb_id"]}
    ta = con.execute("SELECT * FROM team_game_actuals WHERE game_id = ?", [g["game_id"]]).df()
    missed = dict(con.execute("SELECT gsis_id, missed_team_games FROM player_features WHERE game_id = ?",
                              [g["game_id"]]).fetchall())
    roles = player_roles(sim.players)
    rows = []
    for r in au.score_game(sim, act, played, starters, ta, missed):
        r.update(season=g["season"], week=g["week"], role2=roles.get(r["gsis_id"], r["position"]))
        if r["position"] != "TEAM" and r["stat"] in sim.stats.get(r["gsis_id"], {}):
            x = sim.sample(r["gsis_id"], r["stat"]).astype(float)
            if r["stat"] == "anytime_td":
                x = (x > 0).astype(float)
            r["p10"], r["p90"], r["in_p10_p90"] = interval_hit(x, r["actual"])
        s = snap.get(r["gsis_id"], {}).get(r["stat"])
        if s is not None:
            r["snap_mean"] = float(s.mean())
            r["snap_crps"] = ((s.mean() - r["actual"]) ** 2 if r["stat"] == "anytime_td" else au.crps(s, r["actual"]))
        elif snap and r["position"] != "TEAM" and r["stat"] in SNAP_STAT:
            r["snap_mean"], r["snap_crps"] = 0.0, (r["actual"] ** 2 if r["stat"] == "anytime_td" else r["actual"])
        rows.append(r)
    return rows, games


# ======================================================================================
# Parallel run over the snapshot (see audit.prepare)
# ======================================================================================
_W: dict[str, Any] = {}


def _init(cache: str) -> None:
    _W.update(cache=Path(cache), con=None, models={})


def _chunk(games: list[dict[str, Any]], n_trials: int, seed: int, snap_games: int,
           calibration: Mapping[str, float] | None, adjustments: Mapping[str, bool] | None
           ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    if _W["con"] is None:
        _W["con"] = au.open_snapshot(_W["cache"])
    con = _W["con"]
    rows, game_rows, skipped = [], [], []
    for g in games:
        key = str(g["game_date"])
        if key not in _W["models"]:
            _W["models"][key] = gs.fit_game_model(con, before=g["game_date"])
        try:
            r, gr = evaluate_game(con, g, _W["models"][key], n_trials, seed, snap_games, calibration, adjustments,
                                  typical=snap_games > 0)
        except ValueError as exc:
            skipped.append(f"{g['game_id']}: {exc}")
            continue
        rows += r
        game_rows += gr
    return rows, game_rows, skipped


def recent_games(cache: Path, season: int, weeks: Sequence[int]) -> pd.DataFrame:
    g = au.audit_games(cache, [season])
    return g[g["week"].isin(list(weeks))].reset_index(drop=True)


def run(cache: Path, games: pd.DataFrame, n_trials: int = 5000, seed: int = 7, snap_games: int = 60, workers: int = 6,
        calibration: Mapping[str, float] | None = None, adjustments: Mapping[str, bool] | None = None
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(player-stat rows, game rows). The same seed in every game, so two runs differ only by the model."""
    cols = ["game_id", "season", "week", "game_date", "home_team", "away_team", "home_qb_id", "away_qb_id", "roof",
            "temp", "wind", "home_score", "away_score", "spread_line"]
    recs = games[cols].to_dict("records")
    chunks = [recs[i::workers] for i in range(workers) if recs[i::workers]]
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    rows, game_rows = [], []
    with ProcessPoolExecutor(len(chunks), initializer=_init, initargs=(str(cache),)) as ex:
        n = len(chunks)
        for r, gr, skipped in ex.map(_chunk, chunks, [n_trials] * n, [seed] * n, [snap_games] * n,
                                     [calibration] * n, [adjustments] * n):
            rows += r
            game_rows += gr
            for s in skipped:
                logger.warning("skip %s", s)
    return pd.DataFrame(rows), pd.DataFrame(game_rows)


# ======================================================================================
# Reports
# ======================================================================================
def player_metrics(rows: pd.DataFrame, by: Sequence[str] = ("stat",)) -> pd.DataFrame:
    """audit.metrics plus the P10-P90 coverage (80% if calibrated) on the market rows."""
    r = rows[rows["stat"].isin(au.MARKETS)]
    m = au.metrics(r, by)
    if "in_p10_p90" in r:
        cov = r.dropna(subset=["in_p10_p90"]).groupby(list(by), observed=True)["in_p10_p90"].mean().mul(100)
        m = m.merge(cov.rename("cob_p10_p90").reset_index(), on=list(by), how="left")
    return m


def snap_coherence(rows: pd.DataFrame, by: Sequence[str] = ("stat",)) -> pd.DataFrame:
    """Snap-by-snap means next to the Monte Carlo means and the real values on the same player-stats."""
    if "snap_mean" not in rows:
        return pd.DataFrame()
    r = rows[rows["stat"].isin(au.MARKETS)].dropna(subset=["snap_mean"])
    g = r.groupby(list(by), observed=True)
    return pd.DataFrame({"n": g.size(), "montecarlo": g["sim_mean"].mean(), "snap": g["snap_mean"].mean(),
                         "real": g["actual"].mean(),
                         "snap_vs_mc_pct": 100 * (g["snap_mean"].sum() / g["sim_mean"].sum() - 1),
                         "crps_mc": g["crps"].mean(), "crps_snap": g["snap_crps"].mean()}).reset_index()


def largest_errors(rows: pd.DataFrame, min_n: int = 25) -> pd.DataFrame:
    """Role x market cells ranked by how much of the total absolute bias they carry
    (|sim - real| summed, signed bias kept)."""
    r = rows[rows["stat"].isin(au.MARKETS) & rows["role2"].isin(ROLES)]
    g = r.groupby(["role2", "stat"], observed=True)
    t = pd.DataFrame({"n": g.size(), "sim": g["sim_mean"].mean(), "real": g["actual"].mean(),
                      "bias_pct": 100 * (g["sim_mean"].sum() / g["actual"].sum().replace(0, np.nan) - 1),
                      "bias_pp": 100 * (0.5 - g["pit"].mean()), "crps": g["crps"].mean()}).reset_index()
    t = t[t["n"] >= min_n]
    return t.reindex(t["bias_pp"].abs().sort_values(ascending=False).index).reset_index(drop=True)
