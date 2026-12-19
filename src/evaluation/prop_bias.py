"""Player-prop bias diagnostics: simulated distributions vs realized stats (and devigged lines).

For every completed game in the chosen seasons, ``simulate_game`` (point-in-time: game model
trained on earlier dates, as-of player features) is run and each prop-relevant player's simulated
distribution is compared with what he actually recorded:

* ``err`` = actual - simulated mean (mean signed error, MSE in the reports);
* ``pit`` = P(sim < actual) + 0.5 P(sim == actual): uniform on [0, 1] when calibrated, so
  ``mean(pit) - 0.5`` is the over/under bias at any line (> 0: the sim projects too low);
* ``line`` = the sim median rounded to a hook (x.5), ``p_over`` = sim P(stat > line) and
  ``over`` = actual > line, so ``over_rate - implied_over_rate`` = mean(over) - mean(p_over).

Players the sim had active but who did not play are dropped (books void those props). "Prop
relevant" approximates where books hang lines and is decided from pre-game usage only (never from
the sim, so calibrating the sim does not change the sample): the starting QB (passing and rushing),
own carry-share EWMA >= 0.25 (rushing), own target-share EWMA >= 0.10 (receiving).

Team rows compare simulated plays, pass attempts, carries and points with the realized ones.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd

from src.models import game_sim as gs

logger = logging.getLogger(__name__)

ACTUAL_COLUMNS = {"pass_yds": "passing_yards", "pass_tds": "passing_tds", "pass_attempts": "attempts",
                  "pass_completions": "completions", "rush_yds": "rushing_yards", "rush_attempts": "carries",
                  "receptions": "receptions", "reception_yds": "receiving_yards", "targets": "targets"}
PASS_STATS = ("pass_yds", "pass_tds", "pass_attempts", "pass_completions")
RUSH_STATS = ("rush_yds", "rush_attempts")
REC_STATS = ("receptions", "reception_yds", "targets")
MIN_CARRY_SHARE = 0.25     # pre-game own carry-share EWMA: lead / committee backs get rushing lines
MIN_TARGET_SHARE = 0.10    # pre-game own target-share EWMA: WR1-3 / TE1 / pass-catching RB


def readonly_overlay(db_path: str) -> duckdb.DuckDBPyConnection:
    """In-memory connection with a view per table of ``db_path`` (attached read-only): the
    diagnosis never writes to the model DB, yet helpers that cache to a table (the entity
    resolver) still work, in memory."""
    con = duckdb.connect()
    con.execute(f"ATTACH '{db_path}' AS src (READ_ONLY)")
    for (t,) in con.execute("SELECT table_name FROM information_schema.tables WHERE table_catalog = 'src'").fetchall():
        con.execute(f'CREATE VIEW main."{t}" AS SELECT * FROM src.main."{t}"')
    return con


def completed_games(con: duckdb.DuckDBPyConnection, seasons: Sequence[int], weeks: Sequence[int] | None = None
                    ) -> pd.DataFrame:
    q = f"""SELECT game_id, season, week, game_date FROM schedules
            WHERE game_type = 'REG' AND home_score IS NOT NULL AND season IN ({','.join('?' * len(seasons))})
            ORDER BY game_date, game_id"""
    g = con.execute(q, list(seasons)).df()
    return g[g["week"].isin(weeks)] if weeks is not None else g


def _hook(x: float) -> float:
    return float(np.floor(x) + 0.5)


def player_rows(sim: gs.SimResult, actual: pd.DataFrame) -> list[dict[str, Any]]:
    """Per (player, stat) comparison rows for one simulated game; ``actual`` = player_weekly rows."""
    act = actual.set_index("gsis_id")
    meta = sim.players.set_index("gsis_id")
    rows = []
    for pid, s in sim.stats.items():
        if pid not in act.index:
            continue                    # did not play: prop voided
        a = act.loc[pid]
        a = a.iloc[0] if isinstance(a, pd.DataFrame) else a
        m = meta.loc[pid]
        pos = m["position"]
        stats: list[str] = []
        if pos == "QB" and bool(m.get("is_starting_qb", False)):
            stats += list(PASS_STATS)
        own_c = float(m.get("carry_share_own", 0.0) or 0.0)
        own_t = float(m.get("target_share_own", 0.0) or 0.0)
        if (pos == "QB" and bool(m.get("is_starting_qb", False))) or (pos != "QB" and own_c >= MIN_CARRY_SHARE):
            stats += list(RUSH_STATS)
        if pos != "QB" and own_t >= MIN_TARGET_SHARE:
            stats += list(REC_STATS)
        for stat in stats:
            x = s[stat]
            y = float(a[ACTUAL_COLUMNS[stat]] or 0.0)
            line = _hook(float(np.median(x)))
            rows.append({"game_id": sim.game_id, "gsis_id": pid, "team": m["team"], "position": pos, "stat": stat,
                         "own_carry_share": own_c, "own_target_share": own_t,
                         "sim_mean": float(x.mean()), "sim_median": float(np.median(x)), "actual": y,
                         "err": y - float(x.mean()), "pit": float((x < y).mean() + 0.5 * (x == y).mean()),
                         "line": line, "p_over": float((x > line).mean()), "over": float(y > line)})
    return rows


def team_rows(sim: gs.SimResult, team_actual: pd.DataFrame) -> list[dict[str, Any]]:
    ta = team_actual.set_index("team")
    out = []
    for t, d in sim.teams.items():
        if t not in ta.index:
            continue
        a = ta.loc[t]
        out.append({"game_id": sim.game_id, "team": t,
                    "sim_plays": d["plays"].mean(), "act_plays": a["plays"],
                    "sim_pass_attempts": d["pass_attempts"].mean(), "act_pass_attempts": a["pass_attempts"],
                    "sim_carries": (d["carries"] - d["kneels"]).mean(), "act_carries": a["plays"] - a["dropbacks"] + a["scrambles"],
                    "sim_points": d["points"].mean(), "act_points": a["points"],
                    "sim_pass_yds": sum(sim.stats[p]["reception_yds"].mean() for p in sim.stats
                                        if sim.players.set_index("gsis_id").at[p, "team"] == t),
                    "act_pass_yds": a["pass_yds"]})
    return out


def collect(con: duckdb.DuckDBPyConnection, games: pd.DataFrame, n_trials: int = 2000, seed: int = 7,
            depth: Mapping[str, Any] | None = None, calibration: Mapping[str, float] | None = None
            ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(player rows, team rows) for ``games`` (``completed_games`` output)."""
    ids = games["game_id"].tolist()
    ph = ",".join("?" * len(ids))
    pw = con.execute(f"SELECT * FROM player_weekly WHERE game_id IN ({ph})", ids).df()
    gd = gs.build_game_dataset(con)
    gd = gd[gd["game_id"].isin(ids)]
    rec = pw.groupby(["game_id", "team"])["receiving_yards"].sum().rename("pass_yds").reset_index()
    gd = gd.merge(rec, on=["game_id", "team"], how="left")
    prow, trow = [], []
    for i, gid in enumerate(ids):
        try:
            sim = gs.simulate_game(gid, con=con, n_trials=n_trials, seed=seed, depth=depth, calibration=calibration)
        except ValueError as exc:
            logger.warning("skip %s: %s", gid, exc)
            continue
        prow += player_rows(sim, pw[pw["game_id"] == gid])
        trow += team_rows(sim, gd[gd["game_id"] == gid])
        if (i + 1) % 50 == 0:
            logger.info("%d / %d games", i + 1, len(ids))
    p = pd.DataFrame(prow)
    if not p.empty:
        p = p.merge(games[["game_id", "season", "week"]], on="game_id", how="left")
    t = pd.DataFrame(trow)
    if not t.empty:
        t = t.merge(games[["game_id", "season", "week"]], on="game_id", how="left")
    return p, t


def summarize(p: pd.DataFrame, by: Sequence[str] = ("stat",)) -> pd.DataFrame:
    """Bias per group: n, mean sim / actual, mean signed error, ratio, PIT bias and over-rate bias (pp)."""
    g = p.groupby(list(by))
    return pd.DataFrame({
        "n": g.size(),
        "sim_mean": g["sim_mean"].mean(),
        "actual_mean": g["actual"].mean(),
        "mean_signed_error": g["err"].mean(),
        "ratio_actual_sim": g["actual"].sum() / g["sim_mean"].sum(),
        "pit_bias_pp": 100 * (g["pit"].mean() - 0.5),
        "over_rate": g["over"].mean(),
        "implied_over_rate": g["p_over"].mean(),
        "over_bias_pp": 100 * (g["over"].mean() - g["p_over"].mean()),
    }).reset_index()


def summarize_teams(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k in ("plays", "pass_attempts", "carries", "points", "pass_yds"):
        rows.append({"metric": k, "n": len(t), "sim_mean": t[f"sim_{k}"].mean(), "actual_mean": t[f"act_{k}"].mean(),
                     "ratio_actual_sim": t[f"act_{k}"].sum() / t[f"sim_{k}"].sum()})
    return pd.DataFrame(rows)


MARKET_STATS_CHECKED = ("player_pass_yds", "player_pass_tds", "player_pass_attempts", "player_pass_completions",
                        "player_rush_yds", "player_rush_attempts", "player_receptions", "player_reception_yds")


def market_rows(con: duckdb.DuckDBPyConnection, n_trials: int = 4000, seed: int = 7,
                depth: Mapping[str, Any] | None = None, calibration: Mapping[str, float] | None = None,
                method: str = "shin") -> pd.DataFrame:
    """Over side of every cached (``raw_odds``, last pre-kickoff snapshot) main O/U player line of a
    completed game: sim P(over) vs devigged fair P(over) (sharp book first, rule 5) and the result.
    Names go through the entity resolver (rule 4). No HTTP calls."""
    from src.evaluation import backtest as bt
    from src.evaluation import devig as dv
    from src.utils.entity_resolution import PlayerResolver

    emap = bt.map_events_to_games(con)
    played = con.execute("SELECT game_id FROM schedules WHERE home_score IS NOT NULL").df()["game_id"]
    gids = [g for g in emap["game_id"] if g in set(played)]
    _, close = bt.raw_odds_snapshots(con, gids, "last")
    if close.empty:
        return pd.DataFrame()
    close = close[close["market_key"].isin(MARKET_STATS_CHECKED)]
    fair = dv.fair_probabilities(close, method, dv.SHARP_BOOKS)
    fair = fair[fair["outcome_name"] == "Over"]
    gmap = close.drop_duplicates("event_id").set_index("event_id")
    resolver = PlayerResolver(con)
    pw = con.execute(f"SELECT * FROM player_weekly WHERE game_id IN ({','.join('?' * len(gids))})", gids).df()
    sims: dict[str, gs.SimResult] = {}
    rows = []
    for _, r in fair.iterrows():
        ev = gmap.loc[r["event_id"]]
        gid = ev["game_id"]
        res = resolver.resolve(r["outcome_description"], [ev["home_team"], ev["away_team"]], r["market_key"])
        if not res.matched or pd.isna(r["outcome_point"]):
            continue
        if gid not in sims:
            sims[gid] = gs.simulate_game(gid, con=con, n_trials=n_trials, seed=seed, depth=depth,
                                         calibration=calibration)
        sim, stat = sims[gid], gs.MARKET_STATS[r["market_key"]]
        act = pw[(pw["game_id"] == gid) & (pw["gsis_id"] == res.gsis_id)]
        if res.gsis_id not in sim.stats or act.empty:
            continue
        line = float(r["outcome_point"])
        x = sim.get(res.gsis_id, stat)
        y = float(act.iloc[0][ACTUAL_COLUMNS[stat]] or 0.0)
        rows.append({"game_id": gid, "gsis_id": res.gsis_id, "market_key": r["market_key"], "stat": stat,
                     "line": line, "fair_over": float(r["fair_prob"]), "sim_over": float((x > line).mean()),
                     "sim_mean": float(x.mean()), "actual": y, "over": float(y > line)})
    return pd.DataFrame(rows)


def summarize_market(m: pd.DataFrame) -> pd.DataFrame:
    g = m.groupby("stat")
    out = pd.DataFrame({"n": g.size(), "sim_over": g["sim_over"].mean(), "fair_over": g["fair_over"].mean(),
                        "actual_over": g["over"].mean(),
                        "sim_minus_market_pp": 100 * (g["sim_over"].mean() - g["fair_over"].mean())}).reset_index()
    tot = {"stat": "ALL", "n": len(m), "sim_over": m["sim_over"].mean(), "fair_over": m["fair_over"].mean(),
           "actual_over": m["over"].mean(), "sim_minus_market_pp": 100 * (m["sim_over"].mean() - m["fair_over"].mean())}
    return pd.concat([out, pd.DataFrame([tot])], ignore_index=True)


# ======================================================================================
# Fitting the calibration factors
# ======================================================================================
FIT_STATS = ("rush_attempts", "rush_yds", "targets", "receptions", "reception_yds", "pass_attempts", "pass_yds")
# Superseded by ``audit.fit_calibration`` for the shipped factors; kept for what-if searches.
# key -> (target (stat, position or None) groups it mainly moves, grid). Fitted one key at a time,
# in this order (volume before efficiency). ``*_concentration`` is left out on purpose: it centred
# the per-stat averages only by over-projecting RB1/WR1 and under-projecting RB2/WR3 (check the
# by-rank table before adding it back).
FIT_PLAN: dict[str, tuple[tuple[tuple[str, str | None], ...], tuple[float, ...]]] = {
    "qb_carry_share": ((("rush_attempts", "QB"),), (1.0, 1.2, 1.4, 1.6, 1.8)),
    "qb_attempt_share": ((("pass_attempts", "QB"),), (0.88, 0.91, 0.94, 0.97, 1.0)),
    "ypc": ((("rush_yds", None),), (0.94, 0.97, 1.0, 1.03, 1.06, 1.09)),
    "ypr": ((("reception_yds", None),), (0.94, 0.97, 1.0, 1.03, 1.06, 1.09)),
}


def bias_by_stat(p: pd.DataFrame) -> dict[tuple[str, str | None], float]:
    """PIT bias in pp per (stat, position) and per (stat, None) (> 0: the sim projects too low)."""
    out: dict[tuple[str, str | None], float] = {(k, None): 100 * (g["pit"].mean() - 0.5) for k, g in p.groupby("stat")}
    out.update({k: 100 * (g["pit"].mean() - 0.5) for k, g in p.groupby(["stat", "position"])})
    return out


def fit_factors(con: duckdb.DuckDBPyConnection, games: pd.DataFrame, n_trials: int = 1000, seed: int = 7,
                depth: Mapping[str, Any] | None = None, plan: Mapping[str, tuple] = FIT_PLAN,
                start: Mapping[str, float] | None = None, log=print) -> tuple[dict[str, float], pd.DataFrame]:
    """Coordinate grid search: for each key in ``plan`` keep the grid value whose mean squared PIT
    bias (pp) over its target stats is smallest, others fixed. Coarse grids and one pass on
    purpose: a few interpretable knobs, not a fit to noise. Returns (factors, search log)."""
    factors = dict(start or {})
    trace = []
    for key, (targets, grid) in plan.items():
        best = None
        for v in grid:
            trial = {**factors, key: v}
            p, _ = collect(con, games, n_trials=n_trials, seed=seed, depth=depth, calibration=trial)
            b = bias_by_stat(p)
            loss = float(np.mean([b.get(s, 0.0) ** 2 for s in targets]))
            trace.append({"key": key, "value": v, "loss": loss, **{f"bias_{s}": b.get((s, None)) for s in FIT_STATS}})
            log(f"{key}={v}: loss {loss:.2f} " + " ".join(f"{s[0]}/{s[1] or 'all'}={b.get(s, float('nan')):+.1f}"
                                                         for s in targets))
            if best is None or loss < best[0]:
                best = (loss, v)
        factors[key] = best[1]
    return factors, pd.DataFrame(trace)
