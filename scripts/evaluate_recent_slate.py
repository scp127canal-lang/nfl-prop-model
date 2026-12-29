"""Backtest of the latest weeks: Monte Carlo (``simulate_game``) and snap-by-snap vs real results.

Point-in-time like ``scripts/diagnose_nfl_audit.py`` (see ``src/evaluation/recent_slate.py``). Reads the
local DuckDB read-only and works on a parquet snapshot in ``data/audit/recent/``; no HTTP calls (refresh
the box scores first with ``python -m src.ingestion.nfl_data --update-current``).

    python scripts/evaluate_recent_slate.py prepare                          # snapshot (after each refresh)
    python scripts/evaluate_recent_slate.py run --weeks 14 15 16 --save antes
    python scripts/evaluate_recent_slate.py report antes                     # tables of a saved run
    python scripts/evaluate_recent_slate.py compare antes despues            # before vs after, paired
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import audit as au  # noqa: E402
from src.evaluation import recent_slate as rs  # noqa: E402
from src.models import game_sim as gs  # noqa: E402

CACHE = ROOT / "data" / "audit" / "recent"
pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 300)


def show(title: str, df: pd.DataFrame) -> None:
    print(f"\n=== {title} ===\n{df.round(2).to_string(index=False)}", flush=True)


def load(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_parquet(CACHE / f"{name}_rows.parquet"), pd.read_parquet(CACHE / f"{name}_games.parquet")


def report(rows: pd.DataFrame, games: pd.DataFrame) -> None:
    show("Partido: Monte Carlo vs snap-by-snap vs real", rs.game_metrics(games))
    show("Jugadores por mercado", rs.player_metrics(rows))
    roles = rows[rows["role2"].isin(rs.ROLES)]
    show("Jugadores por rol", rs.player_metrics(roles, ("stat", "role2")))
    show("Mayores desviaciones (rol x mercado, por |sesgo pp|)", rs.largest_errors(rows).head(12))
    show("Coherencia snap-by-snap vs Monte Carlo", rs.snap_coherence(rows))
    g = games[games["source"] == "montecarlo"].assign(
        proyeccion=lambda d: d["away_team"] + " " + d["away_mean"].round(1).astype(str) + " - "
        + d["home_mean"].round(1).astype(str) + " " + d["home_team"],
        real=lambda d: d["away_score"].astype(int).astype(str) + " - " + d["home_score"].astype(int).astype(str))
    show("Partido a partido (Monte Carlo)", g[["week", "game_id", "proyeccion", "real", "p_home", "brier"]])


def compare(a: str, b: str) -> None:
    (ra, ga), (rb, gb) = load(a), load(b)
    t = rs.player_metrics(ra).merge(rs.player_metrics(rb), on="stat", suffixes=("_antes", "_desp"))
    show(f"Jugadores: {a} -> {b}", t[["stat", "n_antes"] + [f"{m}_{s}" for m in ("bias_pct", "bias_pp", "mae", "crps")
                                                            for s in ("antes", "desp")]])
    show("Cambio pareado % (IC 95% por partidos)", au.paired(ra, rb))
    x = rs.player_metrics(ra[ra["role2"].isin(rs.ROLES)], ("stat", "role2"))
    y = rs.player_metrics(rb[rb["role2"].isin(rs.ROLES)], ("stat", "role2"))
    show("Por rol", x.merge(y, on=["stat", "role2"], suffixes=("_antes", "_desp"))[
        ["stat", "role2", "n_antes", "bias_pct_antes", "bias_pct_desp", "bias_pp_antes", "bias_pp_desp",
         "crps_antes", "crps_desp"]])
    show("Partido", rs.game_metrics(ga).merge(rs.game_metrics(gb), on="source", suffixes=("_antes", "_desp")))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "run", "report", "compare"])
    ap.add_argument("runs", nargs="*", help="report: one saved run; compare: two")
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--weeks", type=int, nargs="+", default=[14, 15, 16])
    ap.add_argument("--trials", type=int, default=5000)
    ap.add_argument("--snap-games", type=int, default=60, help="full snap-by-snap games per matchup")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--calibration", type=json.loads, default=None, help="JSON factors (default: the model's)")
    ap.add_argument("--adjustments", type=json.loads, default=None, help='JSON flag overrides, e.g. {"availability": true}')
    ap.add_argument("--save", default=None)
    ap.add_argument("--db", default=str(gs.DEFAULT_DB_PATH))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    if args.cmd == "prepare":
        au.prepare(args.db, CACHE)
        return 0
    if args.cmd == "compare":
        compare(*args.runs)
        return 0
    if args.cmd == "report":
        report(*load(args.runs[0]))
        return 0
    games = rs.recent_games(CACHE, args.season, args.weeks)
    rows, game_rows = rs.run(CACHE, games, n_trials=args.trials, snap_games=args.snap_games, workers=args.workers,
                             calibration=args.calibration, adjustments=args.adjustments)
    if args.save:
        rows.to_parquet(CACHE / f"{args.save}_rows.parquet")
        game_rows.to_parquet(CACHE / f"{args.save}_games.parquet")
    report(rows, game_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
