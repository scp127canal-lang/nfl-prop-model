"""Diagnose (and fit a correction for) the player-prop bias of the simulator.

Uses only the local DuckDB (opened read-only through an in-memory overlay) and cached ``raw_odds``:
no HTTP calls.

    python scripts/diagnose_prop_bias.py report --seasons 2024 2025 2026 [--identity] [--market]
    python scripts/diagnose_prop_bias.py fit --train 2024 2025 --test 2026 [--sample 160]

``report`` prints bias per stat / position and team volume (sim vs realized), and with ``--market``
sim P(over) vs the devigged closing line on every cached prop. ``--identity`` runs the raw sim
(no calibration); otherwise ``STAT_CALIBRATION_FACTORS`` applies. ``fit`` searches the factors on
``--train`` games (random ``--sample`` of them) and reports before/after on ``--test`` (out of
sample) and on the cached market lines.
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

from src.evaluation import prop_bias as pb  # noqa: E402
from src.models import game_sim as gs  # noqa: E402

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def _report(con, seasons, calibration, n_trials, depth, market, sample, seed, label=""):
    games = pb.completed_games(con, seasons)
    if sample and len(games) > sample:
        games = games.sample(sample, random_state=seed).sort_values("game_date")
    p, t = pb.collect(con, games, n_trials=n_trials, depth=depth, calibration=calibration)
    print(f"\n=== {label} outcomes: {len(games)} games, seasons {seasons}, calibration {calibration} ===")
    print(pb.summarize(p).round(3).to_string(index=False))
    print(pb.summarize(p, ("stat", "position")).query("n >= 30").round(3).to_string(index=False))
    print(pb.summarize_teams(t).round(3).to_string(index=False))
    if market:
        m = pb.market_rows(con, depth=depth, calibration=calibration)
        print(f"\n=== {label} cached market lines (devigged close) ===")
        print(pb.summarize_market(m).round(3).to_string(index=False))
    return p, t


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--seasons", type=int, nargs="+", default=[2025, 2026])
    r.add_argument("--identity", action="store_true", help="raw sim, no calibration")
    r.add_argument("--calibration", type=json.loads, default=None, help="JSON dict of factors")
    r.add_argument("--market", action="store_true")
    f = sub.add_parser("fit")
    f.add_argument("--train", type=int, nargs="+", default=[2024, 2025])
    f.add_argument("--test", type=int, nargs="+", default=[2026])
    for x in (r, f):
        x.add_argument("--db", default=str(gs.DEFAULT_DB_PATH))
        x.add_argument("--trials", type=int, default=1000)
        x.add_argument("--sample", type=int, default=0, help="random subset of games (0 = all)")
        x.add_argument("--seed", type=int, default=7)
        x.add_argument("--no-depth", action="store_true", help="plain mode instead of the dashboard's depth mode")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    con = pb.readonly_overlay(args.db)
    depth = None if args.no_depth else {}
    if args.cmd == "report":
        cal = {} if args.identity else args.calibration
        _report(con, args.seasons, cal, args.trials, depth, args.market, args.sample, args.seed)
        return 0
    train = pb.completed_games(con, args.train)
    if args.sample and len(train) > args.sample:
        train = train.sample(args.sample, random_state=args.seed).sort_values("game_date")
    factors, trace = pb.fit_factors(con, train, n_trials=args.trials, depth=depth)
    print("\nfitted factors:", json.dumps(factors))
    for label, cal in (("BEFORE (identity)", {}), ("AFTER (fitted)", factors)):
        _report(con, args.test, cal, args.trials, depth, True, 0, args.seed, label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
