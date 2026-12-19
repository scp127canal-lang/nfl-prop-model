"""Walk-forward audit of the simulator (see ``src/evaluation/audit.py`` for sample and metrics).

Reads the local DuckDB read-only, works on a parquet snapshot in ``data/audit/``; no HTTP calls.

    python scripts/diagnose_nfl_audit.py prepare                        # snapshot (once per data refresh)
    python scripts/diagnose_nfl_audit.py report --save after            # bias / MAE by market, role, QB type
    python scripts/diagnose_nfl_audit.py ablation                       # each MODEL_ADJUSTMENTS block off
    python scripts/diagnose_nfl_audit.py weather                        # windy / freezing games only
    python scripts/diagnose_nfl_audit.py fit --train 2024 2025 --test 2026
    python scripts/diagnose_nfl_audit.py compare before_rows after      # saved runs, side by side

Decisions (which blocks stay on, calibration factors) are taken on 2024-2025; 2026 is only looked at
afterwards, as the out-of-sample check.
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
from src.models import game_sim as gs  # noqa: E402

CACHE = ROOT / "data" / "audit"
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 300)


def show(title: str, df: pd.DataFrame) -> None:
    print(f"\n=== {title} ===\n{df.round(2).to_string(index=False)}", flush=True)


def split_label(rows: pd.DataFrame) -> pd.Series:
    return rows["season"].map(lambda s: "2026 (OOS)" if s == 2026 else "2024-25")


def absence_group(rows: pd.DataFrame) -> pd.Series:
    """Why a simulated-active player was in doubt: back after missed games, Questionable, or neither."""
    missed = pd.to_numeric(rows["missed"], errors="coerce").fillna(0)
    g = pd.Series("normal", index=rows.index)
    g[rows["injury_status"].eq("Questionable")] = "Questionable"
    g[missed == 1] = "vuelve tras 1"
    g[missed >= 2] = "vuelve tras 2+"
    return g


def report(rows: pd.DataFrame) -> None:
    r = rows.assign(split=split_label(rows), estado=absence_group(rows))
    show("Por mercado", au.metrics(r, ("split", "stat")))
    show("Por rol", au.metrics(r[r["stat"].isin(au.MARKETS) & (r["position"] != "QB")], ("split", "stat", "role")))
    show("QBs corredores vs bolsillo", au.metrics(r[r["qb_type"] != ""], ("split", "stat", "qb_type")))
    back = r[(r["position"] != "QB") & r["stat"].isin(au.MARKETS)]
    show("Regreso de lesion", au.metrics(back, ("stat", "estado")))


def ablation(rows: pd.DataFrame) -> None:
    for label, part in rows.groupby(split_label(rows)):
        t = au.ablation_table(part)
        show(f"{label}: cambio al APAGAR cada bloque (%, > 0 = el bloque ayuda)", t[t["stat"] == "TOTAL"])
        show(f"{label}: dMAE % por mercado", t.pivot(index="variant", columns="stat", values="d_mae_pct")
             .reindex(columns=[*au.MARKETS, "TOTAL"]).reset_index())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "report", "ablation", "weather", "fit", "compare"])
    ap.add_argument("runs", nargs="*", help="compare: two saved runs")
    ap.add_argument("--seasons", type=int, nargs="+", default=[2024, 2025, 2026])
    ap.add_argument("--train", type=int, nargs="+", default=[2024, 2025])
    ap.add_argument("--test", type=int, nargs="+", default=[2026])
    ap.add_argument("--calibration", type=json.loads, default=None, help="JSON factors ({} = none)")
    ap.add_argument("--trials", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--save", default=None, help="save the scored rows as data/audit/<name>.parquet")
    ap.add_argument("--load", default=None, help="report / ablation: analyse a saved run instead of simulating")
    ap.add_argument("--db", default=str(gs.DEFAULT_DB_PATH))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    if args.cmd == "prepare":
        au.prepare(args.db, CACHE)
        return 0
    if args.cmd == "compare":
        a, b = (pd.read_parquet(CACHE / f"{n}.parquet") for n in args.runs)
        a, b = (x[x["variant"] == x["variant"].iloc[0]] for x in (a, b))
        for label in sorted(split_label(a).unique()):
            x, y = a[split_label(a) == label], b[split_label(b) == label]
            t = au.metrics(x).merge(au.metrics(y), on="stat", suffixes=("_antes", "_desp"))
            show(f"{label}: {args.runs[0]} -> {args.runs[1]}", t[["stat", "n_antes", "n_desp"] + [
                f"{m}_{s}" for m in ("bias_pct", "bias_pp", "mae", "crps") for s in ("antes", "desp")]])
            show(f"{label}: cambio pareado %", au.paired(x, y))
        return 0
    if args.load:
        rows = pd.read_parquet(CACHE / f"{args.load}.parquet")
        (ablation if args.cmd == "ablation" else report)(
            rows if args.cmd == "ablation" else rows[rows["variant"] == rows["variant"].iloc[0]])
        return 0
    if args.cmd == "fit":
        games = au.audit_games(CACHE, args.train)
        factors, trace = au.fit_calibration(CACHE, games, n_trials=args.trials, workers=args.workers)
        show("Ajuste (solo entrenamiento)", trace)
        print("factores:", json.dumps(factors))
        vs = [au.Variant("identidad", calibration={}, n_trials=args.trials),
              au.Variant("ajustado", calibration=factors, n_trials=args.trials)]
        rows, _ = au.run(CACHE, au.audit_games(CACHE, args.test), vs, workers=args.workers)
        show(f"Validacion {args.test}", au.metrics(rows, ("stat", "variant")))
        return 0
    if args.cmd == "report":
        games = au.audit_games(CACHE, args.seasons)
        rows, coh = au.run(CACHE, games, [au.Variant("modelo", calibration=args.calibration, n_trials=args.trials)],
                           workers=args.workers, check=True)
        report(rows)
        show("Coherencia interna (% de simulaciones que violan)",
             (100 * coh[list(au.COHERENCE_CHECKS)].mean()).rename("pct").rename_axis("chequeo").reset_index())
    elif args.cmd == "ablation":
        rows, _ = au.run(CACHE, au.audit_games(CACHE, args.seasons),
                         au.ablation_variants(args.calibration, args.trials), workers=args.workers)
        ablation(rows)
    else:
        games = au.audit_games(CACHE, range(2019, 2026))
        games = games[[au.has_bad_weather(g) for g in games.to_dict("records")]]
        vs = [v for v in au.ablation_variants(args.calibration, args.trials)
              if v.name in ("todo_on", "ruido_semilla", "sin_weather")]
        rows, _ = au.run(CACHE, games, vs, workers=args.workers)
        show(f"{len(games)} partidos con viento > 15 mph o < 25F (2019-25)", au.ablation_table(rows))
        show("Sesgo", au.metrics(rows, ("stat", "variant")))
    if args.save:
        rows.to_parquet(CACHE / f"{args.save}.parquet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
