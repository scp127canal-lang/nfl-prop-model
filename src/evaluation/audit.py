"""Walk-forward audit of the simulator: bias / MAE by market and role, and paired ablations.

Every completed regular-season game is simulated with what was known before kickoff (game model
trained on strictly earlier dates, as-of ``player_features``, that week's injury report, closing
spread / total) and compared with the official box score. ``scripts/diagnose_nfl_audit.py`` is the CLI.

Sample (decided from pre-game data only, so no variant changes it):

* players with at least one offensive snap (books void the rest). ``player_weekly`` leaves out ~12%
  of them, those without any stat, so they are scored as zeros instead of being dropped;
* passing: the simulated starting QB, when he really started;
* rushing: that QB plus RB / FB with own pre-game carry share >= ``MIN_SHARE``;
* receiving: RB / FB / WR / TE with own pre-game target share >= ``MIN_SHARE``;
* anytime TD: everybody in one of the groups above.

Roles: ``Titular`` = starting QB, RB1 (carry share), WR1-2 and TE1 (target share); the rest ``Rotacion``.
QBs also split into ``QB corredor`` / ``QB bolsillo`` at ``RUNNING_QB_SHARE`` of the team's carries.

Metrics: ``bias_pct`` = simulated / actual - 1 (> 0: projects too high); ``bias_pp`` = 100 x (0.5 - mean PIT),
the same sign, i.e. how many points too high P(over) is at the median line (for anytime TD: simulated minus
actual TD rate); ``mae`` of the mean projection; ``mae_med`` of the median; ``crps``, a proper score of the whole
distribution (Brier score for anytime TD). A biased-low mean can win on MAE in skewed stats, so ablations are
judged on MAE and CRPS together.

Weather: ``schedules.temp / wind`` as recorded at the stadium (a perfect forecast; rain is not recorded).
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd

from src.models import game_sim as gs

logger = logging.getLogger(__name__)

MARKETS = ("pass_yds", "pass_tds", "rush_attempts", "rush_yds", "receptions", "reception_yds", "anytime_td")
AUX_STATS = ("pass_attempts", "pass_completions")
TD_STATS = ("rush_tds", "rec_tds")      # parts of anytime TD, to calibrate who scores
TEAM_STATS = ("plays", "dropbacks")
ACTUAL = {"pass_yds": "passing_yards", "pass_tds": "passing_tds", "pass_attempts": "attempts",
          "pass_completions": "completions", "rush_yds": "rushing_yards", "rush_attempts": "carries",
          "receptions": "receptions", "reception_yds": "receiving_yards", "rush_tds": "rushing_tds",
          "rec_tds": "receiving_tds"}
MIN_SHARE = 0.04
SCHEME_TABLES = (gs.SCHEME_TABLE, gs.PLAYER_SCHEME_TABLE)
RUNNING_QB_SHARE = 0.16      # top ~25% of starting QBs by pre-game carry share
MIN_WIND_OR_COLD = (gs.WIND_THRESHOLD_MPH, gs.COLD_TEMP_F)
_WEEKLY = ["gsis_id", "game_id", "season", "week", "team", "position", "game_date", "season_type", "targets",
           "receptions", "receiving_yards", "receiving_tds", "carries", "rushing_yards", "rushing_tds", "attempts",
           "completions", "passing_yards", "passing_tds", "passing_interceptions"]


@dataclass(frozen=True)
class Variant:
    """One simulator configuration. ``features``: ``long`` / ``short`` QB carry EWMA tables."""
    name: str
    adjustments: Mapping[str, bool] = field(default_factory=dict)
    calibration: Mapping[str, float] | None = None
    features: str = "long"
    seed: int = 7
    n_trials: int = 4000


def ablation_variants(calibration: Mapping[str, float] | None = None, n_trials: int = 4000) -> list[Variant]:
    """Everything on, each block off on its own, and the same model with another seed (noise floor)."""
    on = {k: True for k in gs.resolve_adjustments()}
    out = [Variant("todo_on", on, calibration, n_trials=n_trials),
           Variant("ruido_semilla", on, calibration, seed=1007, n_trials=n_trials)]
    for k in on:
        out.append(Variant(f"sin_{k}", {**on, k: False}, calibration, n_trials=n_trials,
                           features="short" if k == "qb_long_carry_ewma" else "long"))
    return out


# ======================================================================================
# Snapshot of the inputs (parquet), so workers never touch the model DB
# ======================================================================================
def prepare(db_path: str | Path, cache: Path) -> None:
    """Copy the tables the simulator needs to ``cache`` and build ``player_features`` with both QB
    carry EWMAs. Reads the DB read-only."""
    from src.features import player_usage as pu

    cache.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db_path), read_only=True) as con:
        def dump(name: str, sql: str) -> None:
            con.execute(f"COPY ({sql}) TO '{(cache / name).as_posix()}.parquet' (FORMAT PARQUET)")
        for t in ("schedules", "team_features", "defense_vs_position", *SCHEME_TABLES):
            dump(t, f"SELECT * FROM {t}")
        dump("player_weekly", f"SELECT {', '.join(_WEEKLY)} FROM player_weekly")
        dump("team_game_actuals", gs.TEAM_GAME_ACTUALS_SQL)
        dump("snaps", "SELECT DISTINCT game_id, gsis_id FROM snap_counts WHERE offense_snaps > 0 AND gsis_id IS NOT NULL")
        for kind, flag in (("long", True), ("short", False)):
            df = pu.compute_player_features(con, adjustments={"qb_long_carry_ewma": flag})
            df["game_date"] = df["game_date"].dt.date
            con.register("_pf", df)
            dump(f"player_features_{kind}", "SELECT * FROM _pf")
            con.unregister("_pf")


def open_snapshot(cache: Path, features: str = "long") -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(config={"threads": 1})
    for t in ("schedules", "team_features", "defense_vs_position", "player_weekly", "team_game_actuals", "snaps"):
        con.execute(f"CREATE TABLE {t} AS SELECT * FROM '{(cache / t).as_posix()}.parquet'")
    for t in SCHEME_TABLES:          # optional: snapshots taken before the scheme block simply lack them
        if (cache / f"{t}.parquet").exists():
            con.execute(f"CREATE TABLE {t} AS SELECT * FROM '{(cache / t).as_posix()}.parquet'")
    con.execute(f"""CREATE TABLE player_features AS
                    SELECT * FROM '{(cache / f"player_features_{features}").as_posix()}.parquet'""")
    return con


def recorded_weather(row: Mapping[str, Any]) -> dict[str, Any]:
    """Simulator weather dict from a ``schedules`` row (no rain data: ``precip_prob`` = 0)."""
    roof = str(row.get("roof") or "").lower()
    if roof in ("dome", "closed"):
        return {"is_dome": True}
    temp, wind = row.get("temp"), row.get("wind")
    return {"is_dome": False, "precip_prob": 0, "wind_mph": 0.0 if wind is None or pd.isna(wind) else float(wind),
            "temp_f": None if temp is None or pd.isna(temp) else float(temp)}


def has_bad_weather(row: Mapping[str, Any]) -> bool:
    w = recorded_weather(row)
    return not w["is_dome"] and (w["wind_mph"] > MIN_WIND_OR_COLD[0]
                                 or (w["temp_f"] is not None and w["temp_f"] < MIN_WIND_OR_COLD[1]))


# ======================================================================================
# Scoring one simulated game
# ======================================================================================
def crps(x: np.ndarray, y: float) -> float:
    """Continuous ranked probability score of the sample ``x`` for outcome ``y``."""
    s = np.sort(np.asarray(x, float))
    n = len(s)
    spread = float(((2 * np.arange(1, n + 1) - n - 1) * s).sum()) / n ** 2
    return float(np.abs(s - y).mean()) - spread


def player_groups(players: pd.DataFrame) -> pd.DataFrame:
    """gsis_id -> pre-game ``starter`` flag, ``qb_type`` and the stat groups he is scored on."""
    p = players[players["active"]].copy()
    for c in ("target_share_own", "carry_share_own"):
        p[c] = p[c].fillna(0.0).astype(float)
    qb = (p["position"] == "QB") & p["is_starting_qb"].astype(bool)
    rb = p["position"].isin(["RB", "FB"])
    rank_t = p.groupby(["team", "position"])["target_share_own"].rank(ascending=False, method="first")
    rank_c = p[rb].groupby("team")["carry_share_own"].rank(ascending=False, method="first").reindex(p.index)
    p["starter"] = (qb | (rank_c == 1) | ((p["position"] == "WR") & (rank_t <= 2))
                    | ((p["position"] == "TE") & (rank_t == 1)))
    p["qb_type"] = np.where(qb, np.where(p["carry_share_own"] >= RUNNING_QB_SHARE, "QB corredor", "QB bolsillo"), "")
    p["passing"] = qb
    p["rushing"] = qb | (rb & (p["carry_share_own"] >= MIN_SHARE))
    p["receiving"] = ~p["position"].eq("QB") & (p["target_share_own"] >= MIN_SHARE)
    return p.set_index("gsis_id")


def score_game(sim: gs.SimResult, actual: pd.DataFrame, played: set[str], starters: Mapping[str, str],
               team_actual: pd.DataFrame | None = None, missed: Mapping[str, float] | None = None) -> list[dict[str, Any]]:
    """Rows (player x stat). ``actual``: the game's ``player_weekly``; ``starters``: team -> real QB1;
    ``team_actual``: ``team_game_actuals`` rows, adds the ``team_plays`` / ``team_dropbacks`` stats;
    ``missed``: gsis_id -> team games missed since his last one."""
    act = actual.drop_duplicates("gsis_id").set_index("gsis_id")
    missed = missed or {}
    rows = []
    for pid, m in player_groups(sim.players).iterrows():
        if pid not in played and pid not in act.index:
            continue
        if m["passing"] and starters.get(m["team"]) != pid:
            continue
        a = act.loc[pid].fillna(0) if pid in act.index else None
        stats = [*(("pass_yds", "pass_tds", *AUX_STATS) if m["passing"] else ()),
                 *(("rush_attempts", "rush_yds") if m["rushing"] else ()),
                 *(("receptions", "reception_yds") if m["receiving"] else ())]
        if not stats:
            continue
        for stat in [*stats, *TD_STATS, "anytime_td"]:
            x = sim.sample(pid, stat).astype(float)
            if stat == "anytime_td":
                x = (x > 0).astype(float)
                y = float(a is not None and a["rushing_tds"] + a["receiving_tds"] > 0)
                pit, score = 0.5 - (x.mean() - y), (x.mean() - y) ** 2
            else:
                y = float(a[ACTUAL[stat]]) if a is not None else 0.0
                pit, score = (x < y).mean() + 0.5 * (x == y).mean(), crps(x, y)
            rows.append({"game_id": sim.game_id, "gsis_id": pid, "player_name": m["player_name"], "team": m["team"],
                         "position": m["position"], "stat": stat, "role": "Titular" if m["starter"] else "Rotacion",
                         "qb_type": m["qb_type"], "injury_status": m["injury_status"], "missed": missed.get(pid, np.nan),
                         "sim_mean": x.mean(), "sim_median": float(np.median(x)), "sim_sd": x.std(), "actual": y,
                         "pit": pit, "crps": score})
    for a in (team_actual.to_dict("records") if team_actual is not None else ()):
        if a["team"] not in sim.teams:      # relocated team: pbp and schedules differ (2019 OAK / LV)
            continue
        for stat in TEAM_STATS:
            x, y = sim.teams[a["team"]][stat].astype(float), float(a[stat])
            rows.append({"game_id": sim.game_id, "gsis_id": a["team"], "player_name": a["team"], "team": a["team"],
                         "position": "TEAM", "stat": f"team_{stat}", "role": "", "qb_type": "", "injury_status": None,
                         "missed": np.nan, "sim_mean": x.mean(), "sim_median": float(np.median(x)), "sim_sd": x.std(),
                         "actual": y, "pit": (x < y).mean() + 0.5 * (x == y).mean(), "crps": crps(x, y)})
    return rows


COHERENCE_CHECKS = ("rec_td_sin_recepcion", "rush_td_sin_acarreo", "recepciones>targets", "yds_rec_sin_recepcion",
                    "yds_rush_sin_acarreo", "intentos_qb!=equipo", "completos>intentos", "int>incompletos",
                    "pass_td_qb>completos", "pass_td_qb>td_receptores+otros")


def coherence(sim: gs.SimResult) -> dict[str, float]:
    """Share of trials (per player or per QB) breaking each box-score identity. All should be 0."""
    bad: dict[str, list[float]] = {k: [] for k in COHERENCE_CHECKS}
    teams = sim.players.set_index("gsis_id")["team"]
    for pid, s in sim.stats.items():
        t = sim.teams[teams[pid]]
        bad["rec_td_sin_recepcion"].append((s["rec_tds"] > s["receptions"]).mean())
        bad["rush_td_sin_acarreo"].append((s["rush_tds"] > s["rush_attempts"]).mean())
        bad["recepciones>targets"].append((s["receptions"] > s["targets"]).mean())
        bad["yds_rec_sin_recepcion"].append(((s["receptions"] == 0) & (s["reception_yds"] != 0)).mean())
        bad["yds_rush_sin_acarreo"].append(((s["rush_attempts"] == 0) & (s["rush_yds"] != 0)).mean())
        if "pass_attempts" in s:
            p = sim.inputs[teams[pid]]
            full = p.qb_attempt_share >= 1.0 and getattr(p, "qb_relief_prob", 0.0) <= 0
            off = s["pass_attempts"] != t["pass_attempts"] if full else s["pass_attempts"] > t["pass_attempts"]
            bad["intentos_qb!=equipo"].append(off.mean())
            bad["completos>intentos"].append((s["pass_completions"] > s["pass_attempts"]).mean())
            bad["int>incompletos"].append(
                (s["pass_interceptions"] > s["pass_attempts"] - s["pass_completions"]).mean())
            bad["pass_td_qb>completos"].append((s["pass_tds"] > s["pass_completions"]).mean())
            named = sum(sim.stats[p]["rush_tds"] for p in sim.stats if teams[p] == teams[pid])
            bad["pass_td_qb>td_receptores+otros"].append((s["pass_tds"] + named > t["tds"]).mean())
    return {k: float(np.mean(v)) if v else 0.0 for k, v in bad.items()}


# ======================================================================================
# Parallel run
# ======================================================================================
_W: dict[str, Any] = {}


def _init(cache: str) -> None:
    _W.update(cache=Path(cache), cons={}, models={})


def _model(con: duckdb.DuckDBPyConnection, gdate: Any) -> gs.GameModel:
    key = str(gdate)
    if key not in _W["models"]:
        _W["models"][key] = gs.fit_game_model(con, before=gdate)
    return _W["models"][key]


def _run_chunk(variants: Sequence[Variant], games: list[dict[str, Any]], check: bool
               ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    rows, coh, skipped = [], [], []
    for g in games:
        for v in variants:
            if v.features not in _W["cons"]:
                _W["cons"][v.features] = open_snapshot(_W["cache"], v.features)
            con = _W["cons"][v.features]
            try:
                sim = gs.simulate_game(g["game_id"], con=con, model=_model(con, g["game_date"]), n_trials=v.n_trials,
                                       seed=v.seed, depth={}, weather=recorded_weather(g), calibration=v.calibration,
                                       adjustments=v.adjustments)
            except ValueError as exc:
                skipped.append(f"{v.name} {g['game_id']}: {exc}")
                continue
            act = con.execute("SELECT * FROM player_weekly WHERE game_id = ?", [g["game_id"]]).df()
            played = {r[0] for r in con.execute("SELECT gsis_id FROM snaps WHERE game_id = ?", [g["game_id"]]).fetchall()}
            starters = {g["home_team"]: g["home_qb_id"], g["away_team"]: g["away_qb_id"]}
            ta = con.execute("SELECT * FROM team_game_actuals WHERE game_id = ?", [g["game_id"]]).df()
            missed = dict(con.execute("SELECT gsis_id, missed_team_games FROM player_features WHERE game_id = ?",
                                      [g["game_id"]]).fetchall())
            for r in score_game(sim, act, played, starters, ta, missed):
                rows.append({"variant": v.name, "season": g["season"], "week": g["week"], **r})
            if check:
                coh.append({"variant": v.name, "game_id": g["game_id"], **coherence(sim)})
    return rows, coh, skipped


def audit_games(cache: Path, seasons: Sequence[int]) -> pd.DataFrame:
    g = pd.read_parquet(cache / "schedules.parquet")
    g = g[(g["game_type"] == "REG") & g["home_score"].notna() & g["season"].isin(list(seasons))]
    return g.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def run(cache: Path, games: pd.DataFrame, variants: Sequence[Variant], workers: int = 5, check: bool = False
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(scored rows, coherence rows) of every variant on ``games``. Same seed per game in every
    variant; the split into chunks does not change results."""
    cols = ["game_id", "season", "week", "game_date", "home_team", "away_team", "home_qb_id", "away_qb_id", "roof",
            "temp", "wind"]
    recs = games[cols].to_dict("records")
    size = max(1, int(np.ceil(len(recs) / (workers * 4))))
    chunks = [recs[i:i + size] for i in range(0, len(recs), size)]
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    rows, coh = [], []
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(str(cache),)) as ex:
        for r, c, skipped in ex.map(_run_chunk, [variants] * len(chunks), chunks, [check] * len(chunks)):
            rows += r
            coh += c
            for s in skipped:
                logger.warning("skip %s", s)
    return pd.DataFrame(rows), pd.DataFrame(coh)


# ======================================================================================
# Reports
# ======================================================================================
def metrics(rows: pd.DataFrame, by: Sequence[str] = ("stat",)) -> pd.DataFrame:
    d = rows.assign(ae=(rows["actual"] - rows["sim_mean"]).abs(), ae_med=(rows["actual"] - rows["sim_median"]).abs())
    g = d.groupby(list(by), observed=True)
    return pd.DataFrame({"n": g.size(), "sim": g["sim_mean"].mean(), "real": g["actual"].mean(),
                         "bias_pct": 100 * (g["sim_mean"].sum() / g["actual"].sum() - 1),
                         "bias_pp": 100 * (0.5 - g["pit"].mean()), "mae": g["ae"].mean(), "mae_med": g["ae_med"].mean(),
                         "crps": g["crps"].mean()}).reset_index()


def paired(base: pd.DataFrame, other: pd.DataFrame, markets: Sequence[str] = MARKETS, n_boot: int = 2000,
           seed: int = 0) -> pd.DataFrame:
    """Relative change (%) of MAE and CRPS going from ``base`` to ``other`` on the same player-stats, per market
    and as the equal-weight mean of ``markets`` (``TOTAL``), with a 95% interval from resampling games.
    Negative = ``other`` is more accurate."""
    key = ["game_id", "gsis_id", "stat"]
    m = base[key + ["sim_mean", "actual", "crps"]].merge(other[key + ["sim_mean", "crps"]], on=key, suffixes=("", "_o"))
    m = m[m["stat"].isin(list(markets))]
    m["a"], m["b"] = (m["actual"] - m["sim_mean"]).abs(), (m["actual"] - m["sim_mean_o"]).abs()
    out = {}
    rng = np.random.default_rng(seed)
    n_games = m["game_id"].nunique()
    w = np.vstack([np.ones(n_games), rng.multinomial(n_games, np.full(n_games, 1 / n_games), n_boot)])
    for label, a, b in (("mae", "a", "b"), ("crps", "crps", "crps_o")):
        pa, pb_ = (m.pivot_table(index="game_id", columns="stat", values=c, aggfunc="sum", fill_value=0.0)
                   .reindex(columns=[s for s in markets if s in set(m["stat"])]) for c in (a, b))
        rel = 100 * ((w @ pb_.to_numpy()) / np.maximum(w @ pa.to_numpy(), 1e-12) - 1)
        rel = np.column_stack([rel, rel.mean(axis=1)])
        out[f"d_{label}_pct"] = rel[0]
        out[f"{label}_lo"], out[f"{label}_hi"] = np.percentile(rel[1:], [2.5, 97.5], axis=0)
        names = [*pa.columns, "TOTAL"]
    return pd.DataFrame({"stat": names, **out})


def ablation_table(rows: pd.DataFrame, base: str = "todo_on") -> pd.DataFrame:
    """TOTAL paired change per variant vs ``base`` (``d > 0``: turning the block off hurts, so it helps)."""
    b = rows[rows["variant"] == base]
    out = []
    for v in [x for x in rows["variant"].unique() if x != base]:
        out.append(paired(b, rows[rows["variant"] == v]).assign(variant=v))
    return pd.concat(out, ignore_index=True)[["variant", "stat", "d_mae_pct", "mae_lo", "mae_hi", "d_crps_pct",
                                              "crps_lo", "crps_hi"]]


# ======================================================================================
# Calibration fit (training seasons only)
# ======================================================================================
STARTER_ATTEMPT_SHARE = 0.96


def calibration_step(rows: pd.DataFrame, factors: Mapping[str, float]) -> dict[str, float]:
    """One multiplicative update of the factors from scored rows: volume factors move by actual / simulated
    volume, efficiency factors by actual / simulated yards per opportunity."""
    tot = rows.groupby(["stat", rows["position"].eq("QB")])[["actual", "sim_mean"]].sum()

    def ratio(stat: str, qb: bool) -> float:
        a, s = tot.loc[(stat, qb)]
        return float(a / s)

    def both(stat: str) -> float:
        d = rows[rows["stat"] == stat]
        return float(d["actual"].sum() / d["sim_mean"].sum())

    def td(stat: str, pos: str) -> float:
        d = rows[(rows["stat"] == stat) & rows["position"].isin(["RB", "FB"] if pos == "RB" else [pos])]
        return float(d["actual"].sum() / d["sim_mean"].sum())

    plays = both("team_plays")
    step = {"plays": plays, "pass_rate": both("team_dropbacks") / plays,
            "qb_carry_share": ratio("rush_attempts", True),
            "ypc": both("rush_yds") / both("rush_attempts"), "ypr": both("reception_yds") / both("receptions"),
            "td_rush_qb": td("rush_tds", "QB") / td("rush_tds", "RB"),
            "td_rec_te": td("rec_tds", "TE") / td("rec_tds", "WR"),
            "td_rec_rb": td("rec_tds", "RB") / td("rec_tds", "WR")}
    return {**factors, **{k: float(factors.get(k, 1.0)) * v for k, v in step.items()}}


def fit_calibration(cache: Path, games: pd.DataFrame, n_trials: int = 4000, workers: int = 5, rounds: int = 2
                    ) -> tuple[dict[str, float], pd.DataFrame]:
    """Interpretable factors matched on mean volume / efficiency in ``games`` and rounded to 0.01.
    ``qb_attempt_share`` is not fitted but measured: starting QBs threw 96% of their team's attempts in
    2024-25 (and 2021-23). Returns (factors, trace)."""
    factors: dict[str, float] = {"qb_attempt_share": STARTER_ATTEMPT_SHARE}
    trace = []
    for i in range(rounds):
        rows, _ = run(cache, games, [Variant("fit", calibration=factors, n_trials=n_trials)], workers=workers)
        factors = calibration_step(rows, factors)
        trace.append({"ronda": i + 1, **factors})
    return {k: round(v, 2) for k, v in factors.items()}, pd.DataFrame(trace)
