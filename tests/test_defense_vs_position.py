"""Defense vs. position factors (team_ratings) and their use in game_sim, plus the
rush + receiving yards market."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import team_ratings as tr
from src.models import game_sim as gs
from tests.test_evaluation import two_season_league
from tests.test_models import build_db


@pytest.fixture(scope="module")
def dvp_db(tmp_path_factory):
    con = build_db(two_season_league(), tmp_path_factory.mktemp("dvp") / "dvp.duckdb")
    tr.build_defense_vs_position(con)
    yield con
    con.close()


def test_dvp_rows_bounds_and_cold_start(dvp_db):
    d = dvp_db.execute(f"SELECT * FROM {tr.DVP_TABLE}").df()
    n_sched = dvp_db.execute("SELECT 2 * COUNT(*) FROM schedules WHERE game_date IS NOT NULL").fetchone()[0]
    assert len(d) == n_sched
    fac = d[[c for c in d.columns if c.endswith("_factor")]]
    assert ((fac >= tr.DVP_MIN_FACTOR - 1e-12) & (fac <= tr.DVP_MAX_FACTOR + 1e-12)).all().all()
    first = d.sort_values("game_date").groupby("team").head(1)
    assert (first["dvp_games"] == 0).all() and np.allclose(first[fac.columns], 1.0)
    assert d["dvp_games"].max() == tr.DVP_WINDOW


def test_dvp_is_point_in_time(dvp_db):
    """Changing a game's stats never moves that game's (or an earlier game's) factors."""
    base = tr.compute_defense_vs_position(dvp_db)
    gid, gdate = dvp_db.execute("SELECT game_id, game_date FROM schedules ORDER BY game_date DESC LIMIT 1 OFFSET 3").fetchone()
    dvp_db.execute("CREATE TEMP TABLE pw_backup AS SELECT * FROM player_weekly")
    try:
        dvp_db.execute("UPDATE player_weekly SET rushing_yards = rushing_yards + 500 WHERE game_id = ?", [gid])
        after = tr.compute_defense_vs_position(dvp_db)
    finally:
        dvp_db.execute("DELETE FROM player_weekly; INSERT INTO player_weekly SELECT * FROM pw_backup; DROP TABLE pw_backup")
    upto = base["game_date"] <= pd.Timestamp(gdate)
    pd.testing.assert_frame_equal(base[upto].reset_index(drop=True), after[upto].reset_index(drop=True))
    later = ~upto
    assert (after.loc[later, "dvp_rb_rush_ratio"] - base.loc[later, "dvp_rb_rush_ratio"]).abs().max() > 0


def test_dvp_ratio_moves_toward_generous_defense():
    allowed = pd.DataFrame({"game_id": [f"g{i}" for i in range(12)],
                            "game_date": pd.date_range("2025-09-07", periods=12, freq="7D"),
                            "team": ["SOFT"] * 6 + ["HARD"] * 6})
    for m in tr.DVP_METRICS:
        allowed[f"y_{m}"] = np.where(allowed["team"] == "SOFT", 300.0, 100.0)
        allowed[f"n_{m}"] = 50.0

    class FakeCon:
        pass
    sched = pd.DataFrame({"game_id": ["next_s", "next_h"], "game_date": pd.to_datetime(["2026-01-01"] * 2),
                          "team": ["SOFT", "HARD"]})
    orig = tr.defense_game_allowed
    tr.defense_game_allowed = lambda con: allowed
    try:
        con = type("C", (), {"execute": lambda self, q, *a: type("R", (), {"df": lambda s: sched.copy()})()})()
        d = tr.compute_defense_vs_position(con).set_index("team")
    finally:
        tr.defense_game_allowed = orig
    assert d.at["SOFT", "dvp_rb_rush_factor"] == pytest.approx(tr.DVP_MAX_FACTOR)
    assert d.at["HARD", "dvp_rb_rush_factor"] < 1.0 and d.at["SOFT", "dvp_rb_rush_ratio"] > 1.0


def test_apply_defense_vs_position_scales_efficiency():
    players = pd.DataFrame({"gsis_id": ["wr", "rb", "qb", "opp"], "team": ["A", "A", "A", "B"],
                            "position": ["WR", "RB", "QB", "WR"], "catch_rate": [0.6, 0.75, 0.5, 0.6],
                            "ypr": [12.0, 7.0, 8.0, 12.0], "ypc": [6.0, 4.0, 5.0, 6.0]})
    f = {"A": {"wr_rec": 1.07, "qb_pass": 1.05, "rb_rush": 0.93, "qb_rush": 1.0, "rb_rec": 1.0, "te_rec": 1.0}}
    out, applied = gs.apply_defense_vs_position(players, f)
    o = out.set_index("gsis_id")
    rec = np.sqrt(1.07 * 1.05)
    assert o.at["wr", "ypr"] == pytest.approx(12.0 * rec ** 0.6) and o.at["wr", "catch_rate"] == pytest.approx(0.6 * rec ** 0.4)
    assert o.at["rb", "ypc"] == pytest.approx(4.0 * 0.93) and o.at["qb", "ypc"] == pytest.approx(5.0)
    assert o.at["opp", "ypr"] == 12.0                                   # other team untouched
    assert applied["A"]["WR_rec"] == pytest.approx(rec) and applied["A"]["RB_rush"] == pytest.approx(0.93)
    assert gs.apply_defense_vs_position(players, {})[1] == {}


def test_dvp_uses_six_games_and_soft_bounds():
    assert tr.DVP_WINDOW == 6
    assert (tr.DVP_MIN_FACTOR, tr.DVP_MAX_FACTOR) == (0.92, 1.08)
    assert gs.DVP_FACTOR_BOUNDS == (0.92, 1.08)


def test_apply_defense_vs_position_reclips_stale_factors():
    """A table built with the old (0.90, 1.10) bounds can't push a player beyond +-8%."""
    players = pd.DataFrame({"gsis_id": ["wr", "rb"], "team": ["A", "A"], "position": ["WR", "RB"],
                            "catch_rate": [0.6, 0.75], "ypr": [12.0, 7.0], "ypc": [6.0, 4.0]})
    f = {"A": {"wr_rec": 1.10, "qb_pass": 1.10, "rb_rush": 0.85, "games": 6.0}}
    out, applied = gs.apply_defense_vs_position(players, f)
    assert applied["A"]["WR_rec"] == pytest.approx(1.08) and applied["A"]["RB_rush"] == pytest.approx(0.92)
    assert out.set_index("gsis_id").at["rb", "ypc"] == pytest.approx(4.0 * 0.92)


def test_simulate_game_uses_dvp_and_prices_rush_reception(dvp_db):
    gid = dvp_db.execute("""SELECT d.game_id FROM defense_vs_position d JOIN player_features f USING (game_id)
                            WHERE d.dvp_games >= 3 ORDER BY d.game_date DESC LIMIT 1""").fetchone()[0]
    with_dvp = gs.simulate_game(gid, con=dvp_db, n_trials=2000, seed=5,
                                adjustments={"defense_vs_position": True})
    without = gs.simulate_game(gid, con=dvp_db, n_trials=2000, seed=5,
                               adjustments={"defense_vs_position": False})
    assert all("dvp" in with_dvp.adjustments[t] for t in with_dvp.teams)
    assert not any("dvp" in a for a in without.adjustments.values())
    pid = next(p for p, s in with_dvp.stats.items() if s["rush_yds"].mean() > 5)
    s = with_dvp.stats[pid]
    assert np.array_equal(s["rush_reception_yds"], s["rush_yds"] + s["reception_yds"])
    assert with_dvp.price_market("player_rush_reception_yds", pid, 40.5) > 0
    assert gs.MARKET_STATS["player_rush_reception_yds"] == "rush_reception_yds"
