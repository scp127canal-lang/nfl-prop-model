"""MODEL_ADJUSTMENTS flags, box-score coherence of the simulated stats, and the audit helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.evaluation import audit as au
from src.features import player_usage as pu
from src.models import game_sim as gs
from tests.test_features import LEAGUE
from tests.test_models import N, _params, _players, build_db, con, enrich, upcoming_game  # noqa: F401

ALL_ON = {k: True for k in config.MODEL_ADJUSTMENTS}


# ======================================================================================
# Flags
# ======================================================================================
def test_resolve_adjustments_overrides_and_rejects_unknown():
    assert config.resolve_adjustments() == config.MODEL_ADJUSTMENTS
    assert config.resolve_adjustments({"weather": False})["weather"] is False
    with pytest.raises(ValueError, match="unknown"):
        config.resolve_adjustments({"wheather": False})


def test_defaults_come_from_config(con, upcoming_game, monkeypatch):  # noqa: F811
    monkeypatch.setitem(config.MODEL_ADJUSTMENTS, "pace_multiplier", False)
    off = gs.simulate_game(upcoming_game, con=con, seed=1, n_trials=500, total=56.0)
    on = gs.simulate_game(upcoming_game, con=con, seed=1, n_trials=500, total=56.0, adjustments={"pace_multiplier": True})
    for team in off.teams:
        assert off.teams[team]["pace_multiplier"][0] == 1.0
        assert on.teams[team]["pace_multiplier"][0] == pytest.approx(gs.pace_multiplier(56.0))


def test_weather_flag_switches_the_penalty(con, upcoming_game):  # noqa: F811
    storm = {"is_dome": False, "wind_mph": 30.0, "precip_prob": 90, "temp_f": 20.0}
    kw = dict(con=con, seed=1, n_trials=500)
    on = gs.simulate_game(upcoming_game, weather=storm, adjustments={"weather": True}, **kw)
    off = gs.simulate_game(upcoming_game, weather=storm, adjustments={"weather": False}, **kw)
    calm = gs.simulate_game(upcoming_game, **kw)
    assert (on.players["ypr"] < off.players["ypr"]).all()
    assert off.players["ypr"].equals(calm.players["ypr"])
    assert not any("weather" in a for a in off.adjustments.values())


def test_missing_starter_flag():
    pl = _players().assign(target_share_own=lambda d: d["target_share"], qual_games=10, snap_share_ewm5=0.9,
                           is_out=False, target_share_if_active=lambda d: d["target_share"],
                           carry_share_if_active=lambda d: d["carry_share"], prior_games=10)
    ov = {"AAA_WR1": {"active": False}}
    on, _ = gs.apply_usage_overrides(pl, ov, ["AAA", "BBB"], depth_adjust=True)
    off, _ = gs.apply_usage_overrides(pl, ov, ["AAA", "BBB"], depth_adjust=True, missing_starter_penalty=False)
    aaa = on["team"] == "AAA"
    assert (on.loc[aaa, "ypr"] < off.loc[aaa, "ypr"]).all()
    assert off["ypr"].to_numpy() == pytest.approx(pl["ypr"].to_numpy())


def test_qb_long_ewma_flag_acts_at_build_time(tmp_path):
    c = build_db(enrich(LEAGUE), tmp_path / "f.duckdb")
    long, short = (pu.compute_player_features(c, adjustments={"qb_long_carry_ewma": f}) for f in (True, False))
    c.close()
    qb = (long["position"] == "QB") & long["carry_share_ewm8"].notna()
    assert np.allclose(long.loc[qb, "carry_share_ewm3"], long.loc[qb, "carry_share_ewm8"])
    assert not np.allclose(short.loc[qb, "carry_share_ewm3"], short.loc[qb, "carry_share_ewm8"])
    pd.testing.assert_series_equal(long.loc[~qb, "carry_share_ewm3"], short.loc[~qb, "carry_share_ewm3"])


# ======================================================================================
# Coherence
# ======================================================================================
@pytest.mark.parametrize("relief, manual", [(0.0, 1.0), (0.3, 1.0), (0.0, 0.6)])
def test_simulated_box_scores_are_coherent(relief, manual):
    kw = dict(qb_relief_prob=relief, qb_attempt_share=manual)
    sim = gs.simulate(_players(), {"AAA": _params("AAA", pred_points=38.0, **kw),
                                   "BBB": _params("BBB", pred_points=10.0, **kw)}, n_trials=N, seed=3)
    assert {k: v for k, v in au.coherence(sim).items() if v > 0} == {}


@pytest.mark.parametrize("flags", [ALL_ON, {k: False for k in ALL_ON}])
def test_full_game_is_coherent_with_every_flag_setting(con, upcoming_game, flags):  # noqa: F811
    sim = gs.simulate_game(upcoming_game, con=con, seed=5, n_trials=4000, depth={}, adjustments=flags)
    assert max(au.coherence(sim).values()) == 0.0


def test_td_allocation_never_exceeds_events():
    rng = np.random.default_rng(0)
    events = rng.integers(0, 3, (5000, 4))
    n = rng.integers(0, 9, 5000)
    out = gs._allocate_tds(rng, n, events, np.array([0.5, 1.0, 2.0, 1.0]))
    assert (out <= events).all()
    assert np.array_equal(out.sum(axis=1), np.minimum(n, events.sum(axis=1)))


def test_kneels_follow_the_result_and_lose_yards():
    k, y = gs.simulate_kneels(np.random.default_rng(0), np.repeat([10.0, -10.0], 20_000))
    assert k[:20_000].mean() == pytest.approx(gs.KNEELS_WIN, abs=0.03)
    assert k[20_000:].mean() == pytest.approx(gs.KNEELS_LOSS, abs=0.02)
    assert (y <= -k).all() and (y[k == 0] == 0).all()


def test_relief_leaves_the_starter_whole_in_most_trials():
    params = {"AAA": _params("AAA"), "BBB": _params("BBB")}
    gs.apply_calibration(_players(), params, {"qb_attempt_share": 0.95})
    sim = gs.simulate(_players(), params, n_trials=N, seed=2)
    share = sim.get("AAA_QB", "pass_attempts") / sim.teams["AAA"]["pass_attempts"]
    assert share.mean() == pytest.approx(0.95, abs=0.01)
    assert np.median(share) == 1.0 and 0.75 < (share == 1.0).mean() < 0.85


def test_running_qb_scrambles_more_and_throws_less():
    def run(share):
        pl = _players()
        pl.loc[pl["gsis_id"] == "AAA_QB", "carry_share"] = share
        params = {"AAA": _params("AAA"), "BBB": _params("BBB")}
        gs.apply_qb_scrambles(pl, params)
        return gs.simulate(pl, params, n_trials=N, seed=2).teams["AAA"]
    runner, pocket = run(0.25), run(0.04)
    assert runner["scrambles"].mean() > 2 * pocket["scrambles"].mean()
    assert runner["pass_attempts"].mean() < pocket["pass_attempts"].mean() - 1


def test_td_factors_move_tds_between_players_not_team_totals():
    def run(factors):
        params = {"AAA": _params("AAA"), "BBB": _params("BBB")}
        return gs.simulate(gs.apply_calibration(_players(), params, factors), params, n_trials=N, seed=2)
    base, f = run({}), run({"td_rush_qb": 2.0, "td_rec_rb": 0.5})
    assert f.get("AAA_QB", "rush_tds").mean() > 1.5 * base.get("AAA_QB", "rush_tds").mean()
    assert f.get("AAA_RB1", "rec_tds").mean() < 0.7 * base.get("AAA_RB1", "rec_tds").mean()
    assert np.array_equal(f.teams["AAA"]["tds"], base.teams["AAA"]["tds"])


# ======================================================================================
# Audit helpers
# ======================================================================================
def test_crps_is_zero_for_a_perfect_point_mass_and_rewards_sharpness():
    assert au.crps(np.full(100, 7.0), 7.0) == pytest.approx(0.0)
    rng = np.random.default_rng(0)
    assert au.crps(rng.normal(0, 1, 5000), 0.0) < au.crps(rng.normal(0, 5, 5000), 0.0)


def _rows(sim_mean: float, seed: int = 0) -> pd.DataFrame:
    y = np.random.default_rng(seed).normal(50, 10, 400)
    return pd.DataFrame({"variant": "v", "game_id": np.repeat(np.arange(40), 10), "gsis_id": np.tile(np.arange(10), 40),
                         "stat": "rush_yds", "sim_mean": sim_mean, "sim_median": sim_mean, "actual": y, "pit": 0.5,
                         "crps": np.abs(y - sim_mean)})


def test_metrics_sign_and_paired_direction():
    assert au.metrics(_rows(55.0))["bias_pct"].iloc[0] == pytest.approx(10, abs=2.5)     # > 0: projects high
    d = au.paired(_rows(50.0), _rows(65.0), n_boot=200).set_index("stat")
    assert d.at["TOTAL", "d_mae_pct"] > 0 and d.at["TOTAL", "mae_lo"] > 0                   # worse than base
    assert au.paired(_rows(50.0), _rows(50.0), n_boot=50)["d_mae_pct"].abs().max() == 0


def test_calibration_step_moves_factors_toward_actual():
    def row(stat, pos, actual, sim):
        return {"stat": stat, "position": pos, "actual": actual, "sim_mean": sim}
    rows = pd.DataFrame([row("rush_attempts", "QB", 4, 5), row("rush_attempts", "RB", 16, 15),
                         row("rush_yds", "QB", 20, 20), row("rush_yds", "RB", 70, 80),
                         row("pass_attempts", "QB", 33, 30), row("receptions", "WR", 5, 5),
                         row("reception_yds", "WR", 55, 50), row("team_plays", "TEAM", 60, 62),
                         row("team_dropbacks", "TEAM", 36, 36), row("rush_tds", "QB", 3, 2), row("rush_tds", "RB", 9, 9),
                         row("rec_tds", "WR", 10, 10), row("rec_tds", "TE", 5, 5), row("rec_tds", "RB", 1, 2)])
    f = au.calibration_step(rows, {"ypr": 1.02, "qb_attempt_share": 0.96})
    assert f["qb_carry_share"] == pytest.approx(0.8) and f["qb_attempt_share"] == 0.96     # measured, not fitted
    assert f["plays"] == pytest.approx(60 / 62) and f["plays"] * f["pass_rate"] == pytest.approx(1.0)
    assert (f["td_rush_qb"], f["td_rec_te"], f["td_rec_rb"]) == pytest.approx((1.5, 1.0, 0.5))
    assert f["ypc"] == pytest.approx(0.9) and f["ypr"] == pytest.approx(1.02 * 1.1)
