"""Tests for src/models/game_sim.py and src/models/td_model.py.

Built on the synthetic league from tests/test_features.py, extended here with touchdowns, scores,
market lines and a player_weekly table, then run through the real feature builders."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import player_usage as pu
from src.features import team_ratings as tr
from src.models import game_sim as gs
from src.models import td_model as tdm
from tests.test_features import LEAGUE, PLAYED_WEEKS, UPCOMING_WEEK, to_db, truncate

N = 10_000
TD_PARAMS = {"min_data_in_leaf": 5, "num_leaves": 4, "bagging_fraction": 1.0, "bagging_freq": 0}


# ======================================================================================
# Synthetic data
# ======================================================================================
def enrich(league: dict[str, pd.DataFrame], seed: int = 3) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    out = {k: v.copy() for k, v in league.items()}
    p = out["pbp"]
    gain_td = p["yards_gained"] >= p["yardline_100"]
    is_pass = p["play_type"] == "pass"
    p["complete_pass"] = np.where(is_pass & gain_td & (p["qtr"] < 4), 1.0, p["complete_pass"])
    p["pass_touchdown"] = (is_pass & gain_td & (p["complete_pass"] == 1)).astype(float)
    p["rush_touchdown"] = (~is_pass & gain_td).astype(float)
    p["touchdown"] = p["pass_touchdown"] + p["rush_touchdown"]
    p["td_player_id"] = np.where(p["pass_touchdown"] == 1, p["receiver_player_id"],
                                 np.where(p["rush_touchdown"] == 1, p["rusher_player_id"], None))
    p["interception"] = (is_pass & (p["complete_pass"] == 0) & (rng.random(len(p)) < 0.04)).astype(float)

    s = out["schedules"]
    tds = p.groupby(["game_id", "posteam"])["touchdown"].sum()
    for col, side in (("home_score", "home_team"), ("away_score", "away_team")):
        s[col] = [7 * tds.get((g, t), 0) + 3 * rng.integers(0, 3) if w <= PLAYED_WEEKS else np.nan
                  for g, t, w in zip(s["game_id"], s[side], s["week"])]
    s["spread_line"] = np.round(np.nan_to_num(s["home_score"] - s["away_score"]) * 0.3 + rng.normal(0, 3, len(s)) * 2) / 2
    s["total_line"] = np.round((np.nan_to_num(s["home_score"] + s["away_score"], nan=44.0) * 0.3 + 31) * 2) / 2

    weeks = s.set_index("game_id")["week"]
    dates = s.set_index("game_id")["game_date"]
    rec = p[(p.pass_attempt == 1) & p.receiver_player_id.notna()].groupby(["game_id", "posteam", "receiver_player_id"]).agg(
        targets=("play_id", "size"), receptions=("complete_pass", "sum"),
        receiving_yards=("yards_gained", lambda x: x[p.loc[x.index, "complete_pass"] == 1].sum()))
    rec.index.names = ["game_id", "team", "gsis_id"]
    rush = p[p.rush_attempt == 1].groupby(["game_id", "posteam", "rusher_player_id"]).agg(
        carries=("play_id", "size"), rushing_yards=("yards_gained", "sum"))
    rush.index.names = ["game_id", "team", "gsis_id"]
    qb = p[p.pass_attempt == 1].groupby(["game_id", "posteam"]).agg(attempts=("play_id", "size"),
                                                                    passing_interceptions=("interception", "sum"))
    pw = rec.join(rush, how="outer").fillna(0).reset_index()
    qrows = qb.reset_index().rename(columns={"posteam": "team"})
    qrows["gsis_id"] = qrows["team"] + "_QB"
    pw = pw.merge(qrows, on=["game_id", "team", "gsis_id"], how="outer").fillna(0)
    pw["season"], pw["week"] = 2025, pw["game_id"].map(weeks)
    pw["game_date"] = pw["game_id"].map(dates)
    pw["position"] = pw["gsis_id"].str.split("_").str[1].str.rstrip("123")
    out["player_weekly"] = pw
    return out


def build_db(league: dict[str, pd.DataFrame], path):
    con = to_db(league, path)
    tr.build_team_features(con)
    pu.build_player_features(con)
    return con


@pytest.fixture(scope="module")
def con(tmp_path_factory):
    c = build_db(enrich(LEAGUE), tmp_path_factory.mktemp("m") / "models.duckdb")
    yield c
    c.close()


@pytest.fixture(scope="module")
def upcoming_game(con):
    return con.execute("SELECT game_id FROM schedules WHERE week = ? ORDER BY game_id LIMIT 1",
                       [UPCOMING_WEEK]).fetchall()[0][0]


@pytest.fixture(scope="module")
def sim(con, upcoming_game):
    return gs.simulate_game(upcoming_game, con=con, seed=42)


def _team_players(res: gs.SimResult, team: str) -> list[str]:
    return [p for p in res.stats if res.players.set_index("gsis_id").loc[p, "team"] == team]


# ======================================================================================
# Game model
# ======================================================================================
def test_game_model_is_market_anchored(con):
    gd = gs.build_game_dataset(con)
    model = gs.GameModel().fit(gd[gd["week"] < UPCOMING_WEEK])
    pred = model.predict(gd)
    dev = pred["pred_points"] - gd["implied_points"]
    assert dev.abs().max() <= gs.MAX_POINTS_DEVIATION + 1e-9
    assert pred["pred_plays"].between(45, 80).all() and pred["pred_pass_rate"].between(0.35, 0.8).all()
    assert model.resid["sd_plays"] > 0 and 0 < model.resid["sd_logit_pass_rate"] < 2
    for k in ("sack_rate", "scramble_rate", "target_rate", "int_rate", "pass_td_share"):
        assert 0 <= model.league[k] <= 1


def test_lgbm_game_model_option(con):
    gd = gs.build_game_dataset(con)
    m = gs.GameModel(kind="lgbm").fit(gd[gd["week"] < UPCOMING_WEEK])
    pred = m.predict(gd)
    assert np.isfinite(pred[["pred_points", "pred_plays", "pred_pass_rate"]].to_numpy()).all()
    assert (pred["pred_points"] - gd["implied_points"]).abs().max() <= gs.MAX_POINTS_DEVIATION + 1e-9
    with pytest.raises(ValueError):
        gs.GameModel(kind="xgb").fit(gd)


def test_model_trained_on_future_is_rejected(con, upcoming_game):
    gd = gs.build_game_dataset(con)
    leaky = gs.GameModel().fit(gd.dropna(subset=["points"]))
    past_game = gd.loc[gd["week"] == 3, "game_id"].iloc[0]
    with pytest.raises(ValueError, match="leakage"):
        gs.game_inputs(con, past_game, model=leaky)


def test_simulate_game_trains_only_on_prior_games(con, upcoming_game):
    gs._MODEL_CACHE.clear()
    gs.game_inputs(con, upcoming_game)
    (model,) = gs._MODEL_CACHE.values()
    gdate = pd.Timestamp(con.execute("SELECT game_date FROM schedules WHERE game_id = ?", [upcoming_game]).fetchall()[0][0])
    assert model.trained_through < gdate


# ======================================================================================
# Simulation: shapes & internal consistency
# ======================================================================================
COUNT_STATS = ["targets", "receptions", "rush_attempts", "rec_tds", "rush_tds", "anytime_td", "first_td"]


def test_result_shapes_and_types(sim):
    assert sim.n_trials == N and len(sim.stats) > 0
    for pid, stats in sim.stats.items():
        for stat, arr in stats.items():
            assert arr.shape == (N,), (pid, stat)
            assert np.isfinite(arr).all()
        for stat in COUNT_STATS:
            a = stats[stat]
            assert (a >= 0).all() and np.allclose(a, np.round(a)), (pid, stat)
        assert (stats["receptions"] <= stats["targets"]).all()
        assert (stats["reception_yds"] == np.round(stats["reception_yds"])).all()
        has = stats["receptions"] > 0
        assert (stats["reception_longest"][has] <= stats["reception_yds"][has] + 1e-9).all()
        assert (stats["reception_longest"][~has] == 0).all() and (stats["reception_yds"][~has] == 0).all()
        assert (stats["rush_yds"][stats["rush_attempts"] == 0] == 0).all()
        assert set(np.unique(stats["first_td"])) <= {0, 1}


@pytest.fixture(scope="module")
def raw_sim(con, upcoming_game):
    """Uncalibrated (identity) sim: the starting QB takes every pass."""
    return gs.simulate_game(upcoming_game, con=con, seed=42, calibration={})


def test_calibrated_qb_keeps_his_share_of_team_passing(sim, raw_sim):
    share = gs.STAT_CALIBRATION_FACTORS.get("qb_attempt_share", 1.0)
    for team, t in sim.teams.items():
        qb = [p for p in _team_players(sim, team) if "pass_yds" in sim.stats[p]][0]
        team_comp = sum(sim.stats[p]["receptions"] for p in _team_players(sim, team))
        assert (sim.get(qb, "pass_completions") <= t["targets"]).all()
        assert sim.get(qb, "pass_attempts").mean() == pytest.approx(share * raw_sim.get(qb, "pass_attempts").mean(), rel=0.03)
        assert sim.get(qb, "pass_completions").mean() <= team_comp.mean() + 1   # + 'other' receivers


def test_team_totals_are_consistent(raw_sim):
    sim = raw_sim
    for team, t in sim.teams.items():
        players = _team_players(sim, team)
        qbs = [p for p in players if "pass_yds" in sim.stats[p]]
        assert len(qbs) == 1, "exactly one starting QB per team"
        qb = sim.stats[qbs[0]]
        named_rec = sum(sim.stats[p]["receptions"] for p in players)
        named_tgt = sum(sim.stats[p]["targets"] for p in players)
        named_car = sum(sim.stats[p]["rush_attempts"] for p in players)
        assert (qb["pass_completions"] >= named_rec).all()          # + unnamed 'other' receivers
        assert (t["targets"] >= named_tgt).all() and (t["carries"] >= named_car).all()
        assert (qb["pass_attempts"] >= t["targets"]).all()
        assert (qb["pass_completions"] <= qb["pass_attempts"]).all()
        assert (qb["pass_interceptions"] <= qb["pass_attempts"] - qb["pass_completions"]).all()
        assert (t["dropbacks"] == t["pass_attempts"] + t["sacks"] + t["scrambles"]).all()
        assert (t["plays"] >= t["dropbacks"]).all()
        assert (qb["pass_tds"] >= sum(sim.stats[p]["rec_tds"] for p in players)).all()  # + 'other' receivers
        assert (qb["pass_tds"] + sum(sim.stats[p]["rush_tds"] for p in players) <= t["tds"]).all()
    first = sum(s["first_td"] for s in sim.stats.values())
    assert (first <= 1).all()                                        # at most one first-TD scorer
    any_td = sum(t["tds"] for t in sim.teams.values()) > 0
    assert first[~any_td].sum() == 0


def test_points_track_model_prediction(sim):
    for team, t in sim.teams.items():
        assert t["points"].mean() == pytest.approx(sim.inputs[team].pred_points, abs=0.6)
        assert 5 < t["points"].std() < 16


def test_seed_reproducibility(con, upcoming_game):
    a = gs.simulate_game(upcoming_game, con=con, seed=7, n_trials=2000)
    b = gs.simulate_game(upcoming_game, con=con, seed=7, n_trials=2000)
    c = gs.simulate_game(upcoming_game, con=con, seed=8, n_trials=2000)
    pid = max(a.stats, key=lambda p: a.get(p, "targets").mean())  # a busy receiver
    assert np.array_equal(a.get(pid, "reception_yds"), b.get(pid, "reception_yds"))
    assert not np.array_equal(a.get(pid, "targets"), c.get(pid, "targets"))


# ======================================================================================
# Distribution shapes (pure simulator, hand-built inputs)
# ======================================================================================
def _params(team: str, **kw) -> gs.TeamParams:
    base = dict(team=team, pred_points=24.0, pred_plays=63.0, pred_pass_rate=0.58, sd_plays=6.0,
                sd_logit_pass_rate=0.25, beta_plays=0.05, beta_pass_rate=-0.02, sack_rate=0.065,
                scramble_rate=0.05, target_rate=0.96, int_rate=0.023, pass_td_share=0.62)
    return gs.TeamParams(**{**base, **kw})


def _players() -> pd.DataFrame:
    rows = []
    for team in ("AAA", "BBB"):
        for slot, pos, ts, cs, cr, ypr, ypc in [("QB", "QB", 0.0, 0.08, 0.5, 8, 5.0), ("RB1", "RB", 0.12, 0.65, 0.8, 7.5, 4.4),
                                                 ("RB2", "RB", 0.05, 0.22, 0.8, 7.0, 4.0), ("WR1", "WR", 0.28, 0.0, 0.65, 13.0, 6.0),
                                                 ("WR2", "WR", 0.20, 0.0, 0.62, 12.0, 6.0), ("TE1", "TE", 0.18, 0.0, 0.70, 10.0, 4.0)]:
            rows.append({"gsis_id": f"{team}_{slot}", "player_name": slot, "team": team, "position": pos,
                         "target_share": ts, "carry_share": cs, "catch_rate": cr, "ypr": ypr, "ypc": ypc,
                         "int_rate": 0.023, "rz_targets_ewm5": ts * 3, "rz_carries_ewm5": cs * 4,
                         "active": True, "is_starting_qb": slot == "QB"})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def pure_sim():
    return gs.simulate(_players(), {"AAA": _params("AAA"), "BBB": _params("BBB", pred_points=20.0)}, n_trials=N, seed=1)


def test_negative_binomial_moments():
    rng = np.random.default_rng(0)
    mu, k = 8.0, 6.0
    x = gs._nb(rng, np.full(400_000, mu), k)
    assert x.mean() == pytest.approx(mu, rel=0.01)
    assert x.var() == pytest.approx(mu + mu ** 2 / k, rel=0.03)


def test_gamma_poisson_keeps_mean_and_raises_variance():
    rng = np.random.default_rng(3)
    lam, alpha, n = 1.6, 0.25, 400_000
    nb = gs.gamma_poisson(rng, lam, alpha, n)
    po = gs.gamma_poisson(rng, lam, 0.0, n)
    assert nb.mean() == pytest.approx(lam, rel=0.01)
    assert po.mean() == pytest.approx(lam, rel=0.01)
    assert nb.var() == pytest.approx(lam + alpha * lam ** 2, rel=0.03)
    assert nb.var() > po.var() * 1.2
    assert (nb == 0).mean() > (po == 0).mean() and (nb >= 3).mean() > (po >= 3).mean()   # fatter tails


def test_td_alpha_in_simulator_keeps_mean_and_widens_pass_tds():
    params = {"AAA": _params("AAA"), "BBB": _params("BBB")}
    base = gs.simulate(_players(), params, n_trials=N, seed=4)
    nb = gs.simulate(_players(), params, n_trials=N, seed=4, td_alpha=0.25)
    a, b = base.get("AAA_QB", "pass_tds"), nb.get("AAA_QB", "pass_tds")
    assert b.mean() == pytest.approx(a.mean(), rel=0.05)
    assert b.var() > a.var() * 1.1
    assert gs.TD_DISPERSION_ALPHA == 0.0   # off by default: real NFL TDs are not overdispersed


def test_pace_multiplier_formula_and_bounds():
    assert gs.pace_multiplier(44.5) == pytest.approx(1.0)
    assert gs.pace_multiplier(51.5) == pytest.approx(1.084)
    assert gs.pace_multiplier(41.5) == pytest.approx(0.964)
    assert gs.pace_multiplier(70.0) == 1.15 and gs.pace_multiplier(20.0) == 0.88
    assert gs.pace_multiplier(None) == 1.0 and gs.pace_multiplier(float("nan")) == 1.0


def test_high_market_total_raises_pass_tds_and_receptions():
    """Same team points; 51.5 vs 41.5 total tilts the mix toward passing (points stay anchored)."""
    def run(total):
        params = {t: _params(t, market_total=total) for t in ("AAA", "BBB")}
        return gs.simulate(_players(), params, n_trials=N, seed=5, adjustments={"pace_multiplier": True})
    hi, lo = run(51.5), run(41.5)
    assert hi.get("AAA_QB", "pass_tds").mean() > lo.get("AAA_QB", "pass_tds").mean() * 1.08
    assert hi.get("AAA_WR1", "receptions").mean() > lo.get("AAA_WR1", "receptions").mean()
    assert hi.get("AAA_QB", "pass_attempts").mean() > lo.get("AAA_QB", "pass_attempts").mean()
    assert hi.teams["AAA"]["points"].mean() == pytest.approx(lo.teams["AAA"]["points"].mean(), rel=0.02)
    assert hi.teams["AAA"]["pace_multiplier"][0] == pytest.approx(1.084)


def test_game_script_multiplier_thresholds_and_mean():
    margin = np.array([-21.0, -11.0, -10.0, 0.0, 7.0, 8.0, 14.0, 3.0])
    m = gs.game_script_multiplier(margin)
    assert m.mean() == pytest.approx(1.0)
    raw = m / m[3]                                   # relative to a close game
    assert raw[[0, 1, 5, 6]] == pytest.approx([gs.GAME_SCRIPT_RB1_TRAIL] * 2 + [gs.GAME_SCRIPT_RB1_LEAD] * 2)
    assert raw[[2, 4, 7]] == pytest.approx([1.0, 1.0, 1.0])     # -10 and +7 are not beyond the thresholds


def test_apply_game_script_keeps_totals_and_qb_share():
    w = np.tile(np.array([0.08, 0.60, 0.20, 0.10, 0.02]), (3, 1))    # QB, RB1, RB2, WR, other
    out = gs.apply_game_script(w, 1, np.array([0.9, 1.0, 1.05]), fixed=[0])
    assert out.sum(axis=1) == pytest.approx(w.sum(axis=1))
    assert out[:, 0] == pytest.approx(w[:, 0])
    assert out[:, 1] == pytest.approx([0.54, 0.60, 0.63])
    assert out[0, 2] / out[0, 3] == pytest.approx(2.0)                   # backups gain in proportion
    assert gs.apply_game_script(w, None, np.ones(3)) is w
    assert gs.rb1_index(["QB", "RB", "RB", "WR"], np.array([0.1, 0.6, 0.2, 0.0])) == 1
    assert gs.rb1_index(["QB", "RB", "RB"], np.array([0.1, 0.25, 0.25])) is None     # committee: no RB1


def test_rb1_carry_share_follows_simulated_margin():
    """RB1 takes fewer of his team's carries in blowouts than in close games; his mean share is kept."""
    params = {"AAA": _params("AAA"), "BBB": _params("BBB", pred_points=20.0)}
    on = gs.simulate(_players(), params, n_trials=N, seed=8, adjustments={"game_script": True})
    off = gs.simulate(_players(), params, n_trials=N, seed=8, adjustments={"game_script": False})

    def split(res):
        margin = res.teams["AAA"]["points"] - res.teams["BBB"]["points"]
        rb1, team = res.get("AAA_RB1", "rush_attempts"), res.teams["AAA"]["carries"]
        qb = res.get("AAA_QB", "rush_attempts")
        share = rb1 / np.maximum(team - qb, 1)
        close = (margin >= -10) & (margin <= 7)
        return share[close].mean(), share[margin > 7].mean(), share[margin < -10].mean(), rb1.sum() / (team - qb).sum()

    c_on, lead_on, trail_on, all_on = split(on)
    c_off, lead_off, trail_off, all_off = split(off)
    assert lead_on < c_on * 0.95 and trail_on < c_on * 0.95
    assert abs(lead_off / c_off - 1) < 0.03 and abs(trail_off / c_off - 1) < 0.03
    assert all_on == pytest.approx(all_off, rel=0.02)
    assert on.get("AAA_QB", "rush_attempts").mean() == pytest.approx(off.get("AAA_QB", "rush_attempts").mean(), rel=0.05)


@pytest.mark.parametrize("allocation", ["constrained", "independent_nb"])
def test_counts_are_overdispersed(allocation):
    res = gs.simulate(_players(), {"AAA": _params("AAA"), "BBB": _params("BBB")}, n_trials=N, seed=2,
                      allocation=allocation)
    for pid, stat in [("AAA_WR1", "targets"), ("AAA_RB1", "rush_attempts"), ("AAA_WR1", "receptions"),
                      ("AAA_QB", "pass_completions")]:
        a = res.get(pid, stat)
        assert a.var() > a.mean(), (pid, stat, a.mean(), a.var())   # NB-type: Var > mean


def test_yardage_distributions(pure_sim):
    wr = pure_sim.stats["AAA_WR1"]
    has = wr["receptions"] > 0
    ypr_sim = wr["reception_yds"][has].sum() / wr["receptions"][has].sum()
    assert ypr_sim == pytest.approx(13.0, rel=0.04)                            # Log-Normal mean preserved
    assert wr["reception_yds"].mean() > np.median(wr["reception_yds"])        # right-skewed
    assert (wr["reception_yds"] >= 0).all()
    rb = pure_sim.stats["AAA_RB1"]
    ypc_sim = rb["rush_yds"].sum() / rb["rush_attempts"].sum()
    assert ypc_sim == pytest.approx(4.4, abs=0.15)                             # shifted Gamma mean
    assert (rb["rush_yds"] < 0).any()                                          # losses possible
    assert (rb["rush_longest"] <= rb["rush_yds"].max()).all()


def test_volume_follows_inputs(pure_sim):
    a = pure_sim.teams["AAA"]
    assert a["plays"].mean() == pytest.approx(63, abs=1.0)
    assert a["pass_rate"].mean() == pytest.approx(0.58, abs=0.02)
    t = pure_sim.stats["AAA_WR1"]["targets"].mean() / a["targets"].mean()
    assert t == pytest.approx(0.28, abs=0.015)
    c = pure_sim.stats["AAA_RB1"]["rush_attempts"].mean() / (a["carries"] - a["kneels"]).mean()
    assert c == pytest.approx(0.65, abs=0.02)


# ======================================================================================
# Pricing
# ======================================================================================
def test_probabilities_strictly_inside_unit_interval(sim):
    for pid, stats in sim.stats.items():
        for stat in ("receptions", "reception_yds", "rush_yds", "anytime_td"):
            for line in (-100.5, 0.5, 2.5, 49.5, 1000.5):
                p = sim.prob_over(pid, stat, line)
                assert 0 < p < 1


def test_over_under_and_alt_lines(pure_sim):
    pid = "AAA_WR1"
    lines = [0.5, 2.5, 4.5, 6.5, 9.5]
    overs = [pure_sim.prob_over(pid, "receptions", l) for l in lines]
    assert all(a > b for a, b in zip(overs, overs[1:]))                       # monotone in the line
    for l in lines:
        assert pure_sim.prob_over(pid, "receptions", l) + pure_sim.prob_under(pid, "receptions", l) == pytest.approx(1.0)
    for k in (1, 3, 5, 8):                                                     # alt "X+" == Over (X-0.5)
        assert pure_sim.prob_at_least(pid, "receptions", k) == pure_sim.prob_over(pid, "receptions", k - 0.5)
    raw = pure_sim.prob_over(pid, "reception_yds", 59.5, smooth=False)
    assert raw == (pure_sim.get(pid, "reception_yds") > 59.5).mean()
    p = pure_sim.price_market("player_reception_yds", pid, 59.5)
    assert p == pytest.approx(raw, abs=1e-3)
    assert pure_sim.price_market("player_anytime_td", pid) == pure_sim.prob_at_least(pid, "anytime_td", 1)
    assert gs.SimResult.fair_american(0.5) == pytest.approx(-100)
    assert gs.SimResult.fair_american(0.25) == pytest.approx(300)


def test_summary_frame(sim):
    s = sim.summary()
    assert {"gsis_id", "stat", "mean", "median", "p10", "p90"} <= set(s.columns)
    assert (s["p10"] <= s["p90"]).all()


# ======================================================================================
# Usage overrides
# ======================================================================================
def _wr_and_team(con, game_id):
    pl = gs.load_players(con, game_id)
    wr = pl[(pl.position == "WR") & pl.active].sort_values("target_share").iloc[0]
    return pl, wr["gsis_id"], wr["team"]


def test_target_share_override_moves_volume(con, upcoming_game, sim):
    pl, wr, team = _wr_and_team(con, upcoming_game)
    base_share = pl.set_index("gsis_id").loc[wr, "target_share"]
    res = gs.simulate_game(upcoming_game, {wr: {"target_share": base_share + 0.15}}, con=con, seed=42)
    assert res.get(wr, "targets").mean() > sim.get(wr, "targets").mean() * 1.3
    mates = [p for p in _team_players(res, team) if p != wr and sim.get(p, "targets").mean() > 0.5]
    assert all(res.get(p, "targets").mean() < sim.get(p, "targets").mean() for p in mates)
    assert res.teams[team]["targets"].mean() == pytest.approx(sim.teams[team]["targets"].mean(), rel=0.03)
    shares = gs.apply_usage_overrides(pl, {wr: {"target_share": base_share + 0.15}}, [team])[0]
    assert shares.loc[shares.team == team, "target_share"].sum() == pytest.approx(
        pl.loc[pl.team == team, "target_share"].sum())


def test_inactive_override_zeroes_player_and_redistributes(con, upcoming_game, sim):
    pl, _, _ = _wr_and_team(con, upcoming_game)
    top = pl[pl.active & (pl.position == "WR")].sort_values("target_share", ascending=False).iloc[0]
    pid, team = top["gsis_id"], top["team"]
    res = gs.simulate_game(upcoming_game, {pid: {"active": False}}, con=con, seed=42)
    assert pid not in res.stats  # removed from the active roster entirely
    mates = [p for p in _team_players(res, team) if sim.get(p, "targets").mean() > 0.5]
    assert all(res.get(p, "targets").mean() > sim.get(p, "targets").mean() for p in mates)
    named = lambda r: sum(r.get(p, "targets").mean() for p in _team_players(r, team))  # noqa: E731
    assert named(res) == pytest.approx(named(sim), rel=0.05)  # share handed to teammates, not lost
    no_redis = gs.simulate_game(upcoming_game, {pid: {"active": False, "redistribute": False}}, con=con, seed=42)
    assert named(no_redis) < named(res)


def test_team_and_efficiency_overrides(con, upcoming_game, sim):
    team = next(iter(sim.teams))
    res = gs.simulate_game(upcoming_game, {team: {"pass_rate": 0.75, "points": 35.0}}, con=con, seed=42)
    assert res.teams[team]["dropbacks"].mean() > sim.teams[team]["dropbacks"].mean() + 3
    assert res.teams[team]["points"].mean() == pytest.approx(35.0, abs=0.8)
    pl, wr, wteam = _wr_and_team(con, upcoming_game)
    big = gs.simulate_game(upcoming_game, {wr: {"ypr": 20.0, "catch_rate": 0.9}}, con=con, seed=42)
    assert big.get(wr, "reception_yds").mean() > sim.get(wr, "reception_yds").mean()
    with pytest.raises(KeyError):
        gs.simulate_game(upcoming_game, {"NOT_A_PLAYER": {"target_share": 0.2}}, con=con)


def test_market_line_override(con, upcoming_game, sim):
    res = gs.simulate_game(upcoming_game, con=con, seed=42, spread=10.0, total=60.0)
    home = con.execute("SELECT home_team FROM schedules WHERE game_id = ?", [upcoming_game]).fetchall()[0][0]
    away = next(t for t in res.teams if t != home)
    assert res.inputs[home].pred_points == pytest.approx(35.0, abs=gs.MAX_POINTS_DEVIATION + 1e-9)
    assert res.inputs[away].pred_points == pytest.approx(25.0, abs=gs.MAX_POINTS_DEVIATION + 1e-9)


# ======================================================================================
# TD model
# ======================================================================================
@pytest.fixture(scope="module")
def td_data(con):
    return tdm.build_td_dataset(con)


@pytest.fixture(scope="module")
def td_models(td_data):
    return {t: tdm.train_td_model(td_data, t, params=TD_PARAMS, num_boost_round=40, cal_frac=0.4)
            for t in tdm.TARGETS}


def test_td_dataset_has_features_and_labels(td_data):
    for f in ["rz_snap_share_ewm5", "i10_carries_ewm5", "i10_targets_ewm5", "implied_team_total", "tds_ewm5"]:
        assert f in td_data.columns
    played = td_data[td_data.played == 1]
    assert played["anytime_td"].sum() > 0 and played["first_td"].sum() > 0
    assert set(played["anytime_td"].unique()) <= {0, 1}
    assert (played["first_td"] <= played["anytime_td"]).all()
    per_game = played.groupby("game_id")["first_td"].sum()
    assert (per_game <= 1).all()
    wk1 = td_data[td_data.week == 1]
    assert wk1["i10_carries_ewm5"].isna().all()                     # no history before week 1
    assert td_data["rz_snap_share_ewm5"].dropna().between(0, 1).all()


def test_td_features_point_in_time(tmp_path, td_data):
    week_n = 5
    lg = enrich(LEAGUE)
    tr_lg = truncate(lg, week_n)
    weeks = lg["schedules"].set_index("game_id")["week"]
    tr_lg["player_weekly"] = lg["player_weekly"][lg["player_weekly"]["game_id"].map(weeks) < week_n]
    with build_db(tr_lg, tmp_path / "trunc.duckdb") as c2:
        trunc = tdm.build_td_dataset(c2)
    cols = [c for c in tdm.FEATURES if c in td_data.columns]
    a = td_data[(td_data.week == week_n) & td_data.eligible].set_index(["game_id", "gsis_id"]).sort_index()[cols]
    b = trunc[(trunc.week == week_n) & trunc.eligible].set_index(["game_id", "gsis_id"]).sort_index()[cols]
    pd.testing.assert_frame_equal(a.astype(float), b.astype(float), check_exact=False, rtol=1e-9)


@pytest.mark.parametrize("target", tdm.TARGETS)
def test_td_probabilities_strictly_between_0_and_1(td_models, td_data, target):
    p = td_models[target].predict_proba(td_data)
    assert np.isfinite(p).all() and (p > 0).all() and (p < 1).all()
    extreme = td_data.head(50).copy()
    for f in td_models[target].features:
        extreme[f] = 1e6
    pe = td_models[target].predict_proba(extreme)
    assert (pe > 0).all() and (pe < 1).all()
    extreme[td_models[target].features] = -1e6
    pe = td_models[target].predict_proba(extreme)
    assert (pe > 0).all() and (pe < 1).all()


@pytest.mark.parametrize("target", tdm.TARGETS)
def test_td_calibration_in_aggregate(td_models, td_data, target):
    m = td_models[target]
    ev = tdm.evaluate(m, td_data)
    assert ev["mean_pred"] == pytest.approx(ev["base_rate"], abs=0.06)
    assert 0 < ev["brier"] < 0.25 and np.isfinite(ev["logloss"])
    assert {"mean_pred", "observed", "n"} <= set(ev["calibration"].columns)


def test_td_monotone_in_implied_total_and_red_zone_usage(td_models, td_data):
    m = td_models["anytime_td"]
    rows = td_data[td_data.played == 1].head(40).copy()
    lo, hi = rows.copy(), rows.copy()
    lo["implied_team_total"], hi["implied_team_total"] = 14.0, 34.0
    assert (m.predict_proba(hi, normalize_games=False) >= m.predict_proba(lo, normalize_games=False) - 1e-12).all()
    lo["i10_carries_ewm5"], hi["i10_carries_ewm5"] = 0.0, 5.0
    assert (m.predict_proba(hi, normalize_games=False) >= m.predict_proba(lo, normalize_games=False) - 1e-12).all()


def test_first_td_probabilities_sum_at_most_one_per_game(td_models, td_data):
    m = td_models["first_td"]
    rows = td_data[td_data.eligible].copy()
    rows["p"] = m.predict_proba(rows)
    assert (rows.groupby("game_id")["p"].sum() <= m.first_td_cap + 1e-9).all()
    assert m.first_td_cap <= 1.0


def test_td_model_save_load_roundtrip(td_models, td_data, tmp_path):
    m = td_models["anytime_td"]
    m.save(tmp_path / "m.pkl")
    m2 = tdm.CalibratedTDModel.load(tmp_path / "m.pkl")
    assert np.allclose(m.predict_proba(td_data), m2.predict_proba(td_data))


def test_td_training_respects_cutoff(td_data):
    cutoff = td_data.loc[td_data.week == 7, "game_date"].min()
    m = tdm.train_td_model(td_data, "anytime_td", before=cutoff, params=TD_PARAMS, num_boost_round=20, cal_frac=0.4)
    assert pd.Timestamp(m.meta["trained_through"]) < pd.Timestamp(cutoff)


def test_predict_game_output(td_models, td_data, upcoming_game):
    out = tdm.predict_game(td_data, upcoming_game, td_models)
    assert len(out) > 0 and {"p_anytime_td", "p_first_td"} <= set(out.columns)
    assert (out["p_first_td"] < out["p_anytime_td"] + 1e-9).mean() > 0.9


# ======================================================================================
# Cold-start blending
# ======================================================================================
def test_blend_cold_start_weights_by_qualifying_games():
    df = pd.DataFrame({"qual_games": [0, 1, 2, 3, 12], "prior_games": [0, 4, 5, 6, 40],
                       "target_share_own": [0.0, 0.03, 0.06, 0.20, 0.25], "carry_share_own": [0.0, 0.0, 0.1, 0.0, 0.0],
                       "target_share_prior": [0.12, 0.12, 0.12, 0.05, 0.05],
                       "carry_share_prior": [0.0, 0.0, 0.4, 0.0, 0.0]})
    out = gs.blend_cold_start(df.copy())
    assert out["usage_prior_weight"].tolist() == pytest.approx([1.0, 2 / 3, 1 / 3, 0.0, 0.0])
    assert out["target_share"].tolist() == pytest.approx([0.12, 0.03 / 3 + 0.12 * 2 / 3, 0.06 * 2 / 3 + 0.04,
                                                          0.20, 0.25])
    assert out["carry_share"].iloc[2] == pytest.approx(0.1 * 2 / 3 + 0.4 / 3)
    assert out["cold_start"].tolist() == [True, True, True, False, False]


def test_blend_cold_start_without_prior_columns_keeps_own_usage():
    df = pd.DataFrame({"qual_games": [None, None], "prior_games": [1, 9], "target_share_own": [0.02, 0.2],
                       "carry_share_own": [0.0, 0.0], "target_share_prior": [None, None],
                       "carry_share_prior": [None, None]})
    out = gs.blend_cold_start(df.copy())
    assert out["target_share"].tolist() == [0.02, 0.2] and not out["cold_start"].any()
    assert out["qual_games"].tolist() == [1, 9]


def test_load_players_blends_only_thin_history(con):
    gid = con.execute("SELECT game_id FROM schedules WHERE week = 9 ORDER BY game_id LIMIT 1").fetchall()[0][0]
    players = gs.load_players(con, gid)
    est = players[players["qual_games"] >= gs.COLD_START_GAMES]
    assert len(est) and (est["usage_prior_weight"] == 0).all()
    own = est[["target_share_ewm3_adj", "target_share_ewm5_adj"]].mean(axis=1).fillna(0)
    assert np.allclose(est["target_share_own"], own)
    rookie = players.iloc[[0]].copy()
    rookie[["qual_games", "target_share_own", "target_share_prior", "carry_share_own", "carry_share_prior"]] = \
        [1, 0.03, 0.12, 0.0, 0.0]
    blended = gs.blend_cold_start(rookie)
    assert blended["target_share"].iloc[0] == pytest.approx(0.03 / 3 + 0.12 * 2 / 3)   # 0.09: 3x raw EWMA


# ======================================================================================
# Depth-chart mode: inactive list, QB replacement, missing-starter penalty
# ======================================================================================
from tests.test_features import with_roster  # noqa: E402


@pytest.fixture(scope="module")
def depth_con(tmp_path_factory):
    c = build_db(enrich(with_roster(LEAGUE)), tmp_path_factory.mktemp("d") / "depth.duckdb")
    yield c
    c.close()


def _game_of(con, team):
    return con.execute("SELECT game_id FROM schedules WHERE week = ? AND (home_team = ? OR away_team = ?)",
                       [UPCOMING_WEEK, team, team]).fetchall()[0][0]


def _pl(res, pid, col):
    return float(res.players.set_index("gsis_id").at[pid, col])


def test_roster_only_backups_load_without_diluting_starters(depth_con, con):
    gid = _game_of(depth_con, "DET")
    pl = gs.load_players(depth_con, gid).set_index("gsis_id")
    assert {"DET_QB2", "DET_WR4"} <= set(pl.index)
    assert not pl.at["DET_QB2", "active"] and pl.at["DET_QB", "is_starting_qb"]
    assert pl.at["DET_WR4", "active"] and 0 < pl.at["DET_WR4", "target_share"] < 0.05
    plain = gs.load_players(con, gid).set_index("gsis_id")              # same league without the roster rows
    for pid in ("DET_WR1", "DET_TE1", "DET_RB1"):
        assert pl.at[pid, "target_share"] == pytest.approx(plain.at[pid, "target_share"], rel=0.05)
    det = pl[pl.team == "DET"]
    assert det.loc[det.active, "target_share"].sum() <= gs.MAX_TEAM_TARGET_SHARE + 1e-9


def test_depth_mode_without_changes_keeps_det_and_penalizes_missing_ir_starter(depth_con):
    det = gs.simulate_game(_game_of(depth_con, "DET"), con=depth_con, seed=5, n_trials=4000, depth={})
    assert det.adjustments["DET"]["pass_efficiency"] == 1.0 and det.adjustments["DET"]["starting_qb"] == "DET_QB"
    gb = gs.simulate_game(_game_of(depth_con, "GB"), con=depth_con, seed=5, n_trials=4000, depth={},
                          adjustments={"missing_starter_penalty": True})
    adj = gb.adjustments["GB"]
    assert adj["missing_starters"] == ["GB WR2"]                          # on IR via the roster snapshot
    assert adj["missing_starter_factor"] < 1.0


def test_qb_out_promotes_backup_with_efficiency_factor(depth_con):
    gid = _game_of(depth_con, "DET")
    base = gs.simulate_game(gid, con=depth_con, seed=5, n_trials=4000, depth={})
    out = gs.simulate_game(gid, con=depth_con, seed=5, n_trials=4000, depth={"inactive": ["DET_QB"]})
    assert "DET_QB" not in out.stats and "pass_yds" in out.stats["DET_QB2"]
    adj = out.adjustments["DET"]
    assert adj["starting_qb"] == "DET_QB2" and adj["qb_efficiency"] == gs.BACKUP_QB_EFFICIENCY
    f = gs.BACKUP_QB_EFFICIENCY
    assert _pl(out, "DET_WR1", "ypr") == pytest.approx(_pl(base, "DET_WR1", "ypr") * f ** 0.6, rel=1e-6)
    assert _pl(out, "DET_WR1", "catch_rate") == pytest.approx(_pl(base, "DET_WR1", "catch_rate") * f ** 0.4, rel=1e-6)
    ypa = lambda r, q: r.get(q, "pass_yds").mean() / r.get(q, "pass_attempts").mean()  # noqa: E731
    assert ypa(out, "DET_QB2") == pytest.approx(ypa(base, "DET_QB") * f, rel=0.06)


def test_explicit_starting_qb_and_attempt_share(depth_con):
    gid = _game_of(depth_con, "DET")
    base = gs.simulate_game(gid, con=depth_con, seed=5, n_trials=4000, depth={})
    pick = gs.simulate_game(gid, con=depth_con, seed=5, n_trials=4000,
                            depth={"starting_qbs": {"DET": "DET_QB2"}, "qb_efficiency": 0.82, "qb_attempt_share": 0.6})
    assert "DET_QB" not in pick.stats and pick.adjustments["DET"]["qb_efficiency"] == 0.82
    assert pick.get("DET_QB2", "pass_attempts").mean() == pytest.approx(
        0.6 * base.get("DET_QB", "pass_attempts").mean(), rel=0.05)
    assert pick.get("DET_QB2", "rush_attempts").mean() > 0               # inherits a QB carry share
    with pytest.raises(KeyError):
        gs.apply_usage_overrides(gs.load_players(depth_con, gid), {"DET": {"starting_qb": "DET_WR1"}},
                                 ["DET", "MIN"])


def test_inactive_wr1_redistributes_within_offense_and_penalizes_qb(depth_con):
    gid = _game_of(depth_con, "DET")
    kw = dict(con=depth_con, seed=5, n_trials=4000, adjustments={"missing_starter_penalty": True})
    base = gs.simulate_game(gid, depth={}, **kw)
    out = gs.simulate_game(gid, depth={"inactive": ["DET_WR1"]}, **kw)
    assert "DET_WR1" not in out.stats
    pl0 = base.players.set_index("gsis_id")
    pl1 = out.players.set_index("gsis_id")
    det = pl1.index[(pl1.team == "DET") & pl1.active]
    assert pl1.loc[det, "target_share"].sum() == pytest.approx(pl0.loc[pl0.active & (pl0.team == "DET"), "target_share"].sum())
    for mate in ("DET_WR2", "DET_WR3", "DET_TE1", "DET_RB1"):
        assert pl1.at[mate, "target_share"] > pl0.at[mate, "target_share"]
    gain = pl1.loc[["DET_WR2", "DET_WR3"], "target_share"].sum() - pl0.loc[["DET_WR2", "DET_WR3"], "target_share"].sum()
    assert gain > pl1.at["DET_TE1", "target_share"] - pl0.at["DET_TE1", "target_share"]   # same group first
    assert pl1.at["DET_QB", "carry_share"] == pytest.approx(pl0.at["DET_QB", "carry_share"], rel=0.05)
    share = float(pl0.loc["DET_WR1", ["target_share_ewm3", "target_share_ewm5"]].mean())
    expect = 1 - gs.MISSING_STARTER_PENALTY * share / gs.MISSING_STARTER_UNIT
    assert out.adjustments["DET"]["missing_starter_factor"] == pytest.approx(expect)
    assert out.get("DET_QB", "pass_yds").mean() < base.get("DET_QB", "pass_yds").mean()


def test_reactivating_listed_player_and_spec_scoping(depth_con):
    gid = _game_of(depth_con, "GB")
    res = gs.simulate_game(gid, con=depth_con, seed=5, n_trials=2000,
                           depth={"reactivate": ["GB_WR2"], "inactive": ["DET_WR1"]})   # DET not in this game
    assert "GB_WR2" in res.stats and _pl(res, "GB_WR2", "target_share") > 0.05
    assert res.adjustments["GB"]["missing_starter_factor"] == 1.0
    ov = gs.depth_overrides(gs.load_players(depth_con, gid), inactive=["DET_WR1", "GB_WR1"])
    assert "DET_WR1" not in ov and ov["GB_WR1"] == {"active": False}


# ======================================================================================
# Fallback to the last available week when this week's feature rows are not built yet
# ======================================================================================
@pytest.fixture(scope="module")
def gap_con(tmp_path_factory):
    """Same league, but the upcoming week's team_features / player_features rows are missing."""
    c = build_db(enrich(LEAGUE), tmp_path_factory.mktemp("gap") / "gap.duckdb")
    c.execute("DELETE FROM team_features WHERE week = ?", [UPCOMING_WEEK])
    c.execute("DELETE FROM player_features WHERE week = ?", [UPCOMING_WEEK])
    yield c
    c.close()


def test_game_inputs_fall_back_to_last_available_week(gap_con, con, upcoming_game):
    assert gap_con.execute("SELECT COUNT(*) FROM team_features WHERE game_id = ?", [upcoming_game]).fetchone()[0] == 0
    params, model = gs.game_inputs(gap_con, upcoming_game)
    home, away = gap_con.execute("SELECT home_team, away_team FROM schedules WHERE game_id = ?",
                                 [upcoming_game]).fetchall()[0]
    assert set(params) == {home, away}
    gdate = pd.Timestamp(gap_con.execute("SELECT game_date FROM schedules WHERE game_id = ?",
                                         [upcoming_game]).fetchone()[0])
    assert model.trained_through < gdate                       # still point-in-time
    fb = gs.fallback_team_feature_rows(gap_con, upcoming_game)
    assert fb["features_fallback"].all() and (fb["features_source_week"] < UPCOMING_WEEK).all()
    assert (fb["game_id"] == upcoming_game).all() and set(fb["team"]) == {home, away}
    for _, r in fb.iterrows():                                  # opp_* mirror the opponent's own row
        o = fb[fb["team"] == r["opponent"]].iloc[0]
        assert r["opp_off_epa_per_dropback_5"] == pytest.approx(o["off_epa_per_dropback_5"], nan_ok=True)
    full, _ = gs.game_inputs(con, upcoming_game)               # close to the fully built week
    for t in params:
        assert abs(params[t].pred_points - full[t].pred_points) < 6


def test_partial_week_only_rebuilds_the_missing_team(con, upcoming_game):
    have = gs.build_game_dataset(con)
    have = have[have["game_id"] == upcoming_game].iloc[:1]
    fb = gs.fallback_team_feature_rows(con, upcoming_game, have)
    assert len(fb) == 1 and fb["team"].iloc[0] != have["team"].iloc[0]
    assert fb["opponent"].iloc[0] == have["team"].iloc[0]


def test_players_fall_back_and_game_simulates(gap_con, upcoming_game):
    players = gs.load_players(gap_con, upcoming_game)
    assert len(players["team"].unique()) == 2
    assert players["features_fallback"].all()
    assert (players["features_source_week"] < UPCOMING_WEEK).all()
    gdate = gap_con.execute("SELECT game_date FROM schedules WHERE game_id = ?", [upcoming_game]).fetchone()[0]
    assert (pd.to_datetime(players["game_date"]).dt.date == gdate).all()
    res = gs.simulate_game(upcoming_game, con=gap_con, seed=1, n_trials=2_000)
    assert set(res.teams) == set(players["team"])
    assert res.stats


def test_direct_rows_win_over_fallback(con, upcoming_game):
    rows = gs.player_feature_rows(con, upcoming_game, "gsis_id, team, week")
    assert not rows["features_fallback"].any() and (rows["week"] == UPCOMING_WEEK).all()


def test_app_loaders_list_fallback_games_and_players(gap_con, upcoming_game):
    from src.app import state
    gdate = pd.Timestamp(gap_con.execute("SELECT game_date FROM schedules WHERE game_id = ?",
                                         [upcoming_game]).fetchone()[0])
    games = state.explorer_games(gap_con, today=gdate - pd.Timedelta(days=2))
    assert upcoming_game in set(games["game_id"])
    slate = state.depth_players(gap_con, today=gdate - pd.Timedelta(days=2))
    home, away = gap_con.execute("SELECT home_team, away_team FROM schedules WHERE game_id = ?",
                                 [upcoming_game]).fetchall()[0]
    mine = slate[slate["game_id"] == upcoming_game]
    assert {home, away} <= set(mine["team"])
    assert mine["gsis_id"].is_unique


# ======================================================================================
# Stat calibration factors
# ======================================================================================
def test_concentrate_shares_keeps_total_and_favours_leaders():
    s = np.array([0.40, 0.30, 0.15, 0.05, 0.0])
    same = gs.concentrate_shares(s, 1.0, 0.9)
    assert same == pytest.approx(s * 0.9 / s.sum())                  # gamma 1 = proportional rescale
    c = gs.concentrate_shares(s, 1.5, 0.9)
    assert c.sum() == pytest.approx(0.9)
    assert c[0] > same[0] and c[3] < same[3] and c[4] == 0.0
    assert list(np.argsort(c)) == list(np.argsort(s))                 # order preserved


def test_apply_calibration_scales_inputs_and_rejects_unknown_keys():
    params = {"AAA": _params("AAA"), "BBB": _params("BBB")}
    pl = _players()
    out = gs.apply_calibration(pl, params, {"plays": 1.05, "pass_rate": 1.02, "catch_rate": 1.1, "ypr": 0.9,
                                            "ypc": 1.2, "carry_concentration": 1.5})
    assert params["AAA"].pred_plays == pytest.approx(63.0 * 1.05)
    assert params["AAA"].pred_pass_rate == pytest.approx(0.58 * 1.02)
    assert out["ypr"].to_numpy() == pytest.approx(pl["ypr"].to_numpy() * 0.9)
    assert out["ypc"].to_numpy() == pytest.approx(pl["ypc"].to_numpy() * 1.2)
    assert out["catch_rate"].to_numpy() == pytest.approx(np.clip(pl["catch_rate"].to_numpy() * 1.1, 0.05, 0.97))
    assert gs.apply_calibration(pl, {"AAA": _params("AAA")}, {})["ypr"].equals(pl["ypr"])   # {} = identity
    with pytest.raises(ValueError):
        gs.apply_calibration(pl, params, {"rec_yds": 1.1})


def test_load_players_carry_concentration_moves_volume_to_lead_back(con, upcoming_game):
    base = gs.load_players(con, upcoming_game, {})
    conc = gs.load_players(con, upcoming_game, {"carry_concentration": 2.0, "target_concentration": 1.5})
    for team in base["team"].unique():
        b, c = base[base["team"] == team].set_index("gsis_id"), conc[conc["team"] == team].set_index("gsis_id")
        for col in ("carry_share", "target_share"):
            assert c[col].sum() == pytest.approx(b[col].sum())                     # team total unchanged
            nq = b.index[(b["position"] != "QB") & (b[col] > 0)]
            lead = b.loc[nq, col].idxmax()
            assert c.at[lead, col] >= b.at[lead, col]
        qb = b.index[b["position"] == "QB"]
        assert c.loc[qb, "carry_share"].to_numpy() == pytest.approx(b.loc[qb, "carry_share"].to_numpy())


def test_calibrated_game_stays_internally_consistent(con, upcoming_game):
    cal = {"carry_concentration": 1.6, "target_concentration": 1.3, "ypr": 1.05, "ypc": 1.04}
    raw = gs.simulate_game(upcoming_game, con=con, seed=3, n_trials=3000, calibration={})
    res = gs.simulate_game(upcoming_game, con=con, seed=3, n_trials=3000, calibration=cal)
    for t, d in res.teams.items():
        ids = [p for p in res.stats if res.players.set_index("gsis_id").at[p, "team"] == t]
        qb = [p for p in ids if "pass_yds" in res.stats[p]][0]
        others = d["targets"] - sum(res.get(p, "targets") for p in ids)              # 'other' bucket
        assert (others >= 0).all()
        assert (res.get(qb, "pass_yds") >= sum(res.get(p, "reception_yds") for p in ids) - 1e-9).all()
        # TDs and points are untouched by volume calibration: same team scoring as the raw sim
        assert d["points"].mean() == pytest.approx(raw.teams[t]["points"].mean(), rel=0.03)
        assert d["carries"].mean() == pytest.approx(raw.teams[t]["carries"].mean(), rel=0.03)


def test_default_calibration_is_used_when_none(con, upcoming_game, monkeypatch):
    monkeypatch.setattr(gs, "STAT_CALIBRATION_FACTORS", {"ypc": 1.5})
    a = gs.simulate_game(upcoming_game, con=con, seed=4, n_trials=2000)
    b = gs.simulate_game(upcoming_game, con=con, seed=4, n_trials=2000, calibration={})
    rb = max(b.stats, key=lambda p: b.get(p, "rush_attempts").mean())
    assert a.get(rb, "rush_yds").mean() > b.get(rb, "rush_yds").mean() * 1.2
