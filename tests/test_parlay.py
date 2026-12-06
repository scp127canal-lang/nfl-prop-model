"""Parlay builder: simulated indicators, correlation lift, fair odds and edge."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.app import state
from src.models import parlay as pl
from tests.test_app import app_env, con, env  # noqa: F401 - fixtures

RNG = np.random.default_rng(0)
T = 20_000
HOME = RNG.normal(24, 10, T).round()
AWAY = RNG.normal(20, 10, T).round()
RB = np.clip(RNG.normal(70, 25, T) + 1.5 * (HOME - AWAY), 0, None)      # RB of the home team
SIM = SimpleNamespace(stats={"rb1": {"rush_yds": RB, "anytime_td": (RB > 90).astype(int)}},
                      get=lambda pid, stat: SIM.stats[pid][stat])


def _leg(**kw):
    base = {"game_id": "g1", "home_team": "Home Team", "away_team": "Away Team", "outcome_description": None,
            "line": None, "gsis_id": None, "label": kw.get("market_key")}
    return {**base, **kw}


def test_leg_indicators_match_definitions():
    sc = (HOME, AWAY)
    ml = pl.leg_indicator(_leg(market_key="h2h", outcome_name="Home Team"), None, sc)
    assert np.allclose(ml, (HOME > AWAY) + 0.5 * (HOME == AWAY))
    sp = pl.leg_indicator(_leg(market_key="alternate_spreads", outcome_name="Away Team", line=3.5), None, sc)
    assert np.array_equal(sp, ((AWAY - HOME) + 3.5 > 0).astype(float))
    tot = pl.leg_indicator(_leg(market_key="totals", outcome_name="Under", line=44.5), None, sc)
    assert np.array_equal(tot, (HOME + AWAY < 44.5).astype(float))
    tt = pl.leg_indicator(_leg(market_key="team_totals", outcome_name="Over", line=20.5,
                               outcome_description="Away Team"), None, sc)
    assert np.array_equal(tt, (AWAY > 20.5).astype(float))
    rb = pl.leg_indicator(_leg(market_key="player_rush_yds", outcome_name="Under", line=65.5, gsis_id="rb1"), SIM, sc)
    assert np.array_equal(rb, (RB < 65.5).astype(float))
    td = pl.leg_indicator(_leg(market_key="player_anytime_td", outcome_name="Yes", gsis_id="rb1"), SIM, sc)
    assert td.mean() == pytest.approx((RB > 90).mean())
    assert pl.leg_indicator(_leg(market_key="player_rush_yds", outcome_name="Over", line=1.5, gsis_id="x"), SIM, sc) is None
    assert pl.leg_indicator(_leg(market_key="totals", outcome_name="Over", line=40.5), None, None) is None


def test_negative_correlation_flagged_and_lowers_joint():
    sc = (HOME, AWAY)
    legs = [_leg(market_key="spreads", outcome_name="Home Team", line=-3.5, model_prob=0.52, label="Home -3.5"),
            _leg(market_key="player_rush_yds", outcome_name="Under", line=70.5, gsis_id="rb1", model_prob=0.50,
                 label="RB1 Under 70.5")]
    ind = [pl.leg_indicator(leg, SIM, sc) for leg in legs]
    res = pl.price_parlay(legs, ind, offered_american=260)
    assert res["correlation_label"] == pl.NEG_LABEL and res["pairs"][0]["corr"] < -0.05
    assert res["joint_prob"] < res["independent_prob"] and res["lift"] < 1
    assert res["fair_american"] == pytest.approx(100 * (1 / res["joint_prob"] - 1), rel=1e-6)
    assert res["edge_pct"] == pytest.approx(100 * (res["joint_prob"] - 1 / 3.6))
    assert res["ev_pct"] == pytest.approx(100 * (res["joint_prob"] * 3.6 - 1))


def test_positive_correlation_and_cross_game_independence():
    sc = (HOME, AWAY)
    fav = [_leg(market_key="h2h", outcome_name="Home Team", model_prob=0.6, label="ML"),
           _leg(market_key="player_rush_yds", outcome_name="Over", line=70.5, gsis_id="rb1", model_prob=0.5,
                label="RB Over")]
    res = pl.price_parlay(fav, [pl.leg_indicator(x, SIM, sc) for x in fav])
    assert res["correlation_label"] == pl.POS_LABEL and res["joint_prob"] > res["independent_prob"]
    assert res["joint_prob"] <= 0.5 + 1e-12                              # never above the weakest leg
    other = [fav[0], _leg(game_id="g2", market_key="totals", outcome_name="Over", line=40.5, model_prob=0.55)]
    res2 = pl.price_parlay(other, [pl.leg_indicator(other[0], None, sc), pl.leg_indicator(other[1], None, sc)])
    assert res2["joint_prob"] == pytest.approx(0.6 * 0.55) and res2["correlation_label"] == pl.IND_LABEL
    assert "edge_pct" not in res2


def test_leg_count_limits():
    leg = _leg(market_key="h2h", outcome_name="Home Team", model_prob=0.5)
    with pytest.raises(ValueError):
        pl.price_parlay([leg], [None])
    with pytest.raises(ValueError):
        pl.price_parlay([leg] * 6, [None] * 6)


def test_parlay_outcomes_share_the_game_simulation(con, env):
    priced, _ = state.price_markets(con, n_trials=2000, include_started=True)
    rows = pd.concat([priced[priced["market_key"] == "spreads"].head(1),
                      priced[priced["market_key"] == "player_receptions"].head(1)])
    legs = state.parlay_legs(rows, ["spread", "rec"])
    ind = state.parlay_outcomes(con, legs, 2000, 11)
    assert all(x is not None and len(x) == 2000 for x in ind)
    res = pl.price_parlay(legs, ind, 300)
    assert 0 < res["joint_prob"] <= min(leg["model_prob"] for leg in legs)
