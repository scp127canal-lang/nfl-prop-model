import numpy as np
import pandas as pd
import pytest

from src.evaluation import audit as au
from src.models import game_sim as gs
from src.models import snap_sim as ss
from tests.test_models import _params, _players

N = 6000


def test_play_probability_flags_only_uncertain_rbs():
    df = pd.DataFrame({"position": ["RB", "RB", "RB", "RB", "WR", "QB"],
                       "injury_status": ["Questionable", None, None, "Questionable", "Questionable", "Questionable"],
                       "missed_team_games": [0, 2, 0, 1, 0, 0], "snap_share_ewm5": [0.6, 0.5, 0.1, 0.05, 0.6, 0.9]})
    p = gs.play_probability(df)
    assert p.tolist() == [gs.PLAY_PROB_QUESTIONABLE, gs.PLAY_PROB_RETURNING, gs.PLAY_PROB_LOW_SNAPS,
                          gs.PLAY_PROB_RETURNING, 1.0, 1.0]       # the lowest applies; WR / QB stay certain
    assert (gs.play_probability(pd.DataFrame({"position": ["RB"]})) == 1.0).all()   # missing columns: certain


def test_availability_weights_hand_volume_to_the_position_group():
    w = np.array([[0.6, 0.2, 0.2, 0.0], [0.6, 0.2, 0.2, 0.0]])        # RB1, RB2, WR, other
    avail = np.array([[False, True, True], [True, True, True]])
    out = gs.availability_weights(w, avail, ["RB", "RB", "WR"])
    assert out[0].tolist() == pytest.approx([0.0, 0.8, 0.2, 0.0])     # RB1 sits: RB2 takes his weight
    assert out[1].tolist() == pytest.approx(w[1].tolist())
    lone = gs.availability_weights(w, np.array([[False, True, True]] * 2), ["RB", "WR", "WR"])
    assert lone[0].sum() == pytest.approx(1.0) and lone[0, 0] == 0.0  # nobody left in the group: everybody


def _uncertain_players(p_rb1: float) -> pd.DataFrame:
    df = _players()
    df["play_prob"] = 1.0
    df.loc[df["gsis_id"] == "AAA_RB1", "play_prob"] = p_rb1
    return df


@pytest.fixture(scope="module")
def sims():
    params = {"AAA": _params("AAA"), "BBB": _params("BBB")}
    on = gs.simulate(_uncertain_players(0.5), params, n_trials=N, seed=3, adjustments={"availability": True})
    off = gs.simulate(_uncertain_players(0.5), params, n_trials=N, seed=3, adjustments={"availability": False})
    return on, off


def test_uncertain_player_sits_in_some_trials_and_props_are_conditional(sims):
    on, off = sims
    m = on.available["AAA_RB1"]
    assert 0.45 < m.mean() < 0.55 and not off.available
    assert (on.raw("AAA_RB1", "rush_attempts")[~m] == 0).all()        # he records nothing when he sits
    cond = on.sample("AAA_RB1", "rush_attempts").mean()
    assert len(on.get("AAA_RB1", "rush_attempts")) == m.sum()
    assert cond == pytest.approx(off.get("AAA_RB1", "rush_attempts").mean(), rel=0.05)   # given he plays: unchanged
    p = on.prob_over("AAA_RB1", "rush_attempts", 10.5)
    assert p == pytest.approx(((on.sample("AAA_RB1", "rush_attempts") > 10.5).sum() + 0.5) / (m.sum() + 1))
    # his teammate gets the carries of the trials he sits: higher line, and the team total is unchanged
    rb2_on, rb2_off = on.get("AAA_RB2", "rush_attempts"), off.get("AAA_RB2", "rush_attempts")
    assert rb2_on.mean() > 1.5 * rb2_off.mean()
    assert rb2_on[~m].mean() > 2.5 * rb2_on[m].mean()
    team_on = sum(on.raw(p, "rush_attempts") for p in on.stats if p.startswith("AAA"))
    team_off = sum(off.raw(p, "rush_attempts") for p in off.stats if p.startswith("AAA"))
    assert team_on.mean() == pytest.approx(team_off.mean(), rel=0.03)


def test_availability_keeps_every_box_score_identity(sims):
    on, _ = sims
    on.players["injury_status"] = None
    assert all(v == 0.0 for v in au.coherence(on).values())


def test_certain_rosters_are_untouched():
    params = {"AAA": _params("AAA"), "BBB": _params("BBB")}
    a = gs.simulate(_uncertain_players(1.0), params, n_trials=2000, seed=9, adjustments={"availability": True})
    b = gs.simulate(_uncertain_players(1.0), params, n_trials=2000, seed=9, adjustments={"availability": False})
    assert not a.available
    assert np.array_equal(a.raw("AAA_RB1", "rush_yds"), b.raw("AAA_RB1", "rush_yds"))


def test_reactivated_player_is_certain():
    df = _uncertain_players(0.5)
    df["is_out"] = False
    for c in ("target_share", "carry_share"):
        df[f"{c}_if_active"] = df[c]
    out, _ = gs.apply_usage_overrides(df, {"AAA_RB1": {"active": True}}, ["AAA", "BBB"])
    assert out.loc[out["gsis_id"] == "AAA_RB1", "play_prob"].item() == 1.0


def test_snap_sit_uncertain_moves_shares_within_group():
    roster = _uncertain_players(0.5)
    roster = roster[roster["team"] == "AAA"].reset_index(drop=True)
    sat = played = 0
    for seed in range(200):
        df, sits = ss.sit_uncertain(roster, np.random.default_rng(seed))
        assert df["carry_share"].sum() == pytest.approx(roster["carry_share"].sum())
        assert df["target_share"].sum() == pytest.approx(roster["target_share"].sum())
        if sits:
            assert sits == ["AAA_RB1"] and df.loc[df["gsis_id"] == "AAA_RB1", "carry_share"].item() == 0.0
            assert df.loc[df["gsis_id"] == "AAA_RB2", "carry_share"].item() == pytest.approx(0.22 + 0.65)
            sat += 1
        else:
            played += 1
    assert 70 < sat < 130 and played > 70
    certain = roster.assign(play_prob=1.0)
    df, sits = ss.sit_uncertain(certain, np.random.default_rng(0))
    assert sits == [] and df is certain


def test_red_zone_run_tilt_only_inside_the_ten():
    inp = ss.SnapInputs("g", "AAA", "BBB", _players(), {"AAA": _params("AAA"), "BBB": _params("BBB")},
                        {"AAA": 0.6, "BBB": 0.6})
    g = ss._Game(inp, 0, record=False)
    g.poss, g.down, g.distance, g.quarter, g.clock = "away", 1, 10, 1, 800.0

    def pass_share(yardline: float) -> float:
        g.yardline, g.rng = yardline, np.random.default_rng(1)
        return np.mean([g._play_call() == "pass" for _ in range(4000)])

    assert pass_share(80) == pytest.approx(pass_share(89), abs=0.03)
    assert pass_share(96) < pass_share(85) - 0.05
