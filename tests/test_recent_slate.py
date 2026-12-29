import numpy as np
import pandas as pd
import pytest

from src.evaluation import recent_slate as rs
from src.models import snap_sim as ss


def _players():
    rows = [("q1", "QB", True, 0.0, 0.10), ("q2", "QB", False, 0.0, 0.0),
            ("r1", "RB", False, 0.10, 0.45), ("r2", "RB", False, 0.05, 0.25), ("r3", "FB", False, 0.01, 0.02),
            ("w1", "WR", False, 0.20, 0.0), ("w2", "WR", False, 0.28, 0.0), ("w3", "WR", False, 0.08, 0.0),
            ("t1", "TE", False, 0.15, 0.0), ("t2", "TE", False, 0.05, 0.0)]
    df = pd.DataFrame(rows, columns=["gsis_id", "position", "is_starting_qb", "target_share_own", "carry_share_own"])
    df["team"], df["active"] = "DET", True
    out = df.copy().assign(gsis_id=lambda d: "x" + d["gsis_id"], active=lambda d: d["gsis_id"] != "xw2")
    return pd.concat([df, out.assign(team="NYG")], ignore_index=True)


def test_player_roles_rank_by_pre_game_share_within_team():
    r = rs.player_roles(_players())
    assert r["q1"] == "QB" and r["q2"] == "QB2"
    assert (r["r1"], r["r2"], r["r3"]) == ("RB1", "RB2", "RB3+")
    assert (r["w2"], r["w1"], r["w3"]) == ("WR1", "WR2", "WR3+")       # by target share, not by listing order
    assert (r["t1"], r["t2"]) == ("TE1", "TE2+")
    assert "xw2" not in r and (r["xw1"], r["xw3"]) == ("WR1", "WR2")   # inactive players are skipped


def test_game_row_and_metrics():
    rng = np.random.default_rng(0)
    home, away = rng.normal(27, 9, 4000).round(), rng.normal(20, 9, 4000).round()
    g = rs.game_row("montecarlo", home, away, 17, 10)
    assert 0.65 < g["p_home"] < 0.80 and g["home_won"] == 1.0
    assert g["brier"] == pytest.approx((g["p_home"] - 1) ** 2)
    assert g["total_mean"] == pytest.approx(home.mean() + away.mean())
    games = pd.DataFrame([{**g, "home_score": 17.0, "away_score": 10.0},
                          {**rs.game_row("montecarlo", home, away, 10, 24), "home_score": 10.0, "away_score": 24.0}])
    m = rs.game_metrics(games).iloc[0]
    assert m["n"] == 2 and m["acierto_ganador"] == 50.0
    assert m["mae_total"] == pytest.approx(np.mean([abs(g["total_mean"] - 27), abs(g["total_mean"] - 34)]))
    assert m["mae_margin"] == pytest.approx(np.mean([abs(g["margin_mean"] - 7), abs(g["margin_mean"] + 14)]))


def test_win_prob_splits_ties():
    assert rs.win_prob(np.array([10, 20, 14]), np.array([10, 10, 21])) == pytest.approx(0.5)


def test_interval_hit():
    lo, hi, inside = rs.interval_hit(np.arange(101), 50)
    assert (lo, hi, inside) == (10.0, 90.0, True)
    assert rs.interval_hit(np.arange(101), 95)[2] is False


def test_snap_player_samples_maps_box_fields_to_markets():
    row = dict.fromkeys(ss.BOX_FIELDS, 0)
    a = {**row, "car": 12, "rush_yds": 60, "rush_td": 1, "rec": 2, "rec_yds": 15}
    b = {**row, "car": 8, "rush_yds": 30}
    box1 = {"away": {"r1": [a[f] for f in ss.BOX_FIELDS]}, "home": {}}
    box2 = {"away": {"r1": [b[f] for f in ss.BOX_FIELDS]}, "home": {"q1": [3 if f == "pass_td" else 0 for f in ss.BOX_FIELDS]}}
    s = rs.snap_player_samples([box1, box2])
    assert s["r1"]["rush_attempts"].tolist() == [12, 8] and s["r1"]["rush_yds"].tolist() == [60, 30]
    assert s["r1"]["anytime_td"].tolist() == [1, 0] and s["r1"]["reception_yds"].tolist() == [15, 0]
    assert s["q1"]["pass_tds"].tolist() == [0, 3]      # not in the first game's box: zeros


def test_largest_errors_ranks_by_absolute_bias_pp():
    rows = pd.DataFrame({"stat": ["rush_yds"] * 30 + ["receptions"] * 30, "role2": ["RB2"] * 30 + ["WR1"] * 30,
                         "sim_mean": [30.0] * 30 + [5.0] * 30, "actual": [20.0] * 30 + [5.0] * 30,
                         "pit": [0.2] * 30 + [0.5] * 30, "crps": [8.0] * 30 + [1.5] * 30})
    t = rs.largest_errors(rows)
    assert t.iloc[0]["role2"] == "RB2" and t.iloc[0]["bias_pct"] == pytest.approx(50.0)
    assert t.iloc[0]["bias_pp"] == pytest.approx(30.0)
