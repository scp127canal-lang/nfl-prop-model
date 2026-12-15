"""Scoreboard projection: most likely final scores from the simulated team points."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.models import game_sim as gs


def test_top5_sorted_by_frequency_and_win_probs_sum_to_one():
    rng = np.random.default_rng(7)
    away = rng.choice([10, 13, 17, 20, 24, 27], size=10_000, p=[.1, .15, .25, .2, .2, .1])
    home = rng.choice([14, 17, 20, 21, 24, 28, 31], size=10_000, p=[.1, .15, .2, .15, .2, .1, .1])
    b = gs.scoreboard_projection(away.astype(float) + 0.3, home.astype(float) - 0.2)   # rounded to whole points
    top = b["top_scores"]
    assert len(top) == 5
    probs = [s["prob"] for s in top]
    assert probs == sorted(probs, reverse=True)
    # matches a direct count of exact scores, and they are the 5 most frequent
    counts = pd.Series(list(zip(away, home))).value_counts() / 10_000
    assert probs == pytest.approx(list(counts.iloc[:5]))
    assert all(isinstance(s["away"], int) and isinstance(s["home"], int) for s in top)
    assert all(counts[(s["away"], s["home"])] == pytest.approx(s["prob"]) for s in top)
    assert b["p_away"] + b["p_home"] + b["p_tie"] == pytest.approx(1.0)
    assert b["p_home"] == pytest.approx(float((home > away).mean()))
    assert b["away_mean"] == pytest.approx(away.mean()) and b["home_median"] == np.median(home)
    # fair odds are the no-vig American price of each score's frequency
    p = top[0]["prob"]
    assert top[0]["fair_american"] == pytest.approx(100 * (1 - p) / p)


def test_frequency_ties_are_deterministic_and_few_scores():
    b = gs.scoreboard_projection(np.array([20, 17, 20, 17]), np.array([24, 21, 24, 21]))
    assert [(s["away"], s["home"]) for s in b["top_scores"]] == [(20, 24), (17, 21)]   # tie -> higher total first
    assert b["p_home"] == 1.0 and b["p_away"] == 0.0 and b["p_tie"] == 0.0
    one = gs.scoreboard_projection(np.array([10, 10]), np.array([10, 10]))
    assert one["p_tie"] == 1.0 and np.isnan(one["top_scores"][0]["fair_american"])
    with pytest.raises(ValueError):
        gs.scoreboard_projection(np.array([1, 2]), np.array([1]))


def test_simresult_scoreboard_uses_simulated_points():
    params = {t: SimpleNamespace(pred_points=pts, sd_points=10.0) for t, pts in (("AWY", 20.5), ("HOM", 24.5))}
    tds, fgs, pts = gs.simulate_points(params, 10_000, np.random.default_rng(1))
    res = gs.SimResult(game_id="g", n_trials=10_000, players=pd.DataFrame(), stats={}, teams={
        t: {"points": pts[t]} for t in pts})
    b = res.scoreboard("AWY", "HOM")
    assert b["n_trials"] == 10_000 and len(b["top_scores"]) == 5
    assert b["home_mean"] == pytest.approx(24.5, abs=0.5) and b["away_mean"] == pytest.approx(20.5, abs=0.5)
    assert b["p_home"] > b["p_away"]
    assert sum(s["prob"] for s in b["top_scores"]) < 1
