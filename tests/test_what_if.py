"""What-If simulator: the same game without one or more players (game_sim.what_if_*, state helpers)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.app import components as ui
from src.app import state
from src.models import game_sim as gs
from tests.test_features import LEAGUE, UPCOMING_WEEK
from tests.test_models import build_db, enrich

N = 6000


@pytest.fixture(scope="module")
def con(tmp_path_factory):
    c = build_db(enrich(LEAGUE), tmp_path_factory.mktemp("whatif") / "whatif.duckdb")
    yield c
    c.close()


@pytest.fixture(scope="module")
def game(con):
    gid = con.execute("SELECT game_id FROM schedules WHERE week = ? ORDER BY game_id LIMIT 1", [UPCOMING_WEEK]).fetchone()[0]
    base = gs.simulate_game(gid, con=con, seed=5, n_trials=500, depth={})
    pl = base.players[base.players["gsis_id"].isin(set(base.stats))]
    # the team with the deepest receiving room (WR1, WR2 and a TE1 all active)
    for team in pl["team"].unique():
        t = pl[pl["team"] == team]
        wrs = t[t["position"] == "WR"].sort_values("target_share", ascending=False)
        tes = t[t["position"] == "TE"].sort_values("target_share", ascending=False)
        if len(wrs) >= 2 and len(tes) >= 1:
            return {"gid": gid, "team": team, "wr1": wrs["gsis_id"].iloc[0], "wr2": wrs["gsis_id"].iloc[1],
                    "te1": tes["gsis_id"].iloc[0]}
    pytest.skip("fixture has no team with WR1, WR2 and TE1")


@pytest.fixture(scope="module")
def wr1_out(con, game):
    base, wi = gs.simulate_what_if(game["gid"], [game["wr1"]], con=con, depth={}, n_trials=N, seed=9)
    return base, wi, gs.what_if_impact(base, wi, [game["wr1"]])


def _team_sum(sim, team, stat):
    meta = sim.players.set_index("gsis_id")
    return float(sum(sim.stats[p][stat].mean() for p in sim.stats if meta.at[p, "team"] == team))


def test_wr1_out_projects_zero(wr1_out, game):
    base, wi, imp = wr1_out
    row = imp.set_index("gsis_id").loc[game["wr1"]]
    assert row["status"] == "OUT"
    assert row["wi_mean"] == 0.0 and row["wi_median"] == 0.0 and row["wi_rec"] == 0.0 and row["wi_td"] == 0.0
    assert row["target_share_wi"] == 0.0 and row["carry_share_wi"] == 0.0
    assert row["base_mean"] > 0 and row["delta_yds"] == pytest.approx(-row["base_mean"])
    assert game["wr1"] not in wi.stats                                  # he is not simulated at all
    meta = wi.players.set_index("gsis_id")
    assert not meta.at[game["wr1"], "active"] and meta.at[game["wr1"], "snap_share_ewm5"] == 0.0


def test_wr2_and_te1_absorb_the_volume_coherently(wr1_out, game):
    base, wi, imp = wr1_out
    r = imp.set_index("gsis_id")
    for pid in (game["wr2"], game["te1"]):
        assert r.at[pid, "target_share_wi"] > r.at[pid, "target_share_base"]
        assert wi.stats[pid]["targets"].mean() > base.stats[pid]["targets"].mean()
        assert r.at[pid, "delta_yds"] > 0 and r.at[pid, "delta_rec"] > 0
    # WR2 (same position group) gains more share than TE1
    gain = lambda pid: r.at[pid, "target_share_wi"] - r.at[pid, "target_share_base"]  # noqa: E731
    assert gain(game["wr2"]) > gain(game["te1"])


def test_team_totals_are_not_inflated(wr1_out, game):
    base, wi, imp = wr1_out
    t = game["team"]
    # same team volume: target shares still sum to the same, team targets unchanged (same seed)
    shares = lambda sim: sim.players.loc[(sim.players["team"] == t) & sim.players["active"].astype(bool), "target_share"].sum()  # noqa: E731
    assert shares(wi) == pytest.approx(shares(base), abs=1e-9)
    np.testing.assert_allclose(wi.teams[t]["targets"].mean(), base.teams[t]["targets"].mean(), rtol=1e-9)
    assert _team_sum(wi, t, "targets") == pytest.approx(_team_sum(base, t, "targets"), rel=0.01)
    # receiving yards follow the redistributed targets at each receiver's own efficiency: nothing is
    # created out of nothing (here WR1 is the least efficient receiver, so the team total may rise a bit)
    yb, yw = _team_sum(base, t, "reception_yds"), _team_sum(wi, t, "reception_yds")
    meta = base.players.set_index("gsis_id")
    ypt = {p: base.stats[p]["reception_yds"].mean() / base.stats[p]["targets"].mean()
           for p in base.stats if meta.at[p, "team"] == t and base.stats[p]["targets"].mean() > 0}
    expected = sum(wi.stats[p]["targets"].mean() * ypt[p] for p in wi.stats if p in ypt)
    assert yw == pytest.approx(expected, rel=0.03)
    assert yw <= _team_sum(wi, t, "targets") * max(ypt.values())
    assert abs(yw - yb) <= 0.12 * yb
    assert imp.loc[imp["team"] == t, "delta_rec"].sum() == pytest.approx(0.0, abs=0.15 * imp.loc[imp["team"] == t, "base_rec"].sum())
    # the game itself and the other team do not move
    other = [x for x in base.teams if x != t][0]
    np.testing.assert_array_equal(wi.teams[t]["points"], base.teams[t]["points"])
    # (team points share the random stream exactly; per-player draws shift a little once a player is gone)
    assert _team_sum(wi, other, "reception_yds") == pytest.approx(_team_sum(base, other, "reception_yds"), rel=0.02)


def test_impact_is_sorted_by_change_and_prices_lines(wr1_out, game):
    base, wi, _ = wr1_out
    lines = {game["wr2"]: {"stat": "reception_yds", "line": 40.5, "market_prob": 0.48, "book": "pinnacle"}}
    imp = gs.what_if_impact(base, wi, [game["wr1"]], lines)
    assert list(imp["delta_yds"].abs()) == sorted(imp["delta_yds"].abs(), reverse=True)
    assert set(imp["position"]) <= set(gs.WHAT_IF_POSITIONS)
    r = imp.set_index("gsis_id").loc[game["wr2"]]
    pw = (float((wi.stats[game["wr2"]]["reception_yds"] > 40.5).sum()) + 0.5) / (wi.n_trials + 1)
    assert r["p_over_wi"] == pytest.approx(pw) and r["p_over_wi"] > r["p_over_base"]
    assert r["fair_odds_wi"] == pytest.approx(gs.SimResult.fair_american(pw)) and r["market_prob"] == 0.48
    assert pd.isna(imp.set_index("gsis_id").loc[game["te1"], "line"])
    shown = ui.what_if_display(imp)
    assert shown.iloc[0]["Jugador"].endswith("· OUT") and "→ 0.0%" in shown.iloc[0]["Target share"]
    assert shown.set_index("Jugador")["Línea mercado"].str.contains("40.5").sum() == 1


def test_summary_reports_both_scenarios(wr1_out):
    base, wi, _ = wr1_out
    a, h = list(base.teams)[:2]
    s = gs.what_if_game_summary(base, wi, a, h)
    assert s["base"]["p_away"] + s["base"]["p_home"] == pytest.approx(1.0)
    assert set(s["delta"]) == set(s["base"]) and s["delta"]["total"] == pytest.approx(s["what_if"]["total"] - s["base"]["total"])


def test_what_if_depth_merges_with_the_sidebar_spec():
    spec = {"inactive": ["A"], "reactivate": ["B", "C"], "starting_qbs": {"KC": "Q2"}, "qb_efficiency": 0.85}
    d = gs.what_if_depth(spec, ["C", "Q2"])
    assert d["inactive"] == ["A", "C", "Q2"] and d["reactivate"] == ["B"] and d["starting_qbs"] == {}
    assert d["qb_efficiency"] == 0.85 and spec["inactive"] == ["A"]          # input untouched
    d = gs.what_if_depth({"inactive": ["Q3"]}, ["Q1"], {"KC": "Q3"})
    assert d["starting_qbs"] == {"KC": "Q3"} and "Q3" not in d["inactive"] and d["reactivate"] == ["Q3"]
    assert gs.what_if_depth(None, ["X"]) == {"inactive": ["X"], "reactivate": []}


def test_backup_qb_starts_even_if_listed_out():
    players = pd.DataFrame({
        "gsis_id": ["Q1", "Q2", "Q3", "W1"], "team": ["KC", "KC", "KC", "KC"], "position": ["QB", "QB", "QB", "WR"],
        "is_starting_qb": [True, False, False, False], "active": [True, False, False, True],
        "is_out": [False, True, False, False], "depth_rank": [1, 2, 3, np.nan], "snap_share_ewm5": [0.98, 0.0, 0.0, 0.8],
        "prior_games": [40, 3, 0, 30]})
    assert gs.what_if_backup_qbs(players, ["Q1"]) == {"KC": "Q2"}          # next on the depth chart, though out
    assert gs.what_if_backup_qbs(players, ["Q1", "Q2"]) == {"KC": "Q3"}
    assert gs.what_if_backup_qbs(players, ["W1"]) == {}


def test_main_lines_pick_the_most_quoted_line_and_devig():
    rows = []
    for book, line, over, under in (("pinnacle", 52.5, -110, -110), ("draftkings", 52.5, -115, -105),
                                    ("fanduel", 53.5, -110, -110)):
        for side, price in (("Over", over), ("Under", under)):
            rows.append({"game_id": "G", "is_player_prop": True, "base_market": "player_reception_yds",
                         "market_key": "player_reception_yds", "bookmaker_key": book, "outcome_point": line,
                         "outcome_name": side, "price_american": price, "gsis_id": "W1"})
    rows.append({**rows[0], "market_key": "player_reception_yds_alternate", "outcome_point": 70.5, "bookmaker_key": "x"})
    lines = state.game_main_lines(pd.DataFrame(rows), "G")
    r = lines.iloc[0]
    assert (r["gsis_id"], r["stat"], r["line"], r["book"]) == ("W1", "reception_yds", 52.5, "pinnacle")
    assert r["market_prob"] == pytest.approx(0.5)
    players = pd.DataFrame({"gsis_id": ["W1"], "position": ["WR"]})
    assert state.what_if_lines(lines, players) == {"W1": {"stat": "reception_yds", "line": 52.5, "market_prob": 0.5,
                                                          "book": "pinnacle"}}
    assert state.what_if_lines(lines, players.assign(position="QB")) == {}     # QB headline market is pass yards
    assert state.game_main_lines(pd.DataFrame(), "G").empty
