"""Roster validation, Circa reference, Draftea minimum price and the Auto-Screener."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.app import state
from src.evaluation import devig as dv
from src.features import player_usage as pu
from src.models import ev_calculator as evc
from tests.test_app import app_env, con, env, no_network  # noqa: F401 - fixtures


# ---------------------------------------------------------------------------- min price
def test_min_acceptable_american_keeps_three_points_of_edge():
    am = evc.min_acceptable_american(np.array([0.55, 0.40, 0.02, 0.53]))
    assert am[0] == -108 and am[1] == 171 and np.isnan(am[2]) and am[3] == 100
    for p, a in ((0.55, am[0]), (0.40, am[1])):
        assert p - 1 / float(dv.american_to_decimal(a)) >= 0.03 - 1e-9


# ---------------------------------------------------------------------------- roster
def _players() -> pd.DataFrame:
    return pd.DataFrame({"gsis_id": ["qb1", "qb2", "wr1", "wr_out", "nyg_wr"],
                         "team": ["DAL", "DAL", "DAL", "DAL", "NYG"],
                         "position": ["QB", "QB", "WR", "WR", "WR"],
                         "active": [True, False, True, False, True],
                         "is_starting_qb": [True, False, False, False, False]})


def test_roster_check_reasons():
    roster = evc.game_roster(_players(), "DAL", "WAS")
    assert evc.roster_check("qb1", roster, "DAL", "WAS") is None
    assert evc.roster_check("wr1", roster, "DAL", "WAS") is None
    assert evc.roster_check("qb2", roster, "DAL", "WAS") == "backup_qb"
    assert evc.roster_check("wr_out", roster, "DAL", "WAS") == "inactive"
    assert evc.roster_check("nyg_wr", roster, "DAL", "WAS") == "wrong_team"
    assert evc.roster_check("ghost", roster, "DAL", "WAS") == "not_in_game_roster"
    assert evc.roster_check(None, evc.game_roster(None, "DAL", "WAS"), "DAL", "WAS") == "not_in_game_roster"
    assert roster["valid"].tolist() == [True, False, True, False, False]


def test_price_markets_rejects_props_off_the_game_roster(con, env, monkeypatch):
    base, diag = state.price_markets(con, n_trials=1000, include_started=True)
    props = base["market_key"].str.startswith("player_")
    assert props.any() and base.loc[props, "roster_valid"].all() and diag["roster_rejected"] == {}
    assert {"outcome_name", "circa_american", "circa_line", "circa_fair_prob"} <= set(base.columns)
    real = evc.game_roster
    monkeypatch.setattr(evc, "game_roster", lambda players, home, away: real(None, home, away))
    out, diag = state.price_markets(con, n_trials=1000, include_started=True)
    assert not out["market_key"].str.startswith("player_").any()
    assert diag["roster_rejected"]["not_in_game_roster"] > 0
    assert len(out) == int((~props).sum())                     # game markets untouched


def test_backup_qb_from_real_sim_is_rejected(con, env):
    sim, _ = state.simulate_for_game(con, env["game_id"], 500, 1)
    roster = evc.game_roster(sim.players, env["home"], env["away"])
    starters = roster[roster["is_starting_qb"]].index.tolist()
    assert starters and all(evc.roster_check(q, roster, env["home"], env["away"]) is None for q in starters)
    players = sim.players.copy()
    players.loc[players["gsis_id"] == starters[0], "is_starting_qb"] = False
    r2 = evc.game_roster(players, env["home"], env["away"])
    assert evc.roster_check(starters[0], r2, env["home"], env["away"]) == "backup_qb"


def test_validate_game_rosters_drops_cross_team_rows():
    sched = pd.DataFrame({"game_id": ["g1", "g1"], "team": ["DAL", "WAS"]})
    panel = pd.DataFrame({"game_id": ["g1", "g1", "g1", "g1"], "team": ["DAL", "WAS", "NYG", "DAL"],
                          "gsis_id": ["a", "b", "c", "d"], "is_out": [False, False, False, True],
                          "roster_status": ["ACT", None, "ACT", "RES"]})
    out = pu.validate_game_rosters(panel, sched).set_index("gsis_id")
    assert list(out.index) == ["a", "b", "d"]
    assert out["roster_valid"].tolist() == [True, True, False]


def test_export_roster_validation_only_touches_unplayed_games():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "export_deploy_db", Path(__file__).resolve().parents[1] / "scripts" / "export_deploy_db.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    c = duckdb.connect(":memory:")
    c.execute("""CREATE TABLE schedules AS SELECT * FROM (VALUES ('past', 'DAL', 'WAS', 20),
                 ('next', 'DAL', 'WAS', NULL)) t(game_id, home_team, away_team, home_score)""")
    c.execute("""CREATE TABLE player_features AS SELECT * FROM (VALUES
        ('past', 'NYG', 'p1', NULL), ('next', 'DAL', 'p2', 'ACT'), ('next', 'NYG', 'p3', 'ACT'),
        ('next', 'WAS', 'p4', 'TRD'), ('gone_game', 'DAL', 'p5', 'ACT'))
        t(game_id, team, gsis_id, roster_status)""")
    assert mod.validate_player_rosters(c) == 3
    assert sorted(r[0] for r in c.execute("SELECT gsis_id FROM player_features").fetchall()) == ["p1", "p2"]


# ---------------------------------------------------------------------------- Circa
def _odds() -> pd.DataFrame:
    rows = []
    for book, over, under, point in (("circasports", -115, -105, 46.5), ("draftkings", -110, -110, 45.5)):
        for name, price in (("Over", over), ("Under", under)):
            rows.append({"event_id": "e1", "bookmaker_key": book, "market_key": "totals", "outcome_name": name,
                         "outcome_description": None, "outcome_point": point, "price_american": price,
                         "home_team": "Washington Commanders", "away_team": "Dallas Cowboys"})
    for name, price in (("Over", 120), ("Under", -150)):
        rows.append({"event_id": "e1", "bookmaker_key": "circasports", "market_key": "player_receptions",
                     "outcome_name": name, "outcome_description": "CeeDee Lamb", "outcome_point": 6.5,
                     "price_american": price, "home_team": "Washington Commanders", "away_team": "Dallas Cowboys"})
    return pd.DataFrame(rows)


def test_circa_quotes_are_devigged_and_matched_exact_or_nearest():
    odds = _odds()
    cq = evc.circa_quotes(odds)
    assert len(cq) == 4 and np.isclose(cq.loc[cq["base_market"] == "totals", "circa_fair_prob"].sum(), 1.0)
    keys = dv.add_group_keys(odds)
    priced = keys[keys["bookmaker_key"] == "draftkings"].rename(columns={"outcome_point": "line"})[
        ["event_id", "market_key", "outcome_name", "outcome_description", "line", "selection_key"]]
    alt = pd.DataFrame([{"event_id": "e1", "market_key": "player_receptions_alternate", "outcome_name": "Over",
                         "outcome_description": "CeeDee Lamb", "line": 7.5, "selection_key": "nope"}])
    out = evc.attach_circa(pd.concat([priced, alt], ignore_index=True), cq)
    assert out["circa_line"].tolist() == [46.5, 46.5, 6.5]
    assert out["circa_american"].tolist() == [-115, -105, 120]
    assert evc.attach_circa(priced, evc.circa_quotes(odds[odds["bookmaker_key"] != "circasports"]))[
        "circa_american"].isna().all()


def test_circa_alignment_direction():
    A, R = evc.ALIGNED_LABEL, evc.REVIEW_LABEL
    assert evc.circa_alignment(0.56, 45.5, 46.5, 0.52, "totals", "Over") == A     # Circa total moved up
    assert evc.circa_alignment(0.56, 45.5, 46.5, 0.48, "totals", "Under") == R
    assert evc.circa_alignment(0.56, 3.5, 2.5, 0.50, "spreads", "Dallas Cowboys") == A
    assert evc.circa_alignment(0.56, 6.5, 6.5, 0.53, "player_receptions", "Over") == A
    assert evc.circa_alignment(0.50, 6.5, 6.5, 0.53, "player_receptions", "Over") == R
    assert evc.circa_alignment(0.40, None, None, 0.35, "player_anytime_td", "Yes") == A
    assert evc.circa_alignment(0.40, None, None, np.nan, "h2h", "Dallas Cowboys") is None


# ---------------------------------------------------------------------------- screener
def _ev() -> pd.DataFrame:
    base = {"game": "DAL @ WAS", "commence_time_utc": pd.Timestamp("2026-12-06 18:00"), "event_id": "e1",
            "is_alternate": False, "model_american": -120.0, "circa_line": 6.5, "circa_american": -110.0,
            "circa_fair_prob": 0.50, "outcome_description": None}
    rows = [
        dict(market_key="player_receptions", market_category="player_receiving", selection="CeeDee Lamb",
             outcome_name="Over", side="Over", line=6.5, edge_pct=6.0, n_books=5, hist_games=30, roster_valid=True,
             model_prob=0.56),
        dict(market_key="player_receptions", market_category="player_receiving", selection="Backup Guy",
             outcome_name="Over", side="Over", line=2.5, edge_pct=6.0, n_books=5, hist_games=4, roster_valid=True,
             model_prob=0.56),                                                   # thin history
        dict(market_key="player_pass_yds", market_category="player_passing", selection="QB2",
             outcome_name="Over", side="Over", line=180.5, edge_pct=7.0, n_books=5, hist_games=40,
             roster_valid=False, model_prob=0.57),                               # roster fail
        dict(market_key="totals", market_category="total", selection="DAL @ WAS", outcome_name="Over", side="Over",
             line=45.5, edge_pct=4.0, n_books=5, hist_games=np.nan, roster_valid=None, model_prob=0.54),  # < 6 books
        dict(market_key="spreads", market_category="spread", selection="DAL", outcome_name="Dallas Cowboys",
             side="", line=3.5, edge_pct=3.5, n_books=7, hist_games=np.nan, roster_valid=None, model_prob=0.535,
             circa_line=2.5),
        dict(market_key="player_rush_yds", market_category="player_rushing", selection="RB1", outcome_name="Under",
             side="Under", line=60.5, edge_pct=16.0, n_books=6, hist_games=20, roster_valid=True, model_prob=0.66),
        dict(market_key="player_receptions", market_category="player_receiving", selection="No Circa",
             outcome_name="Under", side="Under", line=4.5, edge_pct=5.0, n_books=6, hist_games=20,
             roster_valid=True, model_prob=0.55, circa_american=np.nan),
    ]
    return pd.DataFrame([{**base, **r} for r in rows])


def test_screen_applies_every_rule_and_sorts_by_edge():
    picked = evc.screen(_ev())
    assert picked["selection"].tolist() == ["CeeDee Lamb", "DAL"]
    t = evc.format_screener(picked)
    assert list(t.columns) == evc.SCREENER_COLUMNS
    assert t.loc[0, "Jugada"] == "CeeDee Lamb — Recepciones: Más de 6.5"
    assert t.loc[0, "Momio Mínimo Aceptable en Draftea"] == "-112"           # 1 / (0.56 - 0.03)
    assert t.loc[0, "Línea & Momio Circa"].startswith("6.5 @ -110")
    assert t.loc[1, "Jugada"] == "DAL +3.5" and t.loc[1, "Señal Circa"] == evc.ALIGNED_LABEL
    assert t.loc[0, "Partido & Hora"].startswith("DAL @ WAS · Dom 06 Dic 12:00")   # CDMX = UTC-6
    assert evc.format_screener(evc.screen(_ev().iloc[0:0])).empty


@pytest.mark.parametrize("rule, expect", [(evc.ScreenerRules(min_hist_games=0), 3),
                                          (evc.ScreenerRules(require_circa=False), 3)])
def test_screener_rules_are_configurable(rule, expect):
    assert len(evc.screen(_ev(), rule)) == expect


def test_app_renders_auto_screener_without_live_calls(env, no_network):  # noqa: F811
    from tests.test_app import _run_app
    at = _run_app()
    at.toggle(key="scan_started").set_value(True).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Auto-Screener" in m.value for m in at.markdown)
    assert any("Ninguna jugada" in i.value for i in at.info)          # fixture odds have no Circa quote
    assert at.session_state["live_injuries_checked"] and no_network == []


# ---------------------------------------------------------------------------- market shrinkage
def _shrink_rows() -> pd.DataFrame:
    base = {"market_key": "player_receptions", "line": 5.5, "circa_line": 5.5, "model_p_push": 0.0,
            "model_american": -150.0}
    rows = [
        dict(selection="liquid extreme", model_prob=0.70, fair_prob=0.52, circa_fair_prob=0.50, n_books=8),
        dict(selection="thin market", model_prob=0.70, fair_prob=0.52, circa_fair_prob=0.50, n_books=5),
        dict(selection="small edge", model_prob=0.58, fair_prob=0.52, circa_fair_prob=0.50, n_books=9),
        dict(selection="huge edge", model_prob=0.85, fair_prob=0.52, circa_fair_prob=0.50, n_books=9),
        dict(selection="circa other line", model_prob=0.70, fair_prob=0.52, circa_fair_prob=0.40, n_books=9,
             circa_line=6.5),
    ]
    df = pd.DataFrame([{**base, **r} for r in rows])
    df["model_p_win"] = df["model_prob"]
    return df


def test_market_shrinkage_pulls_liquid_extreme_edges_toward_circa():
    out = evc.market_shrinkage(_shrink_rows()).set_index("selection")
    r = out.loc["liquid extreme"]
    assert r["market_shrunk"] and r["raw_model_prob"] == pytest.approx(0.70)
    assert r["model_prob"] == pytest.approx(0.55 * 0.50 + 0.45 * 0.70)        # anchored on Circa no-vig
    assert r["model_p_win"] == pytest.approx(r["model_prob"])
    assert r["model_american"] == pytest.approx(dv.decimal_to_american(1 / r["model_prob"]))
    raw_edge = dv.edge_pct(0.70, 0.52)
    assert dv.edge_pct(r["model_prob"], 0.52) < raw_edge                       # edge recomputed smaller
    assert pd.isna(r["calibration_flag"])                                         # 9 pp after shrink
    assert not out.loc["thin market", "market_shrunk"]                           # < 7 books
    assert out.loc["thin market", "model_prob"] == pytest.approx(0.70)
    assert not out.loc["small edge", "market_shrunk"]                            # 8 pp < 10 pp trigger
    h = out.loc["huge edge"]
    assert h["market_shrunk"] and h["model_prob"] == pytest.approx(0.55 * 0.50 + 0.45 * 0.85)
    assert h["calibration_flag"] == evc.DEVIATION_LABEL                          # still 15.75 pp > 12
    c = out.loc["circa other line"]                                              # Circa at 6.5: use fair_prob
    assert c["model_prob"] == pytest.approx(0.55 * 0.52 + 0.45 * 0.70)


def test_market_shrinkage_treats_both_sides_alike():
    df = _shrink_rows().iloc[[0]].copy()
    under = df.assign(selection="under", model_prob=0.30, model_p_win=0.30, fair_prob=0.48, circa_fair_prob=0.50)
    out = evc.market_shrinkage(pd.concat([df, under], ignore_index=True))
    assert out["market_shrunk"].all()
    assert out["model_prob"].sum() == pytest.approx(1.0)


def test_screener_shows_deviation_flag():
    ev = _ev().iloc[[0]].copy()
    ev["calibration_flag"] = evc.DEVIATION_LABEL
    t = evc.format_screener(evc.screen(ev))
    assert t.loc[0, "Alerta"] == evc.DEVIATION_LABEL
    assert evc.format_screener(evc.screen(_ev())).loc[0, "Alerta"] == ""
