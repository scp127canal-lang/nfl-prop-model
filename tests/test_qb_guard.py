"""No team ever plays without a QB (game_sim.emergency_qb, snap_sim.ensure_snap_qbs) + name / team keys."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ingestion import live_injuries as li
from src.models import game_sim as gs
from src.models import snap_sim as ss
from tests.test_features import LEAGUE, UPCOMING_WEEK
from tests.test_models import build_db, enrich


@pytest.mark.parametrize("a,b", [("Michael Penix Jr.", "Michael Penix"), ("Brian Robinson Jr.", "Brian Robinson"),
                                 ("Kyle Pitts Sr.", "Kyle Pitts"), ("Marvin Harrison Jr", "marvin harrison"),
                                 ("Michael Pittman II", "Michael Pittman"), ("Odell Beckham III", "Odell Beckham"),
                                 ("Ja'Marr Chase", "JaMarr Chase"), ("D.K. Metcalf", "DK Metcalf"),
                                 ("Amon-Ra St. Brown", "Amon Ra St Brown"), ("  Bijan   Robinson ", "Bijan Robinson"),
                                 ("Kenneth Walker IV", "Kenneth Walker")])
def test_player_names_match_across_feeds(a, b):
    assert li.normalize_player_name(a) == li.normalize_player_name(b) != ""


def test_team_abbreviations_match():
    pairs = {"ATL": "ATL", "WSH": "WAS", "WAS": "WAS", "LAR": "LA", "LA": "LA", "JAC": "JAX", "JAX": "JAX",
             "Atlanta Falcons": "ATL", "Washington Commanders": "WAS"}
    assert {k: li.normalize_team(k) for k in pairs} == pairs


def _players():
    base = {"team": "ATL", "position": "QB", "target_share": 0.0, "carry_share": 0.05, "target_share_if_active": 0.0,
            "carry_share_if_active": 0.05, "catch_rate": 0.0, "ypr": 0.0, "ypc": 4.0, "int_rate": 0.02,
            "is_starting_qb": False, "active": False, "is_out": True, "snap_share_ewm5": 0.0, "prior_games": 10,
            "qual_games": 5, "depth_rank": np.nan, "days_since_last_game": 30.0, "injury_status": None,
            "roster_only": False}
    rows = [{**base, "gsis_id": "PENIX", "player_name": "Michael Penix", "injury_status": "IR", "days_since_last_game": 28.0,
             "snap_share_ewm5": 0.68},
            {**base, "gsis_id": "JONES", "player_name": "Daniel Jones", "days_since_last_game": 7.0, "snap_share_ewm5": 0.97},
            {**base, "gsis_id": "DALTON", "player_name": "Andy Dalton", "days_since_last_game": 14.0, "snap_share_ewm5": 0.8},
            {**base, "gsis_id": "OTHER", "team": "NO", "player_name": "NO QB", "ypc": 5.0, "int_rate": 0.03,
             "active": True, "is_out": False, "is_starting_qb": True}]
    return pd.DataFrame(rows)


def test_emergency_qb_prefers_the_official_roster():
    df, qb, src = gs.emergency_qb(_players(), "ATL", ["Michael Penix Jr.", "Andy Dalton"])
    assert qb == "PENIX" or qb == "DALTON"                       # both listed: depth order decides
    df, qb, src = gs.emergency_qb(_players(), "ATL", ["Andy Dalton"])
    assert qb == "DALTON" and src == "roster ESPN"
    df, qb, src = gs.emergency_qb(_players(), "ATL", ["Michael Penix Jr."])   # suffix-insensitive match
    assert qb == "PENIX"


def test_emergency_qb_injects_an_active_roster_qb_without_history():
    df, qb, src = gs.emergency_qb(_players(), "ATL", ["Kirk Cousins"])
    row = df.set_index("gsis_id").loc[qb]
    assert qb == "EMERGENCY_QB_ATL" and row["player_name"] == "Kirk Cousins" and row["team"] == "ATL"
    assert "promedio" in src and row["qual_games"] == 0 and row["carry_share"] == 0.0
    assert row["ypc"] == pytest.approx(_players()["ypc"].median()) and len(df) == len(_players()) + 1
    assert list(df.index[:4]) == [0, 1, 2, 3]                    # existing row labels untouched


def test_emergency_qb_falls_back_to_the_most_recent_qb():
    df, qb, src = gs.emergency_qb(_players(), "ATL")
    assert qb == "JONES" and src == "QB más reciente del equipo"
    df, qb, _ = gs.emergency_qb(_players(), "ATL", avoid={"JONES"})
    assert qb == "DALTON"                                        # explicitly inactive: only as a last resort
    only_ir = _players().query("gsis_id in ['PENIX', 'OTHER']")
    assert gs.emergency_qb(only_ir, "ATL")[1] == "PENIX"         # better an IR name than nobody
    df, qb, src = gs.emergency_qb(_players(), "KC")              # no QB rows at all for the team
    assert qb == "EMERGENCY_QB_KC" and df.set_index("gsis_id").at[qb, "team"] == "KC"


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    con = build_db(enrich(LEAGUE), tmp_path_factory.mktemp("qb") / "qb.duckdb")
    gid = con.execute("SELECT game_id FROM schedules WHERE week = ? AND 'CHI' IN (home_team, away_team)",
                      [UPCOMING_WEEK]).fetchone()[0]
    yield con, gid
    con.close()


def _passes(con, gid, spec, sim):
    prep = gs.prepare_game(gid, con=con, depth=spec)
    away, home = con.execute("SELECT away_team, home_team FROM schedules WHERE game_id = ?", [gid]).fetchone()
    g = ss.simulate_snap_by_snap(ss.snap_inputs(prep, away, home, sim), seed=3, scenario="random")
    side = "away" if away == "CHI" else "home"
    fr = g.frame()
    return fr[(fr["possession"] == side) & fr["play_type"].str.startswith("pass")]


def test_team_whose_only_qb_is_filtered_out_still_has_a_starter(db):
    con, gid = db
    spec = {"inactive": ["CHI_QB"], "reactivate": [], "live_qbs": {"CHI": ["Backup Signee Jr."]}}
    sim = gs.simulate_game(gid, con=con, seed=1, n_trials=2000, depth=spec)
    qb = sim.adjustments["CHI"]["starting_qb"]
    meta = sim.players.set_index("gsis_id")
    assert qb == "EMERGENCY_QB_CHI" and meta.at[qb, "player_name"] == "Backup Signee Jr."
    assert meta.at[qb, "active"] and meta.at[qb, "is_starting_qb"] and "CHI_QB" not in sim.stats
    assert sim.adjustments["CHI"]["emergency_qb"].startswith("roster ESPN")
    assert sim.stats[qb]["pass_yds"].mean() > 100 and sim.stats[qb]["pass_attempts"].mean() > 15
    team = sim.players[(sim.players["team"] == "CHI") & sim.players["active"].astype(bool)]
    assert (team["position"] == "QB").sum() == 1
    passes = _passes(con, gid, spec, sim)
    assert len(passes) > 10 and set(passes["passer_name"].dropna()) == {"Signee"}   # short name, as in the replay
    assert passes["passer_name"].notna().all()


def test_without_live_data_the_most_recent_qb_is_kept(db):
    con, gid = db
    spec = {"inactive": ["CHI_QB"], "reactivate": []}
    sim = gs.simulate_game(gid, con=con, seed=1, n_trials=2000, depth=spec)
    assert sim.adjustments["CHI"]["starting_qb"] == "CHI_QB"     # the only QB the team ever had
    assert sim.adjustments["CHI"]["emergency_qb"] == "QB más reciente del equipo"
    assert sim.stats["CHI_QB"]["pass_yds"].mean() > 100
    base = gs.simulate_game(gid, con=con, seed=1, n_trials=2000, depth={})
    assert "emergency_qb" not in base.adjustments["CHI"]          # a normal game never triggers it
    assert len(gs.depth_overrides(base.players, live_qbs={"CHI": ["X"], "ZZZ": ["Y"]})["CHI"]["live_qbs"]) == 1


def test_snap_inputs_never_leave_a_team_without_a_passer():
    players = pd.DataFrame({"gsis_id": ["W1", "Q2", "W2"], "player_name": ["A", "B", "C"], "team": ["ATL", "NO", "NO"],
                            "position": ["WR", "QB", "WR"], "target_share": [0.5, 0.0, 0.5], "carry_share": [0, 0.1, 0],
                            "catch_rate": [0.6, 0, 0.6], "ypr": [11.0, 0, 11.0], "ypc": [0, 5.0, 0],
                            "int_rate": [0, 0.025, 0], "is_starting_qb": [False, False, False]})
    out = ss.ensure_snap_qbs(players, ("NO", "ATL"))
    starters = out[out["is_starting_qb"].astype(bool)].set_index("team")["gsis_id"]
    assert starters.to_dict() == {"NO": "Q2", "ATL": "EMERGENCY_QB_ATL"}
    assert out.set_index("gsis_id").at["EMERGENCY_QB_ATL", "int_rate"] == pytest.approx(0.025)
