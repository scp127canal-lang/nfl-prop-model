"""Official active rosters (ESPN) -> player pool for upcoming games (live_injuries, player_usage, game_sim)."""

from __future__ import annotations

import httpx
import numpy as np
import pandas as pd
import pytest

from src.app import state
from src.features import player_usage as pu
from src.ingestion import live_injuries as li
from src.models import game_sim as gs
from tests.test_features import LEAGUE, UPCOMING_WEEK
from tests.test_models import build_db, enrich


def _athlete(i, name, pos, injury=None):
    a = {"id": str(i), "fullName": name, "position": {"abbreviation": pos}, "status": {"name": "Active"}}
    if injury:
        a["injuries"] = [{"status": injury}]
    return a


# today's Falcons, as ESPN lists them (Herbert deliberately left out for the exclusion case)
ATL_ROSTER = {"team": {"abbreviation": "ATL", "displayName": "Atlanta Falcons"}, "athletes": [
    {"position": "offense", "items": [
        _athlete(1, "Brian Robinson Jr.", "RB"), _athlete(2, "Jam Miller", "RB"), _athlete(3, "Andy Dalton", "QB"),
        _athlete(4, "Bijan Robinson", "RB", injury="Out"), _athlete(5, "Kyle Pitts Sr.", "TE"),
        _athlete(6, "Big Lineman", "OT")]},
    {"position": "defense", "items": [_athlete(7, "Some Linebacker", "LB")]},
    {"position": "injuredReserveOrOut", "items": [_athlete(8, "Michael Penix Jr.", "QB", injury="Injured Reserve")]},
    {"position": "practiceSquad", "items": [_athlete(9, "Daniel Jones", "QB")]}]}
TEAMS = {"sports": [{"leagues": [{"teams": [{"team": {"id": "1", "abbreviation": "ATL"}},
                                             {"team": {"id": "25", "abbreviation": "SF"}},
                                             {"team": {"id": "28", "abbreviation": "WSH"}}]}]}]}


def _client(fail=("25",)):
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/teams"):
            return httpx.Response(200, json=TEAMS)
        tid = req.url.path.split("/teams/")[1].split("/")[0]
        if tid in fail:
            return httpx.Response(503)
        if tid == "1":
            return httpx.Response(200, json=ATL_ROSTER)
        return httpx.Response(200, json={"team": {"abbreviation": "WSH"}, "athletes": [
            {"position": "offense", "items": [_athlete(20, "Terry McLaurin", "WR")]}]})
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_parse_espn_roster_keeps_skill_players_with_their_status():
    d = li.parse_espn_roster(ATL_ROSTER)
    st_ = dict(zip(d["player_name"], d["roster_status"]))
    assert st_ == {"Brian Robinson Jr.": "ACT", "Jam Miller": "ACT", "Andy Dalton": "ACT",
                   "Bijan Robinson": "INA", "Kyle Pitts Sr.": "ACT", "Michael Penix Jr.": "RES", "Daniel Jones": "DEV"}
    assert set(d["team"]) == {"ATL"} and "Big Lineman" not in st_
    assert d.set_index("player_name").at["Brian Robinson Jr.", "norm_name"] == "brian robinson"   # suffix dropped
    assert li.parse_espn_teams(TEAMS) == {"ATL": "1", "SF": "25", "WAS": "28"}


def test_fetch_live_rosters_skips_failing_teams_and_never_calls_out_under_pytest():
    res = li.fetch_live_rosters(_client())
    assert sorted(res["teams"]) == ["ATL", "WAS"] and res["errors"] == ["SF: HTTPStatusError"]
    assert res["fetched_at"] and set(res["rosters"]["team"]) == {"ATL", "WAS"}
    idx = li.roster_index(res["rosters"])
    assert idx["by_team"]["ATL"] == {"brian robinson", "jam miller", "andrew dalton", "kyle pitts"}
    assert idx["positions"][("ATL", "brian robinson")] == "RB" and idx["status"][("ATL", "daniel jones")] == "DEV"
    assert "SF" not in idx["by_team"]                       # an unread team is never emptied
    off = li.fetch_live_rosters()                            # no injected client under pytest: refused
    assert off["teams"] == [] and off["rosters"].empty and "disabled" in off["errors"][0]


def _atl_panel():
    """Upcoming ATL game rows built from history, plus a played game and Brian Robinson's SF history."""
    up = {"game_id": "2026_17_NO_ATL", "season": 2026, "week": 17, "game_date": pd.Timestamp("2027-01-03"),
          "team": "ATL", "opponent": "NO", "eligible": True, "roster_only": False, "roster_status": "ACT",
          "depth_rank": np.nan, "injury_status": None, "is_out": False}
    rows = [{**up, "gsis_id": g, "player_name": n, "position": pos} for g, n, pos in (
        ("00-0036906", "Khalil Herbert", "RB"), ("00-0041129", "Jam Miller", "RB"), ("00-0035710", "Daniel Jones", "QB"),
        ("00-0038542", "Bijan Robinson", "RB"), ("00-0099999", "Nflverse Backup", "WR"))]
    rows[-1]["roster_only"] = True
    played = {**up, "game_id": "2026_16_ATL_TB", "week": 16, "game_date": pd.Timestamp("2026-12-21"), "opponent": "TB",
              "gsis_id": "00-0036906", "player_name": "Khalil Herbert", "position": "RB", "roster_status": None}
    sf = {**up, "game_id": "2026_16_SF_X", "team": "SF", "week": 16, "game_date": pd.Timestamp("2026-12-21"),
          "gsis_id": "00-0037746", "player_name": "Brian Robinson", "position": "RB", "roster_status": None}
    return pd.DataFrame(rows + [played, sf])


def test_atlanta_live_roster_includes_robinson_and_miller_and_excludes_herbert():
    panel = _atl_panel()
    sched = pd.DataFrame([{"game_id": "2026_17_NO_ATL", "team": "ATL", "season": 2026, "week": 17,
                           "game_date": pd.Timestamp("2027-01-03"), "opponent": "NO"}])
    meta = panel.drop_duplicates("gsis_id")[["gsis_id", "player_name", "position"]]
    live = pu.match_live_roster(li.parse_espn_roster(ATL_ROSTER), meta)
    assert live.set_index("player_name").at["Brian Robinson Jr.", "gsis_id"] == "00-0037746"
    out = pu.apply_roster_status(pu.apply_live_rosters(panel, live, sched, {"2026_17_NO_ATL"}))
    atl = out[(out["game_id"] == "2026_17_NO_ATL") & (out["team"] == "ATL")].set_index("player_name")
    # Brian Robinson Jr. (history with SF) now has an ATL row; Miller stays an active ATL back
    assert "Brian Robinson" in atl.index and atl.at["Brian Robinson", "gsis_id"] == "00-0037746"
    assert atl.at["Brian Robinson", "roster_status"] == "ACT" and not atl.at["Brian Robinson", "is_out"]
    assert atl.at["Jam Miller", "roster_status"] == "ACT" and not atl.at["Jam Miller", "is_out"]
    active_rbs = set(atl.index[(atl["position"] == "RB") & ~atl["is_out"]])
    assert active_rbs == {"Brian Robinson", "Jam Miller"}
    # Herbert (ATL history, not on the official roster) is out with the label; others by their ESPN group
    assert atl.at["Khalil Herbert", "roster_status"] == pu.LIVE_OFF_ROSTER and atl.at["Khalil Herbert", "is_out"]
    assert atl.at["Khalil Herbert", "injury_status"] == "Fuera del roster actual"
    assert atl.at["Daniel Jones", "injury_status"] == "Practice squad" and atl.at["Bijan Robinson", "is_out"]
    assert "Nflverse Backup" not in atl.index               # no history and not on the official roster: gone
    # played games and the other team's history are untouched (point-in-time)
    past = out[out["game_id"] == "2026_16_ATL_TB"].iloc[0]
    assert pd.isna(past["roster_status"]) and not past["is_out"]
    assert out[out["game_id"] == "2026_16_SF_X"].iloc[0]["team"] == "SF"


def test_teams_without_live_data_and_ambiguous_names_are_left_alone():
    panel = _atl_panel()
    sched = pd.DataFrame(columns=["game_id", "team", "season", "week", "game_date", "opponent"])
    live = pd.DataFrame([{"team": "WAS", "gsis_id": "X", "player_name": "Terry McLaurin", "position": "WR",
                          "roster_status": "ACT"}])
    out = pu.apply_live_rosters(panel, live, sched, {"2026_17_NO_ATL"})
    assert (out.loc[out["team"] == "ATL", "roster_status"].fillna("ACT") == "ACT").all()   # ATL not read
    meta = pd.DataFrame({"gsis_id": ["A", "B"], "player_name": ["Josh Allen", "Josh Allen"], "position": ["QB", "LB"]})
    two = pu.match_live_roster(pd.DataFrame([{"team": "BUF", "player_name": "Josh Allen", "norm_name": "josh allen",
                                              "position": "QB", "roster_status": "ACT"}]), meta)
    assert two["gsis_id"].iloc[0] == "A"                     # same name: the same position decides
    meta.loc[1, "position"] = "QB"
    assert pu.match_live_roster(two.drop(columns="gsis_id"), meta)["gsis_id"].iloc[0] is None   # still ambiguous


@pytest.fixture(scope="module")
def live_db(tmp_path_factory):
    con = build_db(enrich(LEAGUE), tmp_path_factory.mktemp("live") / "live.duckdb")
    gid = con.execute("SELECT game_id FROM schedules WHERE week = ? AND 'CHI' IN (home_team, away_team)",
                      [UPCOMING_WEEK]).fetchone()[0]
    before = gs.simulate_game(gid, con=con, seed=3, n_trials=3000, depth={})
    names = {f"{t}_{p}": f"{t} {p}" for t in ("CHI", "GB") for p in ("QB", "RB1", "RB2", "TE1", "WR1", "WR2", "WR3")}
    rows = [{"team": k[:k.index("_")], "player_name": v, "position": ("WR" if "WR" in k else "TE" if "TE" in k else
             "QB" if "QB" in k else "RB"), "roster_status": "ACT"} for k, v in names.items()
            if k not in ("CHI_RB2", "GB_WR3")]                          # CHI RB2 released; GB WR3 ...
    rows.append({"team": "CHI", "player_name": "GB WR3", "position": "WR", "roster_status": "ACT"})   # ... traded to CHI
    live = pd.DataFrame(rows).assign(norm_name=lambda d: d["player_name"].map(li.er.normalize_name))
    pu.store_live_rosters(con, live.assign(espn_group="offense", espn_id=""), "2099-01-01T00:00:00+00:00")
    assert pu.load_live_rosters(con, now=pd.Timestamp("2099-01-01T06:00:00Z")) is not None
    assert pu.load_live_rosters(con, now=pd.Timestamp("2099-01-09T00:00:00Z")) is None     # stale: ignored
    df = pu.compute_player_features(con, live_rosters=live)
    df["game_date"] = df["game_date"].dt.date
    con.register("_pf", df)
    con.execute("CREATE OR REPLACE TABLE player_features AS SELECT * FROM _pf")
    con.unregister("_pf")
    after = gs.simulate_game(gid, con=con, seed=3, n_trials=3000, depth={})
    yield con, gid, before, after, df
    con.close()


def test_off_roster_player_is_excluded_and_his_share_redistributed(live_db):
    con, gid, before, after, df = live_db
    row = df[(df["game_id"] == gid) & (df["gsis_id"] == "CHI_RB2")].iloc[0]
    assert row["injury_status"] == "Fuera del roster actual" and row["is_out"] and not row["roster_valid"]
    assert "CHI_RB2" in before.stats and "CHI_RB2" not in after.stats
    meta = after.players.set_index("gsis_id")
    assert not meta.at["CHI_RB2", "active"] and meta.at["CHI_RB2", "carry_share"] == 0.0
    chi = lambda sim, col: sim.players.loc[(sim.players["team"] == "CHI") & sim.players["active"].astype(bool), col]  # noqa: E731
    b = before.players.set_index("gsis_id")
    assert meta.at["CHI_RB1", "carry_share"] > b.at["CHI_RB1", "carry_share"]               # RB1 absorbs his carries
    assert chi(after, "carry_share").sum() == pytest.approx(chi(before, "carry_share").sum(), abs=0.02)
    # played games never change
    past_before = con.execute("SELECT COUNT(*) FROM player_features WHERE week < ? AND gsis_id = 'CHI_RB2'",
                              [UPCOMING_WEEK]).fetchone()[0]
    assert past_before > 0 and not df[(df["week"] < UPCOMING_WEEK)]["roster_status"].eq(pu.LIVE_OFF_ROSTER).any()


def test_traded_player_plays_for_his_new_team(live_db):
    con, gid, before, after, df = live_db
    up = df[df["week"] == UPCOMING_WEEK]
    # CHI and GB meet in this game: his one row for it moved from GB to CHI (no duplicate player)
    assert up[(up["gsis_id"] == "GB_WR3") & (up["game_id"] == gid)]["team"].tolist() == ["CHI"]
    chi_row = up[(up["gsis_id"] == "GB_WR3") & (up["team"] == "CHI")].iloc[0]
    assert chi_row["game_id"] == gid and not chi_row["is_out"] and chi_row["roster_valid"]
    assert chi_row["prior_games"] > 0 and chi_row["target_share_ewm5"] > 0     # brings his recent usage along
    meta = after.players.set_index("gsis_id")
    assert meta.at["GB_WR3", "team"] == "CHI" and "GB_WR3" in after.stats
    assert after.stats["GB_WR3"]["targets"].mean() > 0


def test_dashboard_applies_the_live_roster_to_slate_players():
    players = pd.DataFrame({"gsis_id": ["H", "M", "J", "B"], "player_name": ["Khalil Herbert", "Jam Miller",
                                                                           "Daniel Jones", "Bijan Robinson"],
                            "team": ["ATL"] * 4, "position": ["RB", "RB", "QB", "RB"], "default_out": False,
                            "is_out": False, "label": ["Herbert", "Miller", "Jones", "Bijan"]})
    out = state.merge_live_rosters(players, li.parse_espn_roster(ATL_ROSTER)).set_index("gsis_id")
    assert out.at["H", "auto_out"] and out.at["H", "live_status"] == "Fuera del roster actual" and out.at["H", "default_out"]
    assert out.at["J", "live_status"] == "Practice squad" and out.at["B", "live_status"] == "Inactive"
    assert not out.at["M", "auto_out"] and not out.at["M", "default_out"]
    assert out.at["H", "label"].endswith("Fuera del roster actual (ESPN)")
    same = state.merge_live_rosters(players.assign(team="KC"), li.parse_espn_roster(ATL_ROSTER))
    assert not same["auto_out"].any()                                       # KC not read: untouched
