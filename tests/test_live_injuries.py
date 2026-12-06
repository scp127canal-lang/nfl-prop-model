"""Live injury feeds (ESPN / Sleeper): parsing, merging, mocked HTTP, slate matching and the
dashboard's auto-out staging. No real HTTP: the client is always a MockTransport."""

from __future__ import annotations

import httpx
import pandas as pd
import pytest

from src.app import state
from src.ingestion import live_injuries as li

ESPN = {"injuries": [
    {"displayName": "Washington Commanders", "injuries": [
        {"status": "Out", "date": "2026-12-05T01:00Z",
         "athlete": {"displayName": "Terry McLaurin", "position": {"abbreviation": "WR"},
                     "team": {"abbreviation": "WSH"}}},
        {"status": "Questionable", "date": "2026-12-05T01:00Z",
         "athlete": {"displayName": "Some Linebacker", "position": {"abbreviation": "LB"}}},
        {"status": "Active", "date": "2026-12-05T01:00Z",
         "athlete": {"displayName": "Brian Robinson Jr.", "position": {"abbreviation": "RB"}}}]},
    {"displayName": "Dallas Cowboys", "injuries": [
        {"status": "Injured Reserve", "athlete": {"displayName": "Jake Ferguson", "position": {"abbreviation": "TE"}}},
        {"status": "Suspension", "athlete": {"displayName": "Rico Dowdle", "position": {"abbreviation": "RB"}}}]},
]}
SLEEPER = {
    "1": {"full_name": "Brian Robinson", "team": "WAS", "position": "RB", "injury_status": "Out",
          "status": "Active", "gsis_id": " 00-0037746 "},
    "2": {"full_name": "Dak Prescott", "team": "DAL", "position": "QB", "injury_status": None, "status": "Active"},
    "3": {"full_name": "CeeDee Lamb", "team": "DAL", "position": "WR", "injury_status": None, "status": "Inactive",
          "gsis_id": "00-0036358"},
    "4": {"full_name": "Free Agent Guy", "team": None, "position": "WR", "injury_status": "IR"},
    "DAL": {"team": "DAL", "position": "DEF"},
}


def test_normalize_status():
    assert li.normalize_status("Injured Reserve") == "IR"
    assert li.normalize_status("INJURY_STATUS_OUT") == "Out"
    assert li.normalize_status("Sus") == "Suspended"
    assert li.normalize_status("Questionable") == "Questionable"
    assert li.normalize_status("weird") is None and li.normalize_status(None) is None


def test_parse_espn_keeps_skill_players_and_maps_teams():
    d = li.parse_espn(ESPN)
    assert set(d["player_name"]) == {"Terry McLaurin", "Brian Robinson Jr.", "Jake Ferguson", "Rico Dowdle"}
    row = d.set_index("player_name")
    assert row.at["Terry McLaurin", "team"] == "WAS" and row.at["Terry McLaurin", "status"] == "Out"
    assert row.at["Jake Ferguson", "status"] == "IR" and row.at["Rico Dowdle", "status"] == "Suspended"
    assert row.at["Brian Robinson Jr.", "norm_name"] == "brian robinson"


def test_parse_sleeper_injury_and_inactive():
    d = li.parse_sleeper(SLEEPER).set_index("player_name")
    assert set(d.index) == {"Brian Robinson", "CeeDee Lamb"}          # no FA, no DEF, no healthy player
    assert d.at["CeeDee Lamb", "status"] == "Inactive"
    assert d.at["Brian Robinson", "gsis_id"] == "00-0037746"


def test_combine_prefers_espn_and_borrows_sleeper_id():
    c = li.combine(li.parse_espn(ESPN), li.parse_sleeper(SLEEPER)).set_index("norm_name")
    assert c.at["brian robinson", "status"] == "Active" and c.at["brian robinson", "source"] == "ESPN"
    assert c.at["brian robinson", "gsis_id"] == "00-0037746"
    assert c.at["ceedee lamb", "source"] == "Sleeper"


def _client(espn_ok: bool = True) -> httpx.Client:
    def handler(req: httpx.Request) -> httpx.Response:
        if "espn" in req.url.host:
            return httpx.Response(200, json=ESPN) if espn_ok else httpx.Response(403, text="denied")
        return httpx.Response(200, json=SLEEPER)
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fetch_with_mock_client_and_partial_failure():
    res = li.fetch_live_injuries(client=_client())
    assert res["sources"] == ["ESPN", "Sleeper"] and not res["errors"] and res["fetched_at"]
    assert len(res["injuries"]) == 5
    res = li.fetch_live_injuries(client=_client(espn_ok=False))
    assert res["sources"] == ["Sleeper"] and res["errors"] == ["espn: HTTPStatusError"]


def test_no_live_http_under_pytest_without_client(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("real HTTP attempted")
    monkeypatch.setattr(httpx.Client, "send", boom)
    res = li.fetch_live_injuries()
    assert res["injuries"].empty and res["fetched_at"] is None and "disabled" in res["errors"][0]
    monkeypatch.setenv("NFL_LIVE_INJURIES", "0")
    assert not li.live_enabled(_client())


PLAYERS = pd.DataFrame({
    "gsis_id": ["00-1", "00-0037746", "00-3", "00-4", "00-5"],
    "player_name": ["Terry McLaurin", "B. Robinson", "Jake Ferguson", "Terry McLaurin", "CeeDee Lamb"],
    "team": ["WAS", "WAS", "DAL", "NYG", "DAL"],
})


def test_match_to_players_by_id_name_and_team_only():
    inj = li.combine(li.parse_espn(ESPN), li.parse_sleeper(SLEEPER))
    m = li.match_to_players(inj, PLAYERS).set_index("gsis_id")
    assert m.at["00-1", "live_status"] == "Out" and bool(m.at["00-1", "auto_out"])
    assert "00-4" not in m.index                          # same name, other team: never matched
    assert m.at["00-0037746", "live_status"] == "Active" and not bool(m.at["00-0037746", "auto_out"])
    assert m.at["00-3", "live_status"] == "IR" and m.at["00-5", "live_status"] == "Inactive"


def _slate() -> pd.DataFrame:
    p = PLAYERS.assign(position=["WR", "RB", "TE", "WR", "WR"], game=["DAL @ WAS"] * 3 + ["NYG @ PHI", "DAL @ WAS"],
                       injury_status=None, default_out=False)
    p["label"] = p["player_name"] + " (" + p["position"] + ", " + p["team"] + ")"
    return p


def test_merge_live_injuries_preloads_outs():
    inj = li.combine(li.parse_espn(ESPN), li.parse_sleeper(SLEEPER))
    p = state.merge_live_injuries(_slate(), inj).set_index("gsis_id")
    assert p.loc[["00-1", "00-3", "00-5"], "default_out"].all() and not p.loc[["00-0037746", "00-4"], "default_out"].any()
    assert p.at["00-1", "label"].endswith("· live: Out (ESPN)")
    by_game = state.auto_out_by_game(p.reset_index())
    assert set(by_game) == {"DAL @ WAS"} and len(by_game["DAL @ WAS"]) == 3
    assert state.auto_out_by_game(p.reset_index(), {"inactive": ["00-1"]}) == {
        "DAL @ WAS": ["Terry McLaurin (WR, WAS · Out)"]}


@pytest.fixture
def session(monkeypatch):
    ss = state.st.session_state
    for k in list(ss.keys()):
        del ss[k]
    inj = li.combine(li.parse_espn(ESPN), li.parse_sleeper(SLEEPER))
    feed = {"injuries": inj, "fetched_at": "2026-12-05T18:00:00+00:00", "sources": ["ESPN", "Sleeper"], "errors": []}
    monkeypatch.setattr(li, "get_live_injuries", type("F", (), {"__call__": lambda self: feed,
                                                                "clear": lambda self: None})())
    monkeypatch.setattr(state, "db_version", lambda path=None: "v")
    monkeypatch.setattr(state, "cached_depth_players", lambda version: _slate())
    yield ss
    for k in list(ss.keys()):
        del ss[k]


def test_refresh_stages_new_outs_once_and_respects_manual_reactivation(session):
    session["depth_inactive"] = []
    new = state.refresh_live_injuries()
    assert sorted(new) == ["00-1", "00-3", "00-5"] and sorted(session["depth_inactive"]) == sorted(new)
    assert session["live_injuries_at"].startswith("2026-12-05")
    session["depth_inactive"] = ["00-3", "00-5"]          # user re-activates McLaurin by hand
    assert state.refresh_live_injuries(force=True) == []
    assert "00-1" not in session["depth_inactive"]


def test_refresh_apply_sets_applied_spec(session):
    session["depth_applied"] = state.depth_spec([], [], {}, 0.85, 1.0)
    state.refresh_live_injuries(force=True, apply=True)
    assert session["depth_applied"]["inactive"] == ["00-1", "00-3", "00-5"]


def test_rerun_callback_refreshes_and_applies_live_outs(session, monkeypatch):
    monkeypatch.setattr(state, "fetch_slate_weather", lambda con: {})
    monkeypatch.setattr(state, "connect", lambda: __import__("contextlib").nullcontext(None))
    session["depth_inactive"] = []
    state.rerun_simulations_callback()
    assert session["depth_applied"]["inactive"] == ["00-1", "00-3", "00-5"] and session["sim_runs"] == 1
