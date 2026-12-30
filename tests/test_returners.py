"""Punt / kick returners from ESPN's depth charts (live_injuries) into the snap-by-snap replay (snap_sim, state), and
the ``drop_fillers`` block of game_sim."""

from __future__ import annotations

import json

import duckdb
import httpx
import pytest

from src import config
from src.app import state
from src.ingestion import live_injuries as li
from src.models import game_sim as gs
from src.models import snap_sim as ss
from tests.test_features import LEAGUE, UPCOMING_WEEK
from tests.test_models import build_db, enrich


def _man(i, name, status=None):
    return {"id": str(i), "displayName": name, "injuries": [{"status": status}] if status else []}


NE = {"depthchart": [
    {"name": "Base 3-4 D", "positions": {"lcb": {"athletes": [_man(1, "Marcus Jones")]}}},
    {"name": "Special Teams", "positions": {
        "pk": {"athletes": [_man(9, "Some Kicker")]},
        "pr": {"athletes": [_man(1, "Marcus Jones"), _man(2, "Efton Chism III")]},
        "kr": {"athletes": [_man(3, "TreVeyon Henderson", "Injured Reserve"), _man(4, "Kyle Williams", "Questionable")]}}}]}
TEAMS = {"sports": [{"leagues": [{"teams": [{"team": {"id": "17", "abbreviation": "NE"}}, {"team": {"id": "7", "abbreviation": "DEN"}}]}]}]}


def _client(calls=None):
    def handler(req: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(req.url.path)
        if req.url.path.endswith("/teams"):
            return httpx.Response(200, json=TEAMS)
        return httpx.Response(200, json=NE) if "/teams/17/depthcharts" in req.url.path else httpx.Response(503)
    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture(scope="module")
def con(tmp_path_factory):
    c = build_db(enrich(LEAGUE), tmp_path_factory.mktemp("ret") / "r.duckdb")
    yield c
    c.close()


@pytest.fixture(scope="module")
def game(con):
    return con.execute("SELECT game_id, away_team, home_team FROM schedules WHERE week = ? ORDER BY game_id LIMIT 1", [UPCOMING_WEEK]).fetchone()


def test_depth_chart_returners_keep_defenders_and_skip_the_injured():
    got = li.parse_espn_returners(NE)
    assert [a["name"] for a in got["PR"]] == ["Marcus Jones", "Efton Chism III"]      # a cornerback
    assert [a["name"] for a in got["KR"]] == ["Kyle Williams"]                        # Henderson is on IR
    assert li.parse_espn_returners({}) == {"PR": [], "KR": []}


def test_fetch_returners_skips_failing_teams_and_never_calls_out_under_pytest():
    calls = []
    res = li.fetch_live_returners(["NE", "DEN", "XXX"], _client(calls))
    assert set(res["returners"]) == {"NE"} and res["errors"] == ["DEN: HTTPStatusError", "XXX: KeyError"] and len(calls) == 3
    off = li.fetch_live_returners(["NE"])
    assert off["returners"] == {} and "disabled" in off["errors"][0]


def test_official_returners_get_their_gsis_id():
    db = duckdb.connect()
    db.execute("CREATE TABLE rosters AS SELECT * FROM (VALUES (2025, 'OLD', '1'), (2026, 'G1', '1'), (2026, 'G2', '2')) t(season, gsis_id, espn_id)")
    got = ss.official_returners(db, {"NE": li.parse_espn_returners(NE)})
    assert got == {"NE": {"PR": [("G1", "Marcus Jones"), ("G2", "Efton Chism III")], "KR": [("espn:4", "Kyle Williams")]}}
    assert ss.official_returners(duckdb.connect(), {}) == {}


def test_the_replay_uses_them_without_adding_them_to_the_offense(con, game):
    gid, away, home = game
    prepared = gs.prepare_game(gid, con=con, depth={})
    p = prepared.players
    on = p[p["active"].astype(bool) & p["position"].eq("WR")]
    own = {t: [(str(r.gsis_id), r.player_name) for r in on[on["team"] == t].itertuples()][:1] for t in (away, home)}
    chart = {home: {"PR": [("CB1", "Marcus Jones")], "KR": [("espn:4", "Kyle Williams")]}}
    base = ss.snap_inputs(prepared, away, home, returners=own, kick_returners=own)
    inp = ss.snap_inputs(prepared, away, home, returners=own, kick_returners=own, official=chart)
    assert inp.returners[home][0] == ("CB1", "Marcus Jones") and inp.returners[home][1:] == own[home]
    assert inp.returners[away] == own[away] == base.returners[away]                   # ESPN did not answer for them: our own
    assert "CB1" not in set(inp.players["gsis_id"])
    play = lambda i, s: ss.simulate_snap_by_snap(i, seed=s, scenario="random", calibrate_points=False)  # noqa: E731
    seen = set()
    for s in range(6):
        g, b = play(inp, s), play(base, s)
        assert (g.box_score, g.away_score) == (b.box_score, b.away_score)             # display only
        assert g.kick_returners["home"] == "Williams"
        for x in g.plays:
            assert "CB1" not in (x["formation_players"] or [])
            if x["play_type"] == "punt" and x["possession"] == "away":
                seen.add((x["returner_player"], x["returner_name"]))
        for op in g.openings():
            assert op["returner"] == g.kick_returners[op["receiving"]] and op["kickoff_captions"][1].startswith(f"{op['returner']} returns it to ")
    assert seen == {("CB1", "Jones")}
    out, _ = ss.exclude_players(inp, ["Marcus Jones"])
    assert out.returners[home] == own[home]                                            # Out in the What-If


def test_an_inactive_official_returner_gives_way(con, game):
    gid, away, home = game
    prepared = gs.prepare_game(gid, con=con, depth={})
    p = prepared.players
    man = p[p["active"].astype(bool) & p["position"].eq("WR") & p["team"].eq(home)].iloc[0]
    out = gs.prepare_game(gid, {man.gsis_id: {"active": False}}, con=con, depth={})
    chart = {home: {"PR": [(str(man.gsis_id), man.player_name), ("CB1", "Marcus Jones")], "KR": []}}
    assert ss.snap_inputs(out, away, home, official=chart).returners == {home: [("CB1", "Marcus Jones")]}


def test_state_asks_only_for_upcoming_games(monkeypatch):
    asked = []
    res = {"returners": {"NE": {"PR": [], "KR": []}}, "fetched_at": "2026-12-29T00:00:00+00:00", "errors": []}
    monkeypatch.setattr(li, "get_live_returners", lambda teams: asked.append(teams) or res)
    monkeypatch.setattr(state, "upcoming_teams", lambda v, g: ("DEN", "NE") if g == "next" else ())
    assert state.official_returners("v", "played") == "{}" and asked == []
    assert json.loads(state.official_returners("v", "next")) == res["returners"] and asked == [("DEN", "NE")]


def test_fillers_are_out_of_player_sim_by_default(con, game):
    """A back without a snap all season: inactive with the block on, his share with his teammates."""
    assert config.MODEL_ADJUSTMENTS["drop_fillers"] is True
    gid, away, _ = game
    snaps = con.execute("SELECT * FROM snap_counts").df()
    p = gs.prepare_game(gid, con=con, depth={}, adjustments={"drop_fillers": False}).players
    man = p[p["active"].astype(bool) & p["team"].eq(away) & p["position"].isin(["WR", "TE", "RB"])].assign(
        use=lambda d: d["target_share"] + d["carry_share"]).sort_values("use").iloc[0]
    con.execute("UPDATE snap_counts SET offense_snaps = 0 WHERE gsis_id = ?", [man.gsis_id])
    try:
        limit = gs.FILLER_MAX_SHARE
        gs.FILLER_MAX_SHARE = 1.0                                                      # the fixture's players all have real roles
        on = gs.prepare_game(gid, con=con, depth={}).players.set_index("gsis_id")
        off = gs.prepare_game(gid, con=con, depth={}, adjustments={"drop_fillers": False}).players.set_index("gsis_id")
        back = gs.prepare_game(gid, {man.gsis_id: {"active": True}}, con=con, depth={}).players.set_index("gsis_id")
    finally:
        gs.FILLER_MAX_SHARE = limit
        con.execute("DELETE FROM snap_counts")
        con.register("_s", snaps)
        con.execute("INSERT INTO snap_counts SELECT * FROM _s")
        con.unregister("_s")
    assert off.at[man.gsis_id, "active"] and not on.at[man.gsis_id, "active"] and on.at[man.gsis_id, "filler"]
    assert back.at[man.gsis_id, "active"]                                              # the user can bring him back
    for c in ("target_share", "carry_share"):
        assert on.loc[on.team == away, c].sum() == pytest.approx(off.loc[off.team == away, c].sum())


def test_player_sim_offers_exactly_the_replays_players_and_the_backup_qbs(con, game):
    gid, away, home = game
    p = gs.prepare_game(gid, con=con, depth={}).players
    use = p[p["active"].astype(bool) & p["position"].eq("WR")].assign(u=lambda d: d["target_share"]).sort_values("u")
    hurt, filler = str(use["gsis_id"].iloc[-1]), str(use["gsis_id"].iloc[0])
    usage = {hurt: {"active": False}, filler: {"active": False}}
    played = gs.season_players(con, gid, [away, home])
    for over, gone in ((usage, {hurt, filler}), ({hurt: {"active": False}}, {hurt})):      # the second: brought back by hand
        prepared = gs.prepare_game(gid, over, con=con, depth={})
        sim = gs.simulate_game(gid, over, con=con, depth={}, seed=3, n_trials=300)
        offered = gs.selectable_players(sim.players)
        ids, qbs = set(offered["gsis_id"]), set(offered.loc[~offered["active"].astype(bool), "gsis_id"])
        inp = ss.snap_inputs(prepared, away, home, sim, played={t: v - {filler} for t, v in played.items()})
        assert set(inp.players["gsis_id"]) == ids - qbs == set(sim.stats) and not ids & gone
        assert set(offered.loc[offered["gsis_id"].isin(qbs), "position"]) <= {"QB"}
        for s in range(4):
            g = ss.simulate_snap_by_snap(inp, seed=s, scenario="random", calibrate_points=False)
            seen = {*g.box_score["away"], *g.box_score["home"]}
            for x in g.plays:
                seen |= {*(x["formation_players"] or []), x["primary_player"], x["secondary_player"]} - {None}
            assert seen <= ids


def test_selectable_players_leave_out_the_hurt_and_the_fillers():
    import pandas as pd
    p = pd.DataFrame([("qb", "QB", True, False), ("qb2", "QB", False, False), ("qb3", "QB", False, True), ("qb4", "QB", False, False),
                      ("rb", "RB", True, False), ("filler", "RB", False, False), ("hurt", "WR", False, True), ("k", "K", True, False)],
                     columns=["gsis_id", "position", "active", "is_out"])
    assert gs.selectable_players(p, ["qb4"])["gsis_id"].tolist() == ["qb", "qb2", "rb"]
    p = p.assign(team="BAL", target_share_if_active=0.2, carry_share_if_active=0.0, qual_games=5, filler=p["gsis_id"] == "filler")
    assert gs.unavailable_players(p, {"qb", "qb2", "rb"})["gsis_id"].tolist() == ["hurt"]
