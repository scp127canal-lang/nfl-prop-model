"""Snap-by-snap simulator (src/models/snap_sim.py) and its replay component."""

from __future__ import annotations

import dataclasses
import json
import re

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.app import snap_replay_component as sr
from src.models import game_sim as gs
from src.models import snap_sim as ss
from tests.test_features import LEAGUE, UPCOMING_WEEK
from tests.test_models import build_db, enrich

QUARTERS = ["Q1", "Q2", "Q3", "Q4", "OT"]
SEEDS = range(40)


@pytest.fixture(scope="module")
def con(tmp_path_factory):
    c = build_db(enrich(LEAGUE), tmp_path_factory.mktemp("snap") / "snap.duckdb")
    yield c
    c.close()


@pytest.fixture(scope="module")
def inputs(con):
    gid, home, away = con.execute("SELECT game_id, home_team, away_team FROM schedules WHERE week = ? ORDER BY game_id "
                                  "LIMIT 1", [UPCOMING_WEEK]).fetchone()
    prepared = gs.prepare_game(gid, con=con, depth={})
    sim = gs.simulate_game(gid, con=con, seed=3, n_trials=2000, depth={})
    inp = ss.snap_inputs(prepared, away, home, sim)
    ss.calibrate(inp, seed=1)
    return inp


@pytest.fixture(scope="module")
def games(inputs):
    return [ss.simulate_snap_by_snap(inputs, seed=s, scenario="random", calibrate_points=False) for s in SEEDS]


def _secs(clock: str) -> int:
    m, s = clock.split(":")
    return int(m) * 60 + int(s)


# ======================================================================================
# Downs, distance and quarters
# ======================================================================================
def test_downs_advance_correctly(games):
    checked = 0
    for g in games:
        downs = [p for p in g.plays if p["play_type"] != "extra_point"]       # an extra point has no down
        for a, b in zip(downs, downs[1:]):
            assert 1 <= a["down"] <= 4 and a["distance"] >= 1 and 1 <= a["yardline"] <= 99
            assert a["yardline"] + a["distance"] <= 100            # never more to go than to the goal line
            same_drive = (a["possession"] == b["possession"] and a["play_type"] not in
                          ("punt", "field_goal", "touchdown", "interception") and not a["scoring"]
                          and not (a["quarter"] == "Q2" and b["quarter"] == "Q3") and b["quarter"] != "OT" or
                          (a["quarter"] == b["quarter"] == "OT" and a["possession"] == b["possession"]
                           and a["play_type"] not in ("punt", "field_goal", "touchdown", "interception")
                           and not a["scoring"]))
            if not same_drive or a["is_penalty"]:                  # flags: test_penalties_move_the_ball_and_the_down
                continue
            checked += 1
            gained_first = a["play_type"] in ("rush", "pass_complete", "sack") and a["yards_gained"] >= a["distance"]
            if gained_first:
                assert b["down"] == 1, (a, b)
                assert b["yardline"] == a["yardline"] + a["yards_gained"]
            else:
                assert b["down"] == a["down"] + 1, (a["description"], a["down"], b["down"])
                assert b["distance"] == a["distance"] - (a["yards_gained"] if a["play_type"] != "pass_incomplete" else 0)
        # a 4th down that is not a kick, a score or a conversion always hands the ball over
        for a, b in zip(g.plays, g.plays[1:]):
            if a["down"] == 4 and a["play_type"] in ("rush", "pass_incomplete", "sack") and a["yards_gained"] < a["distance"] \
                    and not a["scoring"] and not a["is_penalty"]:
                assert b["possession"] != a["possession"] or b["quarter"] != a["quarter"]
    assert checked > 1000


def test_quarters_and_clock_run_in_order(games):
    for g in games:
        qs = [QUARTERS.index(p["quarter"]) for p in g.plays]
        assert qs == sorted(qs)                                    # Q1 -> Q4 (-> OT), never back
        assert set(qs) >= {0, 1, 2, 3}
        for q in set(qs):
            secs = [_secs(p["clock"]) for p in g.plays if QUARTERS.index(p["quarter"]) == q]
            assert secs == sorted(secs, reverse=True)              # the clock only runs down inside a quarter
            assert max(secs) <= (ss.OT_SECONDS if q == 4 else ss.QUARTER_SECONDS)
        assert g.plays[-1]["final"] and not any(p["final"] for p in g.plays[:-1])
        if "OT" in {p["quarter"] for p in g.plays}:
            last_reg = [p for p in g.plays if p["quarter"] == "Q4"][-1]
            assert last_reg["away_score"] == last_reg["home_score"]
        else:
            assert g.away_score != g.home_score


def test_game_length_and_volume_are_realistic(games, inputs):
    snaps = np.mean([len(g.plays) for g in games])
    scrimmage = inputs.params[inputs.away].pred_plays + inputs.params[inputs.home].pred_plays
    assert scrimmage <= snaps <= 1.4 * scrimmage                   # scrimmage plays + punts / FGs / kneels
    for side, team in (("away", inputs.away), ("home", inputs.home)):
        plays = np.mean([g.box_score["team"][side]["plays"] for g in games])
        assert abs(plays / inputs.params[team].pred_plays - 1) < 0.2


# ======================================================================================
# Score vs box score, win probability
# ======================================================================================
def test_score_matches_box_score(games):
    for g in games:
        prev = {"away": 0, "home": 0}
        for p in g.plays:
            for side in ("away", "home"):
                t = p["box_score"]["team"][side]
                assert p[f"{side}_score"] == 6 * (t["td"] + t["def_td"]) + t["xp"] + 3 * t["fg"] + 2 * t["safety"]
                assert p[f"{side}_score"] >= prev[side]
                prev[side] = p[f"{side}_score"]
                box = p["box_score"][side]
                i = {k: ss.BOX_FIELDS.index(k) for k in ss.BOX_FIELDS}
                player_tds = sum(v[i["rush_td"]] + v[i["rec_td"]] for v in box.values())
                assert player_tds == t["td"]                       # every offensive TD has a scorer
                assert sum(v[i["pass_td"]] for v in box.values()) == sum(v[i["rec_td"]] for v in box.values())
                assert sum(v[i["cmp"]] for v in box.values()) == sum(v[i["rec"]] for v in box.values())
                assert sum(v[i["pass_yds"]] for v in box.values()) == sum(v[i["rec_yds"]] for v in box.values())
        final = g.box_score["team"]
        assert g.away_score == 6 * (final["away"]["td"] + final["away"]["def_td"]) + final["away"]["xp"] + \
            3 * final["away"]["fg"] + 2 * final["away"]["safety"]


def test_win_prob_stays_in_unit_interval(games):
    for g in games:
        wp = np.array([p["win_prob_away"] for p in g.plays])
        assert np.all((wp >= 0) & (wp <= 1))
        last = g.plays[-1]
        expect = 1.0 if g.away_score > g.home_score else 0.0 if g.away_score < g.home_score else 0.5
        assert last["win_prob_away"] == expect
    assert 0 < games[0].pregame_win_prob_away < 1


def test_win_prob_model_reacts_to_margin_clock_and_field():
    base = ss.win_prob_away(0, 1800, "away", 25, 0.0)
    assert ss.win_prob_away(7, 1800, "away", 25, 0.0) > base > ss.win_prob_away(-7, 1800, "away", 25, 0.0)
    assert ss.win_prob_away(3, 60, "home", 50, 0.0) > ss.win_prob_away(3, 1800, "home", 50, 0.0)
    assert ss.win_prob_away(0, 600, "away", 90, 0.0) > ss.win_prob_away(0, 600, "away", 10, 0.0)
    assert ss.win_prob_away(0, 600, "home", 90, 0.0) < 0.5
    assert ss.win_prob_away(0, 3600, None, 25, 3.0) > 0.5 > ss.win_prob_away(0, 3600, None, 25, -3.0)
    for m in (-40, -1, 0, 1, 40):
        for s in (0, 1, 30, 3600):
            assert 0 <= ss.win_prob_away(m, s, "away", 99, 0.0) <= 1
    assert ss.win_prob_away(3, 0, None, 0, 0, final=True) == 1.0


# ======================================================================================
# Play rows, overtime, scenarios
# ======================================================================================
def test_play_rows_have_the_documented_fields(games):
    keys = {"play_id", "quarter", "clock", "down", "distance", "yardline", "possession", "play_type", "primary_player",
            "secondary_player", "yards_gained", "air_yards", "pass_direction", "away_score", "home_score",
            "away_timeouts", "home_timeouts", "win_prob_away", "description", "box_score"}
    types = set()
    for g in games:
        assert [p["play_id"] for p in g.plays] == list(range(1, len(g.plays) + 1))
        for p in g.plays:
            assert keys <= set(p)
            assert re.fullmatch(r"\d{1,2}:\d{2}", p["clock"])
            assert p["possession"] in ("away", "home") and 0 <= p["away_timeouts"] <= 3 and 0 <= p["home_timeouts"] <= 3
            assert p["pass_direction"] in (None, "left", "middle", "right") and p["description"]
            types.add(p["play_type"])
    assert {"pass_complete", "pass_incomplete", "rush", "punt", "touchdown", "field_goal"} <= types
    assert types <= {"pass_complete", "pass_incomplete", "rush", "sack", "interception", "punt", "field_goal", "touchdown",
                     "extra_point", "penalty"}


def test_overtime_rules(inputs):
    g = ss._Game(inputs, 5, record=False)
    g.second_half_receiver = "home"
    g.poss, g.yardline, g.down, g.distance = "away", 35, 1, 10
    g.quarter, g.clock, g.score = 4, 0.0, {"away": 17, "home": 17}
    g._end_of_quarter()
    assert g.quarter == 5 and g.clock == ss.OT_SECONDS and len(g.ot_poss) == 1 and not g.over
    first = g.poss
    g.score[first] += 3
    g._scored(first)                                   # opening FG: the other team still gets the ball
    assert not g.over and g.poss != first
    g.score[g.poss] += 3
    g._scored(g.poss)                                  # they tie it: sudden death from here
    assert not g.over
    g.score[g.poss] += 3
    g._scored(g.poss)
    assert g.over


def _cost(g, inp):
    st = ss.starter_targets(inp)
    return ss.typical_cost(g, inp, st, ss.all_targets(inp), ss.band_misses(g, ss.typical_bands(inp, st)))


def test_seed_reproduces_and_median_picks_the_closest(inputs, monkeypatch):
    monkeypatch.setattr(ss, "TAIL_DRAWS", 0)                           # whole seeds only
    a = ss.simulate_snap_by_snap(inputs, seed=11, scenario="random", calibrate_points=False)
    b = ss.simulate_snap_by_snap(inputs, seed=11, scenario="random", calibrate_points=False)
    assert [p["description"] for p in a.plays] == [p["description"] for p in b.plays]
    inputs = dataclasses.replace(inputs, summary_10k=None)             # no Monte Carlo favourite: the whole pool
    m = ss.simulate_snap_by_snap(inputs, seed=11, scenario="median", n_candidates=12, calibrate_points=False)
    starters = ss.starter_targets(inputs)
    assert starters
    d = {s: _cost(ss._Game(inputs, s, record=False).run(), inputs) for s in range(11, 23)}
    assert m.seed == min(d, key=d.get)
    # without game_sim medians for the starters it falls back to the score / plays distance
    bare = dataclasses.replace(inputs, player_medians={})
    t = inputs.targets
    m0 = ss.simulate_snap_by_snap(bare, seed=11, scenario="median", n_candidates=12, calibrate_points=False)
    d0 = {s: ss._distance(ss._summary(ss._Game(bare, s, record=False).run()), t) for s in range(11, 23)}
    assert m0.seed == min(d0, key=d0.get)
    assert (m.away_score, m.home_score) == ss._summary(ss._Game(inputs, m.seed, record=False).run())[:2]
    with pytest.raises(ValueError):
        ss.simulate_snap_by_snap(inputs, scenario="best")


def _fingerprint(g: ss.SnapGame) -> list:
    keys = ("quarter", "clock", "down", "distance", "yardline", "play_type", "yards_gained", "air_yards", "yac_yards",
            "primary_player", "secondary_player", "away_score", "home_score", "win_prob_away", "description")
    return [g.seed, g.scenario, g.box_score] + [tuple(p[k] for k in keys) for p in g.plays]


def _fresh_inputs(inputs: ss.SnapInputs) -> ss.SnapInputs:
    """A copy with the calibration undone, so each call starts from the same state."""
    return dataclasses.replace(inputs, yards_scale={}, tempo_scale={})


def test_scenario_seeds_are_fixed_sha256():
    import hashlib
    want = int(hashlib.sha256(b"2025_09_CHI_GB_typical").hexdigest()[:15], 16)
    assert ss.scenario_seed("2025_09_CHI_GB", "typical") == want
    assert ss.scenario_seed("2025_09_CHI_GB", "typical") != ss.scenario_seed("2025_09_CHI_GB", "alternative")
    assert ss.scenario_seed("2025_09_CHI_GB", "typical") != ss.scenario_seed("2025_10_GB_CHI", "typical")
    assert ss.new_random_seed() != ss.new_random_seed()


@pytest.fixture(scope="module")
def fixed_games(inputs):
    typ = ss.simulate_snap_by_snap(_fresh_inputs(inputs), scenario="typical", n_candidates=20)
    alt = ss.simulate_snap_by_snap(_fresh_inputs(inputs), scenario="alternative", n_candidates=20)
    return typ, alt


def test_typical_and_alternative_are_deterministic(inputs, fixed_games):
    typ, alt = fixed_games
    for scenario, ref in (("typical", typ), ("alternative", alt)):
        for _ in range(2):
            again = ss.simulate_snap_by_snap(_fresh_inputs(inputs), scenario=scenario, n_candidates=20)
            assert _fingerprint(again) == _fingerprint(ref)
    assert typ.seed >= ss.scenario_seed(inputs.game_id, "typical")
    assert typ.seed < ss.scenario_seed(inputs.game_id, "typical") + 20


def test_typical_and_alternative_differ(inputs, fixed_games):
    typ, alt = fixed_games
    assert typ.seed != alt.seed and _fingerprint(typ)[3:] != _fingerprint(alt)[3:]
    dog = ss.underdog(_fresh_inputs(inputs))
    margin = (alt.away_score - alt.home_score) * (1 if dog == "away" else -1)
    assert margin > 0 and "sorpresa" in alt.note             # the underdog wins the alternative game
    assert typ.note and typ.scenario == "typical" and alt.scenario == "alternative"
    assert ss.simulate_snap_by_snap(_fresh_inputs(inputs), scenario="median", n_candidates=20).seed == typ.seed


def test_random_never_touches_the_fixed_scenarios(inputs, fixed_games):
    typ, alt = fixed_games
    shared = _fresh_inputs(inputs)
    randoms = [ss.simulate_snap_by_snap(shared, scenario="random") for _ in range(3)]   # fresh seeds each time
    randoms.append(ss.simulate_snap_by_snap(shared, seed=123, scenario="random"))
    assert len({r.seed for r in randoms}) == len(randoms)
    assert _fingerprint(ss.simulate_snap_by_snap(shared, scenario="typical", n_candidates=20)) == _fingerprint(typ)
    assert _fingerprint(ss.simulate_snap_by_snap(shared, scenario="alternative", n_candidates=20)) == _fingerprint(alt)
    assert shared.yards_scale == typ.yards_scale and shared.tempo_scale == typ.tempo_scale


def test_alternative_falls_back_to_the_closest_call(inputs, monkeypatch):
    monkeypatch.setattr(ss, "underdog", lambda inp: "away")
    monkeypatch.setattr(ss, "_summary", lambda g: (10, 30, 60, 60))   # the away team never wins
    monkeypatch.setattr(ss, "ALTERNATIVE_MAX_CANDIDATES", 5)
    seed, note = ss._pick_alternative(_fresh_inputs(inputs), 100, 3)
    assert seed == 100 and "apretado" in note


def test_pass_and_run_rows_name_their_players(games):
    seen = {"pass_complete": 0, "pass_incomplete": 0, "rush": 0}
    for g in games:
        for p in g.plays:
            t, fam = p["play_type"], p["play_family"]
            caught = t == "pass_complete" or (t == "touchdown" and fam == "pass")
            if caught:
                assert p["passer_name"] and p["receiver_name"] and p["rusher_name"] is None
                assert p["air_yards"] + p["yac_yards"] == p["yards_gained"] or t == "touchdown"
                assert f"to {p['receiver_name']} for " in p["description"]
                assert p["receiver_name"] == ss.short_name(g.names[p["secondary_player"]])
            elif t == "rush" or (t == "touchdown" and fam == "rush"):
                assert p["rusher_name"] == ss.short_name(g.names[p["primary_player"]])
                assert p["passer_name"] is None and p["yac_yards"] is None
                assert p["description"].startswith(p["rusher_name"])
            elif t in ("pass_incomplete", "interception", "sack"):
                assert p["passer_name"] and p["yac_yards"] is None and p["rusher_name"] is None
            else:
                assert p["passer_name"] is p["receiver_name"] is p["rusher_name"] is None
            if t in seen:
                seen[t] += 1
            if t == "touchdown" and fam == "pass":
                assert 0 <= p["air_yards"] <= p["yards_gained"]
    assert all(v > 50 for v in seen.values())
    assert "headline" not in games[0].plays[0] and not hasattr(ss, "headline")      # one text per play: the full one


def test_uses_the_game_sim_inputs(inputs, games):
    ids = set(inputs.players["gsis_id"])
    for g in games:
        for p in g.plays:
            for k in ("primary_player", "secondary_player"):
                assert p[k] is None or p[k] in ids                 # only active players touch the ball
    qb = inputs.players[inputs.players["is_starting_qb"].astype(bool)]
    passers = {pid for g in games for pid, v in g.box_score["away"].items() if v[ss.BOX_FIELDS.index("att")] > 0}
    assert passers <= set(qb["gsis_id"])
    assert set(inputs.yards_scale) == {inputs.away, inputs.home}
    lo, hi = ss.YARDS_SCALE_BOUNDS
    assert all(lo <= v <= hi for v in inputs.yards_scale.values())


def test_calibration_moves_points_toward_the_game_model(inputs):
    pts = np.array([ss._summary(ss._Game(inputs, 700 + i, record=False).run())[:2] for i in range(60)]).mean(axis=0)
    want = np.array([inputs.params[inputs.away].pred_points, inputs.params[inputs.home].pred_points])
    assert np.all(np.abs(pts - want) < 6.0)


def test_helpers():
    assert ss.short_name("Christian McCaffrey") == "McCaffrey" and ss.short_name("Deebo Samuel Sr.") == "Samuel"
    assert ss.yard_label(35, "DET", "NYG") == "DET 35" and ss.yard_label(80, "DET", "NYG") == "NYG 20"
    assert ss.yard_label(50, "DET", "NYG") == "50"
    assert ss.fmt_clock(633) == "10:33" and ss.fmt_clock(-3) == "0:00"


# ======================================================================================
# Replay component
# ======================================================================================
def test_replay_html_embeds_data_safely(games):
    g = games[0]
    evil = next(iter(g.names))
    g.names[evil] = "</script><img src=x onerror=alert(1)>"
    html = sr.replay_html(g, height=780)
    assert html.count("</script>") == 1 and "<img src=x" not in html
    data = json.loads(html.split("const D = ", 1)[1].split(";\nconst P", 1)[0])
    assert data["away"] == g.away and len(data["plays"]) == len(g.plays)
    assert data["away_colors"][0].startswith("#") and data["fields"] == list(ss.BOX_FIELDS)
    for label in ("LAST PLAY", "Prev", "Play", "Next", "1x", "2x", "4x", 'type="range"', "<canvas", "Win Prob",
                  "rgba(10,14,22,0.78)", "blur(12px)", "rgba(255,255,255,0.12)", "#0B0E14", "rgba(255,255,255,0.07)",
                  "goalpost(", "family=Inter:wght@400;600;700;800&family=Teko:wght@600;700", "WIN PROBABILITY", "#0F1815",
                  "🎬 Exportar Video", "captureStream(EXPORT_FPS)", "MediaRecorder", "Grabando 1080p (${speed}x)... ", "`Jugada ${i + 1} / ${N}`", "Detener / Guardar",
                  "_at_${D.home}_sim.${ext}", 'id="bug"', 'id="clock"',
                  "INCOMPLETE", "setLineDash", "receiver_name", "rusher_name"):
        assert label in html
    assert "780px" in html


def test_export_button_lives_in_the_controls_and_names_the_file(games):
    g = games[0]
    html = sr.replay_html(g)
    data = json.loads(html.split("const D = ", 1)[1].split(";\nconst P", 1)[0])
    assert data["away_name"] == sr.team_name(g.away) and data["home_name"] == sr.team_name(g.home)
    ctrl = html.split('<div id="ctrl">', 1)[1].split('</div>\n      </div></div>', 1)[0]
    assert 'id="exp"' in ctrl and 'id="slider"' in ctrl
    assert "EXPORT_SPEED" not in html and "EXPORT_FPS = 60" in html and "EXPORT_BPS = 12000000" in html
    assert "EW = 1920, EH = 1080" in html
    mimes = html.split("function pickMime", 1)[1].split("]", 1)[0]
    assert mimes.index("video/mp4;codecs=avc1") < mimes.index("video/webm;codecs=vp9") < mimes.index("video/webm;codecs=vp8")
    # the compositor draws the full description (wrapped, not truncated) in the exported LAST PLAY bar
    assert "wrap(c, cap ? cap.text : say.text" in html
    assert sr.team_name("DET") == "Lions" and sr.team_name("XYZ") == "XYZ"


def test_team_colors_cover_the_league():
    teams = ["ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET", "GB", "HOU", "IND", "JAX",
             "KC", "LAC", "LA", "LV", "MIA", "MIN", "NE", "NO", "NYG", "NYJ", "PHI", "PIT", "SF", "SEA", "TB", "TEN", "WAS"]
    assert all(t in sr.TEAM_COLORS and t in sr.TEAM_NAMES for t in teams)
    assert sr.team_colors("XXX", 1)[0] == sr.DEFAULT_COLORS[1]


def test_replay_ticker_shows_the_full_play_by_play_description(games):
    g = games[1]
    html = sr.replay_html(g)
    data = json.loads(html.split("const D = ", 1)[1].split(";\nconst P", 1)[0])
    table = g.frame()["description"].tolist()                    # the "Play-by-play completo" column
    assert [p["description"] for p in data["plays"]] == table == [p["description"] for p in g.plays]
    assert "text: P[i].description" in html and "d.textContent = say.text;" in html       # rendered verbatim, no JS reformatting
    assert "headline" not in html and "short_description" not in html
    assert not {"headline", "summary", "short_description"} & set(data["plays"][0])   # no short per-play text
    desc_css = html.split("#desc {", 1)[1].split("}", 1)[0]
    assert "ellipsis" not in desc_css and "nowrap" not in desc_css    # long text wraps, never "..."
    assert any(len(t) > 45 for t in table) and any("pass" in t and " to " in t for t in table)
    # the narration is outside the field; the floating HUD keeps only the controls
    body = html.split("<body>", 1)[1]
    assert body.index('id="ticker"') < body.index('id="fieldwrap"') < body.index('id="hud"')
    hud = body.split('<div id="hud">', 1)[1].split("</div></div>", 1)[0]
    assert 'id="ctrl"' in hud and 'id="lp"' not in hud and 'id="desc"' not in hud


def test_ball_is_a_vector_football_in_the_live_view_and_the_export(games):
    html = sr.replay_html(games[0])
    ball = html.split("function drawFootball(ctx, x, y, angle, isAirborne", 1)[1].split("\n}\n", 1)[0]
    for part in ("rgba(0, 0, 0, 0.45)", "ctx.rotate(angle)", "#9E4B18", "#5E2A0B", "rgba(255, 255, 255, 0.85)", "ctx.lineWidth = 1.2",
                 "[-1.7, 0, 1.7]", "quadraticCurveTo"):              # shadow, heading, leather, outline, 3 stitches, stripes
        assert part in ball, part
    assert "ballDot" not in html
    # one frame() draws both the live field and the exported one; the name tag is painted after the ball
    frame = html.split("function frame(p, t, ms, set){", 1)[1].split("function stateAt(", 1)[0]
    assert "paintLines(s); paintDots(s); paintBall(s); paintTags(s);" in frame
    assert "putBall(ball," in html.split("function paintBall(", 1)[1].split("function paintTags(", 1)[0]
    assert "tag(label[0][0]" in html.split("function paintTags(", 1)[1].split("\n}\n", 1)[0]
    assert "drawFootball(ctx," in html.split("function putBall(", 1)[1].split("\n}\n", 1)[0]
    assert "frame(p, t);" in html.split("function renderFieldTo(", 1)[1].split("function compose(", 1)[0]


# ---------------------------------------------------------------- closing broadcast sequence
def test_quarter_scores_add_up_to_the_final(games, inputs):
    for g in games:
        q = g.quarter_scores
        assert q["quarters"][:4] == ["Q1", "Q2", "Q3", "Q4"]
        assert ("OT" in q["quarters"]) == any(p["quarter"] == "OT" for p in g.plays)
        assert sum(q["away"]) == g.away_score and sum(q["home"]) == g.home_score
        assert len(q["away"]) == len(q["home"]) == len(q["quarters"]) and min(q["away"] + q["home"]) >= 0
        for k, name in enumerate(q["quarters"]):                     # matches the scoring plays of that quarter
            rows = [p for p in g.plays if p["quarter"] == name]
            if rows:
                before = [p for p in g.plays if ss.QUARTERS.index(p["quarter"]) < k]
                start = before[-1]["away_score"] if before else 0
                assert q["away"][k] == rows[-1]["away_score"] - start
    plays = [{"quarter": "Q1", "away_score": 7, "home_score": 0}, {"quarter": "Q3", "away_score": 7, "home_score": 3},
             {"quarter": "Q4", "away_score": 10, "home_score": 3}, {"quarter": "OT", "away_score": 10, "home_score": 9}]
    assert ss.quarter_scores(plays) == {"quarters": ["Q1", "Q2", "Q3", "Q4", "OT"], "away": [7, 0, 0, 3, 0],
                                        "home": [0, 0, 3, 0, 6]}


def test_kicking_stats_match_the_scoring(games):
    for g in games:
        for side in ("away", "home"):
            k, t = g.kicking_stats[side], g.box_score["team"][side]
            assert g.box_score["kicking"][side] == k
            fgs = [p for p in g.plays if p["play_type"] == "field_goal" and p["possession"] == side]
            made = [p for p in fgs if p.get("scoring") == "fg"]
            assert (k["fg"], k["fga"]) == (len(made), len(fgs)) == (t["fg"], t["fga"])
            assert k["long"] == max((p["kick_yards"] for p in made), default=0)
            assert k["xpa"] == t["td"] + t["def_td"] and k["xp"] == t["xp"] <= k["xpa"]
    assert ss.kicking_stats({"away": {"fg": 1, "fga": 2, "fg_long": 51, "xp": 3, "xpa": 3}})["away"] == \
        {"fg": 1, "fga": 2, "long": 51, "xp": 3, "xpa": 3}


def test_win_prob_history_covers_every_snap(games):
    for g in games:
        h = g.win_prob_history
        assert len(h["away"]) == len(g.plays) + 1 and h["away"][0] == pytest.approx(g.pregame_win_prob_away)
        assert all(a + b == pytest.approx(1.0) for a, b in zip(h["away"], h["home"]))
        win = "away" if g.away_score > g.home_score else "home" if g.home_score > g.away_score else None
        assert h["winner"] == win
        series = h[win or "away"]
        assert h["start_win_prob"] == series[0] and h["lowest_win_prob"] == min(series) <= h["start_win_prob"]
        assert h["quarter_starts"]["Q1"] == 1 and list(h["quarter_starts"])[:4] == ["Q1", "Q2", "Q3", "Q4"]


def test_summary_10k_comes_from_the_monte_carlo_run(con, inputs, games):
    s = games[0].summary_10k
    assert s == inputs.summary_10k and s["n_trials"] == 2000
    sim = gs.simulate_game(inputs.game_id, con=con, seed=3, n_trials=2000, depth={})
    a, h = sim.teams[inputs.away]["points"], sim.teams[inputs.home]["points"]
    assert s["away_win_pct"] + s["home_win_pct"] == pytest.approx(100.0)
    assert s["home_win_pct"] == pytest.approx(100 * ((h > a).mean() + (h == a).mean() / 2))
    assert (s["avg_away_score"], s["avg_home_score"]) == pytest.approx((a.mean(), h.mean()))
    assert s["spread_source"] == "model" and 0 <= s["cover_pct"] <= 100       # fixture has no market spread
    # market spread (nflverse: home margin, + = home favoured)
    m = ss.sim_summary(sim, inputs.away, inputs.home, spread_line=3.5)
    assert (m["favorite"], m["spread_label"], m["spread_source"]) == (inputs.home, f"{inputs.home} -3.5", "market")
    assert m["cover_pct"] == pytest.approx(100 * ((h - a) > 3.5).mean())
    m = ss.sim_summary(sim, inputs.away, inputs.home, spread_line=-7.0)
    assert m["favorite"] == inputs.away and m["cover_pct"] == pytest.approx(100 * ((a - h) > 7.0).mean())
    assert ss.snap_inputs(gs.prepare_game(inputs.game_id, con=con, depth={}), inputs.away, inputs.home).summary_10k is None


def test_closing_sequence_is_in_the_replay_and_the_export(games):
    g = games[0]
    html = sr.replay_html(g)
    data = json.loads(html.split("const D = ", 1)[1].split(";\nconst P", 1)[0])
    c = data["closing"]
    assert c["quarter_scores"] == g.quarter_scores and c["summary_10k"]["n_trials"] == g.summary_10k["n_trials"]
    assert c["kicking_stats"] == g.kicking_stats and len(c["win_prob_history"]["away"]) == len(g.plays) + 1
    for label in ("🎬 Ver Resumen Final", "Win probability, every snap", "started at", "Box score", '"Passing"',
                  '"Rushing"', '"Receiving"', '"Kicking"', "Across all", "Average score:", "OUTRO_S1 = 4.5, OUTRO_S2 = 9.0",
                  "13.0", 'id="outrowrap"'):
        assert label in html, label
    # live: the last play hands over to the closing sequence; export: it is drawn on the 1080p compositor
    assert "if (cur >= N - 1) { startOutro(); return; }" in html
    export = html.split("async function exportVideo(){", 1)[1].split("$(\"exp\").dataset.title", 1)[0]
    assert "drawOutro(c," in export and "OUTRO_DUR * 1000" in export and "Resumen final" in export
    assert export.index("drawOutro(c,") < export.index("mr.stop(); return; }\n      requestAnimationFrame(step); return;")


def test_excluded_players_never_play_and_their_volume_moves(inputs):
    pl = inputs.players
    wr1 = pl[pl["position"] == "WR"].sort_values("target_share", ascending=False).iloc[0]
    team = wr1["team"]
    star = "Amon-Ra St. Brown"
    named = dataclasses.replace(inputs, players=pl.assign(player_name=np.where(pl["gsis_id"] == wr1["gsis_id"], star,
                                                                                    pl["player_name"])))
    for scenario in ("typical", "random"):
        g = ss.simulate_snap_by_snap(named, seed=5, scenario=scenario, excluded_players=[star])
        pid = wr1["gsis_id"]
        assert g.excluded == [star] and pid not in g.names
        assert all(pid not in (p["primary_player"], p["secondary_player"]) for p in g.plays)
        assert all(star not in p["description"] for p in g.plays)
        assert all(pid not in p["box_score"][side] for p in g.plays for side in ("away", "home"))
        assert pid not in g.box_score["away"] and pid not in g.box_score["home"]
    # the teammates absorb his share; team totals are kept; the input is not modified
    new, shown = ss.exclude_players(named, ["amon-ra st brown"])           # names match loosely
    assert shown == [star] and wr1["gsis_id"] not in set(new.players["gsis_id"])
    t_old, t_new = pl[pl["team"] == team], new.players[new.players["team"] == team]
    assert t_new["target_share"].sum() == pytest.approx(t_old["target_share"].sum())
    assert t_new["carry_share"].sum() == pytest.approx(t_old["carry_share"].sum())
    wr2 = t_old[(t_old["position"] == "WR") & (t_old["gsis_id"] != wr1["gsis_id"])]["gsis_id"].iloc[0]
    assert new.players.set_index("gsis_id").at[wr2, "target_share"] > t_old.set_index("gsis_id").at[wr2, "target_share"]
    assert wr1["gsis_id"] in set(named.players["gsis_id"])
    # unknown entries (already inactive upstream) are only listed; an excluded starting QB hands over
    same, shown = ss.exclude_players(inputs, ["Someone Inactive"])
    assert same is inputs and shown == ["Someone Inactive"]
    qb = pl[pl["is_starting_qb"].astype(bool) & (pl["team"] == team)]["gsis_id"].iloc[0]
    new, _ = ss.exclude_players(inputs, [qb])
    starters = new.players[new.players["is_starting_qb"].astype(bool) & (new.players["team"] == team)]
    assert qb not in set(starters["gsis_id"]) and len(starters) <= 1


# ======================================================================================
# Alignment with game_sim's player medians
# ======================================================================================
def test_starter_targets_cover_qb_rbs_wrs_and_te1(inputs):
    st = ss.starter_targets(inputs)
    p = inputs.players
    for side, team in (("away", inputs.away), ("home", inputs.home)):
        mine = {(s["role"], s["stat"]): s for s in st if s["team"] == team}
        r = p[p["team"] == team]
        want = {("QB", "pass_yds"), ("QB", "pass_tds"), ("QB", "rush_yds")}
        for pos, n, col, stats in (("RB", 2, "carry_share", ["rush_yds"]), ("WR", 2, "target_share", ["reception_yds", "receptions"]),
                                   ("TE", 1, "target_share", ["reception_yds", "receptions"])):
            have = min(n, int(((r["position"] == pos) & (r[col] > 0)).sum()))
            want |= {(f"{pos}{k + 1}", stat) for k in range(have) for stat in stats}
        assert set(mine) == want and {("RB1", "rush_yds"), ("WR1", "receptions")} <= want
        rb1 = r[r["position"] == "RB"].sort_values("carry_share", ascending=False).iloc[0]
        assert mine[("RB1", "rush_yds")]["gsis_id"] == str(rb1["gsis_id"])
        assert mine[("QB", "pass_yds")]["gsis_id"] == str(r[r["is_starting_qb"].astype(bool)].iloc[0]["gsis_id"])
        assert all(s["sd"] > 0 for s in mine.values())
    # after an exclusion the next man up becomes RB1
    rb1 = [s for s in st if s["role"] == "RB1" and s["side"] == "away"][0]
    less, _ = ss.exclude_players(inputs, [rb1["gsis_id"]])
    new = [s for s in ss.starter_targets(less) if s["role"] == "RB1" and s["side"] == "away"]
    assert not new or new[0]["gsis_id"] != rb1["gsis_id"]


def test_typical_loss_weights_score_and_starters(inputs):
    g = ss._Game(inputs, 5, record=False).run()
    st = ss.starter_targets(inputs)
    loss, score_err, player_err = ss.typical_loss(g, inputs, st)
    assert loss == pytest.approx(ss.TYPICAL_SCORE_WEIGHT * score_err + ss.TYPICAL_PLAYER_WEIGHT * player_err)
    assert (ss.TYPICAL_SCORE_WEIGHT, ss.TYPICAL_PLAYER_WEIGHT) == (0.15, 0.85)
    assert ss.typical_loss(g, inputs, [])[0] == pytest.approx(score_err)
    assert ss.MEDIAN_CANDIDATES == 5000 and ss.RECEIVER_WEIGHT == 2.0 and (ss.RB1_PENALTY, ss.OUTLIER_SD, ss.OUTLIER_PENALTY) == (0.10, 1.5, 0.30) and (ss.SCORE_BAND, ss.YARDS_BAND, ss.PASS_TD_BAND) == (4, 12, 1) and ss.ALTERNATIVE_CANDIDATES == 150
    # by hand: 7 points off on one side, everybody at his median but one 2-SD miss
    sd = {k: max(v, 1.0) for k, v in inputs.score_sd.items()}
    for side in ("away", "home"):
        g.score[side] = inputs.targets[f"{side}_points"] + (7 if side == "home" else 0)
        g.teams[side].sitting = set()
        g.box[side] = {}
    exact = [s | {"median": 0.0, "sd": 4.0} for s in st]
    exact[0]["median"] = 8.0
    total = sum(2 if s["role"] in ("WR1", "WR2", "TE1") else 1 for s in st)
    want = 0.15 * (7 / sd["home"]) / 2 ** 0.5 + 0.85 * 2 / total ** 0.5
    assert exact[0]["role"] == "QB" and ss.typical_loss(g, inputs, exact)[0] == pytest.approx(want)
    # the same miss by a top receiver, yards or receptions, counts twice as much (squared); by RB1 / RB2 it does not
    miss = lambda j: ss.typical_loss(g, inputs, [s | {"median": 8.0 if i == j else 0.0, "sd": 4.0} for i, s in enumerate(st)])[2]  # noqa: E731
    assert {s["role"] for s in st} == {"QB", "RB1", "RB2", "WR1", "WR2", "TE1"}
    for j, s in enumerate(st):
        assert miss(j) ** 2 * total == pytest.approx(8.0 if s["stat"] in ("reception_yds", "receptions") else 4.0)


@pytest.fixture(scope="module")
def typical_full(con):
    """The default typical game (up to 5,000 candidates, fixed seed) next to a 10,000-trial Monte Carlo run."""
    gid, home, away = con.execute("SELECT game_id, home_team, away_team FROM schedules WHERE week = ? ORDER BY game_id "
                                  "LIMIT 1", [UPCOMING_WEEK]).fetchone()
    prepared = gs.prepare_game(gid, con=con, depth={})
    sim = gs.simulate_game(gid, con=con, seed=3, n_trials=10_000, depth={})
    inp = ss.snap_inputs(prepared, away, home, sim)
    return inp, sim, ss.simulate_snap_by_snap(inp, scenario="typical")


def test_typical_starters_sit_inside_their_game_sim_p20_p80(typical_full):
    inp, sim, g = typical_full
    checked = 0
    for s in ss.starter_targets(inp):
        if (s["role"], s["stat"]) not in (("RB1", "rush_yds"), ("QB", "pass_yds")):
            continue
        row = g.box_score[s["side"]].get(s["gsis_id"])
        x = row[ss.BOX_FIELDS.index(ss.KEY_STATS[s["stat"]])] if row else 0
        lo, hi = np.percentile(sim.sample(s["gsis_id"], s["stat"]), [20, 80])
        assert lo <= x <= hi, f"{s['name']} {s['stat']} {x} outside game_sim P20-P80 [{lo}, {hi}]"
        checked += 1
    assert checked == 4                                             # both QBs and both RB1s


def test_typical_top_receivers_sit_inside_their_game_sim_p20_p80(typical_full):
    inp, sim, g = typical_full
    wr = [s for s in ss.starter_targets(inp) if s["role"] in ("WR1", "WR2") and s["stat"] == "reception_yds"]
    assert len(wr) == 4                                             # WR1 and WR2 of both teams
    for s in wr:
        x = g.box_score[s["side"]].get(s["gsis_id"], [0] * len(ss.BOX_FIELDS))[ss.BOX_FIELDS.index("rec_yds")]
        lo, hi = np.percentile(sim.sample(s["gsis_id"], "reception_yds"), [20, 80])
        assert lo <= x <= hi, f"{s['name']} {x} outside game_sim P20-P80 [{lo}, {hi}]"


def test_typical_checks_every_player_against_his_median(typical_full):
    """Bench players and the backs' receptions too: nobody shown far from what game_sim expects of him."""
    inp, sim, g = typical_full
    everyone = ss.all_targets(inp)
    want = {(p, s) for p in inp.players.loc[(inp.players["target_share"] > 0) & (inp.players["position"] != "QB"), "gsis_id"]
            for s in ("reception_yds", "receptions")}
    assert want <= {(s["gsis_id"], s["stat"]) for s in everyone}
    assert {(s["gsis_id"], s["stat"]) for s in ss.starter_targets(inp)} < {(s["gsis_id"], s["stat"]) for s in everyone}
    for s in everyone:
        x = g.box_score[s["side"]].get(s["gsis_id"], [0] * len(ss.BOX_FIELDS))[ss.BOX_FIELDS.index(ss.KEY_STATS[s["stat"]])]
        assert s["median"] == pytest.approx(np.median(sim.sample(s["gsis_id"], s["stat"])))
        assert abs(x - s["median"]) <= 2.0 * s["sd"], f"{s['name']} {s['stat']} {x} vs {s['median']}"


def test_an_outlier_costs_by_how_far_he_is(inputs):
    g = ss._Game(inputs, 5, record=False).run()
    side, pid = "home", str(inputs.players.loc[inputs.players["team"] == inputs.home, "gsis_id"].iloc[0])
    g.teams[side].sitting = set()
    g.box[side][pid] = [0] * len(ss.BOX_FIELDS)
    g.box[side][pid][ss.BOX_FIELDS.index("rec_yds")] = 75
    s = {"side": side, "gsis_id": pid, "stat": "reception_yds", "median": 20.0, "sd": 22.0}
    assert ss.outlier_excess(g, [s]) == pytest.approx(2.5 - 1.5) and ss.outlier_excess(g, [s | {"median": 45.0}]) == 0
    assert ss.typical_penalty(g, [s]) - ss.typical_penalty(g) == pytest.approx(0.30)


def test_targets_and_yards_per_target_are_game_sims(con, inputs):
    """Same target share and yards per target as game_sim for every receiver, also once a filler is out, and the snaps
    really hand the targets out that way: no drift towards backs or third receivers."""
    prepared = _with_filler(con, inputs)
    pools = [(gs.prepare_game(inputs.game_id, con=con, depth={}), None),
             (prepared, ss.season_players(con, inputs.game_id, [inputs.away, inputs.home]))]
    for prep, played in pools:
        inp = ss.snap_inputs(prep, inputs.away, inputs.home, played=played)
        want = prep.players
        if played:
            want = gs.drop_fillers(want, played)
        want = want[want["active"].astype(bool) & (want["position"] != "QB") & (want["target_share"] > 0)].set_index("gsis_id")
        assert "RANDALL" not in want.index
        for t in ss.settled_teams(inp).values():
            w = want[want["team"] == t.team]
            ids = t.recv["gsis_id"].tolist()
            assert set(ids) == set(w.index)
            assert t.tw == pytest.approx((w["target_share"] / w["target_share"].sum()).loc[ids].to_numpy())
            assert (t.recv["catch_rate"] * t.ypr).to_numpy() == pytest.approx((w["catch_rate"] * w["ypr"]).loc[ids].to_numpy())
    teams, tgt = ss.settled_teams(inp), ss.BOX_FIELDS.index("tgt")
    games = [ss._Game(inp, s, record=False, teams=teams).run() for s in range(150)]
    for side, t in teams.items():
        n = np.array([sum(g.box[side][str(i)][tgt] for g in games if str(i) in g.box[side]) for i in t.recv["gsis_id"]], float)
        assert np.abs(n / n.sum() - t.tw).max() < 0.03


def test_typical_starters_are_within_15_yards_of_their_medians(typical_full):
    """The default search on the default seed: QB, RB1, WR1, WR2 and TE1 of both teams within 15 yards of their
    10,000-trial medians, both scores within 4 points, and the Monte Carlo favourite wins."""
    inp, sim, g = typical_full
    stat = {"QB": "pass_yds", "RB1": "rush_yds", "WR1": "reception_yds", "WR2": "reception_yds", "TE1": "reception_yds"}
    checked = 0
    for s in ss.starter_targets(inp):
        x = g.box_score[s["side"]].get(s["gsis_id"], [0] * len(ss.BOX_FIELDS))[ss.BOX_FIELDS.index(ss.KEY_STATS[s["stat"]])]
        med = np.median(sim.sample(s["gsis_id"], s["stat"]))
        if stat.get(s["role"]) == s["stat"]:
            assert abs(x - med) <= 15, f"{s['name']} {s['stat']} {x} vs {med}"
            checked += 1
        elif s["stat"] == "pass_tds":
            assert abs(x - med) <= 1
    assert checked == 10
    home, away = sim.teams[inp.home]["points"], sim.teams[inp.away]["points"]
    assert abs(g.home_score - np.median(home)) <= 4 and abs(g.away_score - np.median(away)) <= 4
    fav = "home" if (home > away).mean() + (home == away).mean() / 2 >= 0.5 else "away"
    assert ss.favorite_side(inp) == fav and (g.home_score > g.away_score if fav == "home" else g.away_score > g.home_score)
    assert "favorito del modelo" in g.note and "titulares" in g.note
    base = ss.scenario_seed(inp.game_id, "typical")
    assert base <= g.seed < base + ss.MEDIAN_CANDIDATES


def test_typical_stops_at_the_first_seed_inside_every_band(inputs, monkeypatch):
    """Medians set to what seed 47 does: the search must take it, and play nothing after it."""
    st, target = ss.starter_targets(inputs), ss._Game(inputs, 47, fast_stats_only=True).run()
    med = {k: dict(v) for k, v in inputs.player_medians.items()}
    for s in st:
        med[s["gsis_id"]][s["stat"]] = (float(ss._starter_value(target, s)), *med[s["gsis_id"]][s["stat"]][1:])
    home_wins = target.score["home"] > target.score["away"]
    assert target.score["home"] != target.score["away"]
    inp = dataclasses.replace(inputs, player_medians=med, summary_10k={"home_win_pct": 60.0 if home_wins else 40.0},
                              targets=inputs.targets | {f"{k}_points": float(v) for k, v in target.score.items()})
    played, init = [], ss._Game.__init__
    monkeypatch.setattr(ss._Game, "__init__", lambda self, i, seed, *a, **k: (played.append((seed, k)), init(self, i, seed, *a, **k))[1])
    seed, tail, note = ss._pick_typical(inp, 40, 500)
    assert (seed, tail) == (47, None) and "dentro del margen" in note
    assert [s for s, _ in played] == list(range(40, 48)) and all(k["fast_stats_only"] for _, k in played)


def test_band_misses_take_the_worst_starter(inputs):
    st, g = ss.starter_targets(inputs), ss._Game(inputs, 5, fast_stats_only=True).run()
    bands = ss.typical_bands(inputs, st)
    assert len(bands) == 2 + 2 * 7                                      # scores; pass yards and TDs, RB1, RB2, WR1, WR2, TE1
    exact = [b | {"median": x} for b, x in zip(bands, ss._band_values(g, bands))]
    assert ss.band_misses(g, exact) == (0, 0)
    for i, b in enumerate(exact):
        off = [x | {"median": x["median"] + 2 * x["band"]} if i == j else x for j, x in enumerate(exact)]
        assert ss.band_misses(g, off) == ((2, 0) if b["role"] == "score" else (0, 2))


@pytest.mark.parametrize("home_pct, fav", [(50.0, "home"), (62.0, "home"), (49.9, "away"), (10.0, "away")])
def test_typical_fallback_is_the_cheapest_game_the_favorite_wins(inputs, monkeypatch, home_pct, fav):
    inp = dataclasses.replace(inputs, summary_10k={"home_win_pct": home_pct, "away_win_pct": 100 - home_pct})
    assert ss.favorite_side(inp) == fav and ss.favorite_side(dataclasses.replace(inputs, summary_10k=None)) is None
    monkeypatch.setattr(ss, "TAIL_DRAWS", 0)
    pool = {s: ss._Game(inp, s, record=False).run() for s in range(40, 80)}
    wins = [s for s, g in pool.items() if (g.score["home"] - g.score["away"]) * (1 if fav == "home" else -1) > 0]
    seed, tail, note = ss._pick_typical(inp, 40, 40)
    assert seed == min(wins, key=lambda s: _cost(pool[s], inp)) and tail is None and "favorito" in note
    lost = next(s for s in pool if s not in wins)
    assert ss._pick_typical(inp, lost, 1)[0] == lost and "favorito" not in ss._pick_typical(inp, lost, 1)[2]


def test_light_mode_and_redrawn_fourth_quarters_replay_exactly(inputs):
    """The search plays light games and forks them at the 4th quarter; the recorded game has to be the same one."""
    for seed in range(12):
        start = ss._Game(inputs, seed, fast_stats_only=True).start().play(until=4)
        before = ss._copied([start.score, start.box, start.team_box])
        fork, full = start.fork(900 + seed).play(), ss._Game(inputs, seed, tail_seed=900 + seed).run()
        assert (fork.score, fork.box, fork.team_box) == (full.score, full.box, full.team_box) and not fork.plays
        assert [start.score, start.box, start.team_box] == before
        whole, light = ss._Game(inputs, seed).run(), start.play()
        assert (light.score, light.box, light.team_box) == (whole.score, whole.box, whole.team_box)
        text = lambda g: [p["description"] for p in g.plays if p["quarter"] in ("Q1", "Q2", "Q3")]                # noqa: E731
        assert text(full) == text(whole) and all(p["description"] and p["clock"] for p in full.plays)


def _with_filler(con, inputs):
    """game_sim's prepared game with a rookie back who has not played all season, as Randall in Baltimore."""
    prepared = gs.prepare_game(inputs.game_id, con=con, depth={})
    p = prepared.players
    back = p[(p["team"] == inputs.away) & (p["position"] == "RB") & p["active"].astype(bool)].iloc[0]
    filler = pd.DataFrame([{**back, "gsis_id": "RANDALL", "player_name": "Adam Randall", "carry_share": 0.04, "target_share": 0.02,
                            "is_starting_qb": False}])
    return dataclasses.replace(prepared, players=pd.concat([p, filler], ignore_index=True),
                               adjustments_flags={**prepared.adjustments_flags, "drop_fillers": False})


def test_only_active_players_of_player_sim_take_part(con, inputs):
    prepared = _with_filler(con, inputs)
    p = prepared.players
    active = set(p.loc[p["active"].astype(bool), "gsis_id"].astype(str))
    some = p.loc[p["active"].astype(bool) & (p["team"] == inputs.home) & (p["position"] == "WR"), ["gsis_id", "player_name"]].iloc[0]
    returners = {t: [("CORNERBACK", "Not Simulated"), (str(some.gsis_id), some.player_name)] for t in (inputs.away, inputs.home)}
    played = ss.season_players(con, inputs.game_id, [inputs.away, inputs.home])
    assert set(played) == {inputs.away, inputs.home} and "RANDALL" not in played[inputs.away]
    build = lambda **kw: ss.snap_inputs(prepared, inputs.away, inputs.home, returners=returners, **kw)  # noqa: E731
    assert "RANDALL" in set(build().players["gsis_id"])
    inp = build(played=played)
    seen = set()
    for seed in range(30):
        g = ss.simulate_snap_by_snap(inp, seed=seed, scenario="random", calibrate_points=False)
        seen |= set(g.box_score["away"]) | set(g.box_score["home"])
        for x in g.plays:
            seen |= {*(x["formation_players"] or []), x["primary_player"], x["secondary_player"], x["returner_player"]} - {None}
    assert seen < active and "RANDALL" not in seen and "CORNERBACK" not in seen
    for c in ("target_share", "carry_share"):                                  # his share goes to the teammates
        assert inp.players.groupby("team")[c].sum().to_dict() == pytest.approx(build().players.groupby("team")[c].sum().to_dict())


def test_fillers_who_must_stay(con, inputs):
    row = inputs.players.iloc[0]
    team = pd.DataFrame([{**row, "team": "BAL", "gsis_id": n, "player_name": n, "position": p, "target_share": t, "carry_share": c}
                         for n, p, t, c in (("qb", "QB", 0.0, 0.05), ("rb", "RB", 0.05, 0.6), ("back", "RB", 0.02, 0.04), ("star", "WR", 0.2, 0.0),
                                            ("wr", "WR", 0.3, 0.0), ("te", "TE", 0.05, 0.0))])
    left = lambda played: set(ss.drop_fillers(team, played)["gsis_id"])        # noqa: E731
    assert left({"BAL": frozenset({"rb", "wr"})}) == {"qb", "rb", "star", "wr", "te"}      # a new QB, a star coming back, the only tight end
    assert ss.drop_fillers(team, {}) is team and ss.drop_fillers(team, {"BAL": frozenset(team["gsis_id"])}) is team


def test_season_players_need_games_and_ignore_later_ones(con, inputs):
    second = con.execute("SELECT game_id, home_team FROM schedules WHERE week = 2 LIMIT 1").fetchone()
    assert ss.season_players(con, second[0], [second[1]]) == {}                 # one game played: too early to tell
    db = duckdb.connect()
    db.execute("CREATE TABLE schedules AS SELECT 'g' || i AS game_id, 2026 AS season, DATE '2026-09-01' + CAST(i * 7 AS INT) AS game_date, 'BAL' AS home_team, 'PIT' AS away_team FROM range(6) t(i)")
    assert ss.season_players(db, "g4", ["BAL"]) == {}
    db.execute("CREATE TABLE skill_games AS SELECT 'p' || i AS gsis_id, 'g' || i AS game_id, 'BAL' AS team FROM range(6) t(i)")   # deploy database
    assert ss.season_players(db, "g4", ["BAL", "CIN"]) == {"BAL": frozenset({"p0", "p1", "p2", "p3"})}


def test_one_back_left_keeps_the_formation_real(inputs):
    """Two backs or five receivers only when the team has them: the look adapts to who is active."""
    p = inputs.players
    mine = p[p["team"] == inputs.home]
    few = pd.concat([mine[mine["position"] == q].head(n) for q, n in (("QB", 1), ("RB", 1), ("WR", 3), ("TE", 1))])
    inp = dataclasses.replace(inputs, players=pd.concat([p[p["team"] != inputs.home], few], ignore_index=True))
    allowed = set(few["gsis_id"].astype(str))
    for seed in range(5):
        for x in ss.simulate_snap_by_snap(inp, seed=seed, scenario="random", calibrate_points=False).plays:
            if x["offense"] == inputs.home and x["personnel"]:
                assert set(x["formation_players"]) <= allowed and x["personnel"][0] <= "1" and x["personnel"][1] <= "1"


def test_shared_teams_play_the_same_games(inputs):
    settled = ss.probable_lineup(_cincinnati(inputs))
    assert ss.settled_teams(_cincinnati(inputs)) is None                      # Brown in doubt: drawn game by game
    for inp in (inputs, settled):
        teams = ss.settled_teams(inp)
        for seed in range(15):
            a, b = ss._Game(inp, seed, record=False, teams=teams).run(), ss._Game(inp, seed, record=True).run()
            assert a.score == b.score and a.box == b.box


def test_formations_do_not_move_the_averages(inputs):
    """Every player's yards per target / carry come from the same distribution in every look, and over many games his
    share of the targets and the team's pass rate are those without formations."""
    tilted = dataclasses.replace(inputs, formations={t: _book(0.55, (0.5, 0.3, 0.15, 0.05), (0.3, 0.4, 0.3, 0.0))
                                                     for t in (inputs.home, inputs.away)})
    tgt, att, car = (ss.BOX_FIELDS.index(f) for f in ("tgt", "att", "car"))
    got = []
    for inp in (inputs, tilted):
        teams, box = ss.settled_teams(inp), {}
        for seed in range(250):
            for side, rows in ss._Game(inp, seed, record=False, teams=teams).run().box.items():
                for x, r in rows.items():
                    box[side, x] = box.get((side, x), 0) + np.array(r)
        assert all((teams[s].ypr == ss._Team(inputs, teams[s].team, np.random.default_rng(0)).ypr).all() for s in teams)
        got.append((box, {s: sum(b for (z, _), b in box.items() if z == s) for s in teams}))
    (a, ta), (b, tb) = got
    for s in ta:
        assert abs(ta[s][att] / (ta[s][att] + ta[s][car]) - tb[s][att] / (tb[s][att] + tb[s][car])) < 0.015
        for k in a:
            if k[0] == s:
                assert abs(a[k][tgt] / ta[s][tgt] - b[k][tgt] / tb[s][tgt]) < 0.02, k


def test_qb_carries_follow_the_game_sim_projection(inputs):
    """Scrambles count against the QB's carry share (game_sim's team carry pool), so his carries and rush
    yards across many games land on the Monte Carlo's instead of carry share + every scramble on top."""
    games = [ss._Game(inputs, 3000 + i, record=False).run() for i in range(120)]
    for side, team in (("away", inputs.away), ("home", inputs.home)):
        off = games[0].teams[side]
        qb = str(off.qb["gsis_id"])
        car = np.array([(g.box[side].get(qb) or [0] * len(ss.BOX_FIELDS))[ss.BOX_FIELDS.index("car")] for g in games])
        yds = np.array([(g.box[side].get(qb) or [0] * len(ss.BOX_FIELDS))[ss.BOX_FIELDS.index("rush_yds")] for g in games])
        med = inputs.player_medians[qb]["rush_yds"]
        assert abs(np.median(yds) - med[0]) <= 0.5 * med[1] + 5
        assert car.mean() < 8                                      # never the old doubled volume
        if off.qb_rush_j is not None:
            assert 0.0 <= off.scramble_keep <= 1.0
            assert off.dw.sum() == pytest.approx(1.0) and off.dw[off.qb_rush_j] <= off.cw[off.qb_rush_j] + 1e-12


def test_pocket_qb_scrambles_are_mostly_handed_back(inputs):
    """A QB with a tiny carry share keeps only c / f of the scrambles and gets no designed run."""
    p = inputs.players.copy()
    qb = p["is_starting_qb"].astype(bool) & (p["team"] == inputs.away)
    p.loc[qb, "carry_share"] = 0.005
    inp = dataclasses.replace(inputs, players=p)
    off = ss._Game(inp, 1, record=False).teams["away"]
    assert off.qb_rush_j is not None and off.scramble_keep < 0.5 and off.dw[off.qb_rush_j] == 0.0
    yds = [(g.box["away"].get(str(off.qb["gsis_id"])) or [0] * 12)[ss.BOX_FIELDS.index("rush_yds")]
           for g in (ss._Game(inp, 4000 + i, record=False).run() for i in range(60))]
    assert np.median(yds) < 15 and max(yds) < 60


# ---------------------------------------------------------------- penalties, first downs, 4th-down decisions
def test_penalties_come_at_the_league_rate(games):
    flags = [p for g in games for p in g.plays if p["is_penalty"]]
    per_team = 150 * len(flags) / sum(len(g.plays) for g in games) / 2     # per 150 snaps: this league plays ~110
    assert 5.3 <= per_team <= 7.5, per_team                          # accepted, 2024-26: 6.2-6.8
    assert sum(ss.PENALTY_TARGETS.values()) / 2 == pytest.approx(6.1, abs=0.3)
    assert set(ss.PENALTY_RATES) == set(ss.PENALTY_TARGETS)
    types = {p["penalty_type"] for p in flags}
    assert {"False start", "Offside", "Delay of game", "Offensive holding", "Defensive pass interference",
            "Unnecessary roughness"} <= types <= set(ss.PENALTY_TARGETS)
    for g in games:
        for p in g.plays:
            if not p["is_penalty"]:
                assert p["penalty_type"] is p["penalty_summary"] is p["nullified"] is None and p["play_type"] != "penalty"


def test_penalties_move_the_ball_and_the_down(games):
    seen = {"pre": 0, "replay": 0, "auto": 0, "added": 0}
    for g in games:
        for prev, a, b in zip([None, *g.plays], g.plays, g.plays[1:]):
            if not a["is_penalty"]:
                continue
            y, side = a["penalty_yards"], a["penalty_team"]
            assert y and (y < 0) == (side == a["possession"])         # against the team that fouled
            assert a["description"].endswith(f"{a['penalty_type']} on {ss.TEAM_CITIES.get(g.away if side == 'away' else g.home)}")
            assert a["penalty_summary"].startswith(f"{abs(y)} yard")
            room = a["yardline"] if y < 0 else 100 - a["yardline"]
            if a["play_type"] != "penalty":                          # personal foul: the play counts, then the yards
                assert a["penalty_type"] in ss.PERSONAL_FOULS and a["nullified"] is None
                if b["quarter"] == a["quarter"]:
                    assert b["possession"] == a["possession"] and b["yardline"] == a["yardline"] + a["yards_gained"] + y
                    if y > 0:
                        assert a["is_first_down"] and b["down"] == 1 and "automatic 1st down" in a["penalty_summary"]
                    seen["added"] += 1
                continue
            before = prev["box_score"] if prev else None             # no play: nothing is credited
            assert a["yards_gained"] == 0 and a["scoring"] is None and a["primary_player"] is None
            assert before is None or a["box_score"] == before
            if a["penalty_type"] in ss.PRE_SNAP_FOULS:
                assert a["nullified"] is None and a["intended"] and not a["is_going_for_it"] and b["clock"] == a["clock"]
                assert y == np.sign(ss.PRE_SNAP_FOULS[a["penalty_type"]]) * min(5, room // 2)
                seen["pre"] += 1
            else:
                assert a["nullified"]["play_type"] in ("rush", "pass_complete", "pass_incomplete", "interception", "sack", "touchdown")
            if b["quarter"] != a["quarter"]:
                continue
            assert b["possession"] == a["possession"] and b["yardline"] == a["yardline"] + y
            if a["is_first_down"]:
                assert b["down"] == 1 and b["distance"] == min(10, 100 - b["yardline"])
                seen["auto"] += a["nullified"] is not None
            else:
                assert (b["down"], b["distance"]) == (a["down"], a["distance"] - y)
                assert a["penalty_summary"].endswith(f"replay {ss._ordinal(a['down'])} down")
                seen["replay"] += a["nullified"] is not None
            if a["penalty_type"] == "Defensive pass interference":   # spot foul
                assert y == a["nullified"]["air_yards"] and a["is_first_down"]
            elif a["penalty_type"] in ss.OFFENSIVE_FOULS:
                assert y == -min(ss.OFFENSIVE_FOULS[a["penalty_type"]], room // 2)
    assert all(v >= 10 for v in seen.values()), seen


def _spot(inputs, down, distance, yardline):
    g = ss._Game(inputs, 1)
    g.second_half_receiver, g.poss = "home", "away"
    g.down, g.distance, g.yardline = down, distance, yardline
    return g


@pytest.mark.parametrize("foul, start, after, summary, first", [
    ("False start", (1, 10, 40), (1, 15, 35), "5 yards, replay 1st down", False),
    ("Delay of game", (3, 2, 6), (3, 5, 3), "3 yards, replay 3rd down", False),       # half the distance
    ("Offside", (2, 8, 40), (2, 3, 45), "5 yards, replay 2nd down", False),
    ("Encroachment", (3, 4, 40), (1, 10, 45), "5 yards, 1st down", True)])
def test_pre_snap_fouls(inputs, monkeypatch, foul, start, after, summary, first):
    monkeypatch.setattr(ss, "PENALTY_RATES", {k: float(k == foul) for k in ss.PENALTY_RATES})
    g = _spot(inputs, *start)
    g._snap()
    p = g.plays[-1]
    assert (g.down, g.distance, g.yardline) == after and g.clock == ss.QUARTER_SECONDS and g.box == {"away": {}, "home": {}}
    assert (p["penalty_summary"], p["is_first_down"], p["is_penalty"]) == (summary, first, True)


def test_declined_and_wiped_out_plays(inputs):
    g = _spot(inputs, 2, 10, 50)
    before = g._state()
    td = {"type": "touchdown", "family": "rush", "yards": 50, "score": "td", "desc": "X runs up the middle for 50 yards, TOUCHDOWN (extra point good)",
          "primary": "p", "secondary": None, "air": None, "direction": "middle"}
    g.score["away"], g.poss = 7, "home"
    assert g._live_penalty("Offensive holding", before, {}, td, False)       # the score comes off the board
    assert g.score["away"] == 0 and (g.poss, g.down, g.distance, g.yardline) == ("away", 2, 20, 40)
    assert "TOUCHDOWN" not in td["desc"] and "nullified" in td["desc"] and td["nullified"]["yards"] == 50
    g = _spot(inputs, 2, 10, 50)
    sack = {"type": "sack", "yards": -8, "score": None, "desc": "", "primary": "p", "secondary": None, "air": None, "direction": None}
    assert not g._live_penalty("Offensive holding", g._state(), {}, sack, False) and sack["type"] == "sack"   # declined


def test_first_down_and_going_for_it_flags(games):
    firsts = gambles = 0
    for g in games:
        for p in g.plays:
            t = p["play_type"]
            if t in ("rush", "pass_complete") and p["yards_gained"] >= p["distance"] and not p["scoring"]:
                assert p["is_first_down"]
                firsts += 1
            elif not p["is_penalty"]:
                assert not p["is_first_down"], p
            assert p["is_going_for_it"] == (p["down"] == 4 and (p["intended"] or t) not in ("punt", "field_goal")
                                             and "kneel" not in p["description"]), p
            gambles += p["is_going_for_it"]
    assert firsts / len(games) > 20 and gambles > 10


@pytest.mark.parametrize("call, going", [("rush", True), ("pass", True), ("kneel", False), ("punt", False), ("field_goal", False)])
def test_going_for_it_is_every_real_fourth_down_attempt(inputs, monkeypatch, call, going):
    monkeypatch.setattr(ss, "PENALTY_RATES", dict.fromkeys(ss.PENALTY_RATES, 0.0))
    for down in (3, 4):
        g = _spot(inputs, down, 2, 92)                                # 4th & 2 at the opponent's 8
        monkeypatch.setattr(g, "_decide", lambda: call)
        g._snap()
        p = [x for x in g.plays if x["play_type"] != "extra_point"][-1]
        assert p["is_going_for_it"] is (going and down == 4) and p["down"] == down
        assert (p["play_type"] in ("punt", "field_goal")) == (call in ("punt", "field_goal"))
        assert ("kneels" in p["description"]) == (call == "kneel")
    monkeypatch.setattr(ss, "PENALTY_RATES", {k: float(k == "False start") for k in ss.PENALTY_RATES})
    g = _spot(inputs, 4, 2, 50)
    monkeypatch.setattr(g, "_decide", lambda: call)
    if call != "kneel":                                               # flag before the snap: what they had called
        g._snap()
        assert g.plays[-1]["play_type"] == "penalty" and g.plays[-1]["is_going_for_it"] is going


def test_kneels_and_spikes_are_not_going_for_it():
    assert not ss.goes_for_it(4, "rush", "Burrow kneels for -1 yard")
    assert not ss.goes_for_it(4, "pass_incomplete", "Burrow spikes the ball")
    assert not ss.goes_for_it(4, "kneel") and not ss.goes_for_it(4, "spike") and not ss.goes_for_it(4, "punt")
    assert ss.goes_for_it(4, "rush", "Brown runs up the middle for 2 yards")
    assert ss.goes_for_it(4, "pass_complete", "Burrow pass to Chase for 9 yards, tackled by Spikes")
    assert ss.goes_for_it(4, "sack", "Burrow sacked for -7 yards") and not ss.goes_for_it(3, "rush", "Brown runs for 2 yards")


def test_every_touchdown_is_followed_by_its_extra_point(games):
    made = missed = 0
    for g in games:
        prev = {"away": 0, "home": 0}
        for i, p in enumerate(g.plays):
            now = {s: p[f"{s}_score"] for s in ("away", "home")}
            if p["play_type"] == "extra_point":
                td = g.plays[i - 1]
                assert td["scoring"] in ("td", "def_td") and p["quarter"] == td["quarter"] and _secs(p["clock"]) <= _secs(td["clock"])
                assert p["pat_good"] in (True, False) and p["down"] is p["distance"] is None and p["yardline"] == 85
                assert p["description"].endswith("extra point is " + ("GOOD" if p["pat_good"] else "NO GOOD"))
                assert p["scoring"] == ("xp" if p["pat_good"] else None) and not p["is_going_for_it"]
                made, missed = made + p["pat_good"], missed + (not p["pat_good"])
            else:
                assert p["pat_good"] is p["kicker_name"] is None
            if p["scoring"] in ("td", "def_td"):
                side = p["possession"] if p["scoring"] == "td" else ss._other(p["possession"])
                pat = g.plays[i + 1]                                          # 6, then 1 more only if the kick is good
                assert pat["play_type"] == "extra_point" and pat["possession"] == side
                assert now[side] == prev[side] + 6 and now[ss._other(side)] == prev[ss._other(side)]
                assert pat[f"{side}_score"] == prev[side] + 6 + pat["pat_good"]
                assert "extra point" not in p["description"] and p["description"].endswith("TOUCHDOWN")
            prev = now
        assert {s: g.kicking_stats[s]["xpa"] for s in prev} == \
            {s: sum(p["play_type"] == "extra_point" and p["possession"] == s for p in g.plays) for s in prev}
    assert made > 50 and missed > 0


def test_extra_points_name_the_teams_kicker(inputs):
    con = duckdb.connect()
    con.execute("CREATE TABLE player_weekly (gsis_id VARCHAR, player_display_name VARCHAR, team VARCHAR, game_date DATE, pat_att INT)")
    con.executemany("INSERT INTO player_weekly VALUES (?, ?, ?, ?, ?)", [
        ("k1", "Old Boot", inputs.home, "2026-10-01", 5), ("k2", "New Leg", inputs.home, "2026-11-01", 1),
        ("k3", "Late Foot", inputs.home, "2026-12-06", 3)])
    ks = ss.place_kickers(con, [inputs.away, inputs.home], "2026-12-06")
    assert ks == {inputs.home: [("k2", "New Leg"), ("k1", "Old Boot")]} and ss.punt_returners(con, [inputs.home], "2026-12-06") == {}
    seen = set()
    for seed in range(4):
        g = ss.simulate_snap_by_snap(dataclasses.replace(inputs, kickers=ks), seed=seed, scenario="random", calibrate_points=False)
        for p in g.plays:
            if p["play_type"] == "extra_point":
                seen.add((p["possession"], p["kicker_name"], p["description"].split(" extra point")[0]))
    assert seen == {("home", "Leg", "Leg"), ("away", None, inputs.away)}


def test_pass_line_turns_solid_only_when_caught(games):
    html = sr.replay_html(games[0])
    assert "s.complete ? null : [6, 6]" in html.split("function paintLines(", 1)[1].split("\n", 1)[0]
    assert html.count("complete = true") == 1
    assert "dashed = line(1); complete = true" in html.split("} else if (caught) {", 1)[1].split("} else if", 1)[0]


def test_place_kicks_spin_and_good_ones_leave_a_solid_team_line(games):
    html = sr.replay_html(games[0])
    kick = html.split("// field goal / extra point", 1)[1].split("const bg = ball", 1)[0]
    assert "spin = -k * Math.PI * 5" in kick and "made = good && k >= 1" in kick
    assert html.count("Math.PI * 5") == 1 and html.count("made = good") == 1                   # punts and passes do not tumble
    assert "ctx.rotate(spin)" in html.split("function drawFootball(", 1)[1].split("\n}\n", 1)[0]
    assert "if (s.made) stroke(s.dashed, scrimmage[s.side], 3, null" in html


def test_balls_in_the_air_leave_their_own_parabola(games):
    html = sr.replay_html(games[0])
    scene = html.split("function scene(", 1)[1].split("\nfunction ", 1)[0]
    assert "ARC_AIR = 8" in html and "deep = airYds >= ARC_AIR" in scene and scene.count("airTrail(at,") == 3       # passes, punts, posts
    assert "airTrail(at, fly)" in html.split("function kickFrame(", 1)[1].split("\nfunction ", 1)[0]
    assert "ballXY(p)" in html.split("function stroke(", 1)[1].split("\nconst ", 1)[0]
    assert "RIPPLE_MS = 300" in html and "since < RIPPLE_MS" in scene


def test_replay_sets_the_formation_types_the_play_and_holds_big_moments(games):
    html = sr.replay_html(games[0])
    fn = lambda name: html.split(f"function {name}(", 1)[1].split("\nfunction ", 1)[0]  # noqa: E731
    assert "SET_MS = 400" in html and "BEAT_MS = 350" in html and "formationTag(p," in fn("frame") and 'fx.kind === "set"' in fn("renderFieldTo")
    assert "tell(i, ph)" in fn("stage") and "SAY = tell(i, ph)" in fn("composeAt") and 'id="lastp">LAST PLAY<' in html
    beat = html.split("const bigMoment = ", 1)[1].split("const holdLen", 1)[0]
    assert "p.yards_gained >= 20" in beat and "goesForIt(p)" in beat and "next.possession !== p.possession" in beat
    assert "AMBIENT = 0.12" in html and html.count("AMBIENT)") == 3


@pytest.mark.parametrize("call, down, distance, yardline, u, look", [
    ("pass", 1, 10, 30, 0.0, "shotgun"), ("pass", 2, 1, 98, 0.0, "shotgun"), ("rush", 3, 4, 50, 0.0, "shotgun"),
    ("rush", 3, 2, 50, 0.9, "under_center"), ("rush", 1, 4, 96, 0.9, "under_center"), ("kneel", 3, 12, 50, 0.9, "under_center"),
    ("rush", 1, 10, 30, 0.1, "under_center"), ("rush", 1, 10, 30, 0.9, "shotgun")])
def test_alignment_follows_the_call_and_the_distance(call, down, distance, yardline, u, look):
    assert ss.alignment(call, down, distance, yardline, u) == look


def test_formation_labels():
    assert ss.formation_label("shotgun", 1, 1) == "Shotgun · 11 Personnel (3 WR)"
    assert ss.formation_label("shotgun", 0, 1) == "Shotgun · Empty (4 WR)"
    assert ss.formation_label("under_center", 1, 2) == "Under Center · 12 Personnel"
    assert ss.formation_label("under_center", 2, 1) == "Under Center · 21 Personnel"


def test_every_snap_has_the_formation_of_the_players_on_the_field(games):
    looks = set()
    for g in games:
        for p in g.plays:
            call = p["intended"] or p["play_type"]
            if call in ("punt", "field_goal", "extra_point"):
                assert p["formation_label"] is p["alignment"] is p["personnel"] is p["formation_players"] is None
                continue
            men = p["formation_players"]
            group = [ss.SKILL_GROUP.get(g.positions[x], "WR") for x in men]
            assert len(set(men)) == len(men) <= 5 and p["personnel"] == f"{group.count('RB')}{group.count('TE')}"
            ball = {x for x in (p["primary_player"], p["secondary_player"]) if x and g.positions[x] != "QB"}
            assert ball <= set(men), (p["description"], p["formation_label"])                  # who gets the ball lined up
            assert "kneels" in p["description"] or p["formation_label"] == ss.formation_label(p["alignment"], *map(int, p["personnel"]))
            if p["play_type"] in ("pass_complete", "pass_incomplete", "interception", "sack"):
                assert p["formation_label"].startswith("Shotgun · ")
            looks.add(p["formation_label"].split(" · ")[0])
    assert looks >= {"Shotgun", "Under Center"}


def _book(shotgun, mix, mix_uc=None):
    """A team that lines up like this in every situation; passes: 70% from the gun, 30% under center."""
    row = {"shotgun_rate": shotgun}
    for a, m, p in (("sg", mix, 0.7), ("uc", mix_uc or mix, 0.3)):
        row |= {f"p{n}_{a}": v for n, v in zip(("11", "12", "21", "_empty"), m)}
        row |= {f"pass{n}_{a}": p for n in ("11", "12", "21", "_empty")}
    return ss.FormationBook(dict.fromkeys(ss.SITUATION_USE, row))


HEAVY, SPREAD = (0.35, (0.25, 0.25, 0.50, 0.0)), (0.85, (0.85, 0.08, 0.03, 0.04))


def test_teams_line_up_as_their_real_rates(inputs):
    inp = dataclasses.replace(inputs, formations={inputs.home: _book(*HEAVY), inputs.away: _book(*SPREAD)})
    looks = {inputs.home: [], inputs.away: []}
    for seed in range(20):
        for p in ss.simulate_snap_by_snap(inp, seed=seed, scenario="random", calibrate_points=False).plays:
            if p["formation_label"] and p["formation_label"] != "Victory Formation":
                looks[p["offense"]].append((p["alignment"] == "under_center", p["personnel"][0] >= "2", p["personnel"] == "11"))
    heavy, spread = (np.mean(looks[t], axis=0) for t in (inputs.home, inputs.away))
    assert abs(heavy[0] - 0.65) < 0.05 and abs(spread[0] - 0.15) < 0.05       # under center, as drawn
    assert abs(heavy[1] - 0.50) < 0.05 and spread[1] < 0.10                   # 21 personnel
    assert spread[2] > heavy[2] + 0.4


def test_recording_a_game_with_real_rates_does_not_change_it(inputs):
    """The typical game is chosen among unrecorded games and then replayed: it must be the same one."""
    inp = dataclasses.replace(inputs, formations={inputs.home: _book(*HEAVY), inputs.away: _book(*SPREAD)})
    for seed in range(25):
        a, b = (ss._Game(inp, seed, record=r).run() for r in (False, True))
        assert a.score == b.score and a.box == b.box


def _cincinnati(inputs, backs=("Chase Brown", "Samaje Perine", "Tahj Brooks"), **book):
    """The home team as the Bengals of BAL @ CIN (2026 week 17): game_sim's shares, Brown 55% to play (ankle)."""
    row = inputs.players[inputs.players["team"] == inputs.home].iloc[0]
    men = [("Joe Burrow", "QB", 0.0, 0.078, 1.0), ("Samaje Perine", "RB", 0.30, 0.327, 1.0), ("Chase Brown", "RB", 0.109, 0.427, 0.55),
           ("Tahj Brooks", "RB", 0.024, 0.106, 0.73), ("Dohnte Meyers", "WR", 0.037, 0.018, 1.0), ("Colbie Young", "WR", 0.031, 0.017, 1.0),
           ("Ja'Marr Chase", "WR", 0.27, 0.0, 1.0), ("Tee Higgins", "WR", 0.13, 0.03, 1.0), ("Mike Gesicki", "TE", 0.09, 0.0, 1.0),
           ("Drew Sample", "TE", 0.06, 0.007, 1.0)]
    team = pd.DataFrame([{**row, "gsis_id": n, "player_name": n, "position": p, "target_share": t, "carry_share": c, "play_prob": q,
                          "is_starting_qb": p == "QB", "ypc": 4.2, "ypr": 10.0, "catch_rate": 0.7}
                         for n, p, t, c, q in men if p != "RB" or n in backs])
    players = pd.concat([inputs.players[inputs.players["team"] != inputs.home].assign(play_prob=1.0), team], ignore_index=True)
    return dataclasses.replace(inputs, players=players, availability=True, player_medians={},
                               formations={inputs.home: _book(0.5, (0.2, 0.2, 0.6, 0.0))})


def test_bengals_carries_go_to_chase_brown_and_no_receiver_is_a_back(inputs):
    inp = _cincinnati(inputs)
    car, two_backs = {}, 0
    for seed in range(30):
        g = ss.simulate_snap_by_snap(inp, seed=seed, scenario="random", calibrate_points=False)
        mine = {x: b[ss.BOX_FIELDS.index("car")] for x, b in g.box_score["home"].items()}
        assert any("Chase Brown" in (p["formation_players"] or []) for p in g.plays)      # 55% to play: he plays
        for x, n in mine.items():
            car[x] = car.get(x, 0) + n
        for p in g.plays:
            if p["offense"] == inputs.home and (p["personnel"] or "")[:1] == "2":
                two_backs += 1
                men = p["formation_players"]
                assert [g.positions[x] for x in men[:2]] == ["RB", "RB"] and sum(g.positions[x] == "RB" for x in men) == int(p["personnel"][0])
                if not p["is_penalty"] and p["primary_player"] != "Tahj Brooks" and p["secondary_player"] != "Tahj Brooks":
                    assert set(men[:2]) == {"Chase Brown", "Samaje Perine"}
    backs = {x: car[x] for x in ("Chase Brown", "Samaje Perine", "Tahj Brooks")}
    assert max(backs, key=backs.get) == "Chase Brown" and backs["Chase Brown"] > 0.45 * sum(backs.values())
    assert not {"Dohnte Meyers", "Colbie Young", "Drew Sample", "Ja'Marr Chase"} & {x for x, n in car.items() if n}
    assert car["Tee Higgins"] > 0 and two_backs > 100                         # above 2%: his sweeps stay


def test_backs_are_ordered_by_carry_share_and_shares_are_kept(inputs):
    inp = ss.probable_lineup(_cincinnati(inputs))
    t = ss._Team(inp, inputs.home, np.random.default_rng(0))
    assert t.skill()["RB"] == ["Chase Brown", "Samaje Perine", "Tahj Brooks"]  # Perine has more targets + carries
    before = inp.players[inp.players["team"] == inputs.home]
    assert abs(t.roster["carry_share"].sum() - before["carry_share"].sum()) < 1e-9
    assert ss.probable_lineup(inputs) is inputs or inputs.availability


def test_the_lead_back_leads_the_typical_game(inputs):
    inp, car = _cincinnati(inputs), ss.BOX_FIELDS.index("car")
    g = ss.simulate_snap_by_snap(inp, scenario="typical", n_candidates=60, calibrate_points=False)
    mine = {x: b[car] for x, b in g.box_score["home"].items() if g.positions[x] == "RB"}
    assert mine["Chase Brown"] == max(mine.values())


@pytest.mark.parametrize("tight_ends, expected", [(2, "12"), (1, "11")])
def test_one_healthy_back_turns_21_into_12_or_11(inputs, tight_ends, expected):
    inp = _cincinnati(inputs, backs=("Chase Brown",))
    if tight_ends == 1:
        inp = dataclasses.replace(inp, players=inp.players[inp.players["gsis_id"] != "Drew Sample"].reset_index(drop=True))
    assert ss.PACKAGES[ss._Team(ss.probable_lineup(inp), inputs.home, np.random.default_rng(0)).package(2)] == tuple(map(int, expected))
    for formations in (inp.formations, {}):
        g = ss.simulate_snap_by_snap(dataclasses.replace(inp, formations=formations), seed=1, scenario="random", calibrate_points=False)
        looks = {p["personnel"] for p in g.plays if p["offense"] == inputs.home and p["personnel"]}
        assert expected in looks and not any(x[0] == "2" for x in looks)


def test_formations_lean_on_the_call_without_moving_the_pass_rate():
    book = _book(0.6, (0.6, 0.25, 0.1, 0.05), (0.3, 0.45, 0.25, 0.0))
    for p in (0.02, 0.3, 0.57, 0.95):
        cum, passes = book.odds("early_down", p)
        share = np.diff([0.0, *cum])
        assert abs(share.sum() - 1) < 1e-9 and abs(share @ passes - p) < 1e-6
        rate = dict(zip(book.LOOKS, passes))
        assert rate["shotgun", 0] > rate["under_center", 1] and rate["shotgun", 3] == 1.0          # empty: always a pass
        assert p < 0.1 or rate["shotgun", 0] > p > rate["under_center", 1]
    share = np.array([0.24, 0.2, 0.12, 0.2, 0.05, 0.19])
    w = book.target_weights(share, ["WR", "WR", "WR", "TE", "TE", "RB"])
    assert np.allclose(w.sum(0), 1) and np.allclose(w @ book.pass_mix, share, atol=1e-6)           # nobody gains or loses targets
    assert w[2, 0] > share[2] > w[2, 1] and w[3, 1] > share[3] and w[5, 2] > share[5] and w[5, 3] == 0


def test_formation_situations():
    at = ss.formation_situation
    assert [at(1, 10, 30), at(2, 3, 85), at(3, 3, 85), at(3, 4, 50), at(4, 1, 60)] == \
        ["early_down", "red_zone", "third_short", "third_long", "third_short"]


def test_without_real_rates_the_game_is_the_same(inputs, con):
    assert ss.team_formations(con, inputs.game_id, [inputs.home, inputs.away]) == {} == inputs.formations


def test_line_of_scrimmage_wears_the_colour_of_the_team_with_the_ball(games):
    html = sr.replay_html(games[0])
    assert "yline(p.field_x, scrimmage[p.possession]" in html and "possession: B.possession, field_x" in html
    assert "scrimmage[op.kicking]" in html and "#3D8BFF" not in html


def test_special_scenes_always_play_at_1x(games):
    html = sr.replay_html(games[0])
    special = html.split("const isSpecial = ", 1)[1].split(";", 1)[0]
    for part in ('ph.kind === "open"', 'ph.kind === "card"', '!!signOf(P[i]) && ph.kind === "hold"', "isPosts(P[i])", '["sack", "interception"].includes(P[i].play_type)'):
        assert part in special, part
    assert "isSpecial(i, ph) ? 1 : speed" in html
    assert re.findall(r'data-s="([\d.]+)">([\d.]+)x<', html) == [(s, s) for s in ("1", "1.5", "2", "4")]
    loop = html.split("function loop(ts){", 1)[1].split("\nfunction ", 1)[0]
    assert "playMs += dt * effectiveSpeed(cur, ph)" in loop and "* speed" not in loop
    export = html.split("async function exportVideo(){", 1)[1].split("\n}", 1)[0]          # the video keeps the player's speed and rule
    assert "ms += dt * effectiveSpeed(i, ph)" in export and "* speed" not in export and "(1x)" not in export


def test_replay_celebrates_touchdowns_and_glows(games):
    html = sr.replay_html(games[0])
    fn = lambda name: html.split(f"function {name}(", 1)[1].split("\nfunction ", 1)[0]  # noqa: E731
    assert "PAT_MS = 1200" in html and "isPAT(p) ? PAT_MS" in html and 'return "EXTRA POINT"' in html
    assert "Math.tan(-10 * Math.PI / 180)" in html and "vivid[signSide(p)]" in fn("giantSign")
    signs = html.split("const signOf = ", 1)[1].split("const signSide", 1)[0]
    assert re.findall(r'"([A-Z][A-Z ]+)"', signs) == ["TOUCHDOWN", "SACK", "INTERCEPTION", "FIELD GOAL"]
    assert "if (signOf(play)) chip = null;" in fn("scene")            # no small tag repeating a sign
    assert 'p.play_type === "interception" ? other(p.possession) : scoreSide(p)' in html      # the defence's colour
    assert "giantSign(p" in fn("frame")                          # one frame() for the live field and the video
    assert '"TOUCHDOWN"' not in html.split("const scoreLabel", 1)[1].split("\n", 1)[0]          # no small pill any more
    assert "ctx.shadowBlur = 14 * px" in fn("stroke") and "vivid[s.side]" in fn("paintLines")
    assert "glowRect(" in fn("drawBugC") and "glowRect(" in fn("drawBoxC") and "setCheer(cheerAt(i, ph))" in fn("stage")
    assert "CH_ = cheerAt(i, ph)" in fn("composeAt")


def test_punts_record_yards_return_and_returner(games, inputs):
    kinds = set()
    for g in games:
        for a, b in zip(g.plays, g.plays[1:] + [None]):
            if a["play_type"] != "punt":
                assert a["punt_yards"] is a["return_yards"] is a["returner_name"] is a["punt_result"] is None
                continue
            assert type(a["punt_yards"]) is int and type(a["return_yards"]) is int and a["punt_yards"] == a["kick_yards"]
            assert a["returner_name"] == "Returner" and a["return_yards"] >= 0                # no return data in the fixture
            kinds.add(a["punt_result"])
            text = {"return": f"returned {a['return_yards']} yards", "fair_catch": "fair catch", "touchback": "touchback"}[a["punt_result"]]
            assert a["description"].endswith(text) and (a["return_yards"] > 0) == (a["punt_result"] == "return")
            if b and b["quarter"] == a["quarter"] and not b["is_penalty"]:                    # the drive starts where he is tackled
                spot = 100 - a["yardline"] - a["punt_yards"] + a["return_yards"]
                assert b["possession"] != a["possession"] and b["yardline"] == (20 if a["punt_result"] == "touchback" else spot)
    assert kinds == {"return", "fair_catch", "touchback"}


def test_punt_returner_is_the_teams_latest_and_changes_nothing_else(inputs):
    con = duckdb.connect()
    con.execute("CREATE TABLE player_weekly (gsis_id VARCHAR, player_display_name VARCHAR, team VARCHAR, game_date DATE, punt_returns INT)")
    con.executemany("INSERT INTO player_weekly VALUES (?, ?, ?, ?, ?)", [
        ("r1", "Old Guy", inputs.home, "2026-10-01", 5), ("r2", "New Guy", inputs.home, "2026-11-01", 1),
        ("r3", "Future Guy", inputs.home, "2026-12-06", 4), ("r4", "Away Guy", inputs.away, "2026-11-01", 2)])
    ret = ss.punt_returners(con, [inputs.away, inputs.home], "2026-12-06")                    # the game's own day is out
    assert ret == {inputs.home: [("r2", "New Guy"), ("r1", "Old Guy")], inputs.away: [("r4", "Away Guy")]}
    con.execute("ALTER TABLE player_weekly DROP COLUMN punt_returns")
    assert ss.punt_returners(con, [inputs.home], "2026-12-06") == {}
    play = lambda inp, **k: ss.simulate_snap_by_snap(inp, seed=5, scenario="random", calibrate_points=False, **k)  # noqa: E731
    who = lambda g, side: {p["returner_name"] for p in g.plays if p["play_type"] == "punt" and p["possession"] == side}  # noqa: E731
    named, base, seen = dataclasses.replace(inputs, returners=ret), play(inputs), play(dataclasses.replace(inputs, returners=ret))
    assert who(seen, "away") <= {"Guy"} and who(seen, "home") <= {"Guy"} and who(seen, "away") | who(seen, "home")
    strip = lambda g: [{k: v for k, v in p.items() if not k.startswith("returner")} for p in g.plays]  # noqa: E731
    assert strip(seen) == strip(base)                                                         # same seed, same game
    assert ss.exclude_players(named, ["New Guy"])[0].returners[inputs.home] == [("r1", "Old Guy")]
    assert named.returners == ret


def test_replay_animates_punts_in_two_phases(games):
    html = sr.replay_html(games[0])
    punt = html.split('p.play_type === "punt") {', 1)[1].split("// field goal", 1)[0]
    assert "CAUGHT = back ? 0.55" in punt and "solid = [to, r]" in punt and "tackle = {now: r, end" in punt
    assert "lp(from, to, z)" in punt and "p.returner_name" in punt and "hasReturn(p) ? PUNT_MS : DUR" in html


def test_replay_shows_flags_pills_tackles_cards_and_glides(games):
    html = sr.replay_html(games[0])
    fn = lambda name: html.split(f"function {name}(", 1)[1].split("\nfunction ", 1)[0]  # noqa: E731
    assert "const goesForIt = p => p.down === 4 && !isKick(p) && !isClockPlay(p);" in html and r"/\b[Kk]neel|\bspike/" in html
    assert 'goesForIt(p) && "Going for it", p.is_penalty ? p.penalty_summary : p.is_first_down && "First down"' in html
    assert 'id="pills"' in html and "pillsOf(P[i])" in html and "say.pills" in fn("narrate") and "say.pills" in fn("drawTickerC")
    assert '"FLAG"' in fn("drawFlag") and "drawFlag(...flag)" in fn("paintTags")
    assert "tackle.now" in fn("scene") and "miss: true" in fn("scene")
    assert "GLIDE_MS = 450" in html and "CARD_MS = 1800, FINAL_MS = 2000" in html
    assert "cubic(k)" in fn("glideFrame") and "drawField(null)" in fn("cardFrame") and "slant(" in fn("cardFrame")
    assert "HALFTIME" in fn("cardFrame") and "`End of ${P[i].quarter}`" in html
    for view in ("loop", "exportVideo"):                             # one timeline for the live view and the video
        assert "phaseAt(" in fn(view) and "stage(" in fn(view), view
    assert "composeAt(c, i, ph)" in fn("exportVideo")
    assert "glideFrame(i, fx.k)" in fn("renderFieldTo") and "cardFrame(fx.card, fx.ms)" in fn("renderFieldTo")


# ======================================================================================
# Real rotation only, and the dynamic scenario
# ======================================================================================
MODES = ("typical", "dynamic", "alternative", "random")


def _usage_row(n, pos, snap, t, c, *, ro=False, qual=20, **kw):
    return {"gsis_id": n, "player_name": n, "team": "BAL", "position": pos, "active": True, "roster_only": ro, "snap_share_ewm5": snap,
            "target_share": t, "carry_share": c, "target_share_ewm5": t, "carry_share_ewm5": c, "qual_games": qual, "prior_games": qual} | kw


def test_who_is_in_the_rotation():
    rows = pd.DataFrame([
        _usage_row("qb", "QB", np.nan, 0.0, 0.1), _usage_row("rb1", "RB", 0.6, 0.08, 0.6), _usage_row("touches", "RB", 0.1, 0.01, 0.09),
        _usage_row("rb4", "RB", 0.05, 0.01, 0.02), _usage_row("edge", "WR", 0.15, 0.03, 0.0), _usage_row("wr5", "WR", 0.149, 0.03, 0.0),
        _usage_row("star", "WR", np.nan, 0.0, 0.0, ro=True, target_share_ewm5=0.22), _usage_row("retired", "WR", 0.8, 0.0, 0.0, ro=True, target_share_ewm5=0.22),
        _usage_row("stale", "WR", 0.3, 0.02, 0.0, ro=True), _usage_row("debut", "WR", np.nan, 0.15, 0.0, ro=True, qual=0, target_share_ewm5=np.nan),
        _usage_row("rookie", "WR", np.nan, 0.03, 0.0, ro=True, qual=0, target_share_ewm5=np.nan)])
    usage = pd.DataFrame([{"gsis_id": n, "opportunities": {"touches": 2.0, "rb4": 1.9, "stale": 3.0}.get(n, 0.5),
                           "last_game": pd.Timestamp("2026-09-20")} for n in rows["gsis_id"] if n not in ("retired", "debut", "rookie")])
    got = set(rows["gsis_id"][gs.regular_players(rows, usage)])
    assert got == {"qb", "rb1", "touches", "edge", "star", "debut"}


def test_recent_usage_is_point_in_time_and_needs_a_sample():
    c = duckdb.connect()
    c.execute("CREATE TABLE schedules AS SELECT 'g' || i AS game_id, DATE '2026-09-01' + CAST(7 * i AS INTEGER) AS game_date FROM range(1, 9) t(i)")
    c.execute("CREATE TABLE player_weekly AS SELECT 'a' AS gsis_id, game_date, 3 AS targets, NULL::INTEGER AS carries FROM schedules "
              "WHERE game_id IN ('g4', 'g6') UNION ALL SELECT 'a', game_date, 90, 9 FROM schedules WHERE game_id IN ('g7', 'g8') "
              "UNION ALL SELECT 'b', game_date, 1, 3 FROM schedules WHERE game_id = 'g6'")
    c.execute("CREATE TABLE snap_counts AS SELECT 'a' AS gsis_id, game_id, 20 AS offense_snaps FROM schedules WHERE game_id IN ('g4', 'g5', 'g6')")
    u = gs.recent_usage(c, ["a", "b", "nobody"], "2026-10-20").set_index("gsis_id")      # the day of g7
    assert u["opportunities"].to_dict() == pytest.approx({"a": 2.0, "b": 4 / 3})          # g5: on the field without a touch
    assert str(u.at["a", "last_game"])[:10] == "2026-10-13" and "nobody" not in u.index
    assert gs.recent_usage(c, ["a"], "2028-01-01").empty                                 # more than a year ago


def test_rotation_keeps_the_volume_and_a_minimum_of_bodies():
    df = pd.DataFrame([_usage_row("qb", "QB", 1.0, 0.0, 0.1, regular=True), _usage_row("rb1", "RB", 0.6, 0.08, 0.5, regular=True),
                       _usage_row("rb2", "RB", 0.3, 0.04, 0.25, regular=True), _usage_row("rb3", "RB", 0.1, 0.02, 0.06, regular=False),
                       _usage_row("wr1", "WR", 0.9, 0.3, 0.0, regular=True), _usage_row("wr4", "WR", 0.1, 0.03, 0.0, regular=False),
                       _usage_row("wr5", "WR", 0.1, 0.01, 0.01, regular=False), _usage_row("te2", "TE", 0.1, 0.05, 0.0, regular=False)])
    out = gs.rotation_only(df)
    on = out[out["active"]].set_index("gsis_id")
    assert set(on.index) == {"qb", "rb1", "rb2", "wr1", "wr4", "te2"}        # the group's most used fill an empty spot
    for c in ("target_share", "carry_share"):
        assert on[c].sum() == pytest.approx(df[c].sum())
    assert on.at["qb", "carry_share"] == 0.1 and on.at["rb1", "target_share"] == pytest.approx(0.08 * (1 + 0.02 / 0.12))
    assert df["active"].all() and gs.rotation_only(df.drop(columns="regular"))["active"].all()


@pytest.fixture(scope="module")
def with_marginals(con, inputs):
    """The prepared game with a deep back, receiver and tight end on each team, all with volume in game_sim."""
    prepared = gs.prepare_game(inputs.game_id, con=con, depth={})
    p = prepared.players
    extra = [{**p[(p["team"] == t) & (p["position"] == pos) & p["active"].astype(bool)].iloc[0], "gsis_id": f"DEEP_{t}_{pos}", "player_name": f"Deep {pos}",
              "target_share": 0.08, "carry_share": 0.10, "regular": False, "is_starting_qb": False}
             for t in (inputs.away, inputs.home) for pos in ("RB", "WR", "TE")]
    prepared = dataclasses.replace(prepared, players=pd.concat([p, pd.DataFrame(extra)], ignore_index=True))
    return prepared, ss.snap_inputs(prepared, inputs.away, inputs.home)


@pytest.mark.parametrize("mode", MODES)
def test_no_marginal_player_in_any_scenario(inputs, with_marginals, mode):
    prepared, inp = with_marginals
    p = prepared.players
    allowed = set(inp.players["gsis_id"])
    regular = set(p.loc[p["active"].astype(bool) & p["regular"], "gsis_id"])
    assert sum(str(x).startswith("DEEP_") for x in p.loc[p["active"].astype(bool), "gsis_id"]) == 6 and allowed <= regular
    inp = dataclasses.replace(inp, player_medians={k: v for k, v in inputs.player_medians.items() if k in allowed})
    for seed in range(8 if mode == "random" else 1):
        g = ss.simulate_snap_by_snap(inp, seed=seed if mode == "random" else None, scenario=mode, n_candidates=20)
        seen = set(g.box_score["away"]) | set(g.box_score["home"])
        for x in g.plays:
            seen |= {*(x["formation_players"] or []), x["primary_player"], x["secondary_player"]} - {None}
        assert seen and seen <= allowed


def test_marginal_volume_goes_to_the_regulars(with_marginals):
    prepared, inp = with_marginals
    p = prepared.players[prepared.players["active"].astype(bool)]
    for c in ("target_share", "carry_share"):
        assert inp.players.groupby("team")[c].sum().to_dict() == pytest.approx(p.groupby("team")[c].sum().to_dict())


def test_dynamic_is_deterministic_and_ignores_the_players(inputs, fixed_games):
    import hashlib
    base = int(hashlib.sha256(f"{inputs.game_id}_dynamic".encode()).hexdigest()[:15], 16)
    shared = _fresh_inputs(inputs)
    first = ss.simulate_snap_by_snap(shared, scenario="dynamic")
    ss.simulate_snap_by_snap(shared, scenario="random")
    assert _fingerprint(ss.simulate_snap_by_snap(shared, scenario="dynamic")) == _fingerprint(first)
    assert first.scenario == "dynamic" and base <= first.seed < base + ss.DYNAMIC_CANDIDATES == base + 100 and first.tail_seed is None
    blind = dataclasses.replace(_fresh_inputs(inputs), player_medians={})
    assert ss.simulate_snap_by_snap(blind, scenario="dynamic").seed == first.seed           # no starter band, no median
    assert not shared.sweeps
    typ = ss.simulate_snap_by_snap(shared, scenario="typical", n_candidates=20)
    assert _fingerprint(typ) == _fingerprint(fixed_games[0])                                # the other modes do not move
    dyn = dataclasses.replace(inputs, sweeps=True)
    seed, _ = ss._pick_dynamic(dyn, 40, 25)
    assert seed == min(range(40, 65), key=lambda s: ss._distance(ss._summary(ss._Game(dyn, s, record=False).run()), dyn.targets))


def test_only_dynamic_gives_the_starting_receivers_jet_sweeps(inputs):
    pl = inputs.players
    wr = pl["position"] == "WR"
    top = {t: pl[wr & (pl["team"] == t)].sort_values("target_share", ascending=False, kind="stable")["gsis_id"].tolist()
           for t in (inputs.away, inputs.home)}
    fast = {ids[0] for ids in top.values()}                          # WR1 already runs sweeps, WR2 never
    pl = pl.assign(carry_share=np.where(pl["gsis_id"].isin(fast), 0.01, np.where(wr, 0.0, pl["carry_share"])))
    car = ss.BOX_INDEX["car"]
    runs = {}
    for sweeps in (False, True):
        inp = dataclasses.replace(inputs, players=pl, sweeps=sweeps)
        teams = ss.settled_teams(inp)
        for side, t in teams.items():
            assert t.roster["carry_share"].sum() == pytest.approx(pl.loc[pl["team"] == t.team, "carry_share"].sum())
        total = {}
        for s in range(150):
            for box in ss._Game(inp, s, teams=teams, fast_stats_only=True).run().box.values():
                for k, v in box.items():
                    total[k] = total.get(k, 0) + v[car]
        runs[sweeps] = {k: n / 150 for k, n in total.items() if n and k in set(pl.loc[wr, "gsis_id"])}
    assert runs[False] == {}
    assert fast <= set(runs[True]) <= {x for ids in top.values() for x in ids[:2]}          # WR3 and beyond never
    assert all(0.2 < runs[True][k] < 0.8 for k in fast)                                     # occasional, as in the league
    assert all(n < 0.2 for k, n in runs[True].items() if k not in fast)
