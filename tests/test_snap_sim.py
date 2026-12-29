"""Snap-by-snap simulator (src/models/snap_sim.py) and its replay component."""

from __future__ import annotations

import dataclasses
import json
import re

import numpy as np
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
        for a, b in zip(g.plays, g.plays[1:]):
            assert 1 <= a["down"] <= 4 and a["distance"] >= 1 and 1 <= a["yardline"] <= 99
            assert a["yardline"] + a["distance"] <= 100            # never more to go than to the goal line
            same_drive = (a["possession"] == b["possession"] and a["play_type"] not in
                          ("punt", "field_goal", "touchdown", "interception") and not a["scoring"]
                          and not (a["quarter"] == "Q2" and b["quarter"] == "Q3") and b["quarter"] != "OT" or
                          (a["quarter"] == b["quarter"] == "OT" and a["possession"] == b["possession"]
                           and a["play_type"] not in ("punt", "field_goal", "touchdown", "interception")
                           and not a["scoring"]))
            if not same_drive:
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
                    and not a["scoring"]:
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
    assert types <= {"pass_complete", "pass_incomplete", "rush", "sack", "interception", "punt", "field_goal", "touchdown"}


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


def test_seed_reproduces_and_median_picks_the_closest(inputs):
    a = ss.simulate_snap_by_snap(inputs, seed=11, scenario="random", calibrate_points=False)
    b = ss.simulate_snap_by_snap(inputs, seed=11, scenario="random", calibrate_points=False)
    assert [p["description"] for p in a.plays] == [p["description"] for p in b.plays]
    m = ss.simulate_snap_by_snap(inputs, seed=11, scenario="median", n_candidates=12, calibrate_points=False)
    starters = ss.starter_targets(inputs)
    assert starters
    d = {s: ss.typical_loss(ss._Game(inputs, s, record=False).run(), inputs, starters)[0] for s in range(11, 23)}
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
                  "goalpost(", "family=Inter:wght@400;600;700&family=Teko:wght@600;700", "WIN PROBABILITY", "#0F1815",
                  "🎬 Exportar Video", "captureStream(EXPORT_FPS)", "MediaRecorder", "Grabando 1080p (1x)... Jugada", "Detener / Guardar",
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
    assert "EXPORT_SPEED = 1," in html and "EXPORT_FPS = 60" in html and "EXPORT_BPS = 12000000" in html
    assert "EW = 1920, EH = 1080" in html
    mimes = html.split("function pickMime", 1)[1].split("]", 1)[0]
    assert mimes.index("video/mp4;codecs=avc1") < mimes.index("video/webm;codecs=vp9") < mimes.index("video/webm;codecs=vp8")
    # the compositor draws the full description (wrapped, not truncated) in the exported LAST PLAY bar
    assert "wrap(c, cap ? cap.text : p.description" in html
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
    assert '$("desc").textContent = p.description;' in html       # rendered verbatim, no JS reformatting
    assert "headline" not in html and "short_description" not in html
    assert not {"headline", "summary", "short_description"} & set(data["plays"][0])   # no short per-play text
    desc_css = html.split("#desc {", 1)[1].split("}", 1)[0]
    assert "ellipsis" not in desc_css and "nowrap" not in desc_css    # long text wraps, never "..."
    assert any(len(t) > 45 for t in table) and any("pass" in t and " to " in t for t in table)
    # LAST PLAY bar sits above the field; the floating HUD keeps only the controls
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
    frame = html.split("function frame(p, t){", 1)[1].split("function stateAt(", 1)[0]
    assert frame.index("putBall(ball,") < frame.index("tag(label[0][0]")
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
    assert "if (cur >= N - 1) { setPlaying(false); startOutro(); return; }" in html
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
def test_starter_targets_cover_qb_rb1_wr1_wr2_te1(inputs):
    st = ss.starter_targets(inputs)
    p = inputs.players
    for side, team in (("away", inputs.away), ("home", inputs.home)):
        mine = {(s["role"], s["stat"]): s for s in st if s["team"] == team}
        assert {("QB", "pass_yds"), ("QB", "pass_tds"), ("QB", "rush_yds"), ("RB1", "rush_yds"),
                ("WR1", "reception_yds")} <= set(mine)
        r = p[p["team"] == team]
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
    assert (ss.TYPICAL_SCORE_WEIGHT, ss.TYPICAL_PLAYER_WEIGHT) == (0.4, 0.6)
    assert ss.typical_loss(g, inputs, [])[0] == pytest.approx(score_err)
    assert ss.MEDIAN_CANDIDATES == 150


@pytest.fixture(scope="module")
def typical_full(con):
    """The default typical game (150 candidates, fixed seed) next to a 10,000-trial Monte Carlo run."""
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


def test_typical_beats_most_candidates(typical_full):
    inp, _, g = typical_full
    st = ss.starter_targets(inp)
    base = ss.scenario_seed(inp.game_id, "typical")
    losses = [ss.typical_loss(ss._Game(inp, base + i, record=False).run(), inp, st)[0] for i in range(30)]
    chosen = ss.typical_loss(ss._Game(inp, g.seed, record=False).run(), inp, st)[0]
    assert chosen <= min(losses) and base <= g.seed < base + ss.MEDIAN_CANDIDATES
    assert "titulares" in g.note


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
