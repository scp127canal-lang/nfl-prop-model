"""Official team logos: URL map, match cards and the replay's preload / fallback wiring (no network)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from src.app import components as ui
from src.app import snap_replay_component as sr
from src.app import team_logos as tl
from src.utils import entity_resolution as er


def test_logo_map_covers_the_league():
    assert set(tl.TEAM_LOGOS) == set(er.TEAM_NAME_TO_ABBR.values()) and len(tl.TEAM_LOGOS) == 32
    assert len(set(tl.TEAM_LOGOS.values())) == 32
    assert tl.team_logo_url("BAL") == "https://a.espncdn.com/i/teamlogos/nfl/500/bal.png"
    for team, espn in {"WAS": "wsh", "LA": "lar", "JAX": "jax", "LV": "lv", "LAC": "lac"}.items():
        assert tl.team_logo_url(team).endswith(f"/{espn}.png")
    assert "/500-dark/" in tl.team_logo_url("NYJ")                    # unreadable on a dark background otherwise


def test_logo_aliases_and_unknown_teams():
    assert tl.team_logo_url("LAR") == tl.team_logo_url("LA") and tl.team_logo_url("wsh") == tl.team_logo_url("WAS")
    assert tl.team_logo_url("OAK") == tl.team_logo_url("LV")
    assert tl.team_logo_url("XXX") is None and tl.team_logo_url(None) is None and tl.logo_img("XXX") == ""


def test_matchup_title_shows_both_logos_next_to_the_names():
    html = ui.matchup_title("BAL", "CIN")
    assert html.index("/bal.png") < html.index(">BAL<") < html.index(">CIN<") < html.index("/cin.png")
    assert html.count("width='32' height='32'") == 2
    plain = ui.matchup_title("<b>", "HOM")                          # unknown teams: escaped names, no image
    assert "<img" not in plain and "&lt;b&gt;" in plain and ">HOM<" in plain


@pytest.fixture
def html():
    game = SimpleNamespace(plays=[], away="WAS", home="LA", names={}, positions={}, pregame_win_prob_away=0.5,
                           scenario="typical", seed=1, closing=lambda: {}, openings=lambda *names: [], excluded=[])
    return sr.replay_html(game)


def test_replay_embeds_logo_urls(html):
    data = json.loads(html.split("const D = ", 1)[1].split(";\nconst P", 1)[0])
    assert data["away_logo"] == tl.team_logo_url("WAS") and data["home_logo"] == tl.team_logo_url("LA")


def test_replay_logos_cannot_break_the_canvas_or_the_recording(html):
    load = html.split("function loadLogo(side){", 1)[1].split("const loadLogos", 1)[0]
    assert load.index('img.crossOrigin = "anonymous"') < load.index("img.src =")       # CORS mode set before the request
    assert "img.onerror = done" in load and "setTimeout(done, LOGO_TIMEOUT)" in load
    adopt = html.split("function adoptLogo", 1)[1].split("function loadLogo", 1)[0]
    assert adopt.index("cut = trim(big)") < adopt.index("catch (e) { return; }") < adopt.index("logos[side] = big")
    assert "getImageData(" in html.split("function trim(k){", 1)[1].split("function adoptLogo", 1)[0]
    export = html.split("async function exportVideo(){", 1)[1]
    assert export.index("await loadLogos()") < export.index("new MediaRecorder(")
    assert 'if (!logos[side]) { badge(c, side, x, y, 108); return; }' in html          # FINAL: abbreviation badge


def test_field_logos_are_painted_on_the_turf_under_lines_and_players(html):
    assert "EZ_ALPHA = 0.82" in html and "MID_ALPHA = 0.25" in html and "MID_SCALE_Y = 0.65" in html
    assert "xc < 50 ? -1 : 1, EZ_ALPHA" in html                                        # -90 deg left, +90 deg right
    field = html.split("function drawField(p){", 1)[1].split("// ---", 1)[0]
    assert field.index("midLogo();") < field.index("yline(x,") < field.index("endzoneLogo(s, x)")
    # missing image: clean midfield, abbreviation in the end zone
    assert "const L = art.home; if (!L) return;" in html and "const L = art[side]; if (!L) return false;" in html
    assert field.index("if (endzoneLogo(s, x)) continue;") < field.index("ctx.fillText(t, 0, 3)")
    # live view and 1080p export share the same drawing code: both go through frame() -> drawField()
    assert "drawField(p);" in html.split("function frame(p, t, ms, set){", 1)[1][:200]
    assert "frame(p, t);" in html.split("function renderFieldTo(", 1)[1].split("function compose(", 1)[0]
