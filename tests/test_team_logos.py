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
                           scenario="typical", seed=1, closing=lambda: {}, excluded=[])
    return sr.replay_html(game)


def test_replay_embeds_logo_urls(html):
    data = json.loads(html.split("const D = ", 1)[1].split(";\nconst P", 1)[0])
    assert data["away_logo"] == tl.team_logo_url("WAS") and data["home_logo"] == tl.team_logo_url("LA")


def test_replay_logos_cannot_break_the_canvas_or_the_recording(html):
    load = html.split("function loadLogo(side){", 1)[1].split("const loadLogos", 1)[0]
    assert load.index('img.crossOrigin = "anonymous"') < load.index("img.src =")       # CORS mode set before the request
    assert "img.onerror = done" in load and "setTimeout(done, LOGO_TIMEOUT)" in load
    assert "getImageData(0, 0, 1, 1)" in html.split("function adoptLogo", 1)[1].split("function loadLogo", 1)[0]
    export = html.split("async function exportVideo(){", 1)[1]
    assert export.index("await loadLogos()") < export.index("new MediaRecorder(")
    assert 'if (!logos[side]) { badge(c, side, x, y, 108); return; }' in html          # FINAL: abbreviation badge
    assert "if (!logos.home) return;" in html and "MID_ALPHA = 0.20" in html           # midfield: clean turf
