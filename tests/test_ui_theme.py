"""Dark terminal theme + pure UI helpers (no Streamlit runtime, no network)."""

from __future__ import annotations

import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.app import components as ui
from src.app import state
from src.models import game_sim as gs

ROOT = Path(__file__).resolve().parents[1]


def test_dark_theme_config():
    theme = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]
    assert theme["base"] == "dark"
    assert theme["backgroundColor"] == "#0E1117" and theme["secondaryBackgroundColor"] == "#161B22"
    assert theme["primaryColor"] == theme["greenColor"] == "#00D47E"
    assert theme["orangeColor"] == "#FFB020"


def test_css_cards_and_padding():
    assert "padding-top: 3rem !important" in ui.CSS
    assert "1px solid rgba(255,255,255,0.08)" in ui.CSS and "border-radius: 12px" in ui.CSS
    assert "@media (max-width: 640px)" in ui.CSS
    assert ui.GOOD == "#00D47E" and ui.WARN == "#FFB020"


def test_shop_player_names():
    labels = ["Noah Brown Over 4.5", "Noah Brown Under 4.5", "Amon-Ra St. Brown Yes", "Amon-Ra St. Brown No",
              "Nonie Over 2.5", "Jo Under 0.5"]
    assert state.shop_player_name("Noah Brown No") == "Noah Brown"
    assert state.shop_players(labels) == ["Amon-Ra St. Brown", "Jo", "Noah Brown", "Nonie"]


def _lines(rows):
    return pd.DataFrame(rows, columns=["bookmaker_key", "market_key", "line", "Over", "Under", "is_alternate"])


def test_main_line_fair_prob_prefers_sharp_then_consensus():
    lines = _lines([("draftkings", "player_receptions", 4.5, -130, 100, False),
                    ("pinnacle", "player_receptions", 4.5, -110, -110, False),
                    ("pinnacle", "player_receptions_alternate", 5.5, 150, None, True)])
    p, src = state.main_line_fair_prob(lines, 4.5, "multiplicative", ("pinnacle", "circa"))
    assert src == "pinnacle" and abs(p - 0.5) < 1e-9
    p, src = state.main_line_fair_prob(lines[lines["bookmaker_key"] != "pinnacle"], 4.5, "multiplicative")
    assert src == "consensus" and 0.5 < p < 0.565                  # devigged: below raw implied 56.5%
    p, src = state.main_line_fair_prob(lines, 5.5)                 # alternate, one-sided -> no fair
    assert np.isnan(p) and src is None
    for empty in (_lines([]), None):
        p, src = state.main_line_fair_prob(empty, 4.5)
        assert np.isnan(p) and src is None


def _team(team, plays, points, total):
    return gs.TeamParams(team=team, pred_points=points, pred_plays=plays, pred_pass_rate=0.6, sd_plays=6,
                         sd_logit_pass_rate=0.3, beta_plays=0, beta_pass_rate=0, sack_rate=0.06, scramble_rate=0.04,
                         target_rate=0.9, int_rate=0.02, pass_td_share=0.6, market_total=total)


def test_match_context_badges():
    players = pd.DataFrame([
        {"team": "KC", "player_name": "P. Mahomes", "position": "QB", "is_starting_qb": True, "is_out": False},
        {"team": "KC", "player_name": "X. Worthy", "position": "WR", "is_starting_qb": False, "is_out": True},
        {"team": "BUF", "player_name": "J. Allen", "position": "QB", "is_starting_qb": True, "is_out": False}])
    sim = SimpleNamespace(players=players, adjustments={"BUF": {"starting_qb": "x"}},
                          inputs={"KC": _team("KC", 64.2, 26.1, 47.5), "BUF": _team("BUF", 62.0, 23.4, 47.5)})
    (w, _, w_color), (inj, _, inj_color), (pace, _, _) = ui.match_context(sim, {"is_dome": True})
    assert "Dome" in w and w_color == "blue"
    assert "BUF: QB J. Allen (ajuste) · 0 bajas" in inj and "KC: QB P. Mahomes · 1 baja" in inj
    assert inj_color == "orange"
    assert pace == "Pace BUF 62 / KC 64 jugadas · Total implícito 47.5"
    no_market = SimpleNamespace(players=players, adjustments={},
                                inputs={"KC": _team("KC", 64, 26.1, None), "BUF": _team("BUF", 62, 23.4, None)})
    assert ui.match_context(no_market, None)[2][0].endswith("Total modelo 49.5")
    high = ui.match_context(None, {"wind_mph": 22, "temp_f": 40, "precip_prob": 10})
    assert len(high) == 1 and high[0][1] == ":material/warning:" and high[0][2] == "red"
