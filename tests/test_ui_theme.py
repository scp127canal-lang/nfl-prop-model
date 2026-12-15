"""Dark terminal theme + pure UI helpers (no Streamlit runtime, no network)."""

from __future__ import annotations

import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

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


def _sim(adjustments=None, total=47.5):
    players = pd.DataFrame([
        {"team": "KC", "player_name": "P. Mahomes", "position": "QB", "is_starting_qb": True, "is_out": False},
        {"team": "KC", "player_name": "X. Worthy", "position": "WR", "is_starting_qb": False, "is_out": True},
        {"team": "BUF", "player_name": "J. Allen", "position": "QB", "is_starting_qb": True, "is_out": False}])
    return SimpleNamespace(players=players, adjustments=adjustments or {},
                           inputs={"KC": _team("KC", 64.2, 26.1, total), "BUF": _team("BUF", 62.0, 23.4, total)})


def test_match_context_pills_in_order():
    game = {"home_team": "KC", "away_team": "BUF", "spread_line": 2.5, "total_line": 47.5}
    adj = {"BUF": {"starting_qb": "q2", "changed_players": ["q1", "q2"], "qb_efficiency": 0.9},
           "KC": {"starting_qb": "q0", "changed_players": [], "qb_efficiency": 1.0}}   # KC: recorded, unchanged
    (w, _, w_color), (ts, _, _), (inj, _, inj_color) = ui.match_context(_sim(adj),
                                                                       {"is_dome": True}, game)
    assert "Dome" in w and w_color == "blue"
    assert ts == "Total 47.5 · KC -2.5 · Pace 62/64"
    assert "BUF: QB J. Allen (ajuste) · 0 bajas" in inj and "KC: QB P. Mahomes · 1 baja" in inj
    assert inj_color == "orange"
    high = ui.match_context(None, {"wind_mph": 22, "temp_f": 40, "precip_prob": 10})
    assert len(high) == 1 and high[0][1] == ":material/warning:" and high[0][2] == "red"


def test_total_spread_pill_fallbacks():
    away_fav = ui.total_spread_pill(_sim(), {"home_team": "KC", "away_team": "BUF", "spread_line": -3.0,
                                             "total_line": None})
    assert away_fav[0].startswith("Total 47.5 · BUF -3")                    # total from the sim's market_total
    model = ui.total_spread_pill(_sim(total=None), {})
    assert model[0] == "Total modelo 49.5 · KC -2.7 (modelo) · Pace 62/64"
    assert ui.total_spread_pill(None, {}) is None


def test_usage_pill():
    assert ui.usage_pill(0.78, 0.24, 0.031) == ("Snap 78% · Tgt 24% · Car 3%", ":material/directions_run:", "green")
    assert ui.usage_pill(0.9, 0.3, 0.0, overridden=True)[0].endswith("(override)")


def test_stat_pill_options_by_position():
    useful = ["pass_yds", "pass_completions", "pass_tds", "reception_yds", "receptions", "rush_yds", "anytime_td"]
    assert state.stat_pill_options("QB", useful)[:4] == ["pass_yds", "pass_tds", "rush_yds", "anytime_td"]
    assert state.stat_pill_options("TE", ["reception_yds", "receptions", "targets", "anytime_td"]) == \
        ["reception_yds", "receptions", "anytime_td", "targets"]
    assert state.stat_pill_options("RB", ["rush_yds", "anytime_td"]) == ["rush_yds", "anytime_td"]
    assert [state.stat_pill_label(s) for s in ("pass_yds", "pass_tds", "rush_yds", "reception_yds", "receptions",
                                                "anytime_td")] == ["Passing Yds", "Pass TDs", "Rushing Yds",
                                                                   "Receiving Yds", "Receptions", "Anytime TD"]


def test_sim_histogram_style():
    x = np.random.default_rng(0).normal(60, 20, 5000).clip(0)
    lines = _lines([("pinnacle", "player_reception_yds", 58.5, -110, -110, False)])
    fig = ui.sim_histogram(x, lines, "Receiving yards", "WR1", 58.5)
    h = fig.data[0]
    assert h.type == "histogram" and h.histnorm == "percent" and h.opacity == 0.92
    assert h.marker.color == "#00D47E" and h.marker.line.color == "#0E1117" and h.marker.line.width == 1
    lay = fig.layout
    assert lay.paper_bgcolor == lay.plot_bgcolor == "rgba(0,0,0,0)" and lay.showlegend is False
    assert (lay.margin.t, lay.margin.b, lay.margin.l, lay.margin.r) == (55, 45, 40, 20)
    assert lay.yaxis.ticksuffix == "%" and lay.yaxis.gridcolor == "rgba(255,255,255,0.06)" and not lay.yaxis.zeroline
    assert lay.xaxis.gridcolor == "rgba(255,255,255,0.04)" and not lay.xaxis.zeroline
    assert lay.xaxis.title.text == "Receiving yards"
    p10, p90 = np.percentile(x, [10, 90])
    band = [sh for sh in lay.shapes if sh.type == "rect"]
    assert len(band) == 1 and band[0].fillcolor == "rgba(255,255,255,0.06)" and band[0].line.width == 0
    assert band[0].x0 == pytest.approx(p10) and band[0].x1 == pytest.approx(p90)
    vlines = {(sh.line.color, sh.line.dash): sh for sh in lay.shapes if sh.type == "line"}
    assert vlines[("rgba(255,255,255,0.75)", "dot")].x0 == pytest.approx(np.median(x))
    assert vlines[("#00D47E", "dash")].x0 == pytest.approx(x.mean())
    active = vlines[("#FFB020", None)]
    assert active.x0 == 58.5 and active.line.width == 2
    notes = {a.text.split(":")[0]: a for a in lay.annotations}
    assert notes["Med"].text == f"Med: {np.median(x):.1f}" and notes["Med"].y == 1.08
    assert notes["Mean"].text == f"Mean: {x.mean():.1f}" and notes["Mean"].y == 1.01
    band_note = notes["10th–90th pct"]
    assert (band_note.x, band_note.xanchor, band_note.y) == (pytest.approx(p90), "right", 0.94)
    assert notes["Line"].text == "Line: 58.5"
    assert all(a.yref == "paper" for a in lay.annotations)
    assert len({a.y for a in lay.annotations}) == len(lay.annotations)        # staggered: no shared height


def test_sim_histogram_discrete_bars_and_no_line():
    x = np.random.default_rng(1).poisson(4, 5000).astype(float)          # receptions-like integer stat
    fig = ui.sim_histogram(x, None, "Receptions", "WR1")
    bar = fig.data[0]
    assert bar.type == "bar" and bar.opacity == 0.92 and bar.marker.color == "#00D47E"
    assert sum(bar.y) == pytest.approx(100.0)                             # percent of simulations
    assert not any(a.text.startswith("Line") for a in fig.layout.annotations)
    assert len(fig.data) == 1
