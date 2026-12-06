"""Bet journal: logging, Circa closing line / CLV, settlement and per-market summary."""

from __future__ import annotations

from datetime import datetime, timezone

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.app import state
from src.evaluation import devig as dv
from src.evaluation import journal as jr

KICK = pd.Timestamp("2026-11-29 18:00")


def _row(**kw):
    base = {"game_id": "g1", "event_id": "e1", "game": "AWY @ HOM", "commence_time_utc": KICK,
            "home_team": "Home Team", "away_team": "Away Team", "market_key": "totals", "market_category": "total",
            "selection": "AWY @ HOM", "outcome_name": "Over", "outcome_description": None, "gsis_id": None,
            "line": 44.5, "model_prob": 0.56, "fair_prob": 0.51, "edge_pct": 5.0, "circa_line": 44.5,
            "circa_american": -110.0, "selection_key": "e1|totals||Over|44.5", "best_american": -105.0}
    return {**base, **kw}


@pytest.fixture
def jpath(tmp_path, monkeypatch):
    p = tmp_path / "bet_journal.csv"
    monkeypatch.setenv("NFL_BET_JOURNAL", str(p))
    return p


def test_append_and_load_roundtrip_with_dedupe(jpath):
    assert jr.load_journal().empty
    pick = jr.make_pick(_row(), -105, book="draftea")
    assert jr.append_pick(pick) and not jr.append_pick(jr.make_pick(_row(), -105))
    assert jr.append_pick(jr.make_pick(_row(), -102))                    # same play, new price
    j = jr.load_journal()
    assert len(j) == 2 and list(j.columns) == jr.JOURNAL_COLUMNS
    assert j.loc[0, "taken_american"] == -105 and j.loc[0, "circa_american_at_log"] == -110 and j.loc[0, "book"] == "draftea"


def _db() -> duckdb.DuckDBPyConnection:
    c = duckdb.connect(":memory:")
    rows = []
    for ts, over, under, point in (("2026-11-28 12:00", -110, -110, 44.5), ("2026-11-29 17:30", -125, 105, 44.5),
                                   ("2026-11-29 19:00", -300, 240, 44.5)):           # last one is in-game
        for name, price in (("Over", over), ("Under", under)):
            rows.append((pd.Timestamp(ts), "e1", KICK, "Home Team", "Away Team", "circasports", "totals",
                         name, None, point, float(price)))
    for name, price in (("Over", -115), ("Under", -105)):                              # prop: Circa moved line
        rows.append((pd.Timestamp("2026-11-29 17:00"), "e1", KICK, "Home Team", "Away Team", "circasports",
                     "player_receptions", name, "Jane Doe", 5.5, float(price)))
    c.execute("""CREATE TABLE raw_odds (snapshot_ts_utc TIMESTAMP, event_id VARCHAR, commence_time_utc TIMESTAMP,
                 home_team VARCHAR, away_team VARCHAR, bookmaker_key VARCHAR, market_key VARCHAR,
                 outcome_name VARCHAR, outcome_description VARCHAR, outcome_point DOUBLE, price_american DOUBLE)""")
    c.executemany("INSERT INTO raw_odds VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    c.execute("""CREATE TABLE schedules AS SELECT * FROM (VALUES ('g1', 'HOM', 'AWY', 27, 20),
                 ('g2', 'X', 'Y', NULL, NULL)) t(game_id, home_team, away_team, home_score, away_score)""")
    c.execute("""CREATE TABLE player_weekly AS SELECT * FROM (VALUES ('p1', 'g1', 6, 70, 30, 1, 0))
                 t(gsis_id, game_id, receptions, receiving_yards, rushing_yards, receiving_tds, rushing_tds)""")
    return c


def _journal() -> pd.DataFrame:
    picks = [jr.make_pick(_row(), -105),
             jr.make_pick(_row(market_key="player_receptions", market_category="player_receiving",
                               selection="Jane Doe", outcome_description="Jane Doe", gsis_id="p1", line=4.5,
                               selection_key="e1|player_receptions|Jane Doe|Over|4.5"), 120),
             jr.make_pick(_row(market_key="player_rush_reception_yds", market_category="player_rushing",
                               gsis_id="p1", outcome_name="Under", line=95.5, selection_key="k3"), -110),
             jr.make_pick(_row(market_key="player_anytime_td", market_category="player_anytime_td", gsis_id="p1",
                               outcome_name="Yes", line=None, selection_key="k4"), 150),
             jr.make_pick(_row(game_id="g2", event_id="e2", selection_key="k5"), -110)]
    return pd.DataFrame(picks)[jr.JOURNAL_COLUMNS]


def test_closing_circa_uses_last_pre_kickoff_quote_and_same_line_clv():
    rep = jr.closing_circa(_db(), _journal(), now=datetime(2026, 12, 1, tzinfo=timezone.utc))
    tot = rep.iloc[0]
    assert tot["close_american"] == -125 and tot["close_status"] == "closing"
    fair_over = dv.devig_american([-125, 105], "shin")[0]
    assert tot["close_fair_prob"] == pytest.approx(fair_over)
    assert tot["clv_pct"] == pytest.approx(100 * (fair_over * dv.american_to_decimal(-105) - 1))
    prop = rep.iloc[1]
    assert prop["close_line"] == 5.5 and np.isnan(prop["clv_pct"])     # line moved: no like-for-like CLV
    assert pd.isna(rep.iloc[4]["close_american"])
    live = jr.closing_circa(_db(), _journal(), now=datetime(2026, 11, 29, 12, tzinfo=timezone.utc))
    assert live.iloc[0]["close_status"] == "live"


def test_settle_game_and_props_and_summary():
    rep = jr.journal_report(_db(), _journal(), now=datetime(2026, 12, 1, tzinfo=timezone.utc))
    assert rep["outcome"].tolist() == ["win", "win", "loss", "win", "pending"]   # 47 > 44.5; 6 > 4.5; 100 > 95.5; TD
    assert rep.loc[0, "profit"] == pytest.approx(dv.american_to_decimal(-105) - 1)
    assert rep.loc[2, "profit"] == -1 and rep.loc[4, "profit"] == 0
    s = jr.summary_by_market(rep).set_index("market_category")
    assert s.at["All", "picks"] == 5 and s.at["All", "settled"] == 4 and s.at["All", "hit_rate"] == pytest.approx(0.75)
    assert s.at["total", "clv_n"] == 1 and s.at["total", "picks"] == 2 and s.at["player_rushing", "hit_rate"] == 0.0
    assert jr.summary_by_market(pd.DataFrame()).empty


def test_log_pick_callback_writes_journal(jpath):
    ss = state.st.session_state
    ss["take_x"], ss["log_book"] = -108, "novibet"
    state.log_pick_callback(_row(), "take_x")
    assert ss["journal_msg"][0] == "success"
    j = jr.load_journal()
    assert len(j) == 1 and j.loc[0, "book"] == "novibet" and j.loc[0, "taken_american"] == -108
    state.log_pick_callback(_row(), "take_x")
    assert ss["journal_msg"][0] == "warning" and len(jr.load_journal()) == 1
    ss["take_x"] = 50
    state.log_pick_callback(_row(), "take_x")
    assert ss["journal_msg"][0] == "error"
    for k in ("take_x", "log_book", "journal_msg"):
        ss.pop(k, None)


# ---------------------------------------------------------------------------- app (AppTest)
from tests.test_app import _run_app, app_env, env, no_network  # noqa: E402,F401 - fixtures


@pytest.fixture
def circa_scanner(env, monkeypatch):
    """Scanner rows that pass every Auto-Screener rule (fixture odds carry no Circa quote)."""
    with state.connect() as c:
        priced, diag = state.price_markets(c, n_trials=2000, include_started=True)
    p = priced[priced["market_key"].isin(["spreads", "totals", "player_receptions"])].copy()
    p["fair_prob"] = (p["model_prob"] - 0.06).clip(0.05, 0.95)
    p = p.assign(circa_line=p["line"], circa_american=-110.0, circa_fair_prob=p["fair_prob"], n_books=8,
                 hist_games=25.0, roster_valid=p["market_key"].str.startswith("player_") | p["roster_valid"].notna())
    monkeypatch.setattr(state, "cached_price_markets", lambda *a, **k: (p.reset_index(drop=True), diag))
    return p


def test_app_log_pick_parlay_and_journal_section(circa_scanner, jpath, no_network):
    at = _run_app()
    assert not at.exception, [e.value for e in at.exception]
    logs = [b for b in at.button if b.label == "📝 Log Pick"]
    assert len(logs) >= 2
    logs[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Pick registrado" in s.value for s in at.success)
    assert len(jr.load_journal()) == 1
    assert any("Marca de 2 a 5" in c.value for c in at.caption)               # builder waits for a selection
    # Backtest tab: the journal section lists the pick (pending, live Circa price unknown here)
    assert any("Bitácora de apuestas" in m.value for m in at.markdown)
    assert "CLV promedio" in [m.label for m in at.metric]
    assert no_network == []


def test_parlay_builder_renders_for_selected_rows(circa_scanner, jpath, no_network):
    at = _run_app()
    at.session_state["screener_table"] = {"selection": {"rows": [0, 1], "columns": [], "cells": []}}
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    labels = [m.label for m in at.metric]
    if "Prob. conjunta (sim)" not in labels:
        pytest.skip("AppTest cannot drive st.dataframe row selection in this Streamlit version")
    assert {"Momio justo", "Edge neto del boleto", "EV del boleto"} <= set(labels)
    at.number_input(key="parlay_offered").set_value(500).run()
    assert not at.exception and no_network == []
