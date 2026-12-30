"""Every market line comes from the last odds pull: spreads / totals (market_lines) and player props (latest_odds)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from src.app import components as ui
from src.app import social_studio as so
from src.app import state
from src.ingestion import odds_client as oc
from src.models import game_sim as gs
from src.models import market_lines as ml
from tests.test_app import TEAM_FULL
from tests.test_features import LEAGUE, UPCOMING_WEEK
from tests.test_models import build_db, enrich

BOOKS = ("draftkings", "fanduel", "betmgm")


def _pull(con, game, ts, spreads, totals, props=(), *, snapshot=True, event="evt"):
    """One pull of ``game``: ``spreads`` / ``totals`` book -> home point / total; ``props`` (book, player, line, over, under)."""
    _, home, away, kick = game
    h, a = TEAM_FULL[home], TEAM_FULL[away]
    books = []
    for b in dict.fromkeys([*spreads, *totals, *(p[0] for p in props)]):
        mk = []
        if b in spreads:
            mk.append({"key": "spreads", "outcomes": [{"name": h, "price": -110, "point": spreads[b]},
                                                      {"name": a, "price": -110, "point": -spreads[b]}]})
        if b in totals:
            mk.append({"key": "totals", "outcomes": [{"name": n, "price": -110, "point": totals[b]} for n in ("Over", "Under")]})
        mine = [p for p in props if p[0] == b]
        if mine:
            mk.append({"key": "player_receptions", "outcomes": [
                {"name": n, "description": p[1], "price": p[3 + i], "point": p[2]} for p in mine for i, n in enumerate(("Over", "Under"))]})
        books.append({"key": b, "title": b, "last_update": ts.isoformat(), "markets": mk})
    w = {"fetched_at_utc": ts.isoformat(), "data": {"id": event, "home_team": h, "away_team": a,
                                                    "commence_time": kick.isoformat(), "bookmakers": books}}
    rows = oc.parse_event_odds(w, f"{event}_{ts:%Y%m%d%H%M%S}.json")
    oc.ingest_rows(con, rows)
    if snapshot:
        oc.record_snapshots(con, oc.snapshot_frame(pd.DataFrame(rows, columns=oc.RAW_ODDS_COLUMNS)))


@pytest.fixture
def db(tmp_path):
    """(connection, upcoming game): the schedule still says home -8.5, total 44.5."""
    con = build_db(enrich(LEAGUE), tmp_path / "lines.duckdb")
    gid, home, away, day = con.execute("SELECT game_id, home_team, away_team, game_date FROM schedules WHERE week = ? "
                                       "ORDER BY game_id LIMIT 1", [UPCOMING_WEEK]).fetchone()
    con.execute("UPDATE schedules SET spread_line = 8.5, total_line = 44.5 WHERE game_id = ?", [gid])
    yield con, (gid, home, away, datetime.combine(pd.Timestamp(day).date(), datetime.min.time(), tzinfo=timezone.utc) + timedelta(hours=18))
    con.close()


def test_schedule_line_only_without_pulls(db):
    con, game = db
    assert ml.current_line(con, game[0]) == (8.5, 44.5)
    assert ml.current_lines(con).set_index("game_id").loc[game[0], ["spread_as_of", "total_as_of"]].isna().all()


def test_spread_and_total_come_from_the_newest_snapshot(db):
    con, game = db
    k = game[3]
    # the newest is recorded first: insertion order must not matter
    _pull(con, game, k - timedelta(hours=5), dict.fromkeys(BOOKS, -11.0), dict.fromkeys(BOOKS, 41.5))
    _pull(con, game, k - timedelta(days=2), dict.fromkeys(BOOKS, -8.5), dict.fromkeys(BOOKS, 44.5))
    _pull(con, game, k + timedelta(hours=1), dict.fromkeys(BOOKS, -20.5), dict.fromkeys(BOOKS, 60.5))      # live line: ignored
    assert ml.current_line(con, game[0]) == (11.0, 41.5)
    con.execute("DROP TABLE raw_odds")                                                                     # odds_snapshots is enough
    assert ml.current_line(con, game[0]) == (11.0, 41.5)


def test_circa_first_then_the_median_book(db):
    con, game = db
    k = game[3]
    _pull(con, game, k - timedelta(hours=9), {"circasports": -8.5, **dict.fromkeys(BOOKS, -9.0)}, {"circasports": 44.5})
    assert ml.current_line(con, game[0]) == (8.5, 44.5)
    _pull(con, game, k - timedelta(hours=5), {"draftkings": -10.5, "fanduel": -11.0, "betmgm": -11.0, "lowvig": -12.5}, {"fanduel": 41.5})
    for _ in range(2):                                               # Circa is not in the last pull: its old line is not kept
        assert ml.current_line(con, game[0]) == (11.0, 41.5)
        con.execute("DROP TABLE IF EXISTS raw_odds")


def test_a_pull_without_totals_keeps_the_last_total_and_cached_payloads_count(db):
    con, game = db
    k = game[3]
    _pull(con, game, k - timedelta(hours=9), {"fanduel": -9.5}, {"fanduel": 43.5})
    _pull(con, game, k - timedelta(hours=5), {"fanduel": -11.0}, {}, snapshot=False)                       # Load cached odds
    assert ml.current_line(con, game[0]) == (11.0, 43.5)


def test_played_games_keep_the_closing_line(db):
    con, game = db
    _pull(con, game, game[3] - timedelta(hours=9), {"fanduel": -11.0}, {"fanduel": 41.5})
    con.execute("UPDATE schedules SET home_score = 20, away_score = 17, total_line = NULL WHERE game_id = ?", [game[0]])
    assert ml.current_line(con, game[0]) == (8.5, 41.5)              # the pull only fills in the missing one


def test_the_line_reaches_the_simulation_the_pill_the_replay_and_the_thread(db, monkeypatch, tmp_path):
    con, game = db
    gid, home, away, k = game
    before, _ = gs.game_inputs(con, gid)
    _pull(con, game, k - timedelta(days=2), dict.fromkeys(BOOKS, -8.5), dict.fromkeys(BOOKS, 44.5))
    _pull(con, game, k - timedelta(hours=5), {"circasports": -11.0, **dict.fromkeys(BOOKS, -10.5)}, dict.fromkeys(BOOKS, 41.5))
    params, _ = gs.game_inputs(con, gid)
    want, _ = gs.game_inputs(con, gid, spread=11.0, total=41.5)
    for t in (home, away):
        assert params[t].pred_points == pytest.approx(want[t].pred_points) and params[t].market_total == 41.5
    assert params[home].pred_points - params[away].pred_points > before[home].pred_points - before[away].pred_points

    row = state.explorer_games(con, today=pd.Timestamp(k).tz_localize(None)).set_index("game_id").loc[gid].to_dict()
    assert (row["spread_line"], row["total_line"]) == (11.0, 41.5)
    assert f"Total 41.5 · {home} -11" in str(ui.total_spread_pill(None, row))
    # the books hang -10.5 and Circa -11: the thread writes about the same line as the rest
    m = so.game_market(state.latest_odds(con, True), gid, spread_line=row["spread_line"], total_line=row["total_line"])
    assert (m["spread"], m["total"]) == (11.0, 41.5) and m["p_home_cover"] == pytest.approx(0.5)

    con.close()
    monkeypatch.setenv("NFL_DB_PATH", str(tmp_path / "lines.duckdb"))
    monkeypatch.setattr(state.ss, "MEDIAN_CANDIDATES", 20)
    st.cache_data.clear()
    snap = state.cached_snap_game("v", gid, "random", 3, 1000, 1)
    points = state.cached_simulation("v", gid, "{}", 1000, 1).teams
    s = snap.summary_10k
    assert (s["spread_label"], s["spread_source"]) == (f"{home} -11", "market")
    assert s["cover_pct"] == pytest.approx(100 * np.mean(points[home]["points"] - points[away]["points"] > 11))


def test_props_use_only_the_last_pull(db):
    con, game = db
    gid, home, _, k = game
    wr = f"{home}_WR1"
    other = wr.replace("WR1", "WR2")
    old = [("fanduel", wr, 3.5, -110, -110), ("draftkings", wr, 3.5, -115, -105), ("betmgm", wr, 3.5, -105, -115),
           ("fanduel", other, 2.5, -110, -110)]
    _pull(con, game, k - timedelta(hours=5), {}, {}, [("fanduel", wr, 5.5, 120, -140)])        # one book left, one player
    _pull(con, game, k - timedelta(days=2), dict.fromkeys(BOOKS, -8.5), dict.fromkeys(BOOKS, 44.5), old)
    odds = state.latest_odds(con, True)
    props = odds[odds["market_key"] == "player_receptions"]
    assert set(props["outcome_point"]) == {5.5} and set(props["bookmaker_key"]) == {"fanduel"} and set(props["outcome_description"]) == {wr}
    assert set(odds["market_key"]) == {"player_receptions", "spreads", "totals"}               # markets the last pull skipped stay

    priced, _ = state.price_markets(con, n_trials=2000, include_started=True)
    p = priced[(priced["market_key"] == "player_receptions") & (priced["outcome_name"] == "Over")]
    assert p["line"].tolist() == [5.5] and p["best_american"].tolist() == [pytest.approx(120)]
    r = p.iloc[0]
    sim = gs.simulate_game(gid, con=con, n_trials=2000, seed=11)
    card = so.build_prop_card(con, sim, {"gsis_id": r["gsis_id"], "stat": "receptions", "side": "Over", "line": r["line"],
                                         "american": r["best_american"], "fair_prob": r["fair_prob"]})
    assert card.prob() == pytest.approx(np.mean(sim.get(r["gsis_id"], "receptions") > 5.5)) and card.break_even == pytest.approx(100 / 220)
    assert 5.5 in dict(card.ladder()) and card.fair_prob == pytest.approx(r["fair_prob"])


def test_new_odds_drop_cached_simulations_and_infographics(monkeypatch):
    session = {"authenticated": True, "prop_cards": {"items": [1]}, "prop_picks": ["a"], "prop_picks_kept": ["a"], "wi_result": {"out": ["x"]}}
    cleared = []
    monkeypatch.setattr(state.st, "session_state", session)
    monkeypatch.setattr(state.st.cache_data, "clear", lambda: cleared.append(1))
    monkeypatch.setattr(state, "is_authenticated", lambda: True)
    monkeypatch.setattr(state, "refresh_live_injuries", lambda **k: set())
    monkeypatch.setattr(state.oc, "load_api_key", lambda: "k")

    async def fails(*a, **k):
        raise RuntimeError("down")

    async def works(*a, **k):
        return oc.RunSummary(mode="live", events_seen=1)

    monkeypatch.setattr(state.oc, "run_live", fails)
    state.pull_live_odds_callback(("main",), ("us",), 1)
    assert session["pull_error"] and "prop_cards" in session          # nothing new came: the finished work stays
    monkeypatch.setattr(state.oc, "run_live", works)
    state.pull_live_odds_callback(("main",), ("us",), 1)
    assert not session["pull_error"] and not {"prop_cards", "prop_picks", "prop_picks_kept"} & set(session)
    assert session["wi_result"] == {"out": ["x"]} and len(cleared) == 2
