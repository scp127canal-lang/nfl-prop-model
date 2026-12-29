"""The deploy DB must carry the whole current season and simulate exactly like the full DB.

Runs on the real ``data/nfl_model.duckdb`` (read-only; skipped when absent), exported to a temp file
with the real script. The committed ``data/deploy_model.duckdb`` is not compared directly: the weekly
workflow runs the tests after ingesting new data and *before* exporting, so it is stale by design then.
"""

from __future__ import annotations

import inspect

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.ingestion import odds_client as oc
from src.models import game_sim as gs
from tests.test_deploy import _load_export_module
from tests.test_evaluation import two_season_league
from tests.test_models import build_db

SEASON = 2026
N_TRIALS = 200
N_PARTS = 4        # the season is split so the parts can run in separate processes (-k part0, ...)
# team ratings live in ``team_features`` and games in ``schedules``
SEASON_TABLES = ["team_features", "player_features", "schedules", "injuries"]


@pytest.fixture(scope="module")
def dbs(tmp_path_factory):
    """(export module, full DB connection, freshly exported deploy DB connection)."""
    src = oc.DEFAULT_DB_PATH
    if not src.exists():
        pytest.skip(f"{src.name} not available")
    mod = _load_export_module()
    dst = tmp_path_factory.mktemp("parity") / "deploy_model.duckdb"
    mod.export(src, dst)                                    # default size limit on purpose
    with duckdb.connect(str(src), read_only=True) as full, duckdb.connect(str(dst), read_only=True) as deploy:
        yield mod, full, deploy


@pytest.fixture(scope="module")
def roster_removed(dbs):
    """(game_id, gsis_id) the export drops on purpose (``validate_player_rosters``: unplayed games only)."""
    mod, full, _ = dbs
    path = full.execute("SELECT path FROM duckdb_databases() WHERE database_name = current_database()").fetchone()[0]
    con = duckdb.connect()
    try:
        con.execute(f"ATTACH '{path}' AS src (READ_ONLY)")
        for t in ("schedules", "player_features"):
            con.execute(f"CREATE TABLE main.{t} AS SELECT * FROM src.{t} WHERE season = {SEASON}")
        mod.validate_player_rosters(con)
        return set(con.execute(f"""SELECT game_id, gsis_id FROM src.player_features WHERE season = {SEASON}
                                   EXCEPT SELECT game_id, gsis_id FROM main.player_features""").fetchall())
    finally:
        con.close()


def _table(con, table):
    where = f"WHERE season = {SEASON}" if table in SEASON_TABLES else ""
    return con.execute(f'SELECT * FROM "{table}" {where} ORDER BY ALL').df()


def _has(con, table):
    return con.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [table]).fetchone()[0] > 0


@pytest.mark.parametrize("table", [*SEASON_TABLES, "odds_snapshots"])
def test_export_keeps_every_current_season_row(dbs, roster_removed, table):
    _, full, deploy = dbs
    if not _has(full, table):
        pytest.skip(f"{table} not in the full DB")          # CI never pulls odds
    types = [[r[:2] for r in c.execute(f'DESCRIBE "{table}"').fetchall()] for c in (full, deploy)]
    assert types[0] == types[1]
    a, b = _table(full, table), _table(deploy, table)
    if table == "player_features" and roster_removed:
        keep = [k not in roster_removed for k in zip(a["game_id"], a["gsis_id"])]
        a = a[keep].reset_index(drop=True)
    assert len(a) > 0 or table == "odds_snapshots"
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def _assert_same_sim(a: gs.SimResult, b: gs.SimResult) -> None:
    pd.testing.assert_frame_equal(a.players, b.players, check_exact=True)
    assert a.inputs == b.inputs
    for x, y in ((a.stats, b.stats), (a.teams, b.teams)):
        assert x.keys() == y.keys()
        for k in x:
            assert x[k].keys() == y[k].keys()
            for s in x[k]:
                np.testing.assert_array_equal(x[k][s], y[k][s], err_msg=f"{a.game_id} {k} {s}")
    assert a.available.keys() == b.available.keys()
    for k in a.available:
        np.testing.assert_array_equal(a.available[k], b.available[k])


@pytest.mark.parametrize("part", range(N_PARTS), ids=lambda i: f"part{i}")
def test_simulation_is_identical_on_deploy_db(dbs, roster_removed, monkeypatch, part):
    """Every simulable game of the season, same seed: bit-identical arrays from both DBs."""
    _, full, deploy = dbs
    # each DB's training set is built once by the real function instead of once per game
    data = {id(c): gs.build_game_dataset(c) for c in (full, deploy)}
    pd.testing.assert_frame_equal(data[id(full)], data[id(deploy)], check_exact=True)
    monkeypatch.setattr(gs, "build_game_dataset", lambda con: data[id(con)].copy())
    monkeypatch.setattr(gs, "_MODEL_CACHE", {})

    skip = {g for g, _ in roster_removed}
    games = [r[0] for r in full.execute("""SELECT game_id FROM schedules WHERE season = ? AND spread_line IS NOT NULL
        AND total_line IS NOT NULL ORDER BY game_date, game_id""", [SEASON]).fetchall() if r[0] not in skip]
    assert games
    for g in games[len(games) * part // N_PARTS:len(games) * (part + 1) // N_PARTS]:
        a, b = (gs.simulate_game(g, con=c, n_trials=N_TRIALS, seed=7) for c in (full, deploy))
        _assert_same_sim(a, b)


def test_export_copies_injuries_and_odds_snapshots(tmp_path):
    src, dst = tmp_path / "full.duckdb", tmp_path / "deploy.duckdb"
    con = build_db(two_season_league(), src)
    con.execute("CREATE OR REPLACE TABLE injuries AS SELECT 2026 AS season, 16.0 AS week, 'P1' AS gsis_id, 'Out' AS report_status")
    con.execute("CREATE OR REPLACE TABLE odds_snapshots AS SELECT 'evt1' AS event_id, 0.52 AS consensus_fair_prob")
    con.close()
    _load_export_module().export(src, dst)
    with duckdb.connect(str(dst), read_only=True) as b:
        assert b.execute("SELECT * FROM injuries").fetchall() == [(2026, 16.0, "P1", "Out")]
        assert [float(x) if i else x for i, x in enumerate(b.execute("SELECT * FROM odds_snapshots").fetchone())] == ["evt1", 0.52]


def test_default_size_limit_is_65_mb():
    mod = _load_export_module()
    assert mod.DEFAULT_MAX_MB == 65.0
    assert inspect.signature(mod.export).parameters["max_mb"].default == 65.0
