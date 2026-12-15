"""The ``Backtest & CLV`` snapshot section must render when ``odds_snapshots`` is absent or empty.

No network: these tests only open local tmp DuckDB files.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest
from streamlit.testing.v1 import AppTest

from src.app import state
from src.evaluation import snapshot_clv as sc
from src.ingestion import odds_client as oc


def _db(tmp_path: Path, with_table: bool) -> Path:
    path = tmp_path / "deploy_model.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE placeholder (x INTEGER)")
        if with_table:
            con.execute(oc.ODDS_SNAPSHOTS_DDL)
    return path


@pytest.fixture(autouse=True)
def _fresh_cache():
    cached = state.cached_snapshot_clv      # held: one test deletes the attribute
    cached.clear()
    yield
    cached.clear()


@pytest.mark.parametrize("with_table", [False, True], ids=["table_absent", "table_empty"])
def test_cached_snapshot_clv_empty_without_snapshots(tmp_path, monkeypatch, with_table):
    path = _db(tmp_path, with_table)
    monkeypatch.setenv("NFL_DB_PATH", str(path))
    clv = state.cached_snapshot_clv(state.db_version(path))
    assert clv.empty and list(clv.columns) == sc.CLV_COLUMNS


def test_cached_snapshot_clv_missing_db(tmp_path, monkeypatch):
    monkeypatch.setenv("NFL_DB_PATH", str(tmp_path / "nope.duckdb"))
    clv = state.cached_snapshot_clv("missing")
    assert clv.empty and list(clv.columns) == sc.CLV_COLUMNS


def _render_section():
    import app
    from src.app import state as s
    app.snapshot_section(s.db_version())


@pytest.mark.parametrize("with_table", [False, True], ids=["table_absent", "table_empty"])
def test_snapshot_section_renders_info_without_snapshots(tmp_path, monkeypatch, with_table):
    monkeypatch.setenv("NFL_DB_PATH", str(_db(tmp_path, with_table)))
    at = AppTest.from_function(_render_section, default_timeout=60).run()
    assert not at.exception
    assert any("Aún no hay snapshots" in i.value for i in at.info)


def test_snapshot_section_survives_stale_state_module(tmp_path, monkeypatch):
    monkeypatch.setenv("NFL_DB_PATH", str(_db(tmp_path, False)))
    monkeypatch.delattr(state, "cached_snapshot_clv")
    at = AppTest.from_function(_render_section, default_timeout=60).run()
    assert not at.exception
    assert any("reinicia la app" in w.value for w in at.warning)
