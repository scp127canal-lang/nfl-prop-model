"""odds_snapshots: recorded on every live pull (Circa no-vig line/price + market consensus) and the
historical CLV computed from them. All HTTP goes through httpx.MockTransport; real network is blocked."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import duckdb
import httpx
import numpy as np
import pandas as pd
import pytest

from src.evaluation import devig as dv
from src.evaluation import snapshot_clv as sc
from src.ingestion import odds_client as oc

API_KEY = "test-secret-key-123"
EVENT = "aaaa1111"
KICKOFF = "2099-11-29T18:00:00Z"


@pytest.fixture(autouse=True)
def _block_real_network(monkeypatch):
    async def _boom(*args, **kwargs):
        raise AssertionError("Real network access attempted in tests!")
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", _boom)


def _book(key, h2h, over, under, point=265.5):
    return {"key": key, "title": key, "last_update": "2099-11-23T20:00:00Z", "markets": [
        {"key": "h2h", "outcomes": [{"name": "Detroit Lions", "price": h2h[0]},
                                    {"name": "Green Bay Packers", "price": h2h[1]}]},
        {"key": "player_pass_yds", "outcomes": [
            {"name": "Over", "description": "Jared Goff", "price": over, "point": point},
            {"name": "Under", "description": "Jared Goff", "price": under, "point": point}]}]}


def _payload(step: int) -> dict:
    """step 0 = opening pull, step 1 = later pull: Lions shorten, Goff's Over gets juiced."""
    lions = (-150, 130) if step == 0 else (-180, 155)
    over = (-110, -110) if step == 0 else (-130, 110)
    return {"id": EVENT, "sport_key": oc.SPORT_KEY, "commence_time": KICKOFF, "home_team": "Detroit Lions",
            "away_team": "Green Bay Packers",
            "bookmakers": [_book("draftkings", lions, *over), _book("fanduel", lions, -112, -108),
                           _book("circasports", lions, *over)]}


class FakeAPI:
    def __init__(self):
        self.step = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        h = {"x-requests-remaining": "9000", "x-requests-used": "1", "x-requests-last": "1"}
        if request.url.path.endswith("/events"):
            return httpx.Response(200, headers=h, json=[{"id": EVENT, "sport_key": oc.SPORT_KEY,
                                                          "commence_time": KICKOFF, "home_team": "Detroit Lions",
                                                          "away_team": "Green Bay Packers"}])
        return httpx.Response(200, headers=h, json=_payload(self.step))


async def _pull(api: FakeAPI, tmp_path):
    return await oc.run_live(API_KEY, markets=["h2h", "player_pass_yds"], raw_dir=tmp_path / "raw",
                             db_path=tmp_path / "t.duckdb", transport=httpx.MockTransport(api),
                             cache_ttl=timedelta(0))


def _snaps(tmp_path) -> pd.DataFrame:
    with duckdb.connect(str(tmp_path / "t.duckdb")) as con:
        return con.execute("SELECT * FROM odds_snapshots ORDER BY snapshot_ts_utc, selection_key").df()


@pytest.mark.asyncio
async def test_live_pull_records_circa_and_consensus_snapshot(tmp_path):
    await _pull(FakeAPI(), tmp_path)
    s = _snaps(tmp_path)
    assert set(s["market_key"]) == {"h2h", "player_pass_yds"} and s["snapshot_ts_utc"].nunique() == 1
    over = s[(s.market_key == "player_pass_yds") & (s.outcome_name == "Over")].iloc[0]
    assert over["circa_line"] == 265.5 and over["circa_american"] == -110
    assert over["circa_fair_prob"] == pytest.approx(0.5)
    assert over["consensus_n_books"] == 3
    # consensus = mean of each book's no-vig probability (rule 5), renormalized within the group
    fd = dv.devig_american([-112, -108], "shin")[0]
    assert over["consensus_fair_prob"] == pytest.approx((0.5 + 0.5 + fd) / 3, abs=1e-9)
    assert s.groupby(["market_key", "outcome_description"], dropna=False)["consensus_fair_prob"].sum().to_numpy() \
        == pytest.approx(1.0)
    assert over["best_american"] == -110 and over["best_book"] in {"draftkings", "circasports"}


@pytest.mark.asyncio
async def test_each_pull_adds_a_snapshot_and_dry_run_does_not(tmp_path):
    api = FakeAPI()
    await _pull(api, tmp_path)
    api.step = 1
    await _pull(api, tmp_path)
    s = _snaps(tmp_path)
    assert s["snapshot_ts_utc"].nunique() == 2
    oc.run_dry(raw_dir=tmp_path / "raw", db_path=tmp_path / "t.duckdb")     # cached ingest: no new snapshot
    assert _snaps(tmp_path)["snapshot_ts_utc"].nunique() == 2


def test_record_snapshots_is_idempotent_per_pull(tmp_path):
    raw = pd.DataFrame(oc.parse_event_odds({"fetched_at_utc": "2099-11-23T12:00:00+00:00", "data": _payload(0)},
                                           "f.json"), columns=oc.RAW_ODDS_COLUMNS)
    snaps = oc.snapshot_frame(raw)
    with duckdb.connect(str(tmp_path / "x.duckdb")) as con:
        oc.record_snapshots(con, snaps)
        oc.record_snapshots(con, snaps)
        assert con.execute("SELECT COUNT(*) FROM odds_snapshots").fetchone()[0] == len(snaps)
    assert oc.snapshot_frame(raw.iloc[0:0]).empty


@pytest.mark.asyncio
async def test_snapshot_clv_measures_line_move(tmp_path):
    api = FakeAPI()
    await _pull(api, tmp_path)
    api.step = 1
    await _pull(api, tmp_path)
    with duckdb.connect(str(tmp_path / "t.duckdb")) as con:
        clv = sc.selection_clv(sc.load_snapshots(con)).set_index(["market_key", "outcome_name"])
    over = clv.loc[("player_pass_yds", "Over")]
    under = clv.loc[("player_pass_yds", "Under")]
    assert over["n_snapshots"] == 2
    assert over["consensus_move_pp"] > 0 > under["consensus_move_pp"]
    # Circa opened Over at -110 (no-vig 50%) and closed -130/+110: the opening price beat the close
    close = dv.devig_american([-130, 110], "shin")[0]
    assert over["close_circa_fair"] == pytest.approx(close)
    assert over["clv_circa_pct"] == pytest.approx(100 * (close * dv.american_to_decimal(-110) - 1))
    assert over["clv_circa_pct"] > 0 > under["clv_circa_pct"]
    assert clv.loc[("h2h", "Detroit Lions"), "clv_best_pct"] > 0

    by = sc.clv_by_market(clv.reset_index())
    assert set(by["base_market"]) == {"h2h", "player_pass_yds", "All"}
    assert by.set_index("base_market").at["All", "selections"] == len(clv)


def test_snapshot_clv_needs_two_snapshots_and_same_circa_line():
    t0 = datetime(2099, 11, 23, 12)
    base = {"selection_key": "k", "event_id": "e", "home_team": "H", "away_team": "A",
            "commence_time_utc": pd.Timestamp("2099-11-29 18:00"), "market_key": "player_pass_yds",
            "base_market": "player_pass_yds", "outcome_name": "Over", "outcome_description": "QB",
            "outcome_point": 265.5, "consensus_n_books": 3, "best_american": -105.0, "best_book": "dk",
            "circa_american": -110.0}
    one = pd.DataFrame([{**base, "snapshot_ts_utc": t0, "consensus_fair_prob": 0.5, "circa_line": 265.5,
                         "circa_fair_prob": 0.5}])
    c = sc.selection_clv(one)
    assert c["n_snapshots"].iloc[0] == 1 and np.isnan(c["clv_best_pct"].iloc[0])
    assert sc.clv_by_market(c).empty

    moved = pd.concat([one, pd.DataFrame([{**base, "snapshot_ts_utc": t0 + timedelta(hours=5),
                                           "consensus_fair_prob": 0.55, "circa_line": 267.5,
                                           "circa_fair_prob": 0.5}])])
    c = sc.selection_clv(moved).iloc[0]
    assert c["consensus_move_pp"] == pytest.approx(5.0)
    assert np.isnan(c["clv_circa_pct"])                      # Circa moved its line: no like-for-like CLV
    assert c["clv_best_pct"] == pytest.approx(100 * (0.55 * dv.american_to_decimal(-105) - 1))

    after_kick = pd.DataFrame([{**base, "snapshot_ts_utc": datetime(2099, 11, 30), "consensus_fair_prob": 0.9,
                                "circa_line": 265.5, "circa_fair_prob": 0.9}])
    with duckdb.connect(":memory:") as con:
        assert sc.load_snapshots(con).empty
        con.execute(oc.ODDS_SNAPSHOTS_DDL)
        full = pd.concat([moved, after_kick]).assign(devig_method="shin", recorded_at_utc=t0)
        oc.record_snapshots(con, full[oc.ODDS_SNAPSHOT_COLUMNS])
        assert len(sc.load_snapshots(con)) == 2              # post-kickoff quotes never count as the close
