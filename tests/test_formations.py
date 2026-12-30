"""Real formation rates per team (``team_ratings.compute_team_formations``)."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from scripts import export_deploy_db as ed
from src.features import team_ratings as tr
from src.models import snap_sim as ss

LINE = "1 C, 2 G, 1 QB, 2 T, "
MEN = {"11": LINE + "1 RB, 1 TE, 3 WR", "12": LINE + "1 RB, 2 TE, 2 WR", "21": "1 C, 1 FB, 2 G, 1 QB, 1 RB, 2 T, 1 TE, 2 WR"}
SNAPS = {"HVY": (1.6, 1.3), "SPR": (1.0, 1.05)}              # backs and tight ends per play


def _db(this_year_participation=False, snap_counts=True, late=None):
    """2025: both teams split 11 / 12 / 21; 2026: HVY plays under center with a fullback, SPR spreads out."""
    con, rng = duckdb.connect(), np.random.default_rng(1)
    sched, pbp, part, snaps = [], [], [], []
    for season in (2025, 2026):
        for week in range(1, 9):
            gid, day = f"{season}_{week:02d}_SPR_HVY", pd.Timestamp(f"{season}-09-07") + pd.Timedelta(days=7 * (week - 1))
            sched.append({"game_id": gid, "season": season, "game_date": day.date(), "home_team": "HVY", "away_team": "SPR"})
            if (season, week) == (2026, 8):
                continue                                     # the game to predict
            for team in ("HVY", "SPR"):
                for i in range(60):
                    n = float(len(pbp) + 1)
                    gun = rng.random() < (0.6 if season == 2025 else 0.3 if team == "HVY" else 0.85)
                    look = rng.choice(["11", "12", "21"], p=(0.6, 0.25, 0.15) if gun else (0.3, 0.4, 0.3))
                    pbp.append({"game_id": gid, "play_id": n, "posteam": team, "down": float(1 + i % 3), "ydstogo": float(1 + i % 10),
                                "yardline_100": float(5 + i), "shotgun": float(gun), "play_type": "pass" if rng.random() < (0.7 if gun else 0.3) else "run"})
                    if season == 2025 or this_year_participation:
                        part.append({"game_id": gid, "play_id": n, "offense_personnel": MEN[look]})
                rb, te = SNAPS[team]
                snaps += [{"game_id": gid, "team": team, "position": p, "offense_snaps": 60.0 * k, "offense_pct": 1.0 * k}
                          for p, k in (("QB", 1), ("C", 1), ("G", 1), ("RB", 1), ("FB", rb - 1), ("TE", 1), ("TE", te - 1))]
    pbp = pd.DataFrame(pbp).assign(qb_dropback=lambda d: (d.play_type == "pass").astype(float))
    if late:
        pbp.loc[pbp.game_id == late, "shotgun"] = 1.0
    frames = {"schedules": pd.DataFrame(sched), "pbp": pbp, "participation": pd.DataFrame(part), "snap_counts": pd.DataFrame(snaps)}
    for name, df in frames.items():
        if name != "snap_counts" or snap_counts:
            con.register("_d", df)
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM _d")
            con.unregister("_d")
    return con


def _next(d):
    return d[d.game_id == "2026_08_SPR_HVY"].set_index(["team", "situation"])


@pytest.fixture(scope="module")
def table():
    return tr.compute_team_formations(_db())


def test_rates_follow_each_team_and_add_up(table):
    r = _next(table)
    assert len(r) == 8 and set(r.personnel_source) == {"snap_counts"} and (r.formation_games == 6).all()
    assert r.loc[("HVY", "early_down"), "shotgun_rate"] < 0.5 < 0.7 < r.loc[("SPR", "early_down"), "shotgun_rate"]
    assert r.loc[("HVY", "early_down"), "p21"] > 0.4 and r.loc[("SPR", "early_down"), "p21"] < 0.05
    assert r.loc[("SPR", "early_down"), "p11"] > 0.8
    for tail in ("", "_sg", "_uc"):
        assert np.allclose(r[[f"p{n}{tail}" for n in ("11", "12", "21", "_empty")]].sum(axis=1), 1)
    assert (r.pass11_sg > r.pass11_uc).all()


def test_tilt_matches_the_real_men_on_the_field(table):
    r = _next(table).xs("HVY")
    assert np.allclose(r.backs_per_play, 1.6) and np.allclose(r.tight_ends_per_play, 1.3)
    assert abs((r.p21 * r.plays).sum() / r.plays.sum() - 0.6) < 0.02          # one extra back on 60% of the plays


def test_rates_never_see_the_game_or_later_ones(table):
    changed = tr.compute_team_formations(_db(late="2026_05_SPR_HVY"))
    a, b = (d[d.game_id <= "2026_05_SPR_HVY"].reset_index(drop=True) for d in (table, changed))
    pd.testing.assert_frame_equal(a, b)
    assert not _next(table).shotgun_rate.equals(_next(changed).shotgun_rate)
    assert not table.game_id.str.startswith("2025").any()                     # no earlier season to learn the packages from


def test_sources_fall_back(table):
    assert set(_next(tr.compute_team_formations(_db(this_year_participation=True))).personnel_source) == {"participation"}
    bare = _next(tr.compute_team_formations(_db(snap_counts=False)))
    assert set(bare.personnel_source) == {"league"} and np.allclose(bare.xs("HVY").p21_uc, bare.xs("SPR").p21_uc)
    con = duckdb.connect()
    con.execute("CREATE TABLE pbp (game_id VARCHAR)")
    assert tr.compute_team_formations(con).empty


def test_simulator_reads_the_table_and_the_export_ships_it():
    con = _db()
    assert ss.team_formations(con, "2026_08_SPR_HVY", ["HVY", "SPR"]) == {}
    assert tr.build_team_formations(con) > 0
    books = ss.team_formations(con, "2026_08_SPR_HVY", ["HVY", "SPR"])
    under = {t: 1 - sum(q for (a, _), q in zip(b.LOOKS, b.cells["early_down"][0]) if a == "shotgun") for t, b in books.items()}
    assert under["HVY"] > under["SPR"] + 0.3 and books["HVY"].pass_mix[2] > books["SPR"].pass_mix[2] + 0.2
    assert ss.team_formations(con, "2025_01_SPR_HVY", ["HVY"]) == {}
    assert "team_formations" in ed.FULL_TABLES
