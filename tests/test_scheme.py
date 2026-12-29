"""Defensive scheme & pressure features (team_ratings / player_usage), the bounded scheme multiplier in
game_sim, and the Matchup Simulation Card helpers (state)."""

from __future__ import annotations

from datetime import date, timedelta

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.app import state
from src.config import MODEL_ADJUSTMENTS
from src.evaluation import audit as au
from src.features import player_usage as pu
from src.features import team_ratings as tr
from src.models import game_sim as gs
from tests.test_features import LEAGUE, UPCOMING_WEEK
from tests.test_models import build_db, enrich


# ======================================================================================
# Hand-built dropbacks: exact blitz / pressure rates
# ======================================================================================
def _scheme_db(with_participation: bool = True, n_games: int = 3) -> duckdb.DuckDBPyConnection:
    """Defense DEF faces OFF in ``n_games`` played games plus one upcoming game. Every played game has
    10 dropbacks: plays 0-3 have 5+ rushers, plays 0-1 a sack, play 2 a QB hit, plays 3-4 a hurry
    (``was_pressure`` only), plays 5-6 are deep completions of 20 yards, plays 7-9 short 5-yard ones."""
    d0 = date(2025, 9, 7)
    sched = pd.DataFrame({"game_id": [f"2025_{w:02d}_OFF_DEF" for w in range(1, n_games + 2)],
                          "season": 2025, "week": range(1, n_games + 2), "game_type": "REG",
                          "game_date": [d0 + timedelta(days=7 * i) for i in range(n_games + 1)],
                          "home_team": "DEF", "away_team": "OFF"})
    rows, part = [], []
    for g in sched["game_id"][:n_games]:
        for i in range(10):
            deep = i in (5, 6)
            att = i >= 5 or i in (2, 3, 4)
            rows.append({"game_id": g, "play_id": i, "season": 2025, "season_type": "REG", "posteam": "OFF",
                         "defteam": "DEF", "qtr": 1, "wp": 0.5, "qb_dropback": 1, "two_point_attempt": 0,
                         "qb_spike": 0, "sack": int(i < 2), "qb_hit": int(i == 2), "pass_attempt": int(att or i < 2),
                         "air_yards": (25.0 if deep else 4.0) if att else None,
                         "passing_yards": 20.0 if deep else (5.0 if i >= 7 else None), "epa": 0.1,
                         "passer_player_id": "QB1", "receiver_player_id": "WRD" if deep else ("WRS" if att else None)})
            part.append({"game_id": g, "play_id": i, "number_of_pass_rushers": 5 if i < 4 else 4,
                         "was_pressure": i < 5, "defense_man_zone_type": "MAN_COVERAGE" if i < 3 else "ZONE_COVERAGE"})
    con = duckdb.connect()
    con.register("_s", sched)
    con.execute("CREATE TABLE schedules AS SELECT * FROM _s")
    con.register("_p", pd.DataFrame(rows))
    con.execute("CREATE TABLE pbp AS SELECT * FROM _p")
    if with_participation:
        con.register("_pa", pd.DataFrame(part))
        con.execute("CREATE TABLE participation AS SELECT * FROM _pa")
    return con


@pytest.fixture
def loose_minimum(monkeypatch):
    monkeypatch.setattr(tr, "SCHEME_MIN_DROPBACKS", 5)


def _upcoming(df: pd.DataFrame, team: str = "DEF") -> pd.Series:
    return df[df["team"] == team].sort_values("game_date").iloc[-1]


def test_blitz_and_pressure_rates_are_exact(loose_minimum):
    d = tr.compute_defense_scheme(_scheme_db())
    r = _upcoming(d)
    assert r["scheme_games"] == 3 and r["dropbacks"] == 30
    assert r["blitz_rate"] == pytest.approx(4 / 10)                 # number_of_pass_rushers >= 5
    assert r["pressure_source"] == "participation"
    assert r["pressure_rate"] == pytest.approx(5 / 10)              # sack + QB hit + hurry, over dropbacks
    assert r["hit_sack_rate"] == pytest.approx(3 / 10)              # pbp only: sack or QB hit
    assert r["man_coverage_rate"] == pytest.approx(0.3) and r["zone_coverage_rate"] == pytest.approx(0.7)
    # every dropback of the window is DEF's, so the league baseline is the same plays
    assert r["league_pressure_rate"] == pytest.approx(0.5) and r["league_blitz_rate"] == pytest.approx(0.4)
    assert r["hit_sack_rate_shrunk"] == pytest.approx(0.3)          # shrunk toward an identical league rate


def test_pressure_falls_back_to_pbp_without_participation(loose_minimum):
    r = _upcoming(tr.compute_defense_scheme(_scheme_db(with_participation=False)))
    assert r["pressure_source"] == "pbp"
    assert r["pressure_rate"] == pytest.approx(0.3) == r["hit_sack_rate"]
    assert pd.isna(r["blitz_rate"]) and pd.isna(r["man_coverage_rate"]) and pd.isna(r["zone_coverage_rate"])
    assert np.isfinite(r["short_ypa_ratio"]) and np.isfinite(r["deep_ypa_ratio"])   # depth fallback always there


def test_short_and_deep_ypa(loose_minimum):
    r = _upcoming(tr.compute_defense_scheme(_scheme_db()))
    # 3 short attempts incomplete (plays 2-4) + 3 short of 5 yards -> 15 / 6; deep 20 / 1
    assert r["league_short_ypa"] == pytest.approx(15 / 6) and r["league_deep_ypa"] == pytest.approx(20.0)
    assert r["league_deep_share"] == pytest.approx(2 / 8)


def test_defense_scheme_is_point_in_time(loose_minimum):
    con = _scheme_db()
    d = tr.compute_defense_scheme(con).sort_values("game_date")
    first = d[d["team"] == "DEF"].iloc[0]
    assert first["scheme_games"] == 0 and pd.isna(first["hit_sack_rate"])       # nothing before game 1
    second = d[d["team"] == "DEF"].iloc[1]
    assert second["scheme_games"] == 1
    # a later game's plays never reach an earlier row
    con.execute("UPDATE pbp SET sack = 1 WHERE game_id = '2025_03_OFF_DEF'")
    after = tr.compute_defense_scheme(con).sort_values("game_date")
    key = ["game_id", "team"]
    before3 = d[d["game_id"] <= "2025_03_OFF_DEF"].set_index(key)["hit_sack_rate"]
    after3 = after[after["game_id"] <= "2025_03_OFF_DEF"].set_index(key)["hit_sack_rate"]
    pd.testing.assert_series_equal(before3, after3)
    assert _upcoming(after)["hit_sack_rate"] > _upcoming(d)["hit_sack_rate"]


def test_player_scheme_profiles_and_window(loose_minimum):
    p = pu.compute_player_scheme(_scheme_db()).set_index(["gsis_id", "game_id"])
    qb = p.loc[("QB1", "2025_03_OFF_DEF")]
    assert qb["db_n"] == 30 and qb["press_n"] == 9 and qb["blitz_n"] == 12 and qb["scheme_games"] == 3
    assert qb["clean_yds"] == pytest.approx(3 * (2 * 20 + 3 * 5))
    assert p.loc[("WRD", "2025_03_OFF_DEF"), "deep_tgt"] == 6
    assert p.loc[("WRS", "2025_01_OFF_DEF"), "short_tgt"] == 6
    small = pu.compute_player_scheme(_scheme_db(), window=2).set_index(["gsis_id", "game_id"])
    assert small.loc[("QB1", "2025_03_OFF_DEF"), "db_n"] == 20                 # rolling window, not cumulative


# ======================================================================================
# Multiplier: direction and the [0.93, 1.07] bound
# ======================================================================================
LEAGUE_ROW = {"team": "DEF", "home_team": "DEF", "away_team": "OFF", "scheme_games": 6,
              "league_hit_sack_rate": 0.15, "hit_sack_rate_shrunk": 0.15, "hit_sack_rate": 0.15,
              "league_pressured_ypd": 2.9, "league_clean_ypd": 6.9, "league_short_ypa": 6.0, "league_deep_ypa": 11.5,
              "short_ypa_ratio": 1.0, "deep_ypa_ratio": 1.0, "league_deep_share": 0.2}


def _players() -> pd.DataFrame:
    return pd.DataFrame({"gsis_id": ["QB", "WR_DEEP", "WR_SHORT", "RB"], "team": "OFF",
                         "position": ["QB", "WR", "WR", "RB"], "is_starting_qb": [True, False, False, False],
                         "active": True, "catch_rate": [0.65, 0.55, 0.75, 0.8], "ypr": [10.0, 16.0, 8.0, 7.0]})


PROFILES = pd.DataFrame({"short_tgt": [0.0, 30.0, 140.0], "short_yds": [0.0, 180.0, 840.0],
                         "deep_tgt": [0.0, 50.0, 5.0], "deep_yds": [0.0, 600.0, 50.0],
                         "db_n": [500.0, 0.0, 0.0], "press_n": [75.0, 0.0, 0.0], "press_yds": [150.0, 0.0, 0.0],
                         "clean_yds": [3000.0, 0.0, 0.0]}, index=pd.Index(["QB", "WR_DEEP", "WR_SHORT"], name="gsis_id"))


def test_league_average_defense_is_neutral():
    f, info = gs.scheme_factors(_players(), {"defense": {"OFF": LEAGUE_ROW}, "profiles": PROFILES})
    assert np.allclose(f["factor"], 1.0)
    assert info["OFF"]["defense"] == "DEF" and info["OFF"]["usable"]


def test_pressure_and_depth_directions():
    strong_rush = {**LEAGUE_ROW, "hit_sack_rate_shrunk": 0.20}
    f = gs.scheme_factors(_players(), {"defense": {"OFF": strong_rush}, "profiles": PROFILES})[0].set_index("gsis_id")
    assert (f.loc[["WR_DEEP", "WR_SHORT", "RB"], "factor"] < 1).all()      # every receiver of the QB pays
    assert f.loc["QB", "factor"] == 1.0                                     # QB lines are sums over receivers
    weak_deep = {**LEAGUE_ROW, "deep_ypa_ratio": 1.10, "short_ypa_ratio": 0.97}
    f = gs.scheme_factors(_players(), {"defense": {"OFF": weak_deep}, "profiles": PROFILES})[0].set_index("gsis_id")
    assert f.loc["WR_DEEP", "depth"] > 1 > f.loc["WR_SHORT", "depth"]
    assert f.loc["RB", "depth"] == 1.0                                      # depth only for WR / TE
    # a defense that is better (or worse) by the same amount everywhere moves nobody: DvP's job
    uniform = {**LEAGUE_ROW, "deep_ypa_ratio": 1.08, "short_ypa_ratio": 1.08}
    f = gs.scheme_factors(_players(), {"defense": {"OFF": uniform}, "profiles": PROFILES})[0]
    assert np.allclose(f["depth"], 1.0)


@pytest.mark.parametrize("rush, deep, short", [(0.60, 3.0, 0.3), (0.01, 0.2, 3.0), (0.60, 0.2, 3.0), (0.01, 3.0, 0.3)])
def test_scheme_multiplier_is_bounded(rush, deep, short):
    row = {**LEAGUE_ROW, "hit_sack_rate_shrunk": rush, "deep_ypa_ratio": deep, "short_ypa_ratio": short}
    f, _ = gs.scheme_factors(_players(), {"defense": {"OFF": row}, "profiles": PROFILES})
    lo, hi = gs.SCHEME_FACTOR_BOUNDS
    assert (lo, hi) == (0.93, 1.07)
    assert f["factor"].between(lo, hi).all()
    assert (f["factor"].round(6).isin([lo, hi])).any()                      # extreme inputs hit the bound
    out = gs.apply_scheme_matchup(_players(), f)
    ratio = (out["catch_rate"] / _players()["catch_rate"]) ** 1 * (out["ypr"] / _players()["ypr"])
    assert ratio.between(lo - 1e-9, hi + 1e-9).all()                        # catch x ypr = f^0.4 x f^0.6 = f


def test_apply_scheme_reclips_and_skips_overrides():
    stale = pd.DataFrame({"gsis_id": ["WR_DEEP", "WR_SHORT"], "factor": [1.5, 0.5]})
    out = gs.apply_scheme_matchup(_players(), stale, skip={"WR_SHORT"}).set_index("gsis_id")
    base = _players().set_index("gsis_id")
    total = out["catch_rate"] / base["catch_rate"] * out["ypr"] / base["ypr"]
    assert total["WR_DEEP"] == pytest.approx(1.07) and total["WR_SHORT"] == pytest.approx(1.0)


def test_thin_defense_window_or_missing_tables_do_nothing():
    thin = {**LEAGUE_ROW, "scheme_games": gs.SCHEME_MIN_DEF_GAMES - 1, "hit_sack_rate_shrunk": 0.3}
    f, info = gs.scheme_factors(_players(), {"defense": {"OFF": thin}, "profiles": PROFILES})
    assert np.allclose(f["factor"], 1.0) and not info["OFF"]["usable"]
    f, info = gs.scheme_factors(_players(), {"defense": {}, "profiles": pd.DataFrame()})
    assert np.allclose(f["factor"], 1.0) and info["OFF"]["defense"] is None


def test_scheme_flag_registered_and_off_by_default():
    assert "scheme_matchup" in MODEL_ADJUSTMENTS
    assert MODEL_ADJUSTMENTS["scheme_matchup"] is False


# ======================================================================================
# Full simulation: team totals unchanged, CRPS stable, card helpers
# ======================================================================================
@pytest.fixture(scope="module")
def scheme_con(tmp_path_factory):
    con = build_db(enrich(LEAGUE), tmp_path_factory.mktemp("scheme") / "scheme.duckdb")
    tr.build_defense_scheme(con)
    pu.build_player_scheme(con)
    yield con
    con.close()


@pytest.fixture(scope="module")
def game_id(scheme_con):
    return scheme_con.execute("SELECT game_id FROM schedules WHERE week = ? ORDER BY game_id LIMIT 1",
                              [UPCOMING_WEEK]).fetchone()[0]


def _pair(con, gid, n=4000, seed=11):
    off = gs.simulate_game(gid, con=con, seed=seed, n_trials=n, adjustments={"scheme_matchup": False})
    on = gs.simulate_game(gid, con=con, seed=seed, n_trials=n, adjustments={"scheme_matchup": True})
    return off, on


def test_scheme_keeps_team_totals(scheme_con, game_id):
    off, on = _pair(scheme_con, game_id)
    assert set(on.scheme) == set(on.teams) and all(v["applied"] == v["usable"] for v in on.scheme.values())
    assert not any(v["applied"] for v in off.scheme.values())
    for t in on.teams:
        for stat in ("points", "plays", "dropbacks"):
            if stat in on.teams[t]:
                np.testing.assert_array_equal(on.teams[t][stat], off.teams[t][stat])
        ids = [p for p in on.stats if on.players.set_index("gsis_id").loc[p, "team"] == t]
        tgt = lambda r: sum(r.stats[p]["targets"] for p in ids if "targets" in r.stats[p])  # noqa: E731
        np.testing.assert_array_equal(tgt(on), tgt(off))                   # volume untouched, only efficiency
        qb = on.players[(on.players["team"] == t) & on.players["is_starting_qb"]]["gsis_id"].iloc[0]
        ratio = on.stats[qb]["pass_yds"].mean() / off.stats[qb]["pass_yds"].mean()
        assert 0.93 - 0.02 <= ratio <= 1.07 + 0.02


def test_scheme_crps_stays_stable(scheme_con):
    games = scheme_con.execute("SELECT game_id FROM schedules WHERE week = 4 ORDER BY game_id").fetchall()
    acts = scheme_con.execute("SELECT * FROM player_weekly").df()
    crps = {"off": [], "on": []}
    for (gid,) in games:
        off, on = _pair(scheme_con, gid, n=2000, seed=5)
        a = acts[acts["game_id"] == gid].set_index("gsis_id")
        for name, res in (("off", off), ("on", on)):
            for pid, stats in res.stats.items():
                if pid in a.index and "reception_yds" in stats:
                    crps[name].append(au.crps(stats["reception_yds"], float(a.loc[pid, "receiving_yards"])))
    off_m, on_m = np.mean(crps["off"]), np.mean(crps["on"])
    assert len(crps["off"]) > 10 and abs(on_m / off_m - 1) < 0.03


def test_matchup_starters_and_insights(scheme_con, game_id):
    _, on = _pair(scheme_con, game_id, n=2000)
    home, away = scheme_con.execute("SELECT home_team, away_team FROM schedules WHERE game_id = ?",
                                    [game_id]).fetchone()
    for team in (away, home):
        s = state.matchup_starters(on, team)
        assert list(s.columns[:len(state.MATCHUP_COLUMNS)]) == state.MATCHUP_COLUMNS
        assert s["Rol"].iloc[0] == "QB" and s["Pase"].iloc[0] > 100 and s["gsis_id"].is_unique
        assert set(s["Rol"]) <= {"QB", "RB1", "WR1", "WR2", "TE1"}
        assert (s.loc[s["Rol"] != "QB", "Pase"] == 0).all()
    ins = state.matchup_insights(on, away, home)
    assert 1 <= len(ins) <= 3
    kinds = [t.split(":**")[0] for t in ins]
    assert len(set(kinds)) == len(kinds)                                   # one insight per kind
    assert all(t.startswith("**") for t in ins)
    texts = " ".join(ins)
    assert "Presión" in texts or "Ritmo" in texts or "Profundidad" in texts


def test_pressure_insight_mentions_rates():
    players = _players().assign(player_name=["Q. Back", "D. Threat", "S. Slot", "R. Back"], target_share=[0, .3, .2, .1])
    sim = gs.SimResult(game_id="g", n_trials=1, players=players, stats={}, teams={})
    sim.scheme = {"OFF": {"usable": True, "applied": False, "defense": "DEF", "hit_sack_rate": 0.21,
                          "league_hit_sack_rate": 0.15, "scheme_games": 6, "blitz_rate": np.nan, "qb": "QB",
                          "qb_pressured_ypd": 2.2, "qb_clean_ypd": 7.4, "qb_pressure_factor": 0.96}}
    score, text = state.pressure_insight(sim, "OFF")
    assert "21.0%" in text and "15.0%" in text and "Q. Back" in text and "x0.96" in text and "apagado" in text
    assert "Blitz" not in text                                              # no participation data -> no blitz claim
    sim.scheme["OFF"].update(blitz_rate=0.33, league_blitz_rate=0.27, applied=True)
    assert "Blitz (5+ rushers) 33.0%" in state.pressure_insight(sim, "OFF")[1]
    assert score > 0
