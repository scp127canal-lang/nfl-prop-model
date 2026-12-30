"""Team-level rolling features (point-in-time) -> DuckDB ``team_features``.

One row per (team, scheduled game), including games not yet played, so the latest row for each
team is the feature vector for its next game.

Point-in-time guarantee
-----------------------
Every rolling metric for a game is computed over that team's last ``w`` *played* games with
``game_date`` strictly before the game (rolling over played games, then an ``ASOF`` join on
``game_date >``); the current game and anything after it never enter. Rest days / home-away come from the schedule, which is known
before kickoff.

Play filter
-----------
Regular + post season scrimmage plays (``play_type`` in pass/run), no two-point tries, EPA present,
and garbage time removed: 4th-quarter plays with offense win probability < 0.05 or > 0.95.
Dropbacks are ``qb_dropback = 1`` (incl. sacks & scrambles); rushes are designed runs (``rush = 1``).

Pace = mean seconds of game clock between consecutive snaps by the same offense within a drive
(non-garbage snaps, gaps outside 1..60s dropped).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

import duckdb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "nfl_model.duckdb"

GARBAGE_WP_LOW = 0.05
GARBAGE_WP_HIGH = 0.95
WINDOWS: tuple[int, ...] = (5, 10)

# metric name -> (numerator column, denominator column) in the team-game stats table
_RATE_METRICS: dict[str, tuple[str, str]] = {
    "off_epa_per_dropback": ("off_db_epa", "off_db_n"),
    "off_epa_per_rush": ("off_rush_epa", "off_rush_n"),
    "off_success_rate": ("off_success", "off_plays"),
    "def_epa_per_dropback": ("def_db_epa", "def_db_n"),
    "def_epa_per_rush": ("def_rush_epa", "def_rush_n"),
    "def_success_rate": ("def_success", "def_plays"),
    "pace_sec_per_play": ("pace_secs", "pace_n"),
    "off_plays_per_game": ("off_plays", "played"),
}


def _not_garbage(alias: str = "") -> str:
    a = f"{alias}." if alias else ""
    return (f"NOT ({a}qtr = 4 AND COALESCE({a}wp < {GARBAGE_WP_LOW} OR {a}wp > {GARBAGE_WP_HIGH}, FALSE))")


def team_game_stats_sql() -> str:
    """Per (game_id, team) offensive/defensive sums for played games (garbage time removed)."""
    return f"""
    WITH plays AS (
        SELECT game_id, play_id, posteam, defteam, epa, success, qb_dropback, rush
        FROM pbp
        WHERE season_type IN ('REG', 'POST') AND posteam IS NOT NULL AND defteam IS NOT NULL
          AND play_type IN ('pass', 'run') AND COALESCE(two_point_attempt, 0) = 0
          AND epa IS NOT NULL AND {_not_garbage()}
    ),
    snaps AS (
        SELECT game_id, posteam, qtr, wp, game_seconds_remaining AS gsr,
               LEAD(game_seconds_remaining) OVER (
                   PARTITION BY game_id, posteam, fixed_drive ORDER BY play_id) AS next_gsr
        FROM pbp
        WHERE season_type IN ('REG', 'POST') AND posteam IS NOT NULL
          AND play_type IN ('pass', 'run', 'no_play')
    ),
    pace AS (
        SELECT game_id, posteam AS team, SUM(gsr - next_gsr) AS pace_secs, COUNT(*) AS pace_n
        FROM snaps
        WHERE next_gsr IS NOT NULL AND gsr - next_gsr BETWEEN 1 AND 60 AND {_not_garbage()}
        GROUP BY ALL
    ),
    off AS (
        SELECT game_id, posteam AS team,
               SUM(epa) FILTER (WHERE qb_dropback = 1) AS off_db_epa,
               COUNT(*) FILTER (WHERE qb_dropback = 1) AS off_db_n,
               SUM(epa) FILTER (WHERE rush = 1 AND COALESCE(qb_dropback, 0) = 0) AS off_rush_epa,
               COUNT(*) FILTER (WHERE rush = 1 AND COALESCE(qb_dropback, 0) = 0) AS off_rush_n,
               SUM(success) AS off_success, COUNT(*) AS off_plays
        FROM plays GROUP BY ALL
    ),
    def AS (
        SELECT game_id, defteam AS team,
               SUM(epa) FILTER (WHERE qb_dropback = 1) AS def_db_epa,
               COUNT(*) FILTER (WHERE qb_dropback = 1) AS def_db_n,
               SUM(epa) FILTER (WHERE rush = 1 AND COALESCE(qb_dropback, 0) = 0) AS def_rush_epa,
               COUNT(*) FILTER (WHERE rush = 1 AND COALESCE(qb_dropback, 0) = 0) AS def_rush_n,
               SUM(success) AS def_success, COUNT(*) AS def_plays
        FROM plays GROUP BY ALL
    )
    SELECT off.game_id, off.team, 1 AS played,
           off.* EXCLUDE (game_id, team), def.* EXCLUDE (game_id, team), pace.* EXCLUDE (game_id, team)
    FROM off
    LEFT JOIN def USING (game_id, team)
    LEFT JOIN pace USING (game_id, team)
    """


def schedule_long_sql() -> str:
    """One row per (team, scheduled game) with home/away, neutral and rest days."""
    return """
    WITH g AS (
        SELECT game_id, season, week, game_type, game_date, home_team, away_team,
               COALESCE(location = 'Neutral', FALSE) AS is_neutral
        FROM schedules WHERE game_date IS NOT NULL
    ),
    long AS (
        SELECT game_id, season, week, game_type, game_date, home_team AS team, away_team AS opponent,
               CASE WHEN is_neutral THEN 0 ELSE 1 END AS is_home, is_neutral::INT AS is_neutral FROM g
        UNION ALL
        SELECT game_id, season, week, game_type, game_date, away_team, home_team, 0, is_neutral::INT FROM g
    )
    SELECT *,
           date_diff('day', LAG(game_date) OVER (PARTITION BY team ORDER BY game_date, game_id), game_date)
               AS rest_days
    FROM long
    """


def team_features_sql(windows: Sequence[int] = WINDOWS) -> str:
    """Rolling windows run over *played* games only (inclusive of each played game), then every
    scheduled game takes the window ending at the team's latest played game strictly before it
    (``ASOF`` join on ``game_date >``). A game can therefore never see its own stats or later ones,
    and games several weeks out still get the last ``w`` played games."""
    roll_cols = []
    for w in windows:
        frame = f"(PARTITION BY team ORDER BY game_date, game_id ROWS BETWEEN {w - 1} PRECEDING AND CURRENT ROW)"
        for name, (num, den) in _RATE_METRICS.items():
            roll_cols.append(f"SUM({num}) OVER {frame} / NULLIF(SUM({den}) OVER {frame}, 0) AS {name}_{w}")
        roll_cols.append(f"COUNT(*) OVER {frame} AS games_in_window_{w}")
    metric_names = [f"{n}_{w}" for w in windows for n in _RATE_METRICS] + [f"games_in_window_{w}" for w in windows]
    opp_cols = ", ".join(f"o.{c} AS opp_{c}" for c in metric_names)
    return f"""
    WITH sched AS ({schedule_long_sql()}),
    stats AS ({team_game_stats_sql()}),
    played AS (
        SELECT s.team, s.game_id, s.game_date, t.* EXCLUDE (game_id, team)
        FROM sched s JOIN stats t ON t.game_id = s.game_id AND t.team = s.team
    ),
    rolled AS (
        SELECT team, game_date AS last_played_date, {', '.join(roll_cols)} FROM played
    ),
    feat AS (
        SELECT s.season, s.week, s.game_type, s.game_id, s.game_date, s.team, s.opponent,
               s.is_home, s.is_neutral, s.rest_days, r.* EXCLUDE (team)
        FROM sched s ASOF LEFT JOIN rolled r ON s.team = r.team AND s.game_date > r.last_played_date
    )
    SELECT f.*, o.rest_days AS opp_rest_days, f.rest_days - o.rest_days AS rest_advantage, {opp_cols}
    FROM feat f
    LEFT JOIN feat o ON o.game_id = f.game_id AND o.team = f.opponent
    ORDER BY f.game_date, f.game_id, f.team
    """


def compute_team_features(con: duckdb.DuckDBPyConnection, windows: Sequence[int] = WINDOWS) -> pd.DataFrame:
    return con.execute(team_features_sql(windows)).df()


def build_team_features(con: duckdb.DuckDBPyConnection, windows: Sequence[int] = WINDOWS,
                        table: str = "team_features") -> int:
    con.execute(f"CREATE OR REPLACE TABLE {table} AS {team_features_sql(windows)}")
    n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchall()[0][0]
    logger.info("Wrote %d rows to %s", n, table)
    return n


# ======================================================================================
# Defense vs. Position (DvP) -> DuckDB ``defense_vs_position``
# ======================================================================================
# What each defense allowed per opportunity to each offensive position over its last
# ``DVP_WINDOW`` played games, relative to the league rate, shrunk and turned into a moderate
# multiplier in [DVP_MIN_FACTOR, DVP_MAX_FACTOR] that ``game_sim`` applies to the opposing
# offense's efficiency. Point-in-time: a game only sees the defense's games strictly before its
# date, and the league baseline is built from games strictly before that date too.
DVP_WINDOW = 6
DVP_WEIGHT = 0.5               # factor = 1 + weight x (shrunk ratio - 1): half of the measured gap
DVP_MIN_FACTOR = 0.92
DVP_MAX_FACTOR = 1.08
DVP_TABLE = "defense_vs_position"
# metric -> (offensive positions, yards column, opportunities column, shrinkage pseudo-opportunities)
DVP_METRICS: dict[str, tuple[tuple[str, ...], str, str, float]] = {
    "qb_pass": (("QB",), "passing_yards", "attempts", 150.0),     # yards per attempt allowed
    "qb_rush": (("QB",), "rushing_yards", "carries", 25.0),
    "rb_rush": (("RB", "FB"), "rushing_yards", "carries", 60.0),
    "rb_rec": (("RB", "FB"), "receiving_yards", "targets", 30.0),
    "wr_rec": (("WR",), "receiving_yards", "targets", 60.0),
    "te_rec": (("TE",), "receiving_yards", "targets", 30.0),
}


def defense_game_allowed(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Per (defense, played game): yards and opportunities allowed to each DvP metric's positions."""
    if not _has_table(con, "player_weekly"):
        return pd.DataFrame()
    cols = {r[0] for r in con.execute("DESCRIBE player_weekly").fetchall()}
    season_type = "AND COALESCE(w.season_type, 'REG') IN ('REG', 'POST')" if "season_type" in cols else ""
    sums = []
    for m, (pos, yds, opp, _) in DVP_METRICS.items():
        in_pos = ", ".join(f"'{p}'" for p in pos)
        y = f"w.{yds}" if yds in cols else "0"       # missing stat column -> no signal (factor 1.0)
        o = f"w.{opp}" if opp in cols else "0"
        sums.append(f"SUM(COALESCE({y}, 0)) FILTER (WHERE w.position IN ({in_pos}))::DOUBLE AS y_{m}")
        sums.append(f"SUM(COALESCE({o}, 0)) FILTER (WHERE w.position IN ({in_pos}))::DOUBLE AS n_{m}")
    df = con.execute(f"""
        SELECT s.game_id, s.game_date,
               CASE WHEN w.team = s.home_team THEN s.away_team ELSE s.home_team END AS team,
               {', '.join(sums)}
        FROM player_weekly w JOIN schedules s ON s.game_id = w.game_id
        WHERE w.team IN (s.home_team, s.away_team) AND s.game_date IS NOT NULL {season_type}
        GROUP BY ALL""").df()
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df.fillna(0.0)


def _has_table(con: duckdb.DuckDBPyConnection, table: str) -> bool:
    return bool(con.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?",
                            [table]).fetchone()[0])


def compute_defense_vs_position(con: duckdb.DuckDBPyConnection, window: int = DVP_WINDOW,
                                weight: float = DVP_WEIGHT) -> pd.DataFrame:
    """One row per (defense ``team``, scheduled game) incl. upcoming games: for every metric the
    shrunk ratio vs the league (``dvp_<m>_ratio``) and the clipped factor (``dvp_<m>_factor``)."""
    metrics = list(DVP_METRICS)
    out_cols = (["game_id", "game_date", "team", "dvp_games"] + [f"dvp_{m}_ratio" for m in metrics]
                + [f"dvp_{m}_factor" for m in metrics])
    allowed = defense_game_allowed(con)
    sched = con.execute("""
        SELECT game_id, game_date, home_team AS team FROM schedules WHERE game_date IS NOT NULL
        UNION ALL SELECT game_id, game_date, away_team FROM schedules WHERE game_date IS NOT NULL""").df()
    sched["game_date"] = pd.to_datetime(sched["game_date"])
    if sched.empty:
        return pd.DataFrame(columns=out_cols)
    val_cols = [f"{k}_{m}" for m in metrics for k in ("y", "n")]
    if allowed.empty:
        out = sched.assign(dvp_games=0)
        for m in metrics:
            out[f"dvp_{m}_ratio"], out[f"dvp_{m}_factor"] = 1.0, 1.0
        return out[out_cols]

    # rolling window per defense (inclusive of each played game), then as-of strictly before
    a = allowed.sort_values(["team", "game_date", "game_id"]).reset_index(drop=True)
    roll = a.groupby("team")[val_cols].rolling(window, min_periods=1).sum().reset_index(level=0, drop=True)
    roll = roll.add_prefix("w_")
    roll["dvp_games"] = a.groupby("team").cumcount().clip(upper=window - 1) + 1
    roll["team"], roll["last_date"] = a["team"], a["game_date"]
    # league baseline: cumulative over all games strictly before each date
    daily = a.groupby("game_date")[val_cols].sum().sort_index().cumsum().add_prefix("l_").reset_index()
    daily = daily.rename(columns={"game_date": "league_date"})

    s = sched.sort_values("game_date").reset_index(drop=True)
    s = pd.merge_asof(s, roll.sort_values("last_date"), left_on="game_date", right_on="last_date", by="team",
                      allow_exact_matches=False, direction="backward")
    s = pd.merge_asof(s, daily, left_on="game_date", right_on="league_date", allow_exact_matches=False,
                      direction="backward")
    s["dvp_games"] = s["dvp_games"].fillna(0).astype(int)
    for m in metrics:
        k = DVP_METRICS[m][3]
        league = s[f"l_y_{m}"] / s[f"l_n_{m}"].where(s[f"l_n_{m}"] > 0)
        rate = (s[f"w_y_{m}"].fillna(0) + k * league) / (s[f"w_n_{m}"].fillna(0) + k)
        ratio = (rate / league).where(league > 0).fillna(1.0)
        s[f"dvp_{m}_ratio"] = ratio
        s[f"dvp_{m}_factor"] = (1.0 + weight * (ratio - 1.0)).clip(DVP_MIN_FACTOR, DVP_MAX_FACTOR)
    return s[out_cols].sort_values(["game_date", "game_id", "team"]).reset_index(drop=True)


def build_defense_vs_position(con: duckdb.DuckDBPyConnection, table: str = DVP_TABLE) -> int:
    df = compute_defense_vs_position(con)
    df["game_date"] = df["game_date"].dt.date
    con.register("_dvp_df", df)
    con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM _dvp_df")
    con.unregister("_dvp_df")
    logger.info("Wrote %d rows to %s", len(df), table)
    return len(df)


# ======================================================================================
# Defensive scheme & pressure -> DuckDB ``defense_scheme``
# ======================================================================================
# Per defense, over its last ``SCHEME_WINDOW`` played games (dropbacks, garbage time removed):
#
# * ``blitz_rate``  = dropbacks with ``number_of_pass_rushers >= 5`` / dropbacks with a rusher count;
# * ``pressure_rate`` = (``was_pressure`` or sack or QB hit) / dropbacks when ``participation`` covers
#   >= ``SCHEME_MIN_COVERAGE`` of the window (``pressure_source = 'participation'``; it includes hurries),
#   else sack or QB hit / dropbacks (``'pbp'``). ``league_pressure_rate`` uses the same source;
# * ``man_coverage_rate`` / ``zone_coverage_rate`` = share of dropbacks with a MAN / ZONE label;
# * ``hit_sack_rate`` (sack or QB hit), always from ``pbp``, and passing yards per attempt allowed on short
#   (``air_yards < DEEP_AIR_YARDS``) and deep passes, shrunk toward the league.
#
# nflverse publishes ``participation`` (rushers, pressure, coverage) with a season of lag: 2026 has none.
# So the simulator's scheme multiplier uses only the pbp measures (hit / sack rate, short / deep YPA), the
# same in training seasons and in live games; blitz / pressure / coverage stay informative columns
# (NaN without data). Point-in-time: a game sees the defense's games strictly before its date, and the
# league baseline is the trailing ``SCHEME_LEAGUE_DAYS`` before that date.
SCHEME_WINDOW = 6
SCHEME_TABLE = "defense_scheme"
SCHEME_MIN_COVERAGE = 0.8
SCHEME_MIN_DROPBACKS = 60          # fewer known plays in the window -> blitz / coverage rates are NaN
SCHEME_LEAGUE_DAYS = 730
DEEP_AIR_YARDS = 15
SCHEME_SHRINK = {"hit_sack": 200.0, "short": 200.0, "deep": 100.0}   # pseudo dropbacks / attempts
_SCHEME_SUMS = ("db_n", "hit_sack_n", "press_yds", "clean_yds", "part_n", "pressure_n", "rush_n", "blitz_n",
                "cov_n", "man_n", "zone_n", "short_n", "short_yds", "deep_n", "deep_yds")


def _columns(con: duckdb.DuckDBPyConnection, table: str) -> set[str]:
    return {r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()} if _has_table(con, table) else set()


def scheme_plays_sql(con: duckdb.DuckDBPyConnection) -> str:
    """One row per dropback (REG / POST, no two-point tries or spikes, garbage time removed) with the
    scheme flags. ``pass_yds`` = passing yards credited to the passer (0 on sacks, incompletions,
    scrambles). Optional columns that a table lacks fall back to neutral values (no participation ->
    NULL rushers / pressure / coverage)."""
    pc, ac = _columns(con, "pbp"), _columns(con, "participation")

    def col(name: str, default: str, cols: set[str] = pc, alias: str = "p") -> str:
        return f"{alias}.{name}" if name in cols else default

    yards = ("COALESCE(p.passing_yards, 0)" if "passing_yards" in pc
             else "CASE WHEN COALESCE(p.complete_pass, 0) = 1 THEN COALESCE(p.yards_gained, 0) ELSE 0 END")
    join = ac >= {"game_id", "play_id"}
    part = "LEFT JOIN participation pa ON pa.game_id = p.game_id AND pa.play_id = p.play_id" if join else ""
    pa = {n: col(n, d, ac, "pa") if join else d for n, d in (("was_pressure", "NULL::BOOLEAN"),
          ("number_of_pass_rushers", "NULL::INTEGER"), ("defense_man_zone_type", "NULL::VARCHAR"))}
    return f"""
    SELECT p.game_id, p.play_id, p.posteam, p.defteam, {col("passer_player_id", "NULL::VARCHAR")} AS passer_id,
           {col("receiver_player_id", "NULL::VARCHAR")} AS receiver_id, p.epa,
           (COALESCE(p.sack, 0) = 1 OR COALESCE({col("qb_hit", "0")}, 0) = 1)::INT AS hit_sack,
           ({yards})::DOUBLE AS pass_yds,
           CASE WHEN COALESCE(p.pass_attempt, 0) = 1 AND COALESCE(p.sack, 0) = 0 AND p.air_yards IS NOT NULL
                THEN (p.air_yards >= {DEEP_AIR_YARDS})::INT END AS deep,
           {pa["was_pressure"]} AS was_pressure, {pa["number_of_pass_rushers"]} AS pass_rushers,
           {pa["defense_man_zone_type"]} AS man_zone
    FROM pbp p {part}
    WHERE p.season_type IN ('REG', 'POST') AND p.posteam IS NOT NULL AND p.defteam IS NOT NULL
      AND COALESCE(p.qb_dropback, 0) = 1 AND COALESCE(p.two_point_attempt, 0) = 0
      AND COALESCE({col("qb_spike", "0")}, 0) = 0 AND {_not_garbage('p')}
    """


def defense_scheme_game_stats(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Per (defense ``team``, played game): the sums behind every ``defense_scheme`` rate."""
    if not _has_table(con, "pbp"):
        return pd.DataFrame()
    df = con.execute(f"""
        WITH d AS ({scheme_plays_sql(con)})
        SELECT d.game_id, s.game_date, d.defteam AS team,
               COUNT(*)::DOUBLE AS db_n,
               SUM(hit_sack)::DOUBLE AS hit_sack_n,
               SUM(pass_yds) FILTER (WHERE hit_sack = 1) AS press_yds,
               SUM(pass_yds) FILTER (WHERE hit_sack = 0) AS clean_yds,
               COUNT(was_pressure)::DOUBLE AS part_n,
               COUNT(*) FILTER (WHERE was_pressure IS NOT NULL AND (was_pressure OR hit_sack = 1))::DOUBLE
                   AS pressure_n,
               COUNT(pass_rushers)::DOUBLE AS rush_n,
               COUNT(*) FILTER (WHERE pass_rushers >= 5)::DOUBLE AS blitz_n,
               COUNT(*) FILTER (WHERE man_zone IN ('MAN_COVERAGE', 'ZONE_COVERAGE'))::DOUBLE AS cov_n,
               COUNT(*) FILTER (WHERE man_zone = 'MAN_COVERAGE')::DOUBLE AS man_n,
               COUNT(*) FILTER (WHERE man_zone = 'ZONE_COVERAGE')::DOUBLE AS zone_n,
               COUNT(*) FILTER (WHERE deep = 0)::DOUBLE AS short_n,
               SUM(pass_yds) FILTER (WHERE deep = 0) AS short_yds,
               COUNT(*) FILTER (WHERE deep = 1)::DOUBLE AS deep_n,
               SUM(pass_yds) FILTER (WHERE deep = 1) AS deep_yds
        FROM d JOIN schedules s ON s.game_id = d.game_id
        WHERE s.game_date IS NOT NULL
        GROUP BY ALL""").df()
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df.fillna({c: 0.0 for c in _SCHEME_SUMS})


def league_scheme_baseline(stats: pd.DataFrame, days: int = SCHEME_LEAGUE_DAYS) -> pd.DataFrame:
    """League sums over the ``days`` before each game date (exclusive), one row per distinct date
    ``league_date`` = the first day these sums are valid for (the day after the last game in them)."""
    daily = stats.groupby("game_date")[list(_SCHEME_SUMS)].sum().sort_index()
    cum = daily.cumsum()
    idx = cum.index
    when = idx.union(idx + pd.Timedelta(days=1))
    upto = idx.searchsorted(when, side="left") - 1                          # last game date < d
    old = idx.searchsorted(when - pd.Timedelta(days=days), side="left") - 1  # last game date < d - days
    keep = upto >= 0
    vals = cum.to_numpy()[upto[keep]] - np.where((old[keep] >= 0)[:, None], cum.to_numpy()[np.maximum(old[keep], 0)], 0.0)
    base = pd.DataFrame(vals, columns=[f"l_{c}" for c in _SCHEME_SUMS])
    base.insert(0, "league_date", when[keep])
    return base


def _rate(num: pd.Series, den: pd.Series, min_den: float = 1.0) -> pd.Series:
    return (num / den.where(den >= min_den)).astype(float)


def compute_defense_scheme(con: duckdb.DuckDBPyConnection, window: int = SCHEME_WINDOW) -> pd.DataFrame:
    """One row per (defense ``team``, scheduled game) incl. upcoming games; see the block comment above."""
    sched = con.execute("""
        SELECT game_id, game_date, home_team AS team FROM schedules WHERE game_date IS NOT NULL
        UNION ALL SELECT game_id, game_date, away_team FROM schedules WHERE game_date IS NOT NULL""").df()
    sched["game_date"] = pd.to_datetime(sched["game_date"])
    stats = defense_scheme_game_stats(con)
    if sched.empty or stats.empty:
        return pd.DataFrame(columns=["game_id", "game_date", "team", "scheme_games"])
    a = stats.sort_values(["team", "game_date", "game_id"]).reset_index(drop=True)
    roll = a.groupby("team")[list(_SCHEME_SUMS)].rolling(window, min_periods=1).sum().reset_index(level=0, drop=True)
    roll = roll.add_prefix("w_")
    roll["scheme_games"] = a.groupby("team").cumcount().clip(upper=window - 1) + 1
    roll["team"], roll["last_date"] = a["team"], a["game_date"]
    s = pd.merge_asof(sched.sort_values("game_date"), roll.sort_values("last_date"), left_on="game_date",
                      right_on="last_date", by="team", allow_exact_matches=False, direction="backward")
    s = pd.merge_asof(s, league_scheme_baseline(a).sort_values("league_date"), left_on="game_date",
                      right_on="league_date", direction="backward")
    s["scheme_games"] = s["scheme_games"].fillna(0).astype(int)
    w = {c: s[f"w_{c}"].fillna(0.0) for c in _SCHEME_SUMS}
    lg = {c: s[f"l_{c}"] for c in _SCHEME_SUMS}

    out = s[["game_id", "game_date", "team", "scheme_games"]].copy()
    out["dropbacks"] = w["db_n"]
    out["blitz_rate"] = _rate(w["blitz_n"], w["rush_n"], SCHEME_MIN_DROPBACKS)
    out["league_blitz_rate"] = _rate(lg["blitz_n"], lg["rush_n"])
    out["man_coverage_rate"] = _rate(w["man_n"], w["cov_n"], SCHEME_MIN_DROPBACKS)
    out["zone_coverage_rate"] = _rate(w["zone_n"], w["cov_n"], SCHEME_MIN_DROPBACKS)
    out["hit_sack_rate"] = _rate(w["hit_sack_n"], w["db_n"])
    out["league_hit_sack_rate"] = _rate(lg["hit_sack_n"], lg["db_n"])
    covered = (w["part_n"] >= SCHEME_MIN_COVERAGE * w["db_n"]) & (w["db_n"] >= SCHEME_MIN_DROPBACKS)
    out["pressure_source"] = np.where(covered, "participation", "pbp")
    out["pressure_rate"] = np.where(covered, _rate(w["pressure_n"], w["part_n"]), out["hit_sack_rate"])
    out["league_pressure_rate"] = np.where(covered, _rate(lg["pressure_n"], lg["part_n"]), out["league_hit_sack_rate"])
    # shrunk toward the league (what the simulator uses)
    k = SCHEME_SHRINK
    out["hit_sack_rate_shrunk"] = (w["hit_sack_n"] + k["hit_sack"] * out["league_hit_sack_rate"]) / (w["db_n"] + k["hit_sack"])
    for b in ("short", "deep"):
        league = _rate(lg[f"{b}_yds"], lg[f"{b}_n"])
        out[f"league_{b}_ypa"] = league
        out[f"{b}_ypa_allowed"] = (w[f"{b}_yds"] + k[b] * league) / (w[f"{b}_n"] + k[b])
        out[f"{b}_ypa_ratio"] = (out[f"{b}_ypa_allowed"] / league).where(league > 0)
        out[f"league_{b}_share"] = _rate(lg[f"{b}_n"], lg["short_n"] + lg["deep_n"])
    out["league_pressured_ypd"] = _rate(lg["press_yds"], lg["hit_sack_n"])
    out["league_clean_ypd"] = _rate(lg["clean_yds"], lg["db_n"] - lg["hit_sack_n"])
    return out.sort_values(["game_date", "game_id", "team"]).reset_index(drop=True)


def build_defense_scheme(con: duckdb.DuckDBPyConnection, table: str = SCHEME_TABLE) -> int:
    df = compute_defense_scheme(con)
    df["game_date"] = pd.to_datetime(df["game_date"]).dt.date
    con.register("_scheme_df", df)
    con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM _scheme_df")
    con.unregister("_scheme_df")
    logger.info("Wrote %d rows to %s", len(df), table)
    return len(df)


# ======================================================================================
# Offensive formations & personnel -> DuckDB ``team_formations``
# ======================================================================================
# How each offense lines up, by situation, over its last ``FORMATION_WINDOW`` played games (strictly before the
# game). One row per (game, team, situation):
#
# * ``shotgun_rate``: share of its passes and runs from the shotgun (``pbp.shotgun``, pistol included), shrunk by
#   ``FORMATION_SHRINK`` plays to the league's rate of the previous 365 days;
# * ``p11 / p12 / p21 / p_empty``: personnel mix, also split by alignment (``*_sg`` shotgun, ``*_uc`` under
#   center). 12 = one back and 2+ tight ends, 21 = 2+ backs, empty = no back on the field, 11 = the rest.
#
# Personnel per play is only in ``participation``, which nflverse publishes with a season of lag (2026: none).
# ``personnel_source`` says where the mix comes from:
#   'participation'  the window is covered: the team's own counts, shrunk by ``FORMATION_SHRINK`` plays;
#   'snap_counts'    the league's mix by situation and alignment (last ``FORMATION_BASE_SEASONS`` seasons with
#                    data) tilted until its backs and tight ends per play equal the team's real ones in the window.
#                    Next-game error on 2025 (total variation): 0.154, against 0.142 with the real counts and
#                    0.203 with the league's mix;
#   'league'         neither exists: the league's mix.
# ``pass11_sg`` ...: the league's share of passes from each look, how strongly a formation gives the call away.
FORMATION_WINDOW = 6
FORMATION_TABLE = "team_formations"
FORMATION_SITUATIONS = ("early_down", "third_short", "third_long", "red_zone")
FORMATION_PACKAGES = ("11", "12", "21", "empty")
FORMATION_SHRINK = 20.0
FORMATION_BASE_SEASONS = 3
FORMATION_MIN_COVERAGE = 0.8
_LOOKS = ("uc", "sg")                                        # index = pbp.shotgun
_MEN = [(rb, te) for rb in range(3) for te in range(4)]      # backs (2 = 2+) and tight ends (3 = 3+) on the field
_FOLD = np.array([3 if rb == 0 else 2 if rb == 2 else 1 if te >= 2 else 0 for rb, te in _MEN])


def formation_plays(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Passes and runs with a down: team, situation index, shotgun flag, pass flag, index in ``_MEN`` (-1 unknown).
    Empty when ``pbp`` lacks the columns."""
    pc, ac = _columns(con, "pbp"), _columns(con, "participation")
    if not {"shotgun", "down", "ydstogo", "yardline_100", "posteam", "play_type", "qb_dropback"} <= pc:
        return pd.DataFrame()
    known = "offense_personnel" in ac
    no = " ".join(f"AND COALESCE(p.{c}, 0) = 0" for c in ("qb_kneel", "qb_spike") if c in pc)
    df = con.execute(f"""
        SELECT s.game_id, s.season, CAST(s.game_date AS DATE) AS game_date, p.posteam AS team,
               CASE WHEN p.down >= 3 THEN CASE WHEN p.ydstogo <= 3 THEN 1 ELSE 2 END WHEN p.yardline_100 <= 20 THEN 3 ELSE 0 END AS sit,
               CAST(p.shotgun AS INT) AS sg, CAST(COALESCE(p.qb_dropback, 0) AS INT) AS is_pass,
               {"a.offense_personnel" if known else "NULL"} AS men
        FROM pbp p JOIN schedules s ON s.game_id = p.game_id
        {"LEFT JOIN participation a ON a.game_id = p.game_id AND a.play_id = p.play_id" if known else ""}
        WHERE p.play_type IN ('pass', 'run') AND p.down IS NOT NULL AND p.shotgun IS NOT NULL AND p.posteam IS NOT NULL {no}""").df()
    df["game_date"] = pd.to_datetime(df["game_date"])

    def men(text: str) -> int:
        n = dict.fromkeys(("RB", "FB", "TE", "WR"), 0)
        for part in str(text).split(","):
            k = part.split()
            if len(k) == 2 and k[1] in n and k[0].isdigit():
                n[k[1]] += int(k[0])
        rb = n["RB"] + n["FB"]
        return _MEN.index((min(rb, 2), min(n["TE"], 3))) if 4 <= rb + n["TE"] + n["WR"] <= 6 else -1

    codes = {t: men(t) for t in df["men"].dropna().unique()}
    df["men"] = df["men"].map(codes).fillna(-1).astype(int)
    return df


def _tilt(base: np.ndarray, weight: np.ndarray, backs: float, ends: float) -> np.ndarray:
    """``base`` (looks x _MEN, rows sum to 1) reweighted by exp(a x backs + b x tight ends), the same a and b in every
    row, so that the average over rows (``weight``) has ``backs`` and ``ends`` men per play."""
    x, goal, ab = np.array(_MEN, float), np.array([backs, ends]), np.zeros(2)
    for _ in range(60):
        p = base * np.exp(np.clip(x @ ab, -30, 30))
        p /= p.sum(1, keepdims=True)
        m = p @ x
        gap = goal - weight @ m
        if np.abs(gap).max() < 1e-4:
            break
        cov = np.einsum("r,rk,ki,kj->ij", weight, p, x, x) - np.einsum("r,ri,rj->ij", weight, m, m)
        ab = np.clip(ab + np.clip(np.linalg.solve(cov + 1e-6 * np.eye(2), gap), -1, 1), -6, 6)
    return p


def compute_team_formations(con: duckdb.DuckDBPyConnection, window: int = FORMATION_WINDOW) -> pd.DataFrame:
    """One row per (scheduled game, team, situation), upcoming games included; see the block comment above. Games
    without an earlier season of ``participation`` have no rows."""
    cols = ["game_id", "game_date", "team", "situation"]
    plays = formation_plays(con)
    if plays.empty:
        return pd.DataFrame(columns=cols)
    n_sit, n_men = len(FORMATION_SITUATIONS), len(_MEN)
    seen = plays[plays["men"] >= 0]
    cube: dict[int, np.ndarray] = {}                         # season -> situation x look x men x (run, pass)
    for season, d in seen.groupby("season"):
        c = np.zeros((n_sit, 2, n_men, 2))
        np.add.at(c, (d["sit"], d["sg"], d["men"], d["is_pass"]), 1)
        cube[int(season)] = c

    def league(season: int) -> tuple[np.ndarray, np.ndarray] | None:
        past = [s for s in sorted(cube) if s < season][-FORMATION_BASE_SEASONS:]
        if not past:
            return None
        c = sum(cube[s] for s in past)
        n = c.sum(3)
        look = (n.sum(0) + 0.5) / (n.sum(0) + 0.5).sum(1, keepdims=True)
        base = n + 20 * look                                 # thin cells (3rd & long under center) lean on the look's own mix
        fold = np.zeros((n_sit, 2, len(FORMATION_PACKAGES), 2))
        for k, f in enumerate(_FOLD):
            fold[:, :, f] += c[:, :, k]
        cell = fold.sum(2)
        mean = (cell[..., 1] + 1) / (cell.sum(-1) + 2)
        return base / base.sum(2, keepdims=True), (fold[..., 1] + 50 * mean[..., None]) / (fold.sum(3) + 50)

    # per team: arrays of its played games in order
    own: dict[str, list[tuple[pd.Timestamp, np.ndarray, np.ndarray, str]]] = {}
    for (team, date, gid), d in plays.groupby(["team", "game_date", "game_id"]):
        n, m = np.zeros((n_sit, 2)), np.zeros((n_sit, 2, n_men))
        np.add.at(n, (d["sit"], d["sg"]), 1)
        k = d[d["men"] >= 0]
        np.add.at(m, (k["sit"], k["sg"], k["men"]), 1)
        own.setdefault(team, []).append((date, n, m, gid))
    onfield: dict[tuple[str, str], tuple[float, float, float]] = {}
    sc = _columns(con, "snap_counts")
    if {"game_id", "team", "position", "offense_snaps", "offense_pct"} <= sc:
        onfield = {(g, t): (n, rb, te) for g, t, n, rb, te in con.execute("""
            SELECT game_id, team, MEDIAN(offense_snaps / offense_pct),
                   SUM(CASE WHEN position IN ('RB', 'FB', 'HB') THEN offense_snaps ELSE 0 END),
                   SUM(CASE WHEN position = 'TE' THEN offense_snaps ELSE 0 END)
            FROM snap_counts WHERE offense_snaps > 0 AND offense_pct > 0 GROUP BY ALL""").fetchall()}
    daily = plays.groupby(["game_date", "sit", "sg"]).size().unstack(["sit", "sg"], fill_value=0)
    daily = daily.reindex(columns=pd.MultiIndex.from_product([range(n_sit), (0, 1)]), fill_value=0).sort_index()
    days, total = daily.index.to_numpy(), np.vstack([np.zeros(2 * n_sit), daily.to_numpy(float).cumsum(0)])

    sched = con.execute("""
        SELECT game_id, season, CAST(game_date AS DATE) AS game_date, home_team AS team FROM schedules WHERE game_date IS NOT NULL
        UNION ALL SELECT game_id, season, CAST(game_date AS DATE), away_team FROM schedules WHERE game_date IS NOT NULL""").df()
    sched["game_date"] = pd.to_datetime(sched["game_date"])
    bases = {int(s): league(int(s)) for s in sched["season"].unique()}
    out = []
    for g in sched.sort_values(["game_date", "game_id", "team"]).itertuples():
        ref = bases[int(g.season)]
        if ref is None:
            continue
        base, passes = ref
        lo, hi = (np.searchsorted(days, np.datetime64(d), side="left") for d in (g.game_date - pd.Timedelta(days=365), g.game_date))
        lg = (total[hi] - total[lo]).reshape(n_sit, 2)
        lg_rate = (lg[:, 1] + 1) / (lg.sum(1) + 2)
        past = [x for x in own.get(g.team, []) if x[0] < g.game_date][-window:]
        n = sum((x[1] for x in past), np.zeros((n_sit, 2)))
        k = sum((x[2] for x in past), np.zeros((n_sit, 2, n_men)))
        rate = (n[:, 1] + FORMATION_SHRINK * lg_rate) / (n.sum(1) + FORMATION_SHRINK)
        snaps = np.array([onfield[(x[3], g.team)] for x in past if (x[3], g.team) in onfield]).reshape(-1, 3).sum(0)
        backs, ends = (snaps[1] / snaps[0], snaps[2] / snaps[0]) if snaps[0] > 0 else (np.nan, np.nan)
        if past and k.sum() >= FORMATION_MIN_COVERAGE * n.sum():
            source, mix = "participation", (k + FORMATION_SHRINK * base) / (k.sum(2, keepdims=True) + FORMATION_SHRINK)
        elif backs + ends > 0:
            source = "snap_counts"
            mix = _tilt(base.reshape(-1, n_men), (n / n.sum()).reshape(-1), backs, ends).reshape(base.shape)
        else:
            source, mix = "league", base
        pkg = np.stack([mix[:, :, _FOLD == f].sum(2) for f in range(len(FORMATION_PACKAGES))], axis=2)
        both = pkg[:, 0] * (1 - rate[:, None]) + pkg[:, 1] * rate[:, None]
        for i, sit in enumerate(FORMATION_SITUATIONS):
            row = {"game_id": g.game_id, "game_date": g.game_date, "team": g.team, "situation": sit, "formation_games": len(past),
                   "plays": n[i].sum(), "shotgun_raw": n[i, 1] / n[i].sum() if n[i].sum() else np.nan,
                   "league_shotgun_rate": lg_rate[i], "shotgun_rate": rate[i], "personnel_source": source,
                   "backs_per_play": backs, "tight_ends_per_play": ends}
            name = lambda f: "_empty" if f == "empty" else f  # noqa: E731
            row |= {f"p{name(f)}": both[i, j] for j, f in enumerate(FORMATION_PACKAGES)}
            for a, look in enumerate(_LOOKS):
                row |= {f"p{name(f)}_{look}": pkg[i, a, j] for j, f in enumerate(FORMATION_PACKAGES)}
                row |= {f"pass{name(f)}_{look}": passes[i, a, j] for j, f in enumerate(FORMATION_PACKAGES)}
            out.append(row)
    return pd.DataFrame(out) if out else pd.DataFrame(columns=cols)


def build_team_formations(con: duckdb.DuckDBPyConnection, table: str = FORMATION_TABLE) -> int:
    df = compute_team_formations(con)
    df["game_date"] = pd.to_datetime(df["game_date"]).dt.date
    con.register("_form_df", df)
    con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM _form_df")
    con.unregister("_form_df")
    logger.info("Wrote %d rows to %s", len(df), table)
    return len(df)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build point-in-time team features, defense vs. position, scheme and formations.")
    p.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    with duckdb.connect(str(args.db_path)) as con:
        build_team_features(con)
        build_defense_vs_position(con)
        build_defense_scheme(con)
        build_team_formations(con)
    return 0


if __name__ == "__main__":
    sys.exit(main())
