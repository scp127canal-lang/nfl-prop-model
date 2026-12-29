"""Player usage & efficiency features (point-in-time) -> DuckDB ``player_features``.

Grain: one row per (player, team-game) for every scheduled game, including upcoming ones. Rows
come from two sources:

* **eligible** players: their most recent *prior* game was for this team, within the team's last
  ``ELIGIBLE_LOOKBACK_GAMES`` games. This pool depends only on history, so it exists for
  upcoming games and drives the injury spillover.
* players who actually appeared in a past game but were not eligible (debuts, returns from long
  absences, trades). They get features but take no part in redistribution.

Point-in-time guarantee
-----------------------
Per-game stats are first computed per player-game. Exponentially weighted averages (span 3 and
5) -- of usage shares (target / carry / snap share ...) and raw volume (``targets_per_game``,
``pass_attempts``), never full-season means; QB carry share uses spans 8 and 12 instead -- are then taken over each player's own game sequence, and each row picks up the EWMA state
from the player's latest game **strictly before** the row's ``game_date`` (``merge_asof`` with
``allow_exact_matches=False``). Same-game stats never reach that game's features. The only
inputs about the current game are the schedule and that week's injury report, both published
before kickoff.

Cold-start usage prior
----------------------
Players with little meaningful history (fewer than ``COLD_START_GAMES`` games above
``QUAL_SNAP_SHARE`` snaps) have EWMAs dominated by spot duty, which badly understates a promoted
rookie. Each row therefore also carries a role-based prior: expected snap share (latest game
weighted over the EWMA) x the league's target/carry share per snap for that position and snap
tier (rotational / starter / full-time). The league rates are cumulative over games on strictly
earlier dates and shrunk toward fixed defaults, so the prior is point-in-time too. The simulator
blends own usage with this prior (``game_sim.load_players``).

Full roster / depth chart for upcoming games
--------------------------------------------
The eligible pool only holds players with recent snaps, so a backup QB or a RB2/WR3/TE2 who has
barely played would never reach the simulator or the UI selectors. For games not yet played,
every ``ACT`` skill player on the current season's ``rosters`` snapshot who is missing from the
pool gets a **roster-only** row (``roster_only = True``, ``eligible = True``). Its usage prior
comes from a conservative depth-chart snap share (``DEPTH_SNAP_PRIOR``; latest ``depth_charts``
snapshot), and the simulator caps these rows to the team's unassigned share so they never dilute
established players. The roster snapshot also marks upcoming rows of players on reserve / IR
(``RES``) or the practice squad (``DEV``) as out, and drops rows of players no longer on the team
(cut / traded). Played games are never touched, so historical training rows stay point-in-time.

Official active rosters (ESPN) overlay the nflverse snapshot for upcoming games
(:func:`apply_live_rosters`; ``live_injuries.fetch_live_rosters``, stored in ``live_rosters`` by
the CLI and used while fresh): a player whose team was read but who is not on its official
roster is out with ``injury_status`` = ``"Fuera del roster actual"`` (``roster_status`` =
``OFF_LIVE_ROSTER``; the simulator hands his share to the active teammates), practice squad /
IR / suspended players are out, the official position replaces the stats one, and an active
skill player missing from his team's upcoming pool (signed or traded in) gets a row for that
team, with his recent usage (any team) as history.

RYOE uses an expected-yards baseline per (down, distance, field-position) bucket built only from
carries on earlier dates, shrunk toward the prior league mean.

Route participation = routes / team dropbacks, where a route is a WR/TE/RB/FB on the field
(``participation.offense_players``) for a dropback. When participation data is missing for a game
(nflverse publishes it with a lag), snap share stands in and ``routes_from_participation = 0``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd

from src.config import resolve_adjustments
from src.utils import entity_resolution as er

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "nfl_model.duckdb"

SPANS: tuple[int, ...] = (3, 5)
ELIGIBLE_LOOKBACK_GAMES = 6
OUT_STATUSES = ("Out", "Doubtful")   # 2023-26: Doubtful players played 1 of 157 games
# An eligible player with no injury designation who has missed this many of his team's *played*
# (ingested) games since his last appearance, and was not on the injury report for the team's
# previous game, is treated as out. Such unreported absences are IR stints (IR drops players from
# the report) and healthy scratches: 2023-26 volume-weighted play rates were 30% after 1 missed
# game, 11% after 2, 7% after 3. Players returning from a *reported* injury came back 61-72% of
# the time and stay active; Questionable players (~55%) too.
MISSED_GAMES_OUT = 1
ABSENCE_LABEL = "Sin jugar ({n} partido(s) del equipo)"
TOP_N = 2
SAME_GROUP_WEIGHT = 2.0        # vacated targets flow preferentially to the same position group
PARTICIPATION_MIN_COVERAGE = 0.8
XYARDS_SHRINK_K = 50.0
XYARDS_DEFAULT = 4.3
QUAL_SNAP_SHARE = 0.20         # a game counts toward established usage above this snap share
COLD_START_GAMES = 3           # fewer qualifying games than this -> blend with the role prior
RECENT_SNAP_WEIGHT = 0.6       # expected snap share = w * latest game + (1 - w) * EWMA(3)
SNAP_TIER_EDGES = (0.5, 0.8)   # tiers: rotational < 0.5 <= starter < 0.8 <= full-time
USAGE_PRIOR_K = 50.0           # pseudo snap-units of the default rate behind the PIT league rate
# (target share per snap share, carry share per snap share) by position and tier: long-run league
# values, used as the shrinkage target and before any history exists
USAGE_PRIOR_DEFAULTS = {
    "WR": ((0.20, 0.015), (0.235, 0.012), (0.25, 0.009)),
    "TE": ((0.125, 0.004), (0.18, 0.002), (0.20, 0.002)),
    "RB": ((0.17, 0.70), (0.175, 0.83), (0.175, 0.84)),
    "FB": ((0.10, 0.20), (0.10, 0.20), (0.10, 0.20)),
    "QB": ((0.01, 0.20), (0.002, 0.13), (0.001, 0.12)),
}
SKILL_POSITIONS = ("QB", "RB", "FB", "WR", "TE")
# Expected snap share of a roster-only player by depth-chart rank (index 0 = starter; deeper
# ranks use the last value). Backup QBs get 0: they only play via a starting-QB override.
DEPTH_SNAP_PRIOR = {"QB": (0.97, 0.0), "RB": (0.55, 0.30, 0.12), "FB": (0.20, 0.08),
                    "WR": (0.85, 0.75, 0.55, 0.25, 0.10), "TE": (0.75, 0.30, 0.12)}
NO_DEPTH_SNAP_PRIOR = {"QB": 0.0, "RB": 0.12, "FB": 0.08, "WR": 0.10, "TE": 0.12}
LIVE_OFF_ROSTER, LIVE_OFF_LABEL = "OFF_LIVE_ROSTER", "Fuera del roster actual"   # not on the ESPN roster
ROSTER_OUT_STATUSES = {"RES": "IR", "DEV": "Practice squad", "INA": "Inactive", "SUS": "Suspended",
                       LIVE_OFF_ROSTER: LIVE_OFF_LABEL}   # not playing (rows kept, shares redistributed)
LIVE_ROSTER_TABLE = "live_rosters"
LIVE_ROSTER_MAX_AGE_HOURS = 72   # an older stored snapshot is ignored
ROSTER_RECENT_DAYS = 70        # roster rows of players who played for the team this recently are regular rows
ROSTER_GONE_STATUSES = ["CUT", "RET", "TRD", "TRC", "EXE", "NOT_ON_ROSTER"]
POSITION_GROUP = {"QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE"}

# Per-game metrics averaged directly with EWMA
SHARE_METRICS = ("snap_share", "route_participation", "target_share", "air_yards_share", "carry_share",
                 "rz_targets", "rz_carries", "rz_touches", "routes_from_participation")
# EWMA ratio metrics: name -> (numerator, denominator)
RATIO_METRICS = {"yprr": ("rec_yards", "routes"), "ryoe_per_carry": ("ryoe", "designed_carries")}
# Per-game raw volume averaged with EWMA (-> ``targets_per_game_ewm{span}``, ``pass_attempts_ewm{span}``):
# recent workload in absolute terms, alongside the shares above.
VOLUME_METRICS = {"targets": "targets_per_game", "pass_attempts": "pass_attempts"}
# QB carry share uses longer EWMAs (-> ``carry_share_ewm8`` / ``carry_share_ewm12``), which replace the
# span-3/5 values on QB rows (``apply_qb_long_carry_ewma``). A QB's rushing is a stable trait but noisy
# game to game: with span 3 one 0-carry game left Josh Allen at a 0.07 carry share going into 2026 wk 12.
QB_CARRY_SPANS: tuple[int, ...] = (8, 12)


def _table_exists(con: duckdb.DuckDBPyConnection, table: str) -> bool:
    return bool(con.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?",
                            [table]).fetchall()[0][0])


# --------------------------------------------------------------------------------------
# Expected rushing yards (point-in-time)
# --------------------------------------------------------------------------------------
def _rush_bucket_sql() -> str:
    return """
        CAST(down AS INT) || '|' ||
        CASE WHEN ydstogo <= 2 THEN 'a' WHEN ydstogo <= 5 THEN 'b' WHEN ydstogo <= 10 THEN 'c' ELSE 'd' END || '|' ||
        CASE WHEN yardline_100 <= 5 THEN 'a' WHEN yardline_100 <= 10 THEN 'b' WHEN yardline_100 <= 20 THEN 'c'
             WHEN yardline_100 <= 50 THEN 'd' WHEN yardline_100 <= 80 THEN 'e' ELSE 'f' END"""


def expected_rush_yards_sql() -> str:
    """Per designed carry: x_yards from carries on strictly earlier dates only."""
    return f"""
    WITH carries AS (
        SELECT p.game_id, p.play_id, s.game_date, p.yards_gained, {_rush_bucket_sql()} AS bucket
        FROM pbp p JOIN schedules s USING (game_id)
        WHERE p.season_type IN ('REG', 'POST') AND p.play_type = 'run' AND p.rush_attempt = 1
          AND COALESCE(p.qb_scramble, 0) = 0 AND COALESCE(p.two_point_attempt, 0) = 0
          AND p.rusher_player_id IS NOT NULL AND p.down IS NOT NULL AND s.game_date IS NOT NULL
    ),
    daily AS (SELECT bucket, game_date, SUM(yards_gained) AS s, COUNT(*) AS n FROM carries GROUP BY ALL),
    bucket_prior AS (
        SELECT bucket, game_date,
               SUM(s) OVER w AS prior_s, SUM(n) OVER w AS prior_n
        FROM daily WINDOW w AS (PARTITION BY bucket ORDER BY game_date ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
    ),
    gdaily AS (SELECT game_date, SUM(s) AS s, SUM(n) AS n FROM daily GROUP BY 1),
    global_prior AS (
        SELECT game_date,
               SUM(s) OVER w / NULLIF(SUM(n) OVER w, 0) AS prior_mean
        FROM gdaily WINDOW w AS (ORDER BY game_date ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
    )
    SELECT c.game_id, c.play_id, c.yards_gained,
           (COALESCE(b.prior_s, 0) + {XYARDS_SHRINK_K} * COALESCE(g.prior_mean, {XYARDS_DEFAULT}))
             / (COALESCE(b.prior_n, 0) + {XYARDS_SHRINK_K}) AS x_yards
    FROM carries c
    JOIN bucket_prior b USING (bucket, game_date)
    JOIN global_prior g USING (game_date)
    """


# --------------------------------------------------------------------------------------
# Per player-game stats
# --------------------------------------------------------------------------------------
def player_game_stats_sql(has_participation: bool, has_passer: bool = True) -> str:
    part_ctes = """
    part AS (
        SELECT game_id, CAST(play_id AS DOUBLE) AS play_id, offense_players
        FROM participation WHERE offense_players IS NOT NULL AND offense_players <> ''
    ),
    part_cov AS (
        SELECT b.game_id, b.posteam AS team, COUNT(*) AS part_dropbacks
        FROM base b JOIN part p USING (game_id, play_id) WHERE b.qb_dropback = 1 GROUP BY ALL
    ),
    routes AS (
        SELECT game_id, team, gsis_id, COUNT(*) AS routes_part FROM (
            SELECT b.game_id, b.posteam AS team, UNNEST(string_split(p.offense_players, ';')) AS gsis_id
            FROM base b JOIN part p USING (game_id, play_id) WHERE b.qb_dropback = 1)
        GROUP BY ALL
    ),""" if has_participation else """
    part_cov AS (SELECT NULL::VARCHAR AS game_id, NULL::VARCHAR AS team, NULL::BIGINT AS part_dropbacks WHERE FALSE),
    routes AS (SELECT NULL::VARCHAR AS game_id, NULL::VARCHAR AS team, NULL::VARCHAR AS gsis_id,
                      NULL::BIGINT AS routes_part WHERE FALSE),"""
    pass_cte = """
    passing AS (
        SELECT game_id, posteam AS team, passer_player_id AS gsis_id, COUNT(*) AS pass_attempts
        FROM base WHERE pass_attempt = 1 AND COALESCE(sack, 0) = 0 AND passer_player_id IS NOT NULL
        GROUP BY ALL
    ),""" if has_passer else """
    passing AS (SELECT NULL::VARCHAR AS game_id, NULL::VARCHAR AS team, NULL::VARCHAR AS gsis_id,
                       NULL::BIGINT AS pass_attempts WHERE FALSE),"""
    return f"""
    WITH base AS (
        SELECT * FROM pbp
        WHERE season_type IN ('REG', 'POST') AND posteam IS NOT NULL AND play_type IN ('pass', 'run')
          AND COALESCE(two_point_attempt, 0) = 0
    ),
    xy AS ({expected_rush_yards_sql()}),
    {part_ctes}
    team_game AS (
        SELECT game_id, posteam AS team,
               COUNT(*) FILTER (WHERE qb_dropback = 1) AS team_dropbacks,
               COUNT(*) FILTER (WHERE pass_attempt = 1 AND COALESCE(sack, 0) = 0 AND receiver_player_id IS NOT NULL) AS team_targets,
               SUM(air_yards) FILTER (WHERE pass_attempt = 1 AND COALESCE(sack, 0) = 0 AND receiver_player_id IS NOT NULL) AS team_air_yards,
               COUNT(*) FILTER (WHERE rush_attempt = 1 AND rusher_player_id IS NOT NULL) AS team_carries
        FROM base GROUP BY ALL
    ),
    rec AS (
        SELECT game_id, posteam AS team, receiver_player_id AS gsis_id,
               COUNT(*) AS targets, SUM(COALESCE(air_yards, 0)) AS air_yards,
               SUM(COALESCE(complete_pass, 0)) AS receptions,
               SUM(CASE WHEN complete_pass = 1 THEN COALESCE(yards_gained, 0) ELSE 0 END) AS rec_yards,
               COUNT(*) FILTER (WHERE yardline_100 <= 20) AS rz_targets,
               SUM(COALESCE(complete_pass, 0)) FILTER (WHERE yardline_100 <= 20) AS rz_receptions
        FROM base WHERE pass_attempt = 1 AND COALESCE(sack, 0) = 0 AND receiver_player_id IS NOT NULL
        GROUP BY ALL
    ),
    rush AS (
        SELECT b.game_id, b.posteam AS team, b.rusher_player_id AS gsis_id,
               COUNT(*) AS carries,
               COUNT(*) FILTER (WHERE b.yardline_100 <= 20) AS rz_carries,
               COUNT(xy.x_yards) AS designed_carries,
               SUM(xy.yards_gained - xy.x_yards) AS ryoe
        FROM base b LEFT JOIN xy USING (game_id, play_id)
        WHERE b.rush_attempt = 1 AND b.rusher_player_id IS NOT NULL
        GROUP BY ALL
    ),
    {pass_cte}
    snaps AS (
        SELECT game_id, team, gsis_id, MAX(offense_snaps) AS offense_snaps, MAX(offense_pct) AS offense_pct
        FROM snap_counts WHERE gsis_id IS NOT NULL GROUP BY ALL
    ),
    keys AS (
        SELECT game_id, team, gsis_id FROM rec
        UNION SELECT game_id, team, gsis_id FROM rush
        UNION SELECT game_id, team, gsis_id FROM passing
        UNION SELECT game_id, team, gsis_id FROM snaps WHERE offense_snaps > 0
    ),
    pos AS (
        SELECT gsis_id, season, ANY_VALUE(position) AS position FROM rosters
        WHERE gsis_id IS NOT NULL GROUP BY ALL
    ),
    dir AS (SELECT gsis_id, ANY_VALUE(position) AS position, ANY_VALUE(display_name) AS player_name
            FROM players GROUP BY 1)
    SELECT k.gsis_id, k.team, k.game_id, s.season, s.week, s.game_date,
           COALESCE(pos.position, dir.position) AS position, dir.player_name,
           tg.team_dropbacks, tg.team_targets, tg.team_air_yards, tg.team_carries,
           COALESCE(rec.targets, 0) AS targets, COALESCE(rec.air_yards, 0) AS air_yards,
           COALESCE(rec.receptions, 0) AS receptions, COALESCE(rec.rec_yards, 0) AS rec_yards,
           COALESCE(rec.rz_targets, 0) AS rz_targets, COALESCE(rec.rz_receptions, 0) AS rz_receptions,
           COALESCE(rush.carries, 0) AS carries, COALESCE(rush.rz_carries, 0) AS rz_carries,
           COALESCE(rush.designed_carries, 0) AS designed_carries, COALESCE(rush.ryoe, 0) AS ryoe,
           COALESCE(passing.pass_attempts, 0) AS pass_attempts,
           sn.offense_snaps, sn.offense_pct,
           pc.part_dropbacks, r.routes_part
    FROM keys k
    JOIN schedules s ON s.game_id = k.game_id
    JOIN team_game tg ON tg.game_id = k.game_id AND tg.team = k.team
    LEFT JOIN rec ON rec.game_id = k.game_id AND rec.team = k.team AND rec.gsis_id = k.gsis_id
    LEFT JOIN rush ON rush.game_id = k.game_id AND rush.team = k.team AND rush.gsis_id = k.gsis_id
    LEFT JOIN passing ON passing.game_id = k.game_id AND passing.team = k.team AND passing.gsis_id = k.gsis_id
    LEFT JOIN snaps sn ON sn.game_id = k.game_id AND sn.team = k.team AND sn.gsis_id = k.gsis_id
    LEFT JOIN part_cov pc ON pc.game_id = k.game_id AND pc.team = k.team
    LEFT JOIN routes r ON r.game_id = k.game_id AND r.team = k.team AND r.gsis_id = k.gsis_id
    LEFT JOIN pos ON pos.gsis_id = k.gsis_id AND pos.season = s.season
    LEFT JOIN dir ON dir.gsis_id = k.gsis_id
    """


def compute_player_game_stats(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    pbp_cols = {r[0] for r in con.execute("DESCRIBE pbp").fetchall()}
    df = con.execute(player_game_stats_sql(_table_exists(con, "participation"), "passer_player_id" in pbp_cols)).df()
    df = df[df["position"].isin(SKILL_POSITIONS)].copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["position_group"] = df["position"].map(POSITION_GROUP)

    def share(num: str, den: str) -> pd.Series:
        d = df[den].astype(float)
        return (df[num].astype(float) / d.where(d > 0)).astype(float)

    covered = (df["part_dropbacks"].fillna(0) >= PARTICIPATION_MIN_COVERAGE * df["team_dropbacks"]) & \
              (df["team_dropbacks"] > 0)
    is_route_runner = df["position"].isin(["RB", "FB", "WR", "TE"])
    part_rp = (df["routes_part"].fillna(0) / df["part_dropbacks"].where(df["part_dropbacks"] > 0)).where(is_route_runner, 0.0)
    df["routes_from_participation"] = covered.astype(float)
    df["snap_share"] = df["offense_pct"].astype(float)
    df["route_participation"] = np.where(covered, part_rp, df["snap_share"].where(is_route_runner, 0.0))
    df["routes"] = df["route_participation"] * df["team_dropbacks"].astype(float)
    df["target_share"] = share("targets", "team_targets")
    df["air_yards_share"] = share("air_yards", "team_air_yards")
    df["carry_share"] = share("carries", "team_carries")
    df["rz_touches"] = df["rz_carries"] + df["rz_receptions"]
    return df.sort_values(["gsis_id", "game_date", "game_id"]).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# EWMA state after each game
# --------------------------------------------------------------------------------------
def ewma_state(stats: pd.DataFrame, spans: Sequence[int] = SPANS) -> pd.DataFrame:
    """Post-game EWMA per player *including* that game. Callers must only attach it to strictly
    later games (see ``attach_state``)."""
    stats = stats.sort_values(["gsis_id", "game_date", "game_id"]).reset_index(drop=True)
    g = stats.groupby("gsis_id", sort=False)
    out = stats[["gsis_id", "game_date", "team"]].rename(columns={"team": "last_game_team",
                                                                  "game_date": "state_date"}).copy()
    out["prior_games"] = g.cumcount() + 1
    qual = (stats["snap_share"].fillna(0.0) > QUAL_SNAP_SHARE).astype(int)
    out["qual_games"] = qual.groupby(stats["gsis_id"], sort=False).cumsum().to_numpy()
    out["last_snap_share"] = stats["snap_share"].astype(float).to_numpy()
    ratio_cols = sorted({c for pair in RATIO_METRICS.values() for c in pair})
    cols = list(SHARE_METRICS) + list(VOLUME_METRICS) + ratio_cols
    values = stats[cols].astype(float)
    values["gsis_id"] = stats["gsis_id"]
    for span in spans:
        ew = (values.groupby("gsis_id", sort=False)[cols].ewm(span=span, min_periods=1).mean()
              .reset_index(level=0, drop=True).sort_index())
        for m in SHARE_METRICS:
            out[f"{m}_ewm{span}"] = ew[m].to_numpy()
        for m, name in VOLUME_METRICS.items():
            out[f"{name}_ewm{span}"] = ew[m].to_numpy()
        for name, (num, den) in RATIO_METRICS.items():
            d = ew[den].to_numpy()
            out[f"{name}_ewm{span}"] = np.where(d > 0, ew[num].to_numpy() / np.where(d > 0, d, 1), np.nan)
    for span in QB_CARRY_SPANS:
        out[f"carry_share_ewm{span}"] = (values.groupby("gsis_id", sort=False)["carry_share"]
                                         .transform(lambda x, s=span: x.ewm(span=s, min_periods=1).mean()).to_numpy())
    return out


def apply_qb_long_carry_ewma(panel: pd.DataFrame, spans: Sequence[int] = SPANS,
                             long_spans: Sequence[int] = QB_CARRY_SPANS) -> pd.DataFrame:
    """On QB rows, replace ``carry_share_ewm{short}`` with the longer ``carry_share_ewm{long}`` (shortest
    span -> shortest long span), so everything downstream (spillover, ``game_sim``'s ewm3/ewm5 blend)
    sees the stable QB rushing share. Other positions keep the responsive short spans."""
    panel = panel.copy()
    qb = panel["position"].eq("QB")
    for short, long in zip(sorted(spans), sorted(long_spans)):
        src, dst = f"carry_share_ewm{long}", f"carry_share_ewm{short}"
        if src in panel and dst in panel:
            panel.loc[qb, dst] = panel.loc[qb, src]
    return panel


def attach_state(panel: pd.DataFrame, state: pd.DataFrame) -> pd.DataFrame:
    """As-of join: each panel row gets the state from the player's latest game strictly before it."""
    panel = panel.assign(game_date=pd.to_datetime(panel["game_date"]).astype("datetime64[ns]"))
    state = state.assign(state_date=pd.to_datetime(state["state_date"]).astype("datetime64[ns]"))
    panel = panel.sort_values("game_date").reset_index(drop=True)
    state = state.sort_values("state_date").reset_index(drop=True)
    merged = pd.merge_asof(panel, state, left_on="game_date", right_on="state_date", by="gsis_id",
                           allow_exact_matches=False, direction="backward")
    merged["prior_games"] = merged["prior_games"].fillna(0).astype(int)
    if "qual_games" in merged:
        merged["qual_games"] = merged["qual_games"].fillna(0).astype(int)
    merged["days_since_last_game"] = (merged["game_date"] - merged["state_date"]).dt.days
    return merged.drop(columns=["state_date"])


# --------------------------------------------------------------------------------------
# Cold-start role prior
# --------------------------------------------------------------------------------------
def snap_tier(snap) -> np.ndarray:
    return np.digitize(np.nan_to_num(np.asarray(snap, float)), SNAP_TIER_EDGES)


def _default_rate(position: str, tier: int, j: int) -> float:
    return USAGE_PRIOR_DEFAULTS.get(position, USAGE_PRIOR_DEFAULTS["WR"])[int(tier)][j]


def positional_usage_rates(stats: pd.DataFrame, k: float = USAGE_PRIOR_K) -> pd.DataFrame:
    """League target/carry share per snap share by (position, tier), cumulative through each date.

    Built from qualifying player-games only and shrunk toward ``USAGE_PRIOR_DEFAULTS`` with ``k``
    pseudo snap-units. Each row is the state *after* ``rate_date``: attach it with
    ``allow_exact_matches=False``.
    """
    d = stats[(stats["snap_share"] > QUAL_SNAP_SHARE) & stats["position"].isin(list(USAGE_PRIOR_DEFAULTS))].copy()
    d["usage_tier"] = snap_tier(d["snap_share"])
    agg = (d.groupby(["position", "usage_tier", "game_date"])
           .agg(snap=("snap_share", "sum"), ts=("target_share", "sum"), cs=("carry_share", "sum"))
           .reset_index().sort_values("game_date").reset_index(drop=True))
    cum = agg.groupby(["position", "usage_tier"], sort=False)[["snap", "ts", "cs"]].cumsum()
    d_t = np.array([_default_rate(pos, t, 0) for pos, t in zip(agg["position"], agg["usage_tier"])])
    d_c = np.array([_default_rate(pos, t, 1) for pos, t in zip(agg["position"], agg["usage_tier"])])
    agg["pos_target_per_snap"] = (cum["ts"].fillna(0) + k * d_t) / (cum["snap"] + k)
    agg["pos_carry_per_snap"] = (cum["cs"].fillna(0) + k * d_c) / (cum["snap"] + k)
    return agg[["position", "usage_tier", "game_date", "pos_target_per_snap", "pos_carry_per_snap"]].rename(
        columns={"game_date": "rate_date"})


def attach_usage_prior(panel: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """Expected snap share, snap tier and the role-based target/carry share prior for every row.

    Uses only the as-of state already attached to the row (latest prior game, EWMAs) and league
    rates from strictly earlier dates.
    """
    p = panel.copy()
    last = p["last_snap_share"].astype(float)
    ewm3 = p["snap_share_ewm3"].astype(float).fillna(last)
    own = RECENT_SNAP_WEIGHT * last + (1 - RECENT_SNAP_WEIGHT) * ewm3
    p["snap_share_expected"] = own.fillna(0.0)
    if "roster_only" in p:
        ro = p["roster_only"].fillna(False).astype(bool).to_numpy()
        dp = depth_snap_prior(p["position"], p.get("depth_rank")).to_numpy()
        # roster-only: depth-chart prior, averaged with stale own history when there is any
        mixed = np.where(own.notna(), 0.5 * own.fillna(0.0).to_numpy() + 0.5 * dp, dp)
        p["snap_share_expected"] = np.where(ro, mixed, p["snap_share_expected"].to_numpy())
    p["usage_tier"] = snap_tier(p["snap_share_expected"])
    rates = positional_usage_rates(stats)
    rates["rate_date"] = pd.to_datetime(rates["rate_date"]).astype("datetime64[ns]")
    p["game_date"] = pd.to_datetime(p["game_date"]).astype("datetime64[ns]")
    p["_row"] = np.arange(len(p))
    known = p.loc[p["position"].isin(list(USAGE_PRIOR_DEFAULTS)), ["_row", "game_date", "position", "usage_tier"]]
    m = pd.merge_asof(known.sort_values("game_date"), rates.sort_values("rate_date"), left_on="game_date",
                      right_on="rate_date", by=["position", "usage_tier"], allow_exact_matches=False,
                      direction="backward").set_index("_row")
    for j, c in ((0, "pos_target_per_snap"), (1, "pos_carry_per_snap")):
        fallback = pd.Series([_default_rate(pos, t, j) for pos, t in zip(p["position"], p["usage_tier"])],
                             index=p.index)
        p[c] = p["_row"].map(m[c]).astype(float).fillna(fallback)
    p["target_share_prior"] = p["pos_target_per_snap"] * p["snap_share_expected"]
    p["carry_share_prior"] = p["pos_carry_per_snap"] * p["snap_share_expected"]
    p["cold_start"] = p["qual_games"] < COLD_START_GAMES
    return p.drop(columns=["_row"])


def depth_snap_prior(position: pd.Series, depth_rank: pd.Series | None) -> pd.Series:
    """Conservative expected snap share from the depth chart (``NO_DEPTH_SNAP_PRIOR`` if unranked)."""
    ranks = depth_rank if depth_rank is not None else pd.Series(np.nan, index=position.index)
    out = []
    for pos, r in zip(position, pd.to_numeric(ranks, errors="coerce")):
        if pd.isna(r) or pos not in DEPTH_SNAP_PRIOR:
            out.append(NO_DEPTH_SNAP_PRIOR.get(pos, 0.08))
        else:
            tiers = DEPTH_SNAP_PRIOR[pos]
            out.append(tiers[min(max(int(r), 1), len(tiers)) - 1])
    return pd.Series(out, index=position.index, dtype=float)


# --------------------------------------------------------------------------------------
# Current roster / depth chart (upcoming games only)
# --------------------------------------------------------------------------------------
def unplayed_games(con: duckdb.DuckDBPyConnection) -> set[str]:
    """Games with no result yet: NULL score, or (schedules without scores) no pbp rows."""
    cols = {r[0] for r in con.execute("DESCRIBE schedules").fetchall()}
    if "home_score" in cols:
        q = "SELECT game_id FROM schedules WHERE home_score IS NULL"
    elif _table_exists(con, "pbp"):
        q = "SELECT game_id FROM schedules WHERE game_id NOT IN (SELECT DISTINCT game_id FROM pbp)"
    else:
        q = "SELECT game_id FROM schedules"
    return {r[0] for r in con.execute(q).fetchall()}


ROSTER_COLUMNS = ["season", "gsis_id", "roster_team", "roster_position", "roster_status", "roster_name"]


def current_rosters(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Latest roster entry per (season, gsis_id): team, position, status (NULL = unknown, e.g. a
    rosters table without a ``status`` column; such rows add no roster context)."""
    if not _table_exists(con, "rosters"):
        return pd.DataFrame(columns=ROSTER_COLUMNS)
    cols = {r[0] for r in con.execute("DESCRIBE rosters").fetchall()}
    status = "status" if "status" in cols else "NULL"
    week = "week" if "week" in cols else "0"
    name = "full_name" if "full_name" in cols else "NULL"
    df = con.execute(f"""
        SELECT CAST(season AS INT) AS season, gsis_id, team AS roster_team, position AS roster_position,
               CAST({status} AS VARCHAR) AS roster_status, CAST({name} AS VARCHAR) AS roster_name
        FROM rosters WHERE gsis_id IS NOT NULL
        QUALIFY ROW_NUMBER() OVER (PARTITION BY season, gsis_id ORDER BY {week} DESC NULLS LAST) = 1""").df()
    return df[ROSTER_COLUMNS]


def latest_depth_chart(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Depth rank per (season, team, gsis_id) from the latest snapshot (or week) of each season/team."""
    if not _table_exists(con, "depth_charts"):
        return pd.DataFrame(columns=["season", "team", "gsis_id", "depth_rank"])
    return con.execute("""
        WITH d AS (SELECT *, COALESCE(CAST(snapshot_date AS VARCHAR), LPAD(CAST(week AS VARCHAR), 2, '0')) AS k
                   FROM depth_charts WHERE gsis_id IS NOT NULL),
             m AS (SELECT season, team, MAX(k) AS k FROM d GROUP BY ALL)
        SELECT CAST(d.season AS INT) AS season, d.team, d.gsis_id, MIN(d.depth_rank) AS depth_rank
        FROM d JOIN m USING (season, team, k) GROUP BY ALL""").df()


def add_roster_rows(panel: pd.DataFrame, sched: pd.DataFrame, rosters: pd.DataFrame,
                    upcoming: set[str]) -> pd.DataFrame:
    """Roster-only rows: every ACT skill player of the team's current roster missing from an
    upcoming game's pool (``eligible = True`` so the simulator and the UI see him)."""
    panel = panel.assign(roster_only=False)
    if rosters.empty or not upcoming:
        return panel
    act = rosters[(rosters["roster_status"] == "ACT") & rosters["roster_position"].isin(SKILL_POSITIONS)]
    games = sched[sched["game_id"].isin(upcoming)][["game_id", "team", "season", "week", "game_date", "opponent"]]
    cand = games.merge(act[["season", "gsis_id", "roster_team"]].rename(columns={"roster_team": "team"}),
                       on=["season", "team"], how="inner")
    have = set(zip(panel["gsis_id"], panel["game_id"]))
    new = cand[[(g, gm) not in have for g, gm in zip(cand["gsis_id"], cand["game_id"])]]
    if new.empty:
        return panel
    new = new.assign(eligible=True, roster_only=True)
    logger.info("Added %d roster-only rows (%d players) for upcoming games", len(new), new["gsis_id"].nunique())
    return pd.concat([panel, new], ignore_index=True)


def match_live_roster(live: pd.DataFrame, meta: pd.DataFrame, rosters: pd.DataFrame | None = None) -> pd.DataFrame:
    """Attach ``gsis_id`` to live roster rows by normalized name (entity_resolution), among known
    players (``meta``: gsis_id, player_name, position). Several players with the same name: the
    one on that team in the nflverse roster, then the one with the same position; still ambiguous
    or unknown -> no id (the row is not used)."""
    live = live.copy()
    live["gsis_id"] = None
    if live.empty or meta.empty:
        return live
    m = meta.dropna(subset=["player_name"]).drop_duplicates("gsis_id").copy()
    m["norm_name"] = m["player_name"].map(er.normalize_name)
    team_of = {}
    if rosters is not None and not rosters.empty:
        last = rosters.sort_values("season").groupby("gsis_id")["roster_team"].last()
        team_of = last.to_dict()
    by_norm: dict[str, list[tuple[str, str]]] = {}
    for r in m.itertuples(index=False):
        by_norm.setdefault(r.norm_name, []).append((r.gsis_id, r.position))
    ids = []
    for r in live.itertuples(index=False):
        cands = by_norm.get(er.normalize_name(r.player_name), [])
        if len(cands) > 1:
            cands = [c for c in cands if team_of.get(c[0]) == r.team] or cands
        if len(cands) > 1:
            cands = [c for c in cands if c[1] == r.position] or cands
        ids.append(cands[0][0] if len(cands) == 1 else None)
    live["gsis_id"] = ids
    return live


def apply_live_rosters(panel: pd.DataFrame, live: pd.DataFrame | None, sched: pd.DataFrame,
                       upcoming: set[str]) -> pd.DataFrame:
    """Overlay the official rosters (``live``: team, gsis_id, player_name, position, roster_status;
    see :func:`match_live_roster`) on the upcoming rows of the teams it covers (see module doc).
    Played games are never touched."""
    p = panel.reset_index(drop=True).copy()
    if live is None or live.empty or not upcoming:
        return p
    teams = set(live["team"])
    live = live.dropna(subset=["gsis_id"]).drop_duplicates(["gsis_id", "team"])
    key = {(g, t): (st_, pos) for g, t, st_, pos in zip(live["gsis_id"], live["team"], live["roster_status"],
                                                         live["position"])}
    up = p["game_id"].isin(upcoming) & p["team"].isin(teams)
    found = [key.get((g, t)) for g, t in zip(p.loc[up, "gsis_id"], p.loc[up, "team"])]
    p.loc[up, "roster_status"] = [f[0] if f else LIVE_OFF_ROSTER for f in found]
    if "position" in p:
        p.loc[up, "position"] = [f[1] if f and f[1] in SKILL_POSITIONS else pos
                                 for f, pos in zip(found, p.loc[up, "position"])]
    off = up & (p["roster_status"] == LIVE_OFF_ROSTER)
    no_history = off & p.get("roster_only", pd.Series(False, index=p.index)).fillna(False).astype(bool)
    p = p[~no_history]               # nflverse-only backups who are not on the official roster: gone
    act = live[(live["roster_status"] == "ACT") & live["position"].isin(SKILL_POSITIONS)]
    games = sched[sched["game_id"].isin(upcoming)][["game_id", "team", "season", "week", "game_date", "opponent"]]
    cand = games.merge(act[["gsis_id", "team", "position", "player_name"]], on="team", how="inner")
    # traded between the two teams of the same game: his row in that game moves to the new team
    row_of = {(g, gm): i for i, g, gm in zip(p.index, p["gsis_id"], p["game_id"])}
    moved = 0
    for g, gm, t, opp in zip(cand["gsis_id"], cand["game_id"], cand["team"], cand["opponent"]):
        i = row_of.get((g, gm))
        if i is not None and p.at[i, "team"] != t:
            p.loc[i, ["team", "opponent", "roster_status", "depth_rank"]] = [t, opp, "ACT", np.nan]
            moved += 1
    have = set(row_of)
    new = cand[[(g, gm) not in have for g, gm in zip(cand["gsis_id"], cand["game_id"])]]
    if not new.empty:
        names = p.dropna(subset=["player_name"]).drop_duplicates("gsis_id").set_index("gsis_id")["player_name"]             if "player_name" in p else pd.Series(dtype=object)
        new = new.assign(eligible=True, roster_only=True, roster_status="ACT", depth_rank=np.nan,
                         player_name=[names.get(g, n) for g, n in zip(new["gsis_id"], new["player_name"])])
        p = pd.concat([p, new], ignore_index=True)
    logger.info("Live rosters (%d teams): %d upcoming rows off the official roster, %d rows added (%d players), "
                "%d moved to the new team", len(teams), int(off.sum()), len(new),
                new["gsis_id"].nunique() if len(new) else 0, moved)
    return p.reset_index(drop=True)


def store_live_rosters(con: duckdb.DuckDBPyConnection, rosters: pd.DataFrame, fetched_at: str) -> None:
    """Keep the latest official-roster snapshot in DuckDB (``live_rosters``)."""
    df = rosters.assign(fetched_at=pd.Timestamp(fetched_at))
    con.register("_live_rosters_df", df)
    try:
        con.execute(f"CREATE OR REPLACE TABLE {LIVE_ROSTER_TABLE} AS SELECT * FROM _live_rosters_df")
    finally:
        con.unregister("_live_rosters_df")


def load_live_rosters(con: duckdb.DuckDBPyConnection, max_age_hours: float = LIVE_ROSTER_MAX_AGE_HOURS,
                      now: pd.Timestamp | None = None) -> pd.DataFrame | None:
    """The stored snapshot if it is fresh enough, else None."""
    if not _table_exists(con, LIVE_ROSTER_TABLE):
        return None
    df = con.execute(f"SELECT * FROM {LIVE_ROSTER_TABLE}").df()
    if df.empty:
        return None
    fetched = pd.to_datetime(df["fetched_at"], utc=True).max()
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    if now - fetched > pd.Timedelta(hours=max_age_hours):
        logger.warning("Ignoring the live roster snapshot from %s (older than %sh)", fetched, max_age_hours)
        return None
    return df


def promote_recent_roster_rows(panel: pd.DataFrame, days: int = ROSTER_RECENT_DAYS) -> pd.DataFrame:
    """A roster row for a player who recently played for this team (e.g. a starter in a game just
    beyond the eligibility lookback) is a regular row, not a no-history backup."""
    p = panel.copy()
    recent = (p["last_game_team"] == p["team"]) & (p["days_since_last_game"] <= days)
    p["roster_only"] = p["roster_only"].fillna(False).astype(bool) & ~recent.fillna(False)
    return p


def attach_roster_context(panel: pd.DataFrame, rosters: pd.DataFrame, depth: pd.DataFrame,
                          upcoming: set[str]) -> pd.DataFrame:
    """``roster_status`` / ``depth_rank`` for upcoming rows (NULL for played games)."""
    p = panel.reset_index(drop=True).copy()
    p["roster_status"] = pd.Series([None] * len(p), dtype=object)
    p["depth_rank"] = np.nan
    up = p["game_id"].isin(upcoming).to_numpy()
    if not up.any():
        return p
    sub = p.loc[up, ["season", "gsis_id", "team"]]
    if not rosters.empty:
        r = sub.merge(rosters, on=["season", "gsis_id"], how="left")
        status = np.where(r["roster_status"].isna(), None,
                          np.where(r["roster_team"] != r["team"], "NOT_ON_ROSTER", r["roster_status"]))
        p.loc[up, "roster_status"] = status
    if not depth.empty:
        d = sub.merge(depth, on=["season", "team", "gsis_id"], how="left")
        p.loc[up, "depth_rank"] = d["depth_rank"].to_numpy(float)
    return p


def apply_roster_status(panel: pd.DataFrame) -> pd.DataFrame:
    """Players on IR / practice squad / gone from the team are out for upcoming games."""
    p = panel.copy()
    rs = p["roster_status"]
    labels = rs.map(ROSTER_OUT_STATUSES)
    labels = labels.where(~rs.isin(ROSTER_GONE_STATUSES), "Not on roster")
    hit = labels.notna() & ~p["injury_status"].isin(OUT_STATUSES)
    p.loc[hit, "injury_status"] = labels[hit]
    p["is_out"] = p["is_out"].fillna(False).astype(bool) | labels.notna()
    return p


def validate_game_rosters(panel: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """Strict per-game roster check (eliminates cross-team false positives downstream).

    * Rows whose ``team`` is not the home or away team of ``game_id`` are dropped.
    * ``roster_valid`` = the player can produce stats in this game: not out (injury report /
      roster status) and not gone from the team. Only that game's own report and the current
      roster snapshot (upcoming games only) are used, so it stays point-in-time.
    The +EV scanner prices a prop only for ``roster_valid`` players of the event's two teams
    (``ev_calculator.roster_check``), and backup QBs only via an explicit starting-QB pick."""
    teams = sched[["game_id", "team"]].drop_duplicates().assign(_in_game=True)
    p = panel.merge(teams, on=["game_id", "team"], how="left")
    bad = p["_in_game"].isna()
    if bad.any():
        logger.warning("Dropping %d player rows whose team is not in their game", int(bad.sum()))
    p = p[~bad].drop(columns="_in_game")
    gone = p["roster_status"].isin(ROSTER_GONE_STATUSES) if "roster_status" in p else False
    p["roster_valid"] = ~p["is_out"].fillna(False).astype(bool) & ~gone
    return p


# --------------------------------------------------------------------------------------
# Panel of (player, team-game)
# --------------------------------------------------------------------------------------
def team_schedule(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    df = con.execute("""
        SELECT game_id, season, week, game_date, home_team AS team, away_team AS opponent FROM schedules
        WHERE game_date IS NOT NULL
        UNION ALL
        SELECT game_id, season, week, game_date, away_team, home_team FROM schedules WHERE game_date IS NOT NULL
    """).df()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df.sort_values(["team", "game_date", "game_id"]).reset_index(drop=True)
    df["team_game_idx"] = df.groupby("team").cumcount()
    return df


def build_panel(stats: pd.DataFrame, sched: pd.DataFrame, lookback: int = ELIGIBLE_LOOKBACK_GAMES) -> pd.DataFrame:
    """Eligible rows (history-only pool) plus rows for players who appeared but weren't eligible."""
    pg = stats[["gsis_id", "team", "game_id", "game_date"]].merge(
        sched[["game_id", "team", "team_game_idx"]], on=["game_id", "team"], how="inner")
    pg = pg.sort_values(["gsis_id", "game_date"]).reset_index(drop=True)
    pg["next_game_date"] = pg.groupby("gsis_id")["game_date"].shift(-1)

    # Each player-game makes the player eligible for that team's next `lookback` games, up to
    # (and including) the date of his next appearance anywhere, which supersedes it.
    targets = sched[["team", "team_game_idx", "game_id", "game_date"]].rename(
        columns={"team_game_idx": "target_idx", "game_id": "target_game_id", "game_date": "target_date"})
    ahead = pd.concat([pg.assign(target_idx=pg["team_game_idx"] + k) for k in range(1, lookback + 1)],
                      ignore_index=True).merge(targets, on=["team", "target_idx"], how="inner")
    ahead = ahead[ahead["next_game_date"].isna() | (ahead["target_date"] <= ahead["next_game_date"])]
    # Team games played (with stats) strictly between the appearance and the target: counting only
    # ingested games keeps this robust to a week of data lag before an upcoming game.
    played = {t: np.sort(g.unique()) for t, g in pg.groupby("team")["team_game_idx"]}
    ahead["missed_team_games"] = 0
    for t, g in ahead.groupby("team"):
        arr = played.get(t, np.array([], dtype=int))
        ahead.loc[g.index, "missed_team_games"] = (np.searchsorted(arr, g["target_idx"].to_numpy(), side="left")
                                                   - np.searchsorted(arr, g["team_game_idx"].to_numpy(), side="right"))
    eligible = ahead[["gsis_id", "team", "target_game_id", "missed_team_games"]].rename(
        columns={"target_game_id": "game_id"})
    eligible = (eligible.sort_values("missed_team_games").drop_duplicates(["gsis_id", "game_id"])
                .assign(eligible=True))

    appeared = stats[["gsis_id", "team", "game_id"]].assign(eligible=False)
    panel = pd.concat([eligible, appeared], ignore_index=True)
    panel = panel.sort_values("eligible", ascending=False).drop_duplicates(["gsis_id", "game_id"], keep="first")
    return panel.merge(sched[["game_id", "team", "season", "week", "game_date", "opponent"]],
                       on=["game_id", "team"], how="inner")


def apply_absence_rule(panel: pd.DataFrame, min_missed: int = MISSED_GAMES_OUT) -> pd.DataFrame:
    """Eligible players without an injury designation who missed >= ``min_missed`` of the team's
    played games since their last appearance, and were not on the report for the team's previous
    game (``on_report_prev_game``, an injury they are returning from), are out (``injury_status`` = :data:`ABSENCE_LABEL`).
    Point-in-time: only games before the row's game count. The dashboard can re-activate them."""
    p = panel.copy()
    if "missed_team_games" not in p:
        return p
    missed = pd.to_numeric(p["missed_team_games"], errors="coerce")
    reported = p["on_report_prev_game"].fillna(False).astype(bool) if "on_report_prev_game" in p else False
    hit = (p["eligible"].fillna(False).astype(bool) & p["injury_status"].isna() & (missed >= min_missed)
           & ~reported)
    p.loc[hit, "injury_status"] = [ABSENCE_LABEL.format(n=int(n)) for n in missed[hit]]
    p["is_out"] = p["is_out"].fillna(False).astype(bool) | hit
    return p


def attach_injuries(con: duckdb.DuckDBPyConnection, panel: pd.DataFrame) -> pd.DataFrame:
    if not _table_exists(con, "injuries"):
        return panel.assign(injury_status=None, is_out=False)
    inj = con.execute("""
        SELECT CAST(season AS INT) AS season, CAST(week AS INT) AS week, team, gsis_id,
               ANY_VALUE(report_status) AS injury_status
        FROM injuries WHERE gsis_id IS NOT NULL GROUP BY ALL""").df()
    panel = panel.merge(inj, on=["season", "week", "team", "gsis_id"], how="left")
    panel["is_out"] = panel["injury_status"].isin(OUT_STATUSES)
    # Was he on the report (any status) for his team's previous scheduled game? Point-in-time:
    # that report precedes this game.
    sched = team_schedule(con)
    prev = sched[["game_id", "team", "team_game_idx"]].merge(
        sched[["team", "team_game_idx", "season", "week"]].rename(
            columns={"season": "prev_season", "week": "prev_week"}).assign(team_game_idx=lambda d: d["team_game_idx"] + 1),
        on=["team", "team_game_idx"], how="left")[["game_id", "team", "prev_season", "prev_week"]]
    on_rep = inj[["season", "week", "team", "gsis_id"]].rename(columns={"season": "prev_season", "week": "prev_week"})
    on_rep = on_rep.assign(on_report_prev_game=True).drop_duplicates(["prev_season", "prev_week", "team", "gsis_id"])
    panel = panel.merge(prev, on=["game_id", "team"], how="left").merge(
        on_rep, on=["prev_season", "prev_week", "team", "gsis_id"], how="left")
    panel["on_report_prev_game"] = panel["on_report_prev_game"].fillna(False).astype(bool)
    return panel.drop(columns=["prev_season", "prev_week"])


def player_meta(stats: pd.DataFrame, con: duckdb.DuckDBPyConnection,
                rosters: pd.DataFrame | None = None) -> pd.DataFrame:
    """Latest known position/name per player (positions rarely change; used for upcoming rows).
    Players with no stats yet (roster-only backups) take them from the roster."""
    latest = (stats.sort_values("game_date").groupby("gsis_id")[["position", "player_name"]].last()).reset_index()
    if rosters is not None and not rosters.empty:
        r = (rosters.sort_values("season").groupby("gsis_id")[["roster_position", "roster_name"]].last()
             .reset_index().rename(columns={"roster_position": "position", "roster_name": "player_name"}))
        latest = pd.concat([latest, r[~r["gsis_id"].isin(latest["gsis_id"])]], ignore_index=True)
    return latest


# --------------------------------------------------------------------------------------
# Injury spillover
# --------------------------------------------------------------------------------------
def apply_injury_spillover(panel: pd.DataFrame, spans: Sequence[int] = SPANS, top_n: int = TOP_N,
                           same_group_weight: float = SAME_GROUP_WEIGHT) -> pd.DataFrame:
    """For each team-game, if any of the team's top-``top_n`` RB/WR/TE (by pre-game EWMA usage)
    is Out, give their target and carry share to the remaining eligible players.

    * targets go to RB/WR/TE/FB in proportion to their own target share, with same-group players
      weighted ``same_group_weight``x;
    * carries go to RB/FB in proportion to carry share.
    Only eligible rows (a history-based pool) take part, so totals per team-game are preserved.
    """
    panel = panel.copy()
    panel["is_top2"] = False
    for span in spans:
        ts, cs = f"target_share_ewm{span}", f"carry_share_ewm{span}"
        panel[f"{ts}_adj"] = panel[ts]
        panel[f"{cs}_adj"] = panel[cs]
        panel[f"vacated_target_share_ewm{span}"] = 0.0
        panel[f"vacated_carry_share_ewm{span}"] = 0.0
    panel["team_top2_out"] = 0

    pool_mask = panel["eligible"] & panel["position_group"].isin(["RB", "WR", "TE"])
    team_index = panel.groupby(["game_id", "team"]).groups
    for (game_id, team), idx in panel[pool_mask].groupby(["game_id", "team"]).groups.items():
        grp = panel.loc[idx]
        for span in spans:
            ts, cs = f"target_share_ewm{span}", f"carry_share_ewm{span}"
            t = grp[ts].fillna(0.0)
            c = grp[cs].fillna(0.0)
            usage = pd.Series(np.where(grp["position_group"] == "RB", t + c, t), index=grp.index)
            # Deterministic tie-break on gsis_id: row order must never influence the result.
            order = (pd.DataFrame({"g": grp["position_group"], "u": usage, "id": grp["gsis_id"]})
                     .sort_values(["g", "u", "id"], ascending=[True, False, True]))
            rank = order.groupby("g").cumcount().add(1).reindex(grp.index)
            top = (rank <= top_n) & (usage > 0)
            if span == max(spans):
                panel.loc[grp.index, "is_top2"] = top.to_numpy()
            out_top = grp.index[top & grp["is_out"]]
            if len(out_top) == 0:
                continue
            if span == max(spans):
                panel.loc[team_index[(game_id, team)], "team_top2_out"] = len(out_top)
            healthy = grp.index[~grp["is_out"]]
            add_t = pd.Series(0.0, index=healthy)
            add_c = pd.Series(0.0, index=healthy)
            for pid in out_top:
                g_out = grp.at[pid, "position_group"]
                w = t[healthy] * np.where(grp.loc[healthy, "position_group"] == g_out, same_group_weight, 1.0)
                if w.sum() > 0:
                    add_t += t[pid] * w / w.sum()
                rb = grp.loc[healthy, "position_group"] == "RB"
                wc = c[healthy].where(rb, 0.0)
                if wc.sum() > 0:
                    add_c += c[pid] * wc / wc.sum()
            panel.loc[healthy, f"{ts}_adj"] = t[healthy] + add_t
            panel.loc[healthy, f"{cs}_adj"] = c[healthy] + add_c
            panel.loc[out_top, f"{ts}_adj"] = 0.0
            panel.loc[out_top, f"{cs}_adj"] = 0.0
            team_rows = team_index[(game_id, team)]  # incl. QBs / non-pool rows
            panel.loc[team_rows, f"vacated_target_share_ewm{span}"] = float(t[out_top].sum())
            panel.loc[team_rows, f"vacated_carry_share_ewm{span}"] = float(c[out_top].sum())
    return panel


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
def compute_player_features(con: duckdb.DuckDBPyConnection, spans: Sequence[int] = SPANS,
                            adjustments: Mapping[str, bool] | None = None,
                            live_rosters: pd.DataFrame | None = None) -> pd.DataFrame:
    """``live_rosters``: official rosters (``live_injuries.fetch_live_rosters`` frame); None reads the
    stored ``live_rosters`` snapshot when fresh (:func:`load_live_rosters`)."""
    adj = resolve_adjustments(adjustments)
    stats = compute_player_game_stats(con)
    sched = team_schedule(con)
    state = ewma_state(stats, spans)
    upcoming = unplayed_games(con)
    rosters = current_rosters(con)
    panel = build_panel(stats, sched)
    panel = add_roster_rows(panel, sched, rosters, upcoming)
    panel = attach_roster_context(panel, rosters, latest_depth_chart(con), upcoming)
    meta = player_meta(stats, con, rosters)
    panel = panel.merge(meta, on="gsis_id", how="left")
    live = live_rosters if live_rosters is not None else load_live_rosters(con)
    if live is not None and not live.empty:
        panel = apply_live_rosters(panel, match_live_roster(live, meta, rosters), sched, upcoming)
    panel = panel[panel["position"].isin(SKILL_POSITIONS)].copy()
    panel["position_group"] = panel["position"].map(POSITION_GROUP)
    panel = attach_state(panel, state)
    if adj["qb_long_carry_ewma"]:
        panel = apply_qb_long_carry_ewma(panel, spans)
    panel = promote_recent_roster_rows(panel)
    panel = attach_usage_prior(panel, stats)
    panel = attach_injuries(con, panel)
    panel = apply_roster_status(panel)
    panel = apply_absence_rule(panel)
    panel = apply_injury_spillover(panel, spans)
    panel = panel[~panel["roster_status"].isin(ROSTER_GONE_STATUSES)]   # cut / traded: no longer on the team
    panel = validate_game_rosters(panel, sched)
    lead = ["season", "week", "game_id", "game_date", "team", "opponent", "gsis_id", "player_name", "position",
            "position_group", "eligible", "roster_only", "roster_status", "depth_rank", "prior_games", "qual_games",
            "cold_start", "days_since_last_game", "missed_team_games", "last_game_team",
            "injury_status", "is_out", "roster_valid", "is_top2", "team_top2_out"]
    rest = sorted(c for c in panel.columns if c not in lead)
    return panel[lead + rest].sort_values(["game_date", "game_id", "team", "gsis_id"]).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Scheme profile (point-in-time) -> DuckDB ``player_scheme``
# --------------------------------------------------------------------------------------
# Per player and played game, sums over his last ``PLAYER_SCHEME_WINDOW`` games (that game included):
# as passer, dropbacks / passing yards / EPA with and without a sack or QB hit (pbp, every season) and under
# a blitz (``participation``, NaN-free sums that stay 0 without data); as receiver, targets and yards on
# short / deep passes (``team_ratings.DEEP_AIR_YARDS``). The simulator looks up the latest row strictly
# before the game date, so the game itself never enters.
PLAYER_SCHEME_WINDOW = 24
PLAYER_SCHEME_TABLE = "player_scheme"
PLAYER_SCHEME_SUMS = ("db_n", "press_n", "press_yds", "press_epa", "clean_yds", "clean_epa", "blitz_n", "blitz_yds",
                      "blitz_epa", "short_tgt", "short_yds", "deep_tgt", "deep_yds")


def compute_player_scheme(con: duckdb.DuckDBPyConnection, window: int = PLAYER_SCHEME_WINDOW) -> pd.DataFrame:
    """One row per (``gsis_id``, played game) with the rolling scheme sums (see the block comment)."""
    from src.features import team_ratings as tr

    cols = ["gsis_id", "game_id", "game_date", *PLAYER_SCHEME_SUMS, "scheme_games"]
    if not _table_exists(con, "pbp") or not _table_exists(con, "schedules"):
        return pd.DataFrame(columns=cols)
    df = con.execute(f"""
        WITH d AS ({tr.scheme_plays_sql(con)}),
        qb AS (
            SELECT passer_id AS gsis_id, game_id,
                   COUNT(*)::DOUBLE AS db_n, SUM(hit_sack)::DOUBLE AS press_n,
                   SUM(pass_yds) FILTER (WHERE hit_sack = 1) AS press_yds,
                   SUM(epa) FILTER (WHERE hit_sack = 1) AS press_epa,
                   SUM(pass_yds) FILTER (WHERE hit_sack = 0) AS clean_yds,
                   SUM(epa) FILTER (WHERE hit_sack = 0) AS clean_epa,
                   COUNT(*) FILTER (WHERE pass_rushers >= 5)::DOUBLE AS blitz_n,
                   SUM(pass_yds) FILTER (WHERE pass_rushers >= 5) AS blitz_yds,
                   SUM(epa) FILTER (WHERE pass_rushers >= 5) AS blitz_epa
            FROM d WHERE passer_id IS NOT NULL GROUP BY ALL
        ),
        rec AS (
            SELECT receiver_id AS gsis_id, game_id,
                   COUNT(*) FILTER (WHERE deep = 0)::DOUBLE AS short_tgt,
                   SUM(pass_yds) FILTER (WHERE deep = 0) AS short_yds,
                   COUNT(*) FILTER (WHERE deep = 1)::DOUBLE AS deep_tgt,
                   SUM(pass_yds) FILTER (WHERE deep = 1) AS deep_yds
            FROM d WHERE receiver_id IS NOT NULL AND deep IS NOT NULL GROUP BY ALL
        )
        SELECT COALESCE(qb.gsis_id, rec.gsis_id) AS gsis_id, COALESCE(qb.game_id, rec.game_id) AS game_id,
               s.game_date, qb.* EXCLUDE (gsis_id, game_id), rec.* EXCLUDE (gsis_id, game_id)
        FROM qb FULL OUTER JOIN rec ON qb.gsis_id = rec.gsis_id AND qb.game_id = rec.game_id
        JOIN schedules s ON s.game_id = COALESCE(qb.game_id, rec.game_id)
        WHERE s.game_date IS NOT NULL""").df()
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["game_date"] = pd.to_datetime(df["game_date"])
    df[list(PLAYER_SCHEME_SUMS)] = df[list(PLAYER_SCHEME_SUMS)].fillna(0.0)
    df = df.sort_values(["gsis_id", "game_date", "game_id"]).reset_index(drop=True)
    roll = (df.groupby("gsis_id")[list(PLAYER_SCHEME_SUMS)].rolling(window, min_periods=1).sum()
            .reset_index(level=0, drop=True))
    out = df[["gsis_id", "game_id", "game_date"]].join(roll)
    out["scheme_games"] = df.groupby("gsis_id").cumcount().clip(upper=window - 1) + 1
    return out[cols]


def build_player_scheme(con: duckdb.DuckDBPyConnection, table: str = PLAYER_SCHEME_TABLE) -> int:
    df = compute_player_scheme(con)
    df["game_date"] = pd.to_datetime(df["game_date"]).dt.date
    con.register("_player_scheme_df", df)
    con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM _player_scheme_df")
    con.unregister("_player_scheme_df")
    logger.info("Wrote %d rows to %s", len(df), table)
    return len(df)


def build_player_features(con: duckdb.DuckDBPyConnection, spans: Sequence[int] = SPANS,
                          table: str = "player_features") -> int:
    df = compute_player_features(con, spans)
    df["game_date"] = df["game_date"].dt.date
    con.register("_player_features_df", df)
    con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM _player_features_df")
    con.unregister("_player_features_df")
    logger.info("Wrote %d rows to %s", len(df), table)
    return len(df)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build point-in-time player usage features.")
    p.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--no-live-rosters", action="store_true",
                   help="do not refresh the official ESPN rosters (a fresh stored snapshot is still used)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    with duckdb.connect(str(args.db_path)) as con:
        if not args.no_live_rosters:
            from src.ingestion import live_injuries as li
            res = li.fetch_live_rosters()
            if res["teams"]:
                store_live_rosters(con, res["rosters"], res["fetched_at"])
            for e in res["errors"]:
                logger.warning("live rosters: %s", e)
        build_player_features(con)
        build_player_scheme(con)
    return 0


if __name__ == "__main__":
    sys.exit(main())
