"""Snap-by-snap game simulator for the dashboard's replay tab.

``game_sim`` prices props from 10,000 vectorized games; this module plays **one** game snap by snap so
it can be watched: downs, distance, field position, clock, timeouts, punts, field goals, touchdowns
and a live box score. It reads the very same inputs (``game_sim.prepare_game``): the active players
after the absence rule and the depth / injury overrides, their target / carry shares, catch rate,
yards per reception / carry and INT rate with ``STAT_CALIBRATION_FACTORS`` applied, the team's
predicted plays, pass rate, sack / scramble rates and (when ``pace_multiplier`` is on) the
market-total tilt of the pass rate. Yards come from the same distributions as ``game_sim``
(log-normal per reception, shifted Gamma per carry).

Scoring is not drawn from the points model here: it emerges from the drives. To stay consistent with
the market-anchored game model each game first runs ``CALIBRATION_PILOTS`` quick games and scales the
team's yards per play (bounded, :data:`YARDS_SCALE_BOUNDS`) so its mean points approach
``TeamParams.pred_points``. ``scenario="typical"`` then looks, among up to ``MEDIAN_CANDIDATES`` games played in
light mode (``fast_stats_only``), for one the favourite wins with both scores and every starter close to their
``game_sim`` medians (:func:`typical_bands`), and stops at the first (:func:`_pick_typical`);
``"dynamic"`` the closest to the median score and pace among a few, nothing else asked (:func:`_pick_dynamic`), with the
starting receivers' jet sweeps; ``"alternative"`` an upset; ``"random"`` keeps the first. In all of them only each
team's real rotation plays (``game_sim.rotation_only``).

QB carries are anchored to game_sim: scrambles count against the QB's carry share (game_sim puts
them in the team's carry pool) and every QB carry draws from his own yards-per-carry Gamma.

Field geometry: ``yardline`` is the offense's distance from its own goal line (0-100; 75 = the
opponent's 25) and ``field_x`` the ball on a fixed field (0 = away end zone, 100 = home end zone).
Win probability (``win_prob_away``) is a Stern-type normal model: current margin plus the
possession team's expected points at that spot plus the pre-game expected margin for the time
left, with SD 13.5 x sqrt(fraction of the game left).
"""

from __future__ import annotations

import copy
import hashlib
import math
import re
import secrets
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm

from src.models import game_sim as gs

QUARTER_SECONDS = 900
OT_SECONDS = 600
KICKOFF_YARDLINE = 35            # 2025 kickoff rule: touchbacks to the 35
TOUCHBACK_YARDLINE = 20
XP_PROB = 0.945
XP_YARDLINE, XP_KICK_YARDS = 85, 33      # extra points: snapped at the 15, a 33-yard kick
WP_SD = 13.5
MEDIAN_CANDIDATES = 5000         # seeds the typical scenario tries at most; it stops at the first inside every band
SCORE_BAND = 4.0                 # its bands (:func:`typical_bands`): points of each team from the game_sim median,
YARDS_BAND = 12.0                # yards of each starter (QB passing, RB1 / RB2 rushing, WR1 / WR2 / TE1 receiving)
PASS_TD_BAND = 1.0               # and passing TDs of each QB
TAIL_GAMES = 20                  # no seed inside every band: the most promising games of all get their 4th quarter
TAIL_DRAWS = 300                 # redrawn this many times each (0: never; a 4th quarter costs a quarter of a game)
RB1_PENALTY = 0.10               # added to the typical cost when a team's RB1 is not the back with most of its carries
OUTLIER_SD = 1.5                 # and, for every player and stat (:func:`all_targets`), what exceeds this many game_sim SDs
OUTLIER_PENALTY = 0.30           # from the median, per SD: no third receiver with 75 yards when his median is 20
ALTERNATIVE_CANDIDATES = 150
DYNAMIC_CANDIDATES = 100         # seeds of the dynamic scenario, chosen by score and plays alone
# Typical-game loss (:func:`typical_loss`): every error is z = (x - game_sim median) / game_sim SD.
TYPICAL_SCORE_WEIGHT = 0.15      # RMS z of the two final scores
TYPICAL_PLAYER_WEIGHT = 0.85     # RMS z of the starters' key stats (:func:`starter_targets`)
RECEIVER_ROLES = frozenset({"WR1", "WR2", "TE1"})
RECEIVER_WEIGHT = 2.0            # of their squared z in that mean (receptions and yards); every other starter stat 1
SCORE_SD_FALLBACK = 10.0         # points SD when there is no Monte Carlo run
# game_sim stat -> box field of the starters' key stats
KEY_STATS = {"pass_yds": "pass_yds", "pass_tds": "pass_td", "rush_yds": "rush_yds", "reception_yds": "rec_yds",
             "receptions": "rec"}
STAT_SD_FLOOR = {"pass_yds": 15.0, "pass_tds": 0.5, "rush_yds": 8.0, "reception_yds": 8.0, "receptions": 1.0}
ALTERNATIVE_MAX_CANDIDATES = 200   # keep looking for an underdog win up to this many games
SCENARIOS = ("typical", "dynamic", "alternative", "random")
CALIBRATION_PILOTS = 30
YARDS_SCALE_BOUNDS = (0.85, 1.2)
POINTS_ELASTICITY = 2.0          # % points per % yards per play (drives compound)
TEMPO_BOUNDS = (0.7, 1.6)        # runoff scale the pilots may set to hit the game model's plays
PLAYS_ELASTICITY = 0.8           # % fewer plays per % longer runoff
PASS_LOGIT_OFFSET = -0.22        # the situational adjustments add ~+0.2 on average; keeps the mean on pred_pass_rate
# Inside the 10 the call leans to the run, linearly from 0 at the 10 to this logit at the 1: without it the
# engine scored 65% of its offensive TDs through the air vs game_sim's 60% (2026 weeks 5 / 9 / 12, 92
# team-games x 40 games), i.e. 8% more passing TDs than the Monte Carlo with the same points.
RED_ZONE_RUN_TILT = -0.6
LIVE_SECONDS = {"rush": 5, "pass_complete": 6, "pass_incomplete": 5, "sack": 6, "interception": 6, "punt": 10,
                "field_goal": 5, "touchdown": 6}
RUNOFF_BASE = 38.0               # seconds between snaps when the clock runs, scaled by the team's tempo
LEAGUE_PLAYS = 61.0
OUT_OF_BOUNDS = 0.22             # completions / runs that stop the clock
DIRECTIONS = ("left", "middle", "right")
DIRECTION_P = (0.37, 0.26, 0.37)
RUSH_DIRECTION_P = (0.33, 0.34, 0.33)
INT_RETURN_TD = 0.03
# Penalties. ``PENALTY_TARGETS``: accepted fouls per game, both teams, in 2024-26 play-by-play (nflverse
# ``penalty_type``), with the scrimmage fouls scaled x1.12 so the total is the league's 6.2-6.8 per team (the
# engine has no fouls on kick returns). ``PENALTY_RATES``: chance per snap that the foul is called, i.e. the
# target / snaps, raised for the fouls the other team declines (:meth:`_Game._live_penalty`); fitted on 12 games
# of 2026 week 15 x 60 simulations.
PENALTY_TARGETS = {"False start": 2.80, "Delay of game": 0.75, "Offside": 0.65, "Neutral zone infraction": 0.38,
                   "Encroachment": 0.15, "Offensive holding": 2.75, "Illegal formation": 0.70,
                   "Offensive pass interference": 0.29, "Defensive pass interference": 1.19, "Defensive holding": 0.72,
                   "Illegal contact": 0.31, "Unnecessary roughness": 0.75, "Roughing the passer": 0.40, "Face mask": 0.37}
PRE_SNAP_FOULS = {"False start": -5, "Delay of game": -5, "Offside": 5, "Neutral zone infraction": 5, "Encroachment": 5}
OFFENSIVE_FOULS = {"Offensive holding": 10, "Illegal formation": 5, "Offensive pass interference": 10}   # replay the down
DEFENSIVE_FOULS = {"Defensive holding": 5, "Illegal contact": 5}                          # 5 yards, automatic first down
PERSONAL_FOULS = ("Unnecessary roughness", "Roughing the passer", "Face mask")            # 15 yards after the play
PASS_FOULS = ("Offensive pass interference", "Defensive pass interference", "Defensive holding", "Illegal contact",
              "Roughing the passer")
OFFENSE_ROUGHNESS = 0.25                          # share of the unnecessary roughness called on the offense
DPI_YARDS_GAMMA = (2.1, 7.3)                      # spot of the foul: median 14, 10th-90th percentile 4-30
PENALTY_RATES = {"False start": 0.0195, "Delay of game": 0.0048, "Offside": 0.0046, "Neutral zone infraction": 0.0026,
                 "Encroachment": 0.0011, "Offensive holding": 0.0265, "Illegal formation": 0.0065,
                 "Offensive pass interference": 0.0052, "Defensive pass interference": 0.0510, "Defensive holding": 0.0185,
                 "Illegal contact": 0.0083, "Unnecessary roughness": 0.0084, "Roughing the passer": 0.0062,
                 "Face mask": 0.0041}
TEAM_CITIES = {
    "ARI": "Arizona", "ATL": "Atlanta", "BAL": "Baltimore", "BUF": "Buffalo", "CAR": "Carolina", "CHI": "Chicago",
    "CIN": "Cincinnati", "CLE": "Cleveland", "DAL": "Dallas", "DEN": "Denver", "DET": "Detroit", "GB": "Green Bay",
    "HOU": "Houston", "IND": "Indianapolis", "JAX": "Jacksonville", "KC": "Kansas City", "LAC": "LA Chargers",
    "LA": "LA Rams", "LAR": "LA Rams", "LV": "Las Vegas", "MIA": "Miami", "MIN": "Minnesota", "NE": "New England",
    "NO": "New Orleans", "NYG": "NY Giants", "NYJ": "NY Jets", "PHI": "Philadelphia", "PIT": "Pittsburgh",
    "SF": "San Francisco", "SEA": "Seattle", "TB": "Tampa Bay", "TEN": "Tennessee", "WAS": "Washington"}
QUARTER_LABELS = {1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4", 5: "OT"}
BOX_FIELDS = ("cmp", "att", "pass_yds", "pass_td", "int", "car", "rush_yds", "rush_td", "rec", "tgt", "rec_yds", "rec_td")
BOX_INDEX = {k: i for i, k in enumerate(BOX_FIELDS)}


# ======================================================================================
# Inputs
# ======================================================================================
@dataclass
class SnapInputs:
    """One game's inputs. ``targets``: game_sim medians (``away_points``, ``home_points``, ``away_plays``,
    ``home_plays``) the median scenario aims at; ``yards_scale`` is set by :func:`calibrate`."""
    game_id: str
    away: str
    home: str
    players: pd.DataFrame
    params: dict[str, gs.TeamParams]
    pass_rate: dict[str, float]
    targets: dict[str, float] = field(default_factory=dict)
    yards_scale: dict[str, float] = field(default_factory=dict)
    tempo_scale: dict[str, float] = field(default_factory=dict)
    summary_10k: dict[str, Any] | None = None     # :func:`sim_summary` of the game's Monte Carlo run
    # game_sim medians, SDs, P20 and P80 (given he plays) of the :data:`KEY_STATS`: gsis_id -> stat -> (median, sd, p20, p80);
    # plus ``score_sd`` (away / home points SD). Read by the typical scenario, see :func:`_pick_typical`.
    player_medians: dict[str, dict[str, tuple[float, ...]]] = field(default_factory=dict)
    score_sd: dict[str, float] = field(default_factory=dict)
    availability: bool = False    # game_sim's availability block: uncertain players (play_prob < 1) may sit
    returners: dict[str, list[tuple[str, str]]] = field(default_factory=dict)   # team -> punt returners, see :func:`punt_returners`
    kick_returners: dict[str, list[tuple[str, str]]] = field(default_factory=dict)   # team -> kickoff returners, same
    kickers: dict[str, list[tuple[str, str]]] = field(default_factory=dict)     # team -> place kickers, see :func:`place_kickers`
    formations: dict[str, "FormationBook"] = field(default_factory=dict)        # team -> its real looks, see :func:`team_formations`
    sweeps: bool = False          # dynamic scenario: the two starting receivers get jet sweeps, see :func:`starter_sweeps`


def snap_inputs(prepared: gs.PreparedGame, away: str, home: str, sim: gs.SimResult | None = None,
                spread_line: float | None = None,
                returners: Mapping[str, Sequence[tuple[str, str]]] | None = None,
                kickers: Mapping[str, Sequence[tuple[str, str]]] | None = None,
                formations: Mapping[str, "FormationBook"] | None = None,
                played: Mapping[str, frozenset[str]] | None = None,
                kick_returners: Mapping[str, Sequence[tuple[str, str]]] | None = None,
                official: Mapping[str, Mapping[str, Sequence[tuple[str, str]]]] | None = None) -> SnapInputs:
    """Build :class:`SnapInputs` from ``game_sim.prepare_game`` output (and, for the median scenario's
    targets and the closing summary, the game's ``SimResult``; without it the team params'
    predictions are the targets and there is no summary). ``spread_line`` is the nflverse market
    spread (home margin, positive = home favoured) used for the cover percentage. ``returners``:
    :func:`punt_returners` and ``kick_returners``: :func:`kick_return_men`, only those active in game_sim (or left out
    just as :func:`drop_fillers` filler). ``official``: :func:`official_returners`, the depth chart's, who go first
    even when game_sim does not simulate them (defenders), unless they are inactive. ``kickers``: :func:`place_kickers`.
    ``played``: :func:`season_players`, to leave out the roster filler when game_sim has not done it
    (``drop_fillers`` block off). Of game_sim's active players only the real rotation takes part, in every scenario
    (``game_sim.rotation_only``); the others' volume goes to it.
    ``formations``: :func:`team_formations`; a team without them gets generic looks that change nothing."""
    p = prepared.players
    on = p["active"].astype(bool) | (p["filler"].fillna(False).astype(bool) if "filler" in p else False)
    active, inactive = (set(p.loc[m, "gsis_id"].astype(str)) for m in (on, ~on))

    def fielders(role: str, own: Mapping[str, Sequence[tuple[str, str]]] | None) -> dict[str, list[tuple[str, str]]]:
        chart = {t: [r for r in (official or {}).get(t, {}).get(role, []) if r[0] not in inactive] for t in (away, home)}
        return {t: list(dict.fromkeys([*chart[t], *(tuple(r) for r in (own or {}).get(t, []) if r[0] in active)]))
                for t in (away, home) if chart[t] or t in (own or {})}
    p = gs.rotation_only(p)
    keep = p["active"].astype(bool) & p["team"].isin([away, home])
    cols = ["gsis_id", "player_name", "team", "position", "target_share", "carry_share", "catch_rate", "ypr", "ypc",
            "int_rate", "is_starting_qb"] + (["play_prob"] if "play_prob" in p else [])
    filtered = bool(prepared.adjustments_flags.get("drop_fillers"))
    players = ensure_snap_qbs(drop_fillers(p.loc[keep, cols].reset_index(drop=True), {} if filtered else played or {}), (away, home))
    params = {t: copy.copy(prepared.params[t]) for t in (away, home)}
    rates = {}
    for t, tp in params.items():
        pace = gs.pace_multiplier(tp.market_total) if prepared.adjustments_flags.get("pace_multiplier") else 1.0
        rates[t] = float(np.clip(tp.pred_pass_rate * (1 + gs.PACE_VOLUME_FRACTION * (pace - 1)), 0.05, 0.95))
    if sim is not None and {away, home} <= set(sim.teams):
        targets = {f"{side}_{k}": float(np.median(sim.teams[t][k])) for side, t in (("away", away), ("home", home))
                   for k in ("points", "plays")}
    else:
        targets = {f"{side}_{k}": float(getattr(params[t], f"pred_{k}")) for side, t in (("away", away), ("home", home))
                   for k in ("points", "plays")}
    has_sim = sim is not None and {away, home} <= set(sim.teams)
    summary = sim_summary(sim, away, home, spread_line) if has_sim else None
    medians: dict[str, dict[str, tuple[float, ...]]] = {}
    score_sd: dict[str, float] = {}
    if has_sim:
        score_sd = {side: float(np.std(sim.teams[t]["points"])) for side, t in (("away", away), ("home", home))}
        for pid in players["gsis_id"].astype(str):
            if pid not in sim.stats:
                continue
            medians[pid] = {}
            for stat in KEY_STATS:
                if stat in sim.stats[pid]:
                    x = np.asarray(sim.sample(pid, stat), float)
                    p20, mid, p80 = np.percentile(x, (20, 50, 80))
                    medians[pid][stat] = (float(mid), max(float(np.std(x)), STAT_SD_FLOOR[stat]), float(p20), float(p80))
    return SnapInputs(prepared.game_id, away, home, players, params, rates, targets, summary_10k=summary,
                      availability=bool(prepared.adjustments_flags.get("availability")),
                      player_medians=medians, score_sd=score_sd,
                      returners=fielders("PR", returners), kick_returners=fielders("KR", kick_returners),
                      kickers={t: list(rs) for t, rs in (kickers or {}).items()}, formations=dict(formations or {}))


season_players = gs.season_players       # who has an offensive snap this season, see game_sim


def drop_fillers(players: pd.DataFrame, played: Mapping[str, frozenset[str]]) -> pd.DataFrame:
    """``players`` without the roster filler (:func:`game_sim.drop_fillers`), for when game_sim's block is off."""
    df = gs.drop_fillers(players.assign(active=True), played)
    return players if df["active"].all() else df[df["active"]].drop(columns="active").reset_index(drop=True)


def punt_returners(con: Any, teams: Sequence[str], before: Any) -> dict[str, list[tuple[str, str]]]:
    """Each team's punt returners as (gsis_id, name), the current one first: ordered by their last game with a
    return, then returns in it. See :func:`_specialists`."""
    return _specialists(con, "punt_returns", teams, before)


def kick_return_men(con: Any, teams: Sequence[str], before: Any) -> dict[str, list[tuple[str, str]]]:
    """Each team's kickoff returners, ordered like :func:`punt_returners`."""
    return _specialists(con, "kickoff_returns", teams, before)


def official_returners(con: Any, live: Mapping[str, Mapping[str, Sequence[Mapping[str, str]]]]
                       ) -> dict[str, dict[str, list[tuple[str, str]]]]:
    """``live_injuries.fetch_live_returners``' ``returners`` with gsis ids: team -> {"PR" / "KR": [(gsis_id, name)]}. The
    id comes from ``rosters.espn_id``; without a match it is ``espn:<id>`` (the name is all the replay needs)."""
    have = {r[0] for r in con.execute("SELECT column_name FROM information_schema.columns WHERE table_name = 'rosters'").fetchall()}
    ids = [a["espn_id"] for roles in live.values() for rs in roles.values() for a in rs if a["espn_id"]]
    known = dict(con.execute("""SELECT CAST(espn_id AS VARCHAR), arg_max(gsis_id, season) FROM rosters
                                WHERE gsis_id IS NOT NULL AND list_contains(?, CAST(espn_id AS VARCHAR)) GROUP BY 1""", [ids]).fetchall()
                 ) if ids and {"espn_id", "gsis_id", "season"} <= have else {}
    return {t: {role: [(str(known.get(a["espn_id"], f"espn:{a['espn_id']}")), a["name"]) for a in rs] for role, rs in roles.items()}
            for t, roles in live.items()}


def place_kickers(con: Any, teams: Sequence[str], before: Any) -> dict[str, list[tuple[str, str]]]:
    """Each team's place kickers, ordered like :func:`punt_returners` by the extra points they tried."""
    return _specialists(con, "pat_att", teams, before)


def _specialists(con: Any, column: str, teams: Sequence[str], before: Any) -> dict[str, list[tuple[str, str]]]:
    """team -> [(gsis_id, name)] of the players with a ``player_weekly.{column}``, latest game first. Only games
    before ``before`` (the game's date) from the last 365 days. Empty when the database lacks the column (test
    fixtures, deploy databases exported earlier)."""
    have = {r[0] for r in con.execute("SELECT column_name FROM information_schema.columns "
                                      "WHERE table_name = 'player_weekly'").fetchall()}
    if not {column, "game_date", "team", "player_display_name"} <= have:
        return {}
    rows = con.execute(f"""
        SELECT team, gsis_id, player_display_name FROM player_weekly
        WHERE {column} > 0 AND gsis_id IS NOT NULL AND list_contains(?, team)
          AND CAST(game_date AS DATE) < CAST(? AS DATE) AND CAST(game_date AS DATE) >= CAST(? AS DATE) - 365
        ORDER BY CAST(game_date AS DATE) DESC, {column} DESC, gsis_id""", [list(teams), str(before), str(before)]).fetchall()
    out: dict[str, dict[str, str]] = {}
    for team, pid, name in rows:
        out.setdefault(str(team), {}).setdefault(str(pid), str(name))
    return {t: list(d.items()) for t, d in out.items()}


# How a formation leans on the play. The call: half (FORMATION_WEIGHT) of the league's real gap, in logits, between
# how often that look passes and the average. The target: the real target share of each group in that package over
# its overall share (2023-25 play-by-play), to the same power. Both are re-centred so the team's pass rate in every
# situation and each player's expected targets stay exactly those of game_sim.
FORMATION_WEIGHT = 0.5
SWEEP_MIN_CARRY_SHARE = 0.02     # a WR / TE runs the ball only with more of the team's carries than this in game_sim
# Jet sweeps of the dynamic scenario. 2024-26: a WR1 / WR2 with three or more carries in his last 16 games runs 0.41-0.46
# times a game (1.6% of the team's carries); the others 0.04-0.06.
SWEEP_RUNNER_MIN = 0.005
SWEEP_RUNNER_SHARE = 0.016
SWEEP_OTHER_SHARE = 0.002
TARGET_LIFT = {"RB": (0.93, 1.01, 1.87, 0.0), "TE": (0.84, 1.59, 0.90, 1.10), "WR": (1.06, 0.85, 0.85, 1.02),
               "WR3": (1.13, 0.64, 0.63, 1.70)}               # packages 11, 12, 21, empty; WR3: third receiver and beyond
SITUATION_USE = {"early_down": (0.655, 0.573), "third_short": (0.075, 0.516), "third_long": (0.159, 0.925),
                 "red_zone": (0.111, 0.480)}                  # league: share of the plays, share of passes


def formation_situation(down: int, distance: float, yardline: float) -> str:
    """The situations of ``team_ratings.FORMATION_SITUATIONS``: 3rd / 4th & up to 3, the longer ones, then 1st / 2nd
    down inside the opponent's 20 and elsewhere."""
    if down >= 3:
        return "third_short" if distance <= 3 else "third_long"
    return "red_zone" if yardline >= 80 else "early_down"


class FormationBook:
    """One team's looks by situation: how often each alignment x package is used and how it leans on the call.

    ``rows``: situation -> ``shotgun_rate`` and, per alignment suffix (``sg`` / ``uc``), the package shares
    ``p11_sg`` ... and the league's pass shares ``pass11_sg`` ... (a ``team_formations`` row). Nobody runs from an
    empty backfield here, and there is no empty set under center."""

    LOOKS = [(align, k) for align in ("shotgun", "under_center") for k in range(4) if (align, k) != ("under_center", 3)]

    def __init__(self, rows: Mapping[str, Mapping[str, float]]):
        self.cells: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._cache: dict[tuple[str, float], tuple[list[float], list[float]]] = {}
        for sit, r in rows.items():
            q, lean = [], []
            for align, k in self.LOOKS:
                a, name = ("sg", "uc")[align == "under_center"], ("11", "12", "21", "_empty")[k]
                used = r["shotgun_rate"] if a == "sg" else (1 - r["shotgun_rate"]) / max(1 - r["p_empty_uc"], 1e-9)
                q.append(used * r[f"p{name}_{a}"])
                lean.append(logit(np.clip(r[f"pass{name}_{a}"], 0.02, 0.98)))
            q = np.array(q, float) / sum(q)
            lean = np.array(lean, float)
            self.cells[sit] = q, FORMATION_WEIGHT * (lean - q @ lean)
        self.pass_mix = self._pass_mix()

    def odds(self, sit: str, p_pass: float) -> tuple[list[float], list[float]]:
        """(cumulative share of each look, its pass probability); the shares average exactly to ``p_pass``."""
        key = (sit, round(float(p_pass), 9))
        if key not in self._cache:
            q, lean = self.cells[sit]
            empty = min(q[3], 0.5 * p_pass)                   # all passes: never more than the passes there are
            q = np.where(np.arange(len(q)) == 3, empty, q * (1 - empty) / max(1 - q[3], 1e-9))
            w, rest = np.delete(q, 3) / (1 - empty), (p_pass - empty) / (1 - empty)
            tilt = np.delete(lean, 3)
            lo, hi = -40.0, 40.0
            for _ in range(60):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if w @ expit(mid + tilt) < rest else (lo, mid)
            self._cache[key] = np.cumsum(q).tolist(), np.insert(expit(lo + tilt), 3, 1.0).tolist()
        return self._cache[key]

    def draw(self, sit: str, p_pass: float, u: float) -> tuple[str, int, float]:
        """(alignment, package index in :data:`PACKAGES`, pass probability from that look) for a uniform ``u``."""
        cum, passes = self.odds(sit, p_pass)
        i = next((i for i, c in enumerate(cum) if u < c), 0)
        return (*self.LOOKS[i], passes[i])

    def _pass_mix(self) -> np.ndarray:
        mix = np.zeros(4)
        for sit, (plays, p) in SITUATION_USE.items():
            cum, passes = self.odds(sit, p)
            for (_, k), q, x in zip(self.LOOKS, np.diff([0.0, *cum]), passes):
                mix[k] += plays * q * x
        return mix / mix.sum()

    def target_weights(self, share: np.ndarray, position: Sequence[str]) -> np.ndarray:
        """Target shares by package (receivers x 4): each package leans on its groups, and over the team's passes
        every receiver keeps his ``share``."""
        rank, wr = np.argsort(np.argsort(-share, kind="stable")), 0
        group = []
        for j in np.argsort(rank):
            g = SKILL_GROUP.get(position[j], "WR")
            wr += g == "WR"
            group.append((j, "WR3" if g == "WR" and wr >= 3 else g))
        lift = np.ones((len(share), 4))
        for j, g in group:
            lift[j] = np.power(TARGET_LIFT[g], FORMATION_WEIGHT)
        m = share[:, None] * self.pass_mix * lift
        if not (m.sum(0) > 0).all():                          # only backs left to throw to
            return np.repeat(share[:, None], 4, axis=1)
        for _ in range(25):                                   # both margins: his share of the targets, each package's share
            m *= (share / np.maximum(m.sum(1), 1e-300))[:, None]
            m *= self.pass_mix / m.sum(0)
        return m / m.sum(0)


def team_formations(con: Any, game_id: str, teams: Sequence[str]) -> dict[str, FormationBook]:
    """team -> :class:`FormationBook` from ``team_formations`` (``team_ratings``: only games before this one). ``{}``
    when the table or the game's rows are missing (older databases)."""
    if not con.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'team_formations'").fetchone()[0]:
        return {}
    df = con.execute("SELECT * FROM team_formations WHERE game_id = ? AND list_contains(?, team)", [game_id, list(teams)]).df()
    out = {}
    for team, d in df.groupby("team"):
        rows = {r["situation"]: r for r in d.to_dict("records")}
        if set(rows) >= set(SITUATION_USE):
            out[str(team)] = FormationBook(rows)
    return out


def ensure_snap_qbs(players: pd.DataFrame, teams: Sequence[str]) -> pd.DataFrame:
    """Hard rule for the replay: every team throws with a starting QB. ``game_sim`` already
    guarantees one (``emergency_qb``); as a last line of defence a team without a starter gets
    its most-used active QB, or an injected replacement QB at the slate's average QB rates."""
    df = players.copy()
    for t in teams:
        m = df["team"] == t
        if (m & df["is_starting_qb"].astype(bool)).any():
            continue
        qbs = df[m & (df["position"] == "QB")]
        if len(qbs):
            df.loc[qbs["carry_share"].idxmax(), "is_starting_qb"] = True
            continue
        allq = df[df["position"] == "QB"]
        row = {"gsis_id": f"{gs.EMERGENCY_QB_PREFIX}{t}", "player_name": f"{t} Replacement QB", "team": t,
               "position": "QB", "target_share": 0.0, "carry_share": 0.0,
               "catch_rate": 0.0, "ypr": 0.0, "ypc": float(allq["ypc"].median()) if len(allq) else 4.0,
               "int_rate": float(allq["int_rate"].median()) if len(allq) else 0.023, "is_starting_qb": True}
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    return df


def sim_summary(sim: gs.SimResult, away: str, home: str, spread_line: float | None = None) -> dict[str, Any]:
    """What the full Monte Carlo run says about the game: win % of each side (ties split), the
    favourite's cover % at the market spread and the average score.

    ``spread_line`` follows nflverse (home margin; positive = home favoured). Without a market line
    (or a pick'em) the line is the simulated mean margin rounded to the half point and
    ``spread_source`` is ``"model"``; covering means winning by more than the line (a push does not
    count)."""
    a, h = np.asarray(sim.teams[away]["points"], float), np.asarray(sim.teams[home]["points"], float)
    margin_home = h - a
    source = "market"
    line = float(spread_line) if spread_line is not None and np.isfinite(spread_line) else float("nan")
    if not np.isfinite(line) or line == 0:
        line, source = round(2 * float(margin_home.mean())) / 2, "model"
    fav = home if line > 0 or (line == 0 and margin_home.mean() >= 0) else away
    fav_margin = margin_home if fav == home else -margin_home
    tie = float((a == h).mean())
    return {"n_trials": int(sim.n_trials),
            "away_win_pct": 100 * (float((a > h).mean()) + tie / 2), "home_win_pct": 100 * (float((h > a).mean()) + tie / 2),
            "favorite": fav, "spread": abs(line), "spread_label": f"{fav} -{abs(line):g}" if line else "PK",
            "spread_source": source, "cover_pct": 100 * float((fav_margin > abs(line)).mean()),
            "avg_away_score": float(a.mean()), "avg_home_score": float(h.mean())}


def _norm_name(name: Any) -> str:
    """'Amon-Ra St. Brown' -> 'amonrastbrown' (accents, punctuation and case ignored)."""
    s = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode()
    return "".join(ch for ch in s.lower() if ch.isalnum())


def exclude_players(inp: SnapInputs, excluded: Sequence[str]) -> tuple[SnapInputs, list[str]]:
    """``inp`` without the ``excluded`` players (gsis ids or names), their target / carry share handed
    to the active teammates with game_sim's redistribution (same position group weighted, targets
    skip QBs, carries go to RBs; team totals preserved). An excluded starting QB is replaced by the
    team's next QB in the inputs, at ``gs.BACKUP_QB_EFFICIENCY`` receiving efficiency.

    Entries that match no player in the inputs are kept as given in the returned display list: they
    are already absent (e.g. made inactive upstream by ``game_sim``'s depth spec). Returns the new
    inputs (``inp`` is not modified) and the display names of everyone excluded."""
    if not excluded:
        return inp, []
    gone = {str(e) for e in excluded} | {_norm_name(e) for e in excluded}
    for role in ("returners", "kick_returners"):
        now = getattr(inp, role)
        left = {t: [r for r in rs if r[0] not in gone and _norm_name(r[1]) not in gone] for t, rs in now.items()}
        if left != now:
            inp = replace(inp, **{role: left})
    df = inp.players.copy()
    by_id = {str(x): i for i, x in zip(df.index, df["gsis_id"])}
    by_name = {_norm_name(n): i for i, n in zip(df.index, df["player_name"])}
    hit, shown = [], []
    for e in excluded:
        i = by_id.get(str(e), by_name.get(_norm_name(e)))
        if i is None:
            shown.append(str(e))
        elif i not in hit:
            hit.append(i)
            shown.append(str(df.at[i, "player_name"]))
    if not hit:
        return inp, shown
    df["active"] = True
    df.loc[hit, "active"] = False
    for i in hit:
        team, pos = df.at[i, "team"], df.at[i, "position"]
        vac = {c: float(df.at[i, c]) for c in ("target_share", "carry_share")}
        df.loc[i, ["target_share", "carry_share"]] = 0.0
        gs._redistribute(df, team, vac, "RB" if pos == "FB" else pos)
        if bool(df.at[i, "is_starting_qb"]):
            df.at[i, "is_starting_qb"] = False
            qbs = df[(df["team"] == team) & df["active"] & (df["position"] == "QB")]
            if len(qbs):
                new = qbs["carry_share"].idxmax()
                df.at[new, "is_starting_qb"] = True
                m = (df["team"] == team) & df["active"]
                df.loc[m, "catch_rate"] = np.clip(df.loc[m, "catch_rate"] * gs.BACKUP_QB_EFFICIENCY ** gs.YPA_CATCH_EXPONENT, 0.3, 0.95)
                df.loc[m, "ypr"] = np.clip(df.loc[m, "ypr"] * gs.BACKUP_QB_EFFICIENCY ** (1 - gs.YPA_CATCH_EXPONENT), 3.0, 25.0)
    players = df[df["active"]].drop(columns="active").reset_index(drop=True)
    return replace(inp, players=players, yards_scale=dict(inp.yards_scale), tempo_scale=dict(inp.tempo_scale)), shown


NOT_A_GAMBLE = ("punt", "field_goal", "kneel", "spike")
_CLOCK_PLAY = re.compile(r"\b[Kk]neel|\bspike")             # "spike" in lower case only: Spikes is also a surname


def goes_for_it(down: int, call: str | None, description: str | None = "") -> bool:
    """A real 4th-down attempt (run, pass or sack): not a kick, nor a kneel or spike, which only manage the clock."""
    return down == 4 and call not in NOT_A_GAMBLE and not _CLOCK_PLAY.search(description or "")


# Personnel packages as (RB, TE) of the five skill players. PACKAGE_P and UNDER_CENTER_P are only for teams without
# real rates (:func:`team_formations`): rough NFL usage that dresses the replay and never changes a result.
PACKAGES = ((1, 1), (1, 2), (2, 1), (0, 1))
PACKAGE_P = {"pass": (0.68, 0.18, 0.05, 0.09), "rush": (0.52, 0.31, 0.17, 0.0), "short": (0.22, 0.50, 0.28, 0.0),
             "long": (0.80, 0.08, 0.02, 0.10)}
UNDER_CENTER_P = 0.45                                       # early-down runs that are neither short nor at the goal line
SKILL_GROUP = {"RB": "RB", "FB": "RB", "HB": "RB", "TE": "TE"}      # any other position lines up as a WR


def alignment(call: str, down: int, distance: int, yardline: float, u: float) -> str:
    """'shotgun' on passes and on 3rd / 4th & 4+; 'under_center' on short-yardage and goal-line runs and on kneels;
    the other runs split by ``u`` (uniform draw)."""
    if call == "kneel":
        return "under_center"
    if call == "pass" or (down >= 3 and distance >= 4):
        return "shotgun"
    return "under_center" if distance <= 2 or yardline >= 95 or u < UNDER_CENTER_P else "shotgun"


def formation_label(align: str, rb: int, te: int) -> str:
    """'Shotgun · 11 Personnel (3 WR)', 'Shotgun · Empty (4 WR)', 'Under Center · 21 Personnel'."""
    if align == "shotgun":
        return f"Shotgun · {f'{rb}{te} Personnel' if rb else 'Empty'} ({5 - rb - te} WR)"
    return f"Under Center · {rb}{te} Personnel"


@lru_cache(maxsize=4096)
def short_name(name: Any) -> str:
    """'Christian McCaffrey' -> 'McCaffrey'; suffixes (Jr., Sr., II ...) dropped."""
    parts = [x for x in str(name or "").replace(".", ". ").split() if x.strip(".").lower() not in
             {"jr", "sr", "ii", "iii", "iv", "v"}]
    return parts[-1].strip() if parts else "Unknown"


def yard_label(yardline: int, offense: str, defense: str) -> str:
    """'DET 35' (own half), '50', 'NYG 20' (opponent's half)."""
    y = int(round(yardline))
    if y == 50:
        return "50"
    return f"{offense} {y}" if y < 50 else f"{defense} {100 - y}"


def fmt_clock(seconds: float) -> str:
    s = max(int(math.ceil(seconds)), 0)
    return f"{s // 60}:{s % 60:02d}"


def expected_points(yardline: float) -> float:
    """Rough expected points of a first down at the offense's ``yardline`` (own 25 ~ 0.8, opp 25 ~ 4.0)."""
    return 5.6 - 0.064 * (100.0 - float(yardline))


def win_prob_away(margin_away: float, seconds_left: float, possession: str | None, yardline: float,
                  pregame_margin_away: float, final: bool = False) -> float:
    """P(away wins), ties counted half. ``seconds_left`` of regulation (OT: of overtime)."""
    if final:
        return 1.0 if margin_away > 0 else 0.0 if margin_away < 0 else 0.5
    tau = float(np.clip(seconds_left / 3600.0, 0.0, 1.0))
    ep = 0.0 if possession is None else expected_points(yardline) * (1 if possession == "away" else -1)
    mean = margin_away + ep + pregame_margin_away * tau
    sd = WP_SD * math.sqrt(tau) + 0.6
    return float(np.clip(norm.cdf(mean / sd), 0.001, 0.999))


# ======================================================================================
# Engine
# ======================================================================================
def sit_uncertain(roster: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, list[str]]:
    """One game's availability draw, as in game_sim: each player with ``play_prob`` < 1 sits with
    1 - p and his target / carry shares go to his position group (RB and FB together) in proportion,
    or to the whole team when nobody of the group is left. Returns (roster, ids of who sits)."""
    pp = pd.to_numeric(roster["play_prob"], errors="coerce").fillna(1.0).to_numpy(float)
    unsure = np.flatnonzero(pp < 1.0)
    if not len(unsure):
        return roster, []
    sits = [j for j in unsure if pp[j] <= 0 or rng.random() >= pp[j]]     # settled players draw nothing
    if not sits:
        return roster, []
    df = roster.copy()
    group = df["position"].replace({"FB": "RB"})
    out = df.index.isin(sits)
    for c in ("target_share", "carry_share"):
        for g in group[out].unique():
            gone = out & (group == g).to_numpy()
            lost = float(df.loc[gone, c].sum())
            df.loc[gone, c] = 0.0
            keep = ~out & (group == g).to_numpy() & (df[c] > 0).to_numpy()
            if not keep.any():
                keep = ~out & (df[c] > 0).to_numpy()
            if lost > 0 and keep.any():
                df.loc[keep, c] *= 1 + lost / float(df.loc[keep, c].sum())
    return df, [str(x) for x in df.loc[out, "gsis_id"]]


def probable_lineup(inp: SnapInputs) -> SnapInputs:
    """The lineup most likely to play: every uncertain player (``play_prob`` < 1) is settled, in if he is at least
    as likely to play as not, out otherwise. The replay shows one game, and one drawn without a starter who is
    expected to play looks like a mistake; the 10,000-trial run keeps the uncertainty. Same object when nothing
    is uncertain."""
    if not inp.availability or "play_prob" not in inp.players:
        return inp
    pp = pd.to_numeric(inp.players["play_prob"], errors="coerce").fillna(1.0)
    return inp if (pp >= 1).all() else replace(inp, players=inp.players.assign(play_prob=(pp >= 0.5).astype(float)))


def drop_stray_carries(roster: pd.DataFrame) -> pd.DataFrame:
    """Carries for RBs, FBs, QBs and the receivers who really run sweeps (:data:`SWEEP_MIN_CARRY_SHARE`); the crumbs
    of the others go to the backs in proportion. Unchanged when no back has carries."""
    back = roster["position"].isin(["RB", "FB", "HB"]) & (roster["carry_share"] > 0)
    stray = ~roster["position"].isin(["RB", "FB", "HB", "QB"]) & (roster["carry_share"] <= SWEEP_MIN_CARRY_SHARE)
    lost = float(roster.loc[stray, "carry_share"].sum())
    if lost <= 0 or not back.any():
        return roster
    share = roster["carry_share"].astype(float).mask(stray, 0.0)
    return roster.assign(carry_share=share.where(~back, share * (1 + lost / float(share[back].sum()))))


def starter_sweeps(roster: pd.DataFrame, own: pd.Series) -> pd.DataFrame:
    """``roster`` with jet sweeps for the two most targeted WRs: at least :data:`SWEEP_RUNNER_SHARE` of the team's
    carries for one who already runs them (``own``, his game_sim carry share, from :data:`SWEEP_RUNNER_MIN`) and
    :data:`SWEEP_OTHER_SHARE` for the rest. The backs give those carries up. Unchanged without backs."""
    back = roster["position"].isin(["RB", "FB", "HB"]) & (roster["carry_share"] > 0)
    wr = roster[(roster["position"] == "WR") & (roster["target_share"] > 0)].sort_values("target_share", ascending=False, kind="stable").index[:2]
    share, total = roster["carry_share"].astype(float), float(roster["carry_share"].sum())
    least = own[wr].map(lambda x: SWEEP_RUNNER_SHARE if x >= SWEEP_RUNNER_MIN else SWEEP_OTHER_SHARE) * total
    more = np.maximum(np.maximum(own[wr], least) - share[wr], 0.0)
    pool = float(share[back].sum())
    if not back.any() or more.sum() >= pool:
        return roster
    share[wr] += more
    return roster.assign(carry_share=share.where(~back, share * (1 - float(more.sum()) / pool)))


def _cdf(p: Any) -> list[float]:
    """Cumulative shares of ``p`` for :func:`_draw`; empty when nobody has any."""
    c = np.cumsum(np.asarray(p, float))
    return (c / c[-1]).tolist() if len(c) and c[-1] > 0 else []


def _draw(rng: np.random.Generator, cdf: Sequence[float]) -> int:
    """``rng.choice(len(p), p=p)`` from the :func:`_cdf` of ``p``: same draw, same index, much faster."""
    return bisect_right(cdf, rng.random())


DIRECTION_CDF, RUSH_DIRECTION_CDF = _cdf(DIRECTION_P), _cdf(RUSH_DIRECTION_P)


class _Team:
    def __init__(self, inp: SnapInputs, team: str, rng: np.random.Generator):
        self.team = team
        p = inp.params[team]
        self.p = p
        mine = inp.players[inp.players["team"] == team].reset_index(drop=True)
        roster = drop_stray_carries(mine)
        if inp.sweeps:
            roster = starter_sweeps(roster, mine["carry_share"].astype(float))
        self._skill: dict[str, list[str]] | None = None
        self.sitting: list[str] = []
        if inp.availability and "play_prob" in roster:
            roster, self.sitting = sit_uncertain(roster, rng)
        self.roster = roster
        qb = roster[roster["is_starting_qb"].astype(bool)]
        self.qb = qb.iloc[0].to_dict() if len(qb) else None
        scale = float(inp.yards_scale.get(team, 1.0))
        self.recv = roster[(roster["target_share"] > 0) & (roster["position"] != "QB")].reset_index(drop=True)
        self.rush = roster[roster["carry_share"] > 0].reset_index(drop=True)
        tw = self.recv["target_share"].to_numpy(float)
        cw = self.rush["carry_share"].to_numpy(float)
        self.tw = tw / tw.sum() if tw.sum() > 0 else tw
        self.cw = cw / cw.sum() if cw.sum() > 0 else cw
        self.ypr = self.recv["ypr"].to_numpy(float) * scale
        self.sig = np.array([gs.LOGNORMAL_SIGMA_REC.get(x, 0.8) for x in self.recv["position"]])
        ypc = self.rush["ypc"].to_numpy(float) * scale
        sd = np.array([gs.RUSH_SD.get(x, 6.0) for x in self.rush["position"]])
        self.rush_shape = (ypc + gs.RUSH_SHIFT) ** 2 / sd ** 2
        self.rush_scale = sd ** 2 / (ypc + gs.RUSH_SHIFT)
        self.pass_rate = inp.pass_rate[team]
        self.pass_logit = float(logit(self.pass_rate))
        self._anchor_qb_carries(p)
        self.runoff = RUNOFF_BASE * LEAGUE_PLAYS / max(float(p.pred_plays), 40.0) * float(inp.tempo_scale.get(team, 1.0))
        self.int_rate = float(self.qb["int_rate"]) if self.qb else float(p.int_rate)
        self.book = inp.formations.get(team)
        self.tw_look = self.book.target_weights(self.tw, self.recv["position"].tolist()) if self.book and self.tw.sum() > 0 else None
        self.recv_rows = self.recv.to_dict("records")
        self.rush_rows = self.rush.to_dict("records")
        self.tw_cdf, self.dw_cdf, self.no_qb_cdf = _cdf(self.tw), _cdf(self.dw), _cdf(self.cw_no_qb)
        self.look_cdf = None if self.tw_look is None else [_cdf(self.tw_look[:, k]) for k in range(len(PACKAGES))]

    def skill(self) -> dict[str, list[str]]:
        """gsis ids of the active RB / TE / WR: backs by carry share (RB1 first), the others by target share."""
        if self._skill is None:
            r = self.roster[(self.roster["position"] != "QB") & ~self.roster["gsis_id"].astype(str).isin(self.sitting)]
            back = r["position"].map(SKILL_GROUP).eq("RB")
            r = r.assign(use=r["carry_share"].where(back, r["target_share"])).sort_values("use", ascending=False, kind="stable")
            self._skill = {"RB": [], "TE": [], "WR": []}
            for pid, pos in zip(r["gsis_id"].astype(str), r["position"]):
                self._skill[SKILL_GROUP.get(pos, "WR")].append(pid)
        return self._skill

    def package(self, k: int) -> int:
        """Package ``k`` of :data:`PACKAGES` with the men there are: two backs need two active RBs / FBs, otherwise it
        is 12 personnel, or 11 without a second tight end. A receiver never lines up as a back."""
        have = self.skill()
        if k == 2 and len(have["RB"]) < 2:
            return 1 if len(have["TE"]) >= 2 else 0
        return k

    def _anchor_qb_carries(self, p: gs.TeamParams) -> None:
        """Split the starting QB's carry share between scrambles and designed runs as game_sim does.

        In game_sim scrambles join the team's carries (plays - dropbacks + scrambles) and *all* carries
        are split by carry share, so the QB's expected carries are ``c x (designed + scrambles)``. Here a
        scramble is a play of its own, so with ``f`` = the expected scramble fraction of the team's
        carries: when ``c >= f`` every scramble is the QB's and he keeps ``(c - f) / (1 - f)`` of the
        designed runs; when ``c < f`` he gets no designed run and keeps a scramble with ``c / f`` (the
        rest become a designed run by a non-QB). Either way his carries match game_sim's, and each
        carry's yards come from his own shifted Gamma (ypc, ``RUSH_SD["QB"]``)."""
        self.dw, self.cw_no_qb = self.cw, self.cw
        self.qb_rush_j: int | None = None
        self.scramble_keep = 0.0
        if self.qb is None or not len(self.rush):
            return
        hit = np.flatnonzero(self.rush["gsis_id"].astype(str).to_numpy() == str(self.qb["gsis_id"]))
        others = self.cw.copy()
        if len(hit):
            self.qb_rush_j = int(hit[0])
            others[self.qb_rush_j] = 0.0
        self.cw_no_qb = others / others.sum() if others.sum() > 0 else others
        if self.qb_rush_j is None:
            return
        c = float(self.cw[self.qb_rush_j])
        pr = float(self.pass_rate)
        scr = pr * (1 - float(p.sack_rate)) * float(p.scramble_rate)
        f = scr / (scr + (1 - pr)) if scr + (1 - pr) > 0 else 0.0
        if f <= 0:
            return
        self.scramble_keep = float(min(c / f, 1.0))
        q = max(c - f, 0.0) / (1 - f) if f < 1 else 0.0
        if self.cw_no_qb.sum() <= 0:
            q = 1.0
        self.dw = (1 - q) * self.cw_no_qb
        self.dw[self.qb_rush_j] = q


def _copied(x: Any) -> Any:
    """A deep copy of the engine's plain state (dicts, lists and sets of numbers and strings): copy.deepcopy, much faster."""
    if isinstance(x, dict):
        return {k: _copied(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_copied(v) for v in x] if x and isinstance(x[0], (dict, list, set)) else x[:]
    return set(x) if isinstance(x, set) else x


class _Game:
    """One game. ``fast_stats_only`` (or ``record=False``, the same) plays only the numbers, score and box score: no
    play rows, descriptions, clock labels or box snapshots (pilots and typical candidates). Every random draw is the
    same as in the full game, so replaying the seed with ``record=True`` gives exactly those totals. ``teams``: the
    sides from :func:`settled_teams`, to play many games without building them each time; same games either way."""

    def __init__(self, inp: SnapInputs, seed: int | None, record: bool = True, teams: dict[str, _Team] | None = None,
                 fast_stats_only: bool = False, tail_seed: int | None = None):
        self.inp, self.rng, self.record = inp, np.random.default_rng(seed), record and not fast_stats_only
        self.fast = not self.record
        self.tail_seed = tail_seed                         # the 4th quarter on is drawn from this seed instead (:func:`_redraw_tails`)
        self.look = np.random.default_rng(None if seed is None else [abs(int(seed)), 11])   # generic looks, drawn only when the game is recorded
        self.lineup = np.random.default_rng(None if seed is None else [abs(int(seed)), 12])   # real looks: the same draws recorded or not
        self.form: tuple[str, int] | None = None           # the look called on this snap: alignment, index in PACKAGES
        self.side = {"away": inp.away, "home": inp.home}
        self.teams = teams or {s: _Team(inp, t, self.rng) for s, t in self.side.items()}
        self.names = dict(zip(inp.players["gsis_id"], inp.players["player_name"]))
        self.score = {"away": 0, "home": 0}
        self.timeouts = {"away": 3, "home": 3}
        self.team_box = {s: {"td": 0, "xp": 0, "fg": 0, "safety": 0, "def_td": 0, "plays": 0, "punts": 0,
                             "fga": 0, "fg_long": 0, "xpa": 0}
                         for s in self.side}
        self.box: dict[str, dict[str, list[int]]] = {s: {} for s in self.side}
        self.plays: list[dict[str, Any]] = []
        self.pregame_margin = inp.params[inp.away].pred_points - inp.params[inp.home].pred_points
        self.quarter, self.clock = 1, float(QUARTER_SECONDS)
        self.n = 0
        self.over = False
        self.ot_poss: set[str] = set()
        self.two_min_done = set()

    # ---------------------------------------------------------------- helpers
    def _row(self, side: str, pid: str | None) -> list[int] | None:
        if pid is None:
            return None
        return self.box[side].setdefault(pid, [0] * len(BOX_FIELDS))

    def _add(self, side: str, pid: str | None, **kw: int) -> None:
        r = self._row(side, pid)
        if r is None:
            return
        for k, v in kw.items():
            r[BOX_INDEX[k]] += int(v)

    def _seconds_left_regulation(self) -> float:
        if self.quarter >= 5:
            return self.clock
        return self.clock + QUARTER_SECONDS * (4 - self.quarter)

    def _margin(self, side: str) -> int:
        return self.score[side] - self.score[_other(side)]

    def _late(self, quarter: int, seconds: float) -> bool:
        return self.quarter == quarter and self.clock <= seconds

    # ---------------------------------------------------------------- game flow
    def start(self) -> "_Game":
        first = "away" if self.rng.random() < 0.5 else "home"
        self.second_half_receiver = _other(first)
        self.poss, self.yardline = first, KICKOFF_YARDLINE
        self.down, self.distance = 1, 10
        return self

    def play(self, until: int = 99) -> "_Game":
        """Snap after snap until the game ends or quarter ``until`` starts."""
        while not self.over and self.n < 260 and self.quarter < until:
            self._snap()
        return self

    def run(self) -> "_Game":
        return self.start().play()

    def _reseed(self, seed: int) -> None:
        self.rng, self.look, self.lineup = (np.random.default_rng(k) for k in (seed, [seed, 11], [seed, 12]))

    def fork(self, seed: int) -> "_Game":
        """This unrecorded game from here on with the draws of ``seed``; the original does not change."""
        g = copy.copy(self)
        for k in ("score", "timeouts", "team_box", "box", "ot_poss", "two_min_done"):
            setattr(g, k, _copied(getattr(self, k)))
        g._reseed(seed)
        return g

    def _new_possession(self, side: str, yardline: float) -> None:
        """Hand the ball to ``side``. Overtime (2025 rule): both teams get a possession, then the first
        score wins; the game ends at a change of possession once both have had the ball and one leads."""
        if self.quarter == 5:
            if self.ot_poss == {"away", "home"} and self.score["away"] != self.score["home"]:
                self.over = True
                return
            self.ot_poss.add(side)
        self.poss = side
        self.yardline = float(min(max(round(yardline), 1), 99))
        self.down, self.distance = 1, min(10, 100 - int(self.yardline))

    def _scored(self, side: str, defensive: bool = False) -> None:
        """After any score: overtime may end, else the scoring team kicks off."""
        if self.quarter == 5 and self.score["away"] != self.score["home"] and \
                (defensive or self.ot_poss == {"away", "home"}):
            self.over = True
            return
        self._new_possession(_other(side), KICKOFF_YARDLINE)

    def _advance_clock(self, play_type: str, stop: bool) -> None:
        """Live seconds of the play, then the runoff before the next snap unless the clock stops."""
        self.clock -= LIVE_SECONDS.get(play_type, 5)
        if not stop and self.clock > 0:
            off = self.teams[self.poss]
            runoff = off.runoff
            m = self._margin(self.poss)
            hurry = (self.quarter in (2, 4) and self.clock <= 120 and (self.quarter == 2 or m <= 0)) or \
                    (self.quarter == 4 and self.clock <= 300 and m < 0)
            bleed = self.quarter == 4 and m > 0 and self.clock <= 600
            runoff = 12.0 if hurry else runoff * 1.25 if bleed else runoff
            d = _other(self.poss)
            # defense trailing late in a half spends a timeout to stop the clock
            if self.quarter in (2, 4) and self.clock <= 120 and self.timeouts[d] > 0 and \
                    (self.quarter == 2 or self._margin(d) < 0):
                self.timeouts[d] -= 1
                self._last_timeout = d
                runoff = 0.0
            elif hurry and self.timeouts[self.poss] > 0 and self.clock <= 60:
                self.timeouts[self.poss] -= 1
                self._last_timeout = self.poss
                runoff = 0.0
            # two-minute warning stops the clock
            if self.quarter in (2, 4) and self.clock > 120 and self.clock - runoff <= 120 and \
                    self.quarter not in self.two_min_done:
                self.two_min_done.add(self.quarter)
                runoff = self.clock - 120
            self.clock -= runoff

    def _end_of_quarter(self) -> None:
        if self.clock > 0 or self.over:
            return
        if self.quarter in (1, 3):
            self.quarter += 1
            self.clock = float(QUARTER_SECONDS)
            if self.quarter == 4 and self.tail_seed is not None:
                self._reseed(self.tail_seed)
        elif self.quarter == 2:
            self.quarter, self.clock = 3, float(QUARTER_SECONDS)
            self.timeouts = {"away": 3, "home": 3}
            self._new_possession(self.second_half_receiver, KICKOFF_YARDLINE)
        elif self.quarter == 4:
            if self.score["away"] == self.score["home"]:
                self.quarter, self.clock = 5, float(OT_SECONDS)
                self.timeouts = {"away": 2, "home": 2}
                self.ot_poss = set()
                self._new_possession("away" if self.rng.random() < 0.5 else "home", KICKOFF_YARDLINE)
            else:
                self.over = True
        else:
            self.over = True              # overtime expired: regular-season tie

    # ---------------------------------------------------------------- decisions
    def _decide(self) -> str:
        """'pass' | 'rush' | 'punt' | 'field_goal' | 'kneel'."""
        off, m, y = self.poss, self._margin(self.poss), self.yardline
        fg_dist = 117 - y
        opp_to = self.timeouts[_other(off)]
        if self.quarter == 4 and m > 0 and self.clock <= 40 * (5 - self.down) - 35 * opp_to + 2:
            return "kneel"
        if self.quarter == 2 and self.clock <= 25 and y < 50 and m >= 0:
            return "kneel"
        end_of_half = self.quarter in (2, 4, 5) and self.clock <= 20
        if end_of_half and fg_dist <= 58 and (self.quarter == 2 or -3 <= m <= 0 or self.quarter == 5):
            return "field_goal"
        if self.down == 4:
            late_trail = self.quarter >= 4 and self.clock <= 300 and m < 0
            if late_trail and (m < -3 or fg_dist > 57):
                return self._play_call(go=True)
            go = (self.distance <= 1 and 45 <= y <= 97 and self.rng.random() < 0.55) or \
                 (self.distance <= 2 and 60 <= y and self.rng.random() < 0.3)
            if go:
                return self._play_call(go=True)
            if fg_dist <= 56:
                return "field_goal"
            return "punt"
        return self._play_call()

    def _play_call(self, go: bool = False) -> str:
        off = self.teams[self.poss]
        m = self._margin(self.poss)
        z = off.pass_logit + PASS_LOGIT_OFFSET
        z += {1: -0.22, 2: 0.05, 3: 0.0, 4: 0.0}[self.down]
        if self.down >= 3:
            z += 1.3 if self.distance >= 5 else -0.7 if self.distance <= 2 else 0.4
        if self.quarter >= 3 and m <= -9:
            z += 0.6 if m > -17 else 1.0
        if self.quarter >= 4 and m >= 9:
            z -= 0.9
        if (self.quarter == 2 and self.clock <= 120) or (self.quarter >= 4 and self.clock <= 300 and m < 0):
            z += 1.0
        if self.yardline >= 90:
            z += RED_ZONE_RUN_TILT * (self.yardline - 89) / 10
        if self.yardline >= 98:
            z -= 0.5
        p = 1.0 / (1.0 + math.exp(-z))
        if off.book:                                        # the team lines up first; its look leans on the call
            align, k, p = off.book.draw(formation_situation(self.down, self.distance, self.yardline), p, self.lineup.random())
            self.form = align, off.package(k)
        return "pass" if self.rng.random() < p else "rush"

    # ---------------------------------------------------------------- one snap
    def _snap(self) -> None:
        self._last_timeout, self.form = None, None
        pre = {"quarter": QUARTER_LABELS[self.quarter], "clock": "" if self.fast else fmt_clock(self.clock), "down": self.down,
               "distance": self.distance, "yardline": int(self.yardline), "possession": self.poss}
        call = self._decide()
        if call != "kneel" and self._pre_snap_penalty(pre, call):
            return
        off_s = self.poss
        off = self.teams[off_s]
        res: dict[str, Any] = {"primary": None, "secondary": None, "yards": 0, "air": None, "direction": None, "call": call,
                               "type": None, "desc": "", "score": None}
        stop = False
        foul = self._called_foul(call)
        before = self._state() if foul else None
        if call == "punt":
            stop = self._punt(res)
        elif call == "field_goal":
            stop = self._field_goal(res)
        elif call == "kneel":
            qb = off.qb["gsis_id"] if off.qb else None
            res.update(type="rush", primary=qb, yards=-1, direction="middle",
                       desc="" if self.fast else f"{short_name(self.names.get(qb))} kneels for -1 yard")
            self._add(off_s, qb, car=1, rush_yds=-1)
            self._gain(res)
        elif call == "pass":
            stop = self._pass(res)
        else:
            stop = self._rush(res)
        gained_first = res["yards"] >= pre["distance"] and res["type"] in ("rush", "pass_complete", "sack") and \
            res["score"] is None
        ran = res["type"]                                  # what happened on the field, also when it is wiped out
        if foul and self._live_penalty(foul, before, pre, res, gained_first):
            stop = True
        res.update(is_first_down=bool(res.get("penalty_first_down", gained_first)),
                   is_going_for_it=not self.fast and goes_for_it(pre["down"], call, res["desc"]))
        if call in ("pass", "rush") and res["type"] != "penalty":
            self.team_box[off_s]["plays"] += 1
        self.n += 1
        if res["type"] in ("touchdown",) or res.get("score") in ("safety", "def_td"):
            stop = True
        self._advance_clock(ran or "rush", stop)
        self._close_snap(pre, res, off_s)

    def _close_snap(self, pre: dict[str, Any], res: dict[str, Any], off_s: str) -> None:
        """Record the row, end the quarter when the clock is out and set the win probability after it."""
        if self.record and res["score"] in ("td", "def_td"):
            self._record_touchdown(pre, res, off_s)
        elif self.record:
            self._record(pre, res, self.side[off_s], self.side[_other(off_s)], off_s)
        self._end_of_quarter()
        if self.record and self.plays:
            last = self.plays[-1]
            last["final"] = self.over
            last["win_prob_away"] = win_prob_away(self._margin("away"), self._seconds_left_regulation(),
                                                  None if self.over else self.poss, self.yardline,
                                                  self.pregame_margin, final=self.over)

    def _record_touchdown(self, pre: dict[str, Any], res: dict[str, Any], off_s: str) -> None:
        """Two rows: the touchdown (6 points) and the extra point the engine already drew (``extra_point``, one
        more if good). Between them the win probability weighs both outcomes of the kick."""
        side, good = _other(off_s) if res["score"] == "def_td" else off_s, res["pat"]
        rival, box = _other(side), self.team_box[side]
        self.score[side] -= good
        box["xp"] -= good
        box["xpa"] -= 1
        self._record(pre, res, self.side[off_s], self.side[_other(off_s)], off_s)
        m, sign = self._margin("away"), 1 if side == "away" else -1
        wp = [win_prob_away(m + sign * k, max(self._seconds_left_regulation(), 0), None if self.over else self.poss,
                            self.yardline, self.pregame_margin) for k in (1, 0)]
        self.plays[-1].update(final=False, win_prob_away=XP_PROB * wp[0] + (1 - XP_PROB) * wp[1])
        self.score[side] += good
        box["xp"] += good
        box["xpa"] += 1
        name = next((short_name(n) for _, n in self.inp.kickers.get(self.side[side], [])), None)
        self._record({**pre, "clock": fmt_clock(max(self.clock, 0)), "down": None, "distance": None,
                      "yardline": XP_YARDLINE, "possession": side},
                     {"type": "extra_point", "primary": None, "secondary": None, "yards": 0, "air": None, "direction": None,
                      "kick": XP_KICK_YARDS, "score": "xp" if good else None, "pat_good": good, "kicker_name": name,
                      "desc": f"{name or self.side[side]} extra point is {'GOOD' if good else 'NO GOOD'}",
                      "is_first_down": False, "is_going_for_it": False}, self.side[side], self.side[rival], side)

    # ---------------------------------------------------------------- penalties
    def _state(self) -> dict[str, Any]:
        keys = ("score", "team_box", "box", "poss", "yardline", "down", "distance", "ot_poss", "over")
        return {k: _copied(getattr(self, k)) for k in keys}

    def _walk_off(self, yards: int) -> int:
        """Enforceable yards (signed, + = towards the opponent's goal): never more than half the distance."""
        room = 100 - self.yardline if yards > 0 else self.yardline
        return int(math.copysign(min(abs(yards), int(room) // 2), yards))

    def _pre_snap_penalty(self, pre: dict[str, Any], call: str) -> bool:
        """A dead-ball foul before the snap: moves the ball, repeats the down (a defensive one can be worth
        the first down) and takes no time, play or statistic. True when there was one."""
        u, foul = self.rng.random(), None
        for name in PRE_SNAP_FOULS:
            u -= PENALTY_RATES[name]
            if u < 0:
                foul = name
                break
        yards = self._walk_off(PRE_SNAP_FOULS[foul]) if foul else 0
        if not yards:
            return False
        off_s = self.poss
        first = yards >= self.distance
        self.yardline += yards
        if first:
            self.down, self.distance = 1, min(10, 100 - int(self.yardline))
        else:
            self.distance -= yards
        res = {"primary": None, "secondary": None, "yards": 0, "air": None, "direction": None, "score": None,
               "type": "penalty", "desc": "", "intended": call, "call": call, "is_first_down": first,
               "is_going_for_it": goes_for_it(pre["down"], call)}
        self._flag(res, foul, off_s if yards < 0 else _other(off_s), yards,
                   "1st down" if first else f"replay {_ordinal(self.down)} down")
        self.n += 1
        self._close_snap(pre, res, off_s)
        return True

    def _flag(self, res: dict[str, Any], foul: str, side: str, yards: int, then: str) -> None:
        res.update(is_penalty=True, penalty_type=foul, penalty_team=side, penalty_yards=yards,
                   penalty_summary=f"{_yards(abs(yards))}, {then}")
        if self.fast:
            return
        text = f"{foul} on {TEAM_CITIES.get(self.side[side], self.side[side])}"
        res["desc"] = f"{res['desc']}. {text}" if res["desc"] else text

    def _called_foul(self, call: str) -> str | None:
        """The foul committed during a pass / run, if any (none in the last seconds of a quarter: a half cannot
        end on a defensive foul and the engine has no untimed down)."""
        if call not in ("pass", "rush"):
            return None
        u = self.rng.random()
        if self.clock <= 10:
            return None
        for name, rate in PENALTY_RATES.items():
            if name in PRE_SNAP_FOULS or (call == "rush" and name in PASS_FOULS):
                continue
            u -= rate
            if u < 0:
                return name
        return None

    def _live_penalty(self, foul: str, before: dict[str, Any], pre: dict[str, Any], res: dict[str, Any],
                      gained_first: bool) -> bool:
        """Enforce ``foul`` after the play it happened on, unless the other team would decline it (then the
        play stands without a flag). Fouls that wipe the play out restore ``before`` (score, box score,
        ball) and leave a ``penalty`` row that keeps the play in ``nullified`` for the animation."""
        off_s, t = before["poss"], res["type"]
        kept = self.poss == off_s and not self.over and res["score"] is None       # still the offense's ball
        if foul in OFFENSIVE_FOULS:
            if t == "sack" or (not kept and res["score"] != "td") or (kept and self.down == 4) or res["yards"] <= -5:
                return False                                                       # the defense prefers the play
            side, yards, first = off_s, -OFFENSIVE_FOULS[foul], False
        elif foul == "Defensive pass interference":
            if t not in ("pass_incomplete", "interception") or res["secondary"] is None or before["yardline"] >= 99:
                return False
            res["air"] = max(int(round(self.rng.gamma(*DPI_YARDS_GAMMA))), 1)      # flagged where the ball was going
            res["air"] = min(res["air"], int(99 - before["yardline"]))             # in the end zone: ball at the 1
            res["desc"] = f"{short_name(self.names.get(res['primary']))} pass incomplete {_depth(res['air'])} " \
                          f"{res['direction']} intended for {short_name(self.names.get(res['secondary']))}"
            res["type"] = t = "pass_incomplete"
            side, yards, first = _other(off_s), res["air"], True
        elif foul in DEFENSIVE_FOULS or (foul == "Roughing the passer" and t == "pass_incomplete"):
            if t not in ("pass_incomplete", "interception", "sack", "pass_complete", "rush") or res["score"] or \
                    gained_first or (t in ("pass_complete", "rush") and res["yards"] >= 5):
                return False
            side, yards, first = _other(off_s), DEFENSIVE_FOULS.get(foul, 15), True
        else:                                              # personal foul: the play counts, 15 yards on top
            if t not in (("pass_complete",) if foul == "Roughing the passer" else ("pass_complete", "rush")) or not kept:
                return False
            on_offense = foul == "Unnecessary roughness" and self.rng.random() < OFFENSE_ROUGHNESS
            yards = self._walk_off(-15 if on_offense else 15)
            if not yards:
                return False
            self.yardline += yards
            if on_offense and not gained_first:
                self.distance -= yards
            else:
                self.down, self.distance = 1, min(10, 100 - int(self.yardline))
            res["penalty_first_down"] = gained_first or not on_offense
            self._flag(res, foul, off_s if on_offense else _other(off_s), yards,
                       f"{_ordinal(self.down)} down" if on_offense else "automatic 1st down")
            return True
        after = self._state()
        for k, v in before.items():
            setattr(self, k, v)
        if foul != "Defensive pass interference":
            yards = self._walk_off(yards)
        if not yards:
            for k, v in after.items():
                setattr(self, k, v)
            return False
        self.yardline += yards
        if first:
            self.down, self.distance = 1, min(10, 100 - int(self.yardline))
        else:
            self.distance -= yards
        res["nullified"] = {k: res[k] for k in ("type", "yards", "air", "direction", "primary", "secondary")} | \
            {"family": res.get("family")}
        text = res["desc"].split(", TOUCHDOWN")[0].replace(" (turnover on downs)", "")
        res.update(type="penalty", yards=0, score=None, penalty_first_down=first,
                   desc=text if t == "pass_incomplete" else f"{text}, nullified")
        for k in ("primary", "secondary", "air", "direction", "family"):
            res[k] = None
        self._flag(res, foul, side, yards, "automatic 1st down" if first else f"replay {_ordinal(self.down)} down")
        return True

    def _gain(self, res: dict[str, Any]) -> None:
        """Move the ball by ``res['yards']``; handle TD, safety, first downs and turnovers on downs."""
        off_s = self.poss
        y_new = self.yardline + res["yards"]
        if y_new >= 100:
            res["yards"] = int(100 - self.yardline)
            res["family"] = "pass" if res["type"] == "pass_complete" else "rush"
            res["type"] = "touchdown"
            self._touchdown(off_s, res)
            return
        if y_new <= 0:
            res["score"] = "safety"
            self.score[_other(off_s)] += 2
            self.team_box[_other(off_s)]["safety"] += 1
            res["desc"] += ", SAFETY"
            if self.quarter == 5:
                self.over = True
                return
            self._new_possession(_other(off_s), 40)   # free kick from the 20
            return
        self.yardline = y_new
        if res["yards"] >= self.distance:
            self.down, self.distance = 1, min(10, 100 - int(self.yardline))
        elif self.down == 4:
            res["desc"] += " (turnover on downs)"
            self._new_possession(_other(off_s), 100 - self.yardline)
        else:
            self.down += 1
            self.distance -= res["yards"]

    def _touchdown(self, side: str, res: dict[str, Any], defensive: bool = False) -> None:
        self.score[side] += 6
        self.team_box[side]["def_td" if defensive else "td"] += 1
        self.team_box[side]["xpa"] += 1
        res["pat"] = bool(self.rng.random() < XP_PROB)     # drawn here, shown as its own row (:meth:`_record_touchdown`)
        if res["pat"]:
            self.score[side] += 1
            self.team_box[side]["xp"] += 1
        res["desc"] += ", TOUCHDOWN"
        res["score"] = "def_td" if defensive else "td"
        self._scored(side, defensive)

    def _pass(self, res: dict[str, Any]) -> bool:
        off_s = self.poss
        off = self.teams[off_s]
        p = off.p
        qb = off.qb["gsis_id"] if off.qb else None
        qn = short_name(self.names.get(qb))
        rng = self.rng
        if rng.random() < p.sack_rate:
            yds = -int(round(rng.gamma(2.6, 2.7)))
            res.update(type="sack", primary=qb, yards=yds, desc="" if self.fast else f"{qn} sacked for {yds} yards")
            self._gain(res)
            return False
        if rng.random() < p.scramble_rate:
            if off.no_qb_cdf and (off.qb_rush_j is None or rng.random() >= off.scramble_keep):
                return self._rush(res, no_qb=True)          # in game_sim this carry is a teammate's
            j = off.qb_rush_j
            yds = int(round(rng.gamma(off.rush_shape[j], off.rush_scale[j]) - gs.RUSH_SHIFT if j is not None
                            else rng.gamma(1.4, 5.0) - 1))              # no rusher at all on the roster
            d = DIRECTIONS[_draw(rng, DIRECTION_CDF)]
            res.update(type="rush", primary=qb, yards=yds, direction=d,
                       desc="" if self.fast else f"{qn} scrambles {_dir_text(d)} for {_yards(yds)}")
            credit = min(yds, int(100 - self.yardline))
            self._add(off_s, qb, car=1, rush_yds=credit)
            self._gain(res)
            if res["type"] == "touchdown":
                self._add(off_s, qb, rush_td=1)
                res["desc"] = res["desc"].replace(f"for {_yards(yds)}", f"for {_yards(credit)}")
            return self.rng.random() < OUT_OF_BOUNDS
        d = DIRECTIONS[_draw(rng, DIRECTION_CDF)]
        self._add(off_s, qb, att=1)
        if not off.recv_rows or rng.random() > p.target_rate:
            res.update(type="pass_incomplete", primary=qb, direction=d, air=int(rng.integers(5, 25)),
                       desc="" if self.fast else f"{qn} pass incomplete, thrown away")
            return self._incomplete(res)
        j = _draw(rng, off.tw_cdf if self.form is None or off.look_cdf is None else off.look_cdf[self.form[1]])
        r = off.recv_rows[j]
        rid, rn = str(r["gsis_id"]), short_name(r["player_name"])
        self._add(off_s, rid, tgt=1)
        if rng.random() < off.int_rate:
            air = int(round(rng.gamma(2.5, 5.5)))
            res.update(type="interception", primary=qb, secondary=rid, direction=d, air=air,
                       desc="" if self.fast else f"{qn} pass {_depth(air)} {d} intended for {rn} INTERCEPTED")
            self._add(off_s, qb, int=1)
            spot = self.yardline + air
            if spot >= 100:
                self._new_possession(_other(off_s), TOUCHBACK_YARDLINE)
                res["desc"] += ", touchback"
                return True
            if rng.random() < INT_RETURN_TD:
                res["desc"] += ", returned for a"
                self._touchdown(_other(off_s), res, defensive=True)
                return True
            ret = int(round(rng.gamma(1.5, 6.0)))
            self._new_possession(_other(off_s), 100 - spot + ret)
            return True
        if rng.random() >= float(r["catch_rate"]):
            air = int(round(max(rng.lognormal(np.log(10.0), 0.6), 1)))
            res.update(type="pass_incomplete", primary=qb, secondary=rid, direction=d, air=air,
                       desc="" if self.fast else f"{qn} pass incomplete {_depth(air)} {d} intended for {rn}")
            return self._incomplete(res)
        sig = off.sig[j]
        yds = int(round(rng.lognormal(math.log(off.ypr[j]) - sig ** 2 / 2, sig)))
        yds = max(yds, -3)
        air = int(round(yds * rng.uniform(0.35, 0.85))) if yds > 0 else int(rng.integers(-3, 2))
        res.update(type="pass_complete", primary=qb, secondary=rid, direction=d, air=air,
                   desc="" if self.fast else f"{qn} pass {_depth(air)} {d} to {rn} for {_yards(yds)}")
        to_goal = int(100 - self.yardline)
        yds_credit = min(yds, to_goal)
        self._add(off_s, qb, cmp=1, pass_yds=yds_credit)
        self._add(off_s, rid, rec=1, rec_yds=yds_credit)
        res["yards"] = yds
        self._gain(res)
        if res["type"] == "touchdown":
            self._add(off_s, qb, pass_td=1)
            self._add(off_s, rid, rec_td=1)
            res["desc"] = res["desc"].replace(f"for {_yards(yds)}", f"for {_yards(yds_credit)}")
            res["air"] = min(air, yds_credit)              # the catch happens inside the field of play
        return self.rng.random() < OUT_OF_BOUNDS

    def _incomplete(self, res: dict[str, Any]) -> bool:
        if self.down == 4:
            res["desc"] += " (turnover on downs)"
            self._new_possession(_other(self.poss), 100 - self.yardline)
        else:
            self.down += 1
        return True

    def _rush(self, res: dict[str, Any], no_qb: bool = False) -> bool:
        """A run. ``no_qb``: a scramble game_sim gives to a teammate (drawn by carry share without the QB)."""
        off_s = self.poss
        off = self.teams[off_s]
        rng = self.rng
        if not (off.no_qb_cdf if no_qb else off.dw_cdf):
            return self._pass(res)
        j = _draw(rng, off.no_qb_cdf if no_qb else off.dw_cdf)
        r = off.rush_rows[j]
        pid = str(r["gsis_id"])
        yds = int(round(rng.gamma(off.rush_shape[j], off.rush_scale[j]) - gs.RUSH_SHIFT))
        d = DIRECTIONS[_draw(rng, RUSH_DIRECTION_CDF)]
        res.update(type="rush", primary=pid, yards=yds, direction=d,
                   desc="" if self.fast else f"{short_name(r['player_name'])} runs {_dir_text(d)} for {_yards(yds)}")
        to_goal = int(100 - self.yardline)
        credit = min(yds, to_goal)
        self._add(off_s, pid, car=1, rush_yds=credit)
        self._gain(res)
        if res["type"] == "touchdown":
            self._add(off_s, pid, rush_td=1)
            res["desc"] = res["desc"].replace(f"for {_yards(yds)}", f"for {_yards(credit)}")
        return self.rng.random() < OUT_OF_BOUNDS * 0.5

    def _punt(self, res: dict[str, Any]) -> bool:
        off_s = self.poss
        rng = self.rng
        gross = int(round(rng.normal(46, 7)))
        res.update(type="punt", yards=0, kick=gross, desc="" if self.fast else f"{self.side[off_s]} punts {gross} yards")
        self.team_box[off_s]["punts"] += 1
        landing = self.yardline + gross
        rec = _other(off_s)
        # who fields it (display only: no draw, no statistic); without return data the replay just says "Returner"
        pid, name = next((r for r in self.inp.returners.get(self.side[rec], []) if r[0] not in self.teams[rec].sitting),
                         (None, None))
        res.update(punt_yards=gross, return_yards=0, returner=pid, returner_name=short_name(name) if name else "Returner",
                   punt_result="touchback" if landing >= 100 else "fair_catch")
        if landing >= 100:
            res["desc"] += ", touchback"
            self._new_possession(_other(off_s), TOUCHBACK_YARDLINE)
        else:
            ret = int(round(max(rng.normal(7, 6), 0))) if rng.random() < 0.55 else 0
            ret = min(ret, int(landing) - 1)                # never past the kicking team's 1
            res.update(return_yards=ret, punt_result="return" if ret else "fair_catch")
            res["desc"] += f", returned {ret} yards" if ret else ", fair catch"
            self._new_possession(_other(off_s), 100 - landing + ret)
        return True

    def _field_goal(self, res: dict[str, Any]) -> bool:
        off_s = self.poss
        dist = int(117 - self.yardline)
        p_make = 1.0 / (1.0 + math.exp((dist - 56) / 5.5))
        res.update(type="field_goal", yards=0, kick=dist)
        self.team_box[off_s]["fga"] += 1
        if self.rng.random() < p_make:
            self.score[off_s] += 3
            self.team_box[off_s]["fg"] += 1
            self.team_box[off_s]["fg_long"] = max(self.team_box[off_s]["fg_long"], dist)
            res.update(desc="" if self.fast else f"{self.side[off_s]} {dist}-yard field goal is GOOD", score="fg")
            self._scored(off_s)
        else:
            res["desc"] = "" if self.fast else f"{self.side[off_s]} {dist}-yard field goal is NO GOOD"
            self._new_possession(_other(off_s), max(100 - (self.yardline - 7), TOUCHBACK_YARDLINE))
        return True

    # ---------------------------------------------------------------- formation
    def _formation(self, pre: dict[str, Any], res: dict[str, Any], off_s: str) -> dict[str, Any]:
        """Who lines up for a pass, run or kneel and how: ``alignment``, ``personnel`` ('11' = 1 RB, 1 TE),
        ``formation_players`` (the five skill players) and ``formation_label``. The look is the one drawn from the
        team's real rates before the call (:meth:`_play_call`), or a generic one without them; it is filled with
        the team's most used active players, and whoever the play goes to is always on the field. None on kicks."""
        call = res.get("call")
        if call not in ("pass", "rush", "kneel"):
            return dict.fromkeys(("formation_label", "alignment", "personnel", "formation_players"))
        down, dist, y = pre["down"], pre["distance"], pre["yardline"]
        if self.form:
            align, k = self.form
        else:
            u, v = self.look.random(2)
            align = alignment(call, down, dist, y, u)
            kind = "long" if down >= 3 and dist >= 4 else "short" if call != "pass" and (dist <= 2 or y >= 95) else \
                "pass" if call == "pass" else "rush"
            k = self.teams[off_s].package(min(int(np.searchsorted(np.cumsum(PACKAGE_P[kind]), v, side="right")), len(PACKAGES) - 1))
        rb, te = PACKAGES[k]
        pool = self.teams[off_s].skill()
        seen = res.get("nullified") or res
        ball = {str(x) for x in (seen["primary"], seen["secondary"]) if x}
        star = {g: [x for x in ids if x in ball] for g, ids in pool.items()}
        n = {"RB": max(rb, len(star["RB"]), int(call != "pass")), "TE": max(te, len(star["TE"]))}
        n = {g: min(k, len(pool[g])) for g, k in n.items()}
        n["WR"] = 5 - n["RB"] - n["TE"]
        for g, low in (("TE", len(star["TE"])), ("RB", max(len(star["RB"]), int(call != "pass")))):    # room for a WR the play goes to
            while n["WR"] < len(star["WR"]) and n[g] > low:
                n[g] -= 1
                n["WR"] += 1
        for g in ("TE", "RB"):                             # not enough healthy receivers: more tight ends, then backs
            while n["WR"] > len(pool["WR"]) and n[g] < len(pool[g]):
                n[g] += 1
                n["WR"] -= 1
        men = [x for g in ("RB", "TE", "WR") for x in (star[g] + [i for i in pool[g] if i not in ball])[:n[g]]]
        return {"formation_label": "Victory Formation" if call == "kneel" else formation_label(align, n["RB"], n["TE"]),
                "alignment": align, "personnel": f"{n['RB']}{n['TE']}", "formation_players": men}

    # ---------------------------------------------------------------- output row
    def _record(self, pre: dict[str, Any], res: dict[str, Any], o_team: str, d_team: str, off_s: str) -> None:
        roles = play_roles(res["type"], res.get("family"), res["primary"], res["secondary"])
        name = lambda pid: short_name(self.names.get(pid)) if pid else None  # noqa: E731
        yards = int(res.get("yards") or 0)
        caught = res["type"] == "pass_complete" or (res["type"] == "touchdown" and res.get("family") == "pass")
        yac = yards - int(res["air"] or 0) if caught else None
        start_x = pre["yardline"] if off_s == "away" else 100 - pre["yardline"]
        end_y = pre["yardline"] + int(res.get("yards") or 0)
        end_x = float(np.clip(end_y if off_s == "away" else 100 - end_y, 0, 100))
        wiped = None
        if res.get("nullified"):                           # what the replay animates before the flag
            z = res["nullified"]
            zr = play_roles(z["type"], z["family"], z["primary"], z["secondary"])
            z_end = pre["yardline"] + int(z["yards"] or 0)
            wiped = {"play_type": z["type"], "play_family": z["family"], "yards_gained": int(z["yards"] or 0),
                     "air_yards": z["air"], "pass_direction": z["direction"],
                     "end_x": float(np.clip(z_end if off_s == "away" else 100 - z_end, 0, 100)),
                     **{f"{k}_name": name(v) for k, v in zr.items()}}
        to_go = 100 - pre["yardline"]
        first_down_y = pre["yardline"] + min(pre["distance"] or to_go, to_go)     # no down on an extra point
        self.plays.append({
            "play_id": len(self.plays) + 1, **pre,
            "offense": o_team, "defense": d_team,
            "field_x": float(start_x), "end_x": end_x,
            "first_down_x": float(first_down_y if off_s == "away" else 100 - first_down_y),
            "yard_label": yard_label(pre["yardline"], o_team, d_team),
            "play_type": res["type"], "play_family": res.get("family"),
            "primary_player": res["primary"], "secondary_player": res["secondary"],
            "primary_name": self.names.get(res["primary"]) if res["primary"] else None,
            "secondary_name": self.names.get(res["secondary"]) if res["secondary"] else None,
            "yards_gained": int(res.get("yards") or 0), "air_yards": res["air"], "pass_direction": res["direction"],
            "kick_yards": res.get("kick"), "punt_yards": res.get("punt_yards"), "return_yards": res.get("return_yards"),
            "returner_player": res.get("returner"), "returner_name": res.get("returner_name"),
            "punt_result": res.get("punt_result"), "pat_good": res.get("pat_good"), "kicker_name": res.get("kicker_name"),
            "yac_yards": yac, **self._formation(pre, res, off_s),
            "passer_name": name(roles["passer"]), "receiver_name": name(roles["receiver"]),
            "rusher_name": name(roles["rusher"]),
            "scoring": res["score"], "description": res["desc"],
            "is_first_down": bool(res["is_first_down"]), "is_going_for_it": bool(res["is_going_for_it"]),
            "is_penalty": bool(res.get("is_penalty")), "penalty_type": res.get("penalty_type"),
            "penalty_team": res.get("penalty_team"), "penalty_yards": res.get("penalty_yards"),
            "penalty_summary": res.get("penalty_summary"), "intended": res.get("intended"), "nullified": wiped,
            "away_score": self.score["away"], "home_score": self.score["home"],
            "away_timeouts": self.timeouts["away"], "home_timeouts": self.timeouts["home"],
            "timeout_by": self._last_timeout,
            "box_score": {"away": _copied(self.box["away"]), "home": _copied(self.box["home"]),
                          "team": _copied(self.team_box)},
        })


def play_roles(play_type: str, family: str | None, primary: str | None, secondary: str | None
               ) -> dict[str, str | None]:
    """gsis ids of the passer / receiver (intended receiver on misses) / rusher of a play."""
    is_pass = play_type in ("pass_complete", "pass_incomplete", "interception", "sack") or \
        (play_type == "touchdown" and family == "pass")
    is_rush = play_type == "rush" or (play_type == "touchdown" and family == "rush")
    return {"passer": primary if is_pass else None, "receiver": secondary if is_pass else None,
            "rusher": primary if is_rush else None}


def _other(side: str) -> str:
    return "home" if side == "away" else "away"


def _ordinal(down: int) -> str:
    return ("1st", "2nd", "3rd", "4th")[int(down) - 1]


def _yards(y: int) -> str:
    if y == 0:
        return "no gain"
    return f"{y} yard" if abs(y) == 1 else f"{y} yards"


def _dir_text(d: str) -> str:
    return {"left": "to the left", "middle": "up the middle", "right": "to the right"}[d]


def _depth(air: int) -> str:
    return "deep" if air >= 15 else "short"


# ======================================================================================
# Public API
# ======================================================================================
@dataclass
class SnapGame:
    """One simulated game: ``plays`` (one dict per snap, see :func:`simulate_snap_by_snap`), the final
    ``box_score``, the pre-game win probability and the seed that reproduces it."""
    game_id: str
    away: str
    home: str
    seed: int
    scenario: str
    plays: list[dict[str, Any]]
    box_score: dict[str, Any]
    names: dict[str, str]
    positions: dict[str, str]
    pregame_win_prob_away: float
    targets: dict[str, float]
    yards_scale: dict[str, float]
    tempo_scale: dict[str, float] = field(default_factory=dict)
    note: str = ""
    quarter_scores: dict[str, Any] = field(default_factory=dict)
    win_prob_history: dict[str, Any] = field(default_factory=dict)
    kicking_stats: dict[str, dict[str, int]] = field(default_factory=dict)
    summary_10k: dict[str, Any] | None = None
    excluded: list[str] = field(default_factory=list)   # display names of the players simulated without
    tail_seed: int | None = None                        # typical: seed of the 4th quarter on, when it was redrawn
    kick_returners: dict[str, str] = field(default_factory=dict)   # away / home -> short name of its kickoff returner

    def closing(self) -> dict[str, Any]:
        """Everything the closing broadcast sequence needs, as one dict."""
        return {"quarter_scores": self.quarter_scores, "win_prob_history": self.win_prob_history,
                "kicking_stats": self.kicking_stats, "summary_10k": self.summary_10k,
                "away_score": self.away_score, "home_score": self.home_score}

    def openings(self, away_name: str | None = None, home_name: str | None = None) -> list[dict[str, Any]]:
        return openings(self.plays, away_name or self.away, home_name or self.home, self.kick_returners)

    @property
    def away_score(self) -> int:
        return int(self.plays[-1]["away_score"]) if self.plays else 0

    @property
    def home_score(self) -> int:
        return int(self.plays[-1]["home_score"]) if self.plays else 0

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([{k: v for k, v in p.items() if k != "box_score"} for p in self.plays])


QUARTERS = ("Q1", "Q2", "Q3", "Q4", "OT")
KICKOFF_CATCH_YARDLINE = 6       # where the returner fields the opening kickoffs (display only)


def openings(plays: Sequence[Mapping[str, Any]], away: str, home: str,
             returners: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """The animated openings of the replay: coin toss + kickoff before the first snap and the kickoff of the
    second half. Purely descriptive (no play, clock or statistic changes): who receives and where the
    return ends come from the drive the engine actually played.

    ``before_play``: index in ``plays`` of the snap it precedes. The toss winner defers, so he kicks off
    first and receives after half-time. ``kick_x`` / ``catch_x`` / ``start_x`` are field coordinates
    (yards from the away goal line, like ``field_x``). ``returners``: away / home -> who fields the kick
    (``returner``, None when unknown)."""
    nick = {"away": away, "home": home}
    first = {q: next((i for i, p in enumerate(plays) if p["quarter"] == q), None) for q in ("Q1", "Q3")}
    out = []
    for q, i in first.items():
        if i is None:
            continue
        p = plays[i]
        rec, kick = str(p["possession"]), _other(str(p["possession"]))
        man = (returners or {}).get(rec)
        from_goal = lambda side, y: float(y if side == "away" else 100 - y)  # noqa: E731
        op: dict[str, Any] = {
            "before_play": i, "quarter": q, "kind": "coin_toss" if q == "Q1" else "kickoff",
            "kicking": kick, "receiving": rec, "kick_x": from_goal(kick, KICKOFF_YARDLINE),
            "catch_x": from_goal(rec, KICKOFF_CATCH_YARDLINE), "start_x": float(p["field_x"]), "returner": man,
            "kickoff_captions": [f"{nick[kick]} kick off to {nick[rec]}",
                                 f"{man} returns it to {p['yard_label']}" if man else f"{nick[rec]} return it to {p['yard_label']}"]}
        if q == "Q1":
            op.update(winner=kick, coin_captions=["Coin toss", "The coin is in the air",
                                                  f"{nick[kick]} win the toss and defer",
                                                  f"{nick[rec]} will receive"])
        out.append(op)
    return out


def quarter_scores(plays: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Points each side scored in each quarter (Q1-Q4, plus OT when played), from the running score
    after every snap: ``{"quarters": [...], "away": [...], "home": [...]}``; the lists sum to the final."""
    played = [q for q in QUARTERS if any(p["quarter"] == q for p in plays)]
    quarters = [q for q in QUARTERS[:4]] + (["OT"] if "OT" in played else [])
    out = {"quarters": quarters, "away": [], "home": []}
    prev = {"away": 0, "home": 0}
    for q in quarters:
        rows = [p for p in plays if p["quarter"] == q]
        for side in ("away", "home"):
            end = int(rows[-1][f"{side}_score"]) if rows else prev[side]
            out[side].append(end - prev[side])
            prev[side] = end
    return out


def win_prob_history(plays: Sequence[Mapping[str, Any]], pregame_away: float) -> dict[str, Any]:
    """The win probability after every snap (pre-game value first) for both sides, the winner (None
    on a tie) and his pre-game (``start_win_prob``) and lowest (``lowest_win_prob``) probability, plus
    the snap index where each quarter starts (for chart ticks)."""
    away = [float(pregame_away)] + [float(p["win_prob_away"]) for p in plays]
    home = [1.0 - x for x in away]
    final = plays[-1] if plays else {"away_score": 0, "home_score": 0}
    winner = ("away" if final["away_score"] > final["home_score"] else
              "home" if final["home_score"] > final["away_score"] else None)
    series = away if winner in (None, "away") else home
    starts = {}
    for i, p in enumerate(plays):
        starts.setdefault(p["quarter"], i + 1)
    return {"away": away, "home": home, "winner": winner, "start_win_prob": series[0],
            "lowest_win_prob": float(min(series)), "quarter_starts": starts}


def kicking_stats(team_box: Mapping[str, Mapping[str, int]]) -> dict[str, dict[str, int]]:
    """Field goals (made / attempted, longest made) and extra points (made / attempted) per side."""
    return {side: {"fg": int(t.get("fg", 0)), "fga": int(t.get("fga", 0)), "long": int(t.get("fg_long", 0)),
                   "xp": int(t.get("xp", 0)), "xpa": int(t.get("xpa", 0))} for side, t in team_box.items()}


def settled_teams(inp: SnapInputs) -> dict[str, _Team] | None:
    """Both sides ready to share between games of ``inp`` (a game never changes them), or None while somebody is
    in doubt: then who plays is drawn game by game."""
    if inp.availability and "play_prob" in inp.players:
        pp = pd.to_numeric(inp.players["play_prob"], errors="coerce").fillna(1.0)
        if ((pp > 0) & (pp < 1)).any():
            return None
    return {s: _Team(inp, t, np.random.default_rng(0)) for s, t in (("away", inp.away), ("home", inp.home))}


def _summary(g: _Game) -> tuple[int, int, int, int]:
    return g.score["away"], g.score["home"], g.team_box["away"]["plays"], g.team_box["home"]["plays"]


def calibrate(inp: SnapInputs, seed: int = 0, n: int = CALIBRATION_PILOTS, rounds: int = 3) -> dict[str, float]:
    """Per team, the yards-per-play scale (:data:`YARDS_SCALE_BOUNDS`) and the between-snap runoff
    scale (:data:`TEMPO_BOUNDS`) that bring the engine's mean points and scrimmage plays to the game
    model's ``pred_points`` / ``pred_plays``. Stored on ``inp``; returns the yards scales."""
    lo, hi = YARDS_SCALE_BOUNDS
    tlo, thi = TEMPO_BOUNDS
    scale = {inp.away: 1.0, inp.home: 1.0}
    tempo = {inp.away: 1.0, inp.home: 1.0}
    for r in range(rounds):
        inp.yards_scale, inp.tempo_scale = dict(scale), dict(tempo)
        teams = settled_teams(inp)
        out = np.array([_summary(_Game(inp, seed + 10_000 * (r + 1) + i, record=False, teams=teams).run()) for i in range(n)])
        for k, t in enumerate((inp.away, inp.home)):
            want, got = float(inp.params[t].pred_points), max(float(out[:, k].mean()), 3.0)
            scale[t] = float(np.clip(scale[t] * (want / got) ** (1 / POINTS_ELASTICITY), lo, hi))
            want_p, got_p = float(inp.params[t].pred_plays), max(float(out[:, 2 + k].mean()), 20.0)
            tempo[t] = float(np.clip(tempo[t] * (got_p / want_p) ** (1 / PLAYS_ELASTICITY), tlo, thi))
    inp.yards_scale, inp.tempo_scale = scale, tempo
    return scale


def scenario_seed(game_id: str, scenario: str) -> int:
    """Fixed seed of a game's scenario: ``sha256(f"{game_id}_{scenario}")`` (first 15 hex digits)."""
    return int(hashlib.sha256(f"{game_id}_{scenario}".encode()).hexdigest()[:15], 16)


def new_random_seed() -> int:
    return secrets.randbelow(2**62)


def _distance(s: tuple[int, int, int, int], t: Mapping[str, float], mirror: bool = False) -> float:
    """How far a game's (away pts, home pts, away plays, home plays) is from the targets; ``mirror``
    swaps the two teams' target points (the 'opposite' scoreline)."""
    a, h, pa, ph = s
    ta, th = (t.get("home_points", h), t.get("away_points", a)) if mirror else (t.get("away_points", a),
                                                                               t.get("home_points", h))
    return ((a - ta) / 7) ** 2 + ((h - th) / 7) ** 2 + ((pa - t.get("away_plays", pa)) / 8) ** 2 + \
        ((ph - t.get("home_plays", ph)) / 8) ** 2


def underdog(inp: SnapInputs) -> str:
    """'away' / 'home': the side the game model makes the underdog (lower median points, then lower
    predicted points; the away team when even)."""
    t = inp.targets
    a, h = t.get("away_points"), t.get("home_points")
    if a is None or h is None or a == h:
        a, h = inp.params[inp.away].pred_points, inp.params[inp.home].pred_points
    return "away" if a <= h else "home"


def favorite_side(inp: SnapInputs) -> str | None:
    """'away' / 'home': who wins at least half of the Monte Carlo run (ties split; home when even), or None
    without one. Not the market favourite, and not always the opposite of :func:`underdog` (median points)."""
    s = inp.summary_10k
    return None if not s else "home" if s["home_win_pct"] >= 50 else "away"


def starter_targets(inp: SnapInputs) -> list[dict[str, Any]]:
    """The starters whose game_sim medians the typical game aims at, per team: the starting QB (pass
    yards, pass TDs and rush yards, so a pocket QB does not run for 50), RB1 / RB2 (rush yards;
    most carry share) and WR1 / WR2 / TE1 (reception yards and receptions; most target share). Read from the
    current inputs, so after :func:`exclude_players` the next man up takes the role. Only players with a game_sim median (``inp.player_medians``) are listed."""
    out: list[dict[str, Any]] = []
    p = inp.players.assign(gsis_id=inp.players["gsis_id"].astype(str))
    for side, team in (("away", inp.away), ("home", inp.home)):
        r = p[p["team"] == team]
        picks: list[tuple[str, pd.Series, tuple[str, ...]]] = []
        qb = r[r["is_starting_qb"].astype(bool)]
        if len(qb):
            picks.append(("QB", qb.iloc[0], ("pass_yds", "pass_tds", "rush_yds")))
        rec = ("reception_yds", "receptions")
        for pos, n, col, stats in (("RB", 2, "carry_share", ("rush_yds",)), ("WR", 2, "target_share", rec),
                                   ("TE", 1, "target_share", rec)):
            g = r[(r["position"] == pos) & (r[col] > 0)].sort_values(col, ascending=False, kind="stable").head(n)
            picks += [(f"{pos}{k + 1}", row, stats) for k, (_, row) in enumerate(g.iterrows())]
        for role, row, stats in picks:
            med = inp.player_medians.get(row["gsis_id"], {})
            for stat in stats:
                if stat in med:
                    out.append({"side": side, "team": team, "role": role, "gsis_id": row["gsis_id"],
                                "name": row["player_name"], "stat": stat, "median": med[stat][0], "sd": med[stat][1],
                                "low": med[stat][2], "high": med[stat][3]})
    return out


def all_targets(inp: SnapInputs) -> list[dict[str, Any]]:
    """Every stat of every player with a game_sim median, starter or not: passing for the starting QBs, rushing for
    whoever carries, receptions and reception yards for whoever is targeted (backs too)."""
    out = []
    for r in inp.players.itertuples():
        med, qb = inp.player_medians.get(str(r.gsis_id), {}), r.position == "QB"
        use = {"pass_yds": bool(r.is_starting_qb), "pass_tds": bool(r.is_starting_qb), "rush_yds": r.carry_share > 0,
               "reception_yds": not qb and r.target_share > 0, "receptions": not qb and r.target_share > 0}
        out += [{"side": "away" if r.team == inp.away else "home", "gsis_id": str(r.gsis_id), "name": r.player_name, "stat": s,
                 "median": med[s][0], "sd": med[s][1]} for s in KEY_STATS if use[s] and s in med]
    return out


def outlier_excess(g: "_Game", everyone: Sequence[Mapping[str, Any]]) -> float:
    """Sum over ``everyone``'s stats (:func:`all_targets`) of the SDs beyond :data:`OUTLIER_SD` from the median."""
    return sum(max(abs(_starter_value(g, s) - s["median"]) / s["sd"] - OUTLIER_SD, 0.0) for s in everyone
               if s["gsis_id"] not in g.teams[s["side"]].sitting)


def _starter_value(g: "_Game", s: Mapping[str, Any]) -> float:
    """What the player of ``s`` (:func:`starter_targets`, :func:`all_targets`) did in the game ``g`` in that stat."""
    row = g.box[s["side"]].get(s["gsis_id"])
    return row[BOX_INDEX[KEY_STATS[s["stat"]]]] if row else 0


def typical_loss(g: "_Game", inp: SnapInputs, starters: Sequence[Mapping[str, Any]]) -> tuple[float, float, float]:
    """(loss, score error, starters error) of one game: ``TYPICAL_SCORE_WEIGHT`` x the RMS z of the two
    final scores against game_sim's median points plus ``TYPICAL_PLAYER_WEIGHT`` x the root mean square z
    of the starters' key stats (WR1 / WR2 / TE1 count :data:`RECEIVER_WEIGHT`) against their game_sim medians (z = error / game_sim SD; the score term is
    an RMS too: one starter far off costs more than several a little off). A starter who sits in
    this game (availability draw) is left out: game_sim's medians are given that he plays. Without
    starters the loss is the score error."""
    t = inp.targets
    errs = []
    for side in ("away", "home"):
        want = t.get(f"{side}_points", inp.params[inp.away if side == "away" else inp.home].pred_points)
        sd = max(float(inp.score_sd.get(side, SCORE_SD_FALLBACK)), 1.0)
        errs.append((g.score[side] - want) / sd)
    score_err = float(np.sqrt(np.mean(np.square(errs))))
    perr, weight = [], []
    for s in starters:
        if s["gsis_id"] in g.teams[s["side"]].sitting:
            continue
        x = _starter_value(g, s)
        perr.append((x - s["median"]) / s["sd"])
        weight.append(RECEIVER_WEIGHT if s["role"] in RECEIVER_ROLES else 1.0)
    if not perr:
        return score_err, score_err, float("nan")
    player_err = float(np.sqrt(np.average(np.square(perr), weights=weight)))
    return TYPICAL_SCORE_WEIGHT * score_err + TYPICAL_PLAYER_WEIGHT * player_err, score_err, player_err


def lead_backs_lead(g: "_Game") -> bool:
    """Each team's RB1 by carry share has at least as many carries as any other of its backs."""
    car = BOX_FIELDS.index("car")
    for side, team in g.teams.items():
        n = [g.box[side][x][car] if x in g.box[side] else 0 for x in team.skill()["RB"]]
        if n and n[0] < max(n):
            return False
    return True


def typical_penalty(g: "_Game", everyone: Sequence[Mapping[str, Any]] = ()) -> float:
    """What a candidate pays on top of the errors in :func:`typical_cost`: :data:`RB1_PENALTY` unless
    :func:`lead_backs_lead`, and :data:`OUTLIER_PENALTY` x :func:`outlier_excess` of ``everyone``, so no bench player
    has the game of his life either."""
    return RB1_PENALTY * (not lead_backs_lead(g)) + OUTLIER_PENALTY * outlier_excess(g, everyone)


def typical_bands(inp: SnapInputs, starters: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """What the typical game has to match, each with its ``median`` and ``band``: the two final scores
    (:data:`SCORE_BAND`), and the ``starters``' passing TDs (:data:`PASS_TD_BAND`) and yards (:data:`YARDS_BAND`:
    QB passing, RB1 / RB2 rushing, WR1 / WR2 / TE1 receiving)."""
    out = [{"side": side, "role": "score", "gsis_id": None, "stat": "points", "band": SCORE_BAND,
            "median": inp.targets.get(f"{side}_points", inp.params[team].pred_points)}
           for side, team in (("away", inp.away), ("home", inp.home))]
    for s in starters:
        if s["stat"] == "pass_tds" or s["stat"].endswith("_yds") and (s["role"], s["stat"]) != ("QB", "rush_yds"):
            out.append({**s, "band": PASS_TD_BAND if s["stat"] == "pass_tds" else YARDS_BAND})
    return out


def _band_values(g: "_Game", bands: Sequence[Mapping[str, Any]]) -> list[float]:
    return [g.score[b["side"]] if b["gsis_id"] is None else _starter_value(g, b) for b in bands]


def band_misses(g: "_Game", bands: Sequence[Mapping[str, Any]]) -> tuple[float, float]:
    """(worst score error, worst starter error) of a game, in bands: up to 1 is inside. Who sits does not count."""
    worst = [0.0, 0.0]
    for b, x in zip(bands, _band_values(g, bands)):
        if b["gsis_id"] is None or b["gsis_id"] not in g.teams[b["side"]].sitting:
            k = int(b["gsis_id"] is not None)
            worst[k] = max(worst[k], abs(x - b["median"]) / b["band"])
    return worst[0], worst[1]


def _won_by(g: "_Game", side: str | None) -> bool:
    return side is not None and g.score[side] > g.score[_other(side)]


def typical_cost(g: "_Game", inp: SnapInputs, starters: Sequence[Mapping[str, Any]],
                 everyone: Sequence[Mapping[str, Any]], misses: tuple[float, float]) -> float:
    """What the fallback minimises: the worst single miss (``misses``: :func:`band_misses`) plus the overall error
    (:func:`typical_loss`), both 85% starters / 15% score, plus :func:`typical_penalty`."""
    return TYPICAL_SCORE_WEIGHT * misses[0] + TYPICAL_PLAYER_WEIGHT * misses[1] + typical_loss(g, inp, starters)[0] \
        + typical_penalty(g, everyone)


class _TypicalSearch:
    """Keeps the best typical game seen so far: ``pick`` is its (seed, tail seed). :meth:`offer` says whether the game is
    inside every band and won by the favourite; the search ends there."""

    def __init__(self, inp: SnapInputs, starters: Sequence[Mapping[str, Any]]):
        self.inp, self.starters, self.everyone = inp, starters, all_targets(inp)
        self.fav, self.bands = favorite_side(inp), typical_bands(inp, starters)
        self.best: tuple[bool, float] | None = None        # (the favourite does not win, cost): his wins always go first
        self.pick: tuple[int, int | None] = (0, None)
        self.found = False

    def offer(self, g: "_Game", seed: int, tail: int | None = None) -> bool:
        lost, misses = self.fav is not None and not _won_by(g, self.fav), band_misses(g, self.bands)
        self.found = not lost and max(misses) <= 1
        if self.found:
            self.pick = seed, tail
            return True
        if self.best is None or (lost, max(misses) * TYPICAL_SCORE_WEIGHT) < self.best:       # cheap lower bound of the cost
            key = lost, typical_cost(g, self.inp, self.starters, self.everyone, misses)
            if self.best is None or key < self.best:
                self.best, self.pick = key, (seed, tail)
        return False


def _redraw_tails(search: _TypicalSearch, base: int, at_q4: np.ndarray, final: np.ndarray, teams: dict[str, _Team] | None,
                  draws: int) -> None:
    """When no whole game is inside every band (some twelve starters within 12 yards at once is about one game in a
    million): take the :data:`TAIL_GAMES` whose first three quarters leave each stat closest to what a 4th quarter usually adds, and
    redraw their 4th quarter ``draws`` times each. ``at_q4`` / ``final``: the band values of the games from ``base``
    at the start of the 4th quarter and at the end. Same engine, same rules: only the seed changes at that point."""
    med, added = np.array([b["median"] for b in search.bands], float), final - at_q4
    z = (med - at_q4 - added.mean(axis=0)) / np.maximum(added.std(axis=0), 1.0)
    order = np.argsort((z ** 2).sum(axis=1), kind="stable")[:TAIL_GAMES]
    starts = [(base + int(i), _Game(search.inp, base + int(i), teams=teams, fast_stats_only=True).start().play(until=4)) for i in order]
    for k in range(draws):
        for seed, g in starts:
            tail = scenario_seed(f"{seed}_{k}", "tail")
            if search.offer(g.fork(tail).play(), seed, tail):
                return


def _pick_typical(inp: SnapInputs, base: int, n: int) -> tuple[int, int | None, str]:
    """(seed, 4th-quarter seed or None, note) of the typical game. Plays up to ``n`` seeds from ``base`` in light mode and
    stops at the first one the Monte Carlo favourite wins with everything inside its band (:func:`typical_bands`).
    If there is none, redraws 4th quarters (:func:`_redraw_tails`), also until the first inside. If that fails too, the game
    with the lowest :func:`typical_cost` of all those the favourite won (of all, if he never does). Without game_sim medians for the starters
    (no Monte Carlo run): the lowest :func:`_distance` (score and plays)."""
    starters, teams = starter_targets(inp), settled_teams(inp)
    if not starters:
        best = min(range(n), key=lambda i: _distance(_summary(_Game(inp, base + i, teams=teams, fast_stats_only=True).run()), inp.targets))
        return base + best, None, "el más cercano a la mediana del Monte Carlo"
    search = _TypicalSearch(inp, starters)
    at_q4, final = [], []
    for i in range(n):
        g = _Game(inp, base + i, teams=teams, fast_stats_only=True).start().play(until=4)
        at_q4.append(_band_values(g, search.bands))
        if search.offer(g.play(), base + i):
            break
        final.append(_band_values(g, search.bands))
    if not search.found and TAIL_DRAWS:
        _redraw_tails(search, base, np.array(at_q4, float), np.array(final, float), teams, max(TAIL_DRAWS * n // MEDIAN_CANDIDATES, 1))
    note = "titulares y marcador dentro del margen de sus medianas del Monte Carlo" if search.found else \
        "el más cercano a las medianas del Monte Carlo (titulares y marcador)"
    if search.fav and (search.found or not search.best[0]):
        note += f"; gana {inp.home if search.fav == 'home' else inp.away}, el favorito del modelo"
    if search.pick[1] is not None:
        note += "; último cuarto sorteado de nuevo"
    return *search.pick, note


def _pick_dynamic(inp: SnapInputs, base: int, n: int) -> tuple[int, str]:
    """An open script: of ``n`` seeds from ``base``, the game closest to the median score and number of plays
    (:func:`_distance`). No player is looked at, so anybody in the rotation may have a big or a quiet day."""
    teams = settled_teams(inp)
    best = min(range(n), key=lambda i: _distance(_summary(_Game(inp, base + i, teams=teams, fast_stats_only=True).run()), inp.targets))
    return base + best, "guion abierto: el más cercano al marcador y ritmo medianos, sin ajustar a los jugadores"


def _pick_alternative(inp: SnapInputs, base: int, n: int) -> tuple[int, str]:
    """An upset: among games where the underdog wins, the one closest to the mirrored scoreline (the
    favourite's median for the underdog and vice versa). If none of the first ``n`` games is an upset,
    keeps drawing up to :data:`ALTERNATIVE_MAX_CANDIDATES`; failing that, the closest call."""
    dog = underdog(inp)
    fav_team, dog_team = (inp.home, inp.away) if dog == "away" else (inp.away, inp.home)
    best, chosen, closest = None, None, None
    teams = settled_teams(inp)
    for i in range(max(n, ALTERNATIVE_MAX_CANDIDATES)):
        if i >= n and chosen is not None:
            break
        s = _summary(_Game(inp, base + i, record=False, teams=teams).run())
        margin = (s[0] - s[1]) * (1 if dog == "away" else -1)
        if margin > 0:
            d = _distance(s, inp.targets, mirror=True)
            if best is None or d < best:
                best, chosen = d, base + i
        elif closest is None or margin > closest[0]:
            closest = (margin, base + i)
    if chosen is not None:
        return chosen, f"sorpresa: gana {dog_team} (underdog) a {fav_team}"
    return closest[1], f"el partido más apretado para {dog_team} (underdog) en {ALTERNATIVE_MAX_CANDIDATES} simulaciones"


def simulate_snap_by_snap(game_inputs: SnapInputs, seed: int | None = None, scenario: str = "typical",
                          n_candidates: int | None = None, calibrate_points: bool = True,
                          excluded_players: Sequence[str] | None = None) -> SnapGame:
    """Play one full game snap by snap (4 quarters, overtime if tied).

    ``excluded_players`` (gsis ids or names): play the game without them, see :func:`exclude_players`;
    they record no play and do not appear in the box score, their teammates absorb the volume, and
    ``SnapGame.excluded`` lists them.

    Players in doubt take part when they are at least as likely to play as not (:func:`probable_lineup`).

    Scenarios (``"median"`` is an alias of ``"typical"``):

    * ``"typical"``: the first of up to ``n_candidates`` seeds (:data:`MEDIAN_CANDIDATES`) that the Monte Carlo
      favourite wins with both scores and every starter inside their bands around the game_sim medians, else
      the one that misses by least, see :func:`_pick_typical`. ``SnapGame.tail_seed``: its 4th quarter was redrawn from that seed;
    * ``"dynamic"``: an open script, see :func:`_pick_dynamic` (``n_candidates``: :data:`DYNAMIC_CANDIDATES`), where the
      two starting receivers of each team may run jet sweeps (:func:`starter_sweeps`);
    * ``"alternative"``: an upset, see :func:`_pick_alternative` (``n_candidates``: :data:`ALTERNATIVE_CANDIDATES`);
    * ``"random"``: the game drawn from ``seed``.

    With ``seed=None`` typical, dynamic and alternative use their fixed :func:`scenario_seed`, so the same inputs
    always give exactly the same game; random draws a fresh seed. The point / tempo calibration always
    uses the game's own ``scenario_seed(game_id, "calibration")``, so the scenarios share the same engine
    inputs and never depend on each other.

    Each play dict holds ``play_id``, ``quarter`` (Q1-Q4 / OT), ``clock`` (MM:SS at the snap), ``down``,
    ``distance``, ``yardline`` (offense's distance from its own goal, 0-100), ``possession``
    (away / home), ``play_type`` (pass_complete, pass_incomplete, rush, sack, interception, punt,
    field_goal, touchdown, penalty; ``play_family`` says whether a TD was a pass or a run), ``primary_player``,
    ``secondary_player`` (gsis ids, plus ``*_name``), ``passer_name`` / ``receiver_name`` / ``rusher_name``,
    ``yards_gained``, ``air_yards``, ``yac_yards`` (completions: yards after the catch),
    ``pass_direction``, ``away_score`` / ``home_score`` / timeouts after the play, ``win_prob_away``,
    ``description`` (the full play-by-play text, also shown by the replay) and the cumulative
    ``box_score`` (per side:
    gsis_id -> :data:`BOX_FIELDS` counts, plus team scoring counts).

    ``is_first_down``: the offense moved the chains (touchdowns excluded); ``is_going_for_it``: a real
    4th-down attempt, so not a punt, field goal, kneel or spike (before-the-snap fouls: the call was not one). Accepted fouls set ``is_penalty``, ``penalty_type``, ``penalty_team`` (away / home),
    ``penalty_yards`` (+ = for the offense) and ``penalty_summary`` ("5 yards, replay 1st down"). Fouls before
    the snap and those that wipe the play out are rows of ``play_type`` "penalty": no play, statistic or
    yards; ``intended`` is the call before a pre-snap foul and ``nullified`` the play that did not count.
    After a personal foul the play counts and keeps its own type and yards.

    Passes, runs and kneels add ``formation_label`` ("Shotgun · 11 Personnel (3 WR)"), ``alignment`` (shotgun /
    under_center), ``personnel`` ("11") and ``formation_players`` (five gsis ids), see :meth:`_Game._formation`.

    Punts add ``punt_yards`` (gross), ``return_yards``, ``punt_result`` (return / fair_catch / touchback) and
    ``returner_name`` (the team's current punt returner, "Returner" when unknown); None on every other play.

    Every touchdown row (6 points) is followed by its ``extra_point`` row, also in overtime: ``pat_good``,
    ``kicker_name`` (None when unknown), ``scoring`` "xp" if good, ``possession`` the team that scored, and
    ``down`` / ``distance`` None.
    """
    scenario = "typical" if scenario == "median" else scenario
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    if seed is None:
        seed = new_random_seed() if scenario == "random" else scenario_seed(game_inputs.game_id, scenario)
    base, tail = int(seed), None
    game_inputs, excluded = exclude_players(game_inputs, list(excluded_players or []))
    game_inputs = probable_lineup(game_inputs)
    if scenario == "dynamic":
        game_inputs = replace(game_inputs, sweeps=True)
    if calibrate_points:
        calibrate(game_inputs, seed=scenario_seed(game_inputs.game_id, "calibration") % (2**31))
    if scenario == "typical":
        chosen, tail, note = _pick_typical(game_inputs, base, n_candidates or MEDIAN_CANDIDATES)
    elif scenario == "dynamic":
        chosen, note = _pick_dynamic(game_inputs, base, n_candidates or DYNAMIC_CANDIDATES)
    elif scenario == "alternative":
        chosen, note = _pick_alternative(game_inputs, base, n_candidates or ALTERNATIVE_CANDIDATES)
    else:
        chosen, note = base, "un partido cualquiera de la distribución"
    g = _Game(game_inputs, chosen, record=True, tail_seed=tail).run()
    p = game_inputs.players
    return SnapGame(game_id=game_inputs.game_id, away=game_inputs.away, home=game_inputs.home, seed=chosen,
                    scenario=scenario, plays=g.plays,
                    box_score={"away": g.box["away"], "home": g.box["home"], "team": g.team_box,
                               "kicking": kicking_stats(g.team_box)},
                    names=dict(zip(p["gsis_id"], p["player_name"])), positions=dict(zip(p["gsis_id"], p["position"])),
                    pregame_win_prob_away=win_prob_away(0, 3600, None, 25, g.pregame_margin),
                    tail_seed=tail, targets=dict(game_inputs.targets), yards_scale=dict(game_inputs.yards_scale),
                    tempo_scale=dict(game_inputs.tempo_scale), note=note,
                    quarter_scores=quarter_scores(g.plays),
                    win_prob_history=win_prob_history(g.plays, win_prob_away(0, 3600, None, 25, g.pregame_margin)),
                    kicking_stats=kicking_stats(g.team_box),
                    summary_10k=dict(game_inputs.summary_10k) if game_inputs.summary_10k else None,
                    excluded=excluded,
                    kick_returners={s: short_name(r[0][1]) for s, t in (("away", game_inputs.away), ("home", game_inputs.home))
                                    if (r := [x for x in game_inputs.kick_returners.get(t, []) if x[0] not in g.teams[s].sitting])})


def box_table(box: Mapping[str, Sequence[int]], names: Mapping[str, str], positions: Mapping[str, str]
              ) -> pd.DataFrame:
    """One side's box score as a DataFrame (one row per player, :data:`BOX_FIELDS` columns)."""
    rows = [{"gsis_id": pid, "player": names.get(pid, pid), "position": positions.get(pid, ""),
             **dict(zip(BOX_FIELDS, v))} for pid, v in box.items()]
    return pd.DataFrame(rows, columns=["gsis_id", "player", "position", *BOX_FIELDS])
