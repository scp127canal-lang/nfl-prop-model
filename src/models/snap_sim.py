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
``TeamParams.pred_points``. ``scenario="typical"`` then plays ``MEDIAN_CANDIDATES`` games and keeps the
one closest to ``game_sim``'s median score and its starters' medians (:func:`typical_loss`);
``"alternative"`` an upset; ``"random"`` keeps the first.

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
import secrets
import unicodedata
from dataclasses import dataclass, field, replace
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
WP_SD = 13.5
MEDIAN_CANDIDATES = 150
# Typical-game loss (:func:`typical_loss`): every error is z = (x - game_sim median) / game_sim SD.
TYPICAL_SCORE_WEIGHT = 0.4       # RMS z of the two final scores
TYPICAL_PLAYER_WEIGHT = 0.6      # RMS z of the starters' key stats (:func:`starter_targets`)
SCORE_SD_FALLBACK = 10.0         # points SD when there is no Monte Carlo run
# game_sim stat -> box field of the starters' key stats
KEY_STATS = {"pass_yds": "pass_yds", "pass_tds": "pass_td", "rush_yds": "rush_yds", "reception_yds": "rec_yds"}
STAT_SD_FLOOR = {"pass_yds": 15.0, "pass_tds": 0.5, "rush_yds": 8.0, "reception_yds": 8.0}
ALTERNATIVE_MAX_CANDIDATES = 200   # keep looking for an underdog win up to this many games
SCENARIOS = ("typical", "alternative", "random")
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
INT_RETURN_TD = 0.03
QUARTER_LABELS = {1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4", 5: "OT"}
BOX_FIELDS = ("cmp", "att", "pass_yds", "pass_td", "int", "car", "rush_yds", "rush_td", "rec", "tgt", "rec_yds", "rec_td")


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
    # game_sim medians and SDs (given he plays) of the :data:`KEY_STATS`: gsis_id -> stat -> (median, sd);
    # plus ``score_sd`` (away / home points SD). Read by the typical scenario, see :func:`typical_loss`.
    player_medians: dict[str, dict[str, tuple[float, float]]] = field(default_factory=dict)
    score_sd: dict[str, float] = field(default_factory=dict)
    availability: bool = False    # game_sim's availability block: uncertain players (play_prob < 1) may sit


def snap_inputs(prepared: gs.PreparedGame, away: str, home: str, sim: gs.SimResult | None = None,
                spread_line: float | None = None) -> SnapInputs:
    """Build :class:`SnapInputs` from ``game_sim.prepare_game`` output (and, for the median scenario's
    targets and the closing summary, the game's ``SimResult``; without it the team params'
    predictions are the targets and there is no summary). ``spread_line`` is the nflverse market
    spread (home margin, positive = home favoured) used for the cover percentage."""
    p = prepared.players
    keep = p["active"].astype(bool) & p["team"].isin([away, home])
    cols = ["gsis_id", "player_name", "team", "position", "target_share", "carry_share", "catch_rate", "ypr", "ypc",
            "int_rate", "is_starting_qb"] + (["play_prob"] if "play_prob" in p else [])
    players = ensure_snap_qbs(p.loc[keep, cols].reset_index(drop=True), (away, home))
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
    medians: dict[str, dict[str, tuple[float, float]]] = {}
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
                    medians[pid][stat] = (float(np.median(x)), max(float(np.std(x)), STAT_SD_FLOOR[stat]))
    return SnapInputs(prepared.game_id, away, home, players, params, rates, targets, summary_10k=summary,
                      availability=bool(prepared.adjustments_flags.get("availability")),
                      player_medians=medians, score_sd=score_sd)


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
    sits = [j for j in unsure if rng.random() >= pp[j]]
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


class _Team:
    def __init__(self, inp: SnapInputs, team: str, rng: np.random.Generator):
        self.team = team
        p = inp.params[team]
        self.p = p
        roster = inp.players[inp.players["team"] == team].reset_index(drop=True)
        self.sitting: list[str] = []
        if inp.availability and "play_prob" in roster:
            roster, self.sitting = sit_uncertain(roster, rng)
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
        self._anchor_qb_carries(p)
        self.runoff = RUNOFF_BASE * LEAGUE_PLAYS / max(float(p.pred_plays), 40.0) * float(inp.tempo_scale.get(team, 1.0))
        self.int_rate = float(self.qb["int_rate"]) if self.qb else float(p.int_rate)
        self.recv_rows = self.recv.to_dict("records")
        self.rush_rows = self.rush.to_dict("records")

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


class _Game:
    """One game. ``record=False`` skips play rows / box snapshots (pilots and median candidates)."""

    def __init__(self, inp: SnapInputs, seed: int | None, record: bool = True):
        self.inp, self.rng, self.record = inp, np.random.default_rng(seed), record
        self.side = {"away": inp.away, "home": inp.home}
        self.teams = {s: _Team(inp, t, self.rng) for s, t in self.side.items()}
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
            r[BOX_FIELDS.index(k)] += int(v)

    def _seconds_left_regulation(self) -> float:
        if self.quarter >= 5:
            return self.clock
        return self.clock + QUARTER_SECONDS * (4 - self.quarter)

    def _margin(self, side: str) -> int:
        return self.score[side] - self.score[_other(side)]

    def _late(self, quarter: int, seconds: float) -> bool:
        return self.quarter == quarter and self.clock <= seconds

    # ---------------------------------------------------------------- game flow
    def run(self) -> "_Game":
        first = "away" if self.rng.random() < 0.5 else "home"
        self.second_half_receiver = _other(first)
        self.poss, self.yardline = first, KICKOFF_YARDLINE
        self.down, self.distance = 1, 10
        while not self.over and self.n < 260:
            self._snap()
        return self

    def _new_possession(self, side: str, yardline: float) -> None:
        """Hand the ball to ``side``. Overtime (2025 rule): both teams get a possession, then the first
        score wins; the game ends at a change of possession once both have had the ball and one leads."""
        if self.quarter == 5:
            if self.ot_poss == {"away", "home"} and self.score["away"] != self.score["home"]:
                self.over = True
                return
            self.ot_poss.add(side)
        self.poss = side
        self.yardline = float(np.clip(round(yardline), 1, 99))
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
        z = logit(off.pass_rate) + PASS_LOGIT_OFFSET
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
        return "pass" if self.rng.random() < expit(z) else "rush"

    # ---------------------------------------------------------------- one snap
    def _snap(self) -> None:
        self._last_timeout = None
        pre = {"quarter": QUARTER_LABELS[self.quarter], "clock": fmt_clock(self.clock), "down": self.down,
               "distance": self.distance, "yardline": int(self.yardline), "possession": self.poss}
        call = self._decide()
        off_s, def_s = self.poss, _other(self.poss)
        off, d_team = self.teams[off_s], self.side[def_s]
        o_team = self.side[off_s]
        res: dict[str, Any] = {"primary": None, "secondary": None, "yards": 0, "air": None, "direction": None,
                               "type": None, "desc": "", "score": None}
        stop = False
        if call == "punt":
            stop = self._punt(res)
        elif call == "field_goal":
            stop = self._field_goal(res)
        elif call == "kneel":
            qb = off.qb["gsis_id"] if off.qb else None
            res.update(type="rush", primary=qb, yards=-1, direction="middle",
                       desc=f"{short_name(self.names.get(qb))} kneels for -1 yard")
            self._add(off_s, qb, car=1, rush_yds=-1)
            self._gain(res)
        elif call == "pass":
            stop = self._pass(res)
        else:
            stop = self._rush(res)
        if call in ("pass", "rush", "kneel"):
            self.team_box[off_s]["plays"] += call != "kneel"
        self.n += 1
        if res["type"] in ("touchdown",) or res.get("score") in ("safety", "def_td"):
            stop = True
        self._advance_clock(res["type"] or "rush", stop)
        if self.record:
            self._record(pre, res, o_team, d_team, off_s)
        self._end_of_quarter()
        if self.record and self.plays:
            last = self.plays[-1]
            last["final"] = self.over
            last["win_prob_away"] = win_prob_away(self._margin("away"), self._seconds_left_regulation(),
                                                  None if self.over else self.poss, self.yardline,
                                                  self.pregame_margin, final=self.over)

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
        if self.rng.random() < XP_PROB:
            self.score[side] += 1
            self.team_box[side]["xp"] += 1
            res["desc"] += ", TOUCHDOWN (extra point good)"
        else:
            res["desc"] += ", TOUCHDOWN (extra point no good)"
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
            res.update(type="sack", primary=qb, yards=yds, desc=f"{qn} sacked for {yds} yards")
            self._gain(res)
            return False
        if rng.random() < p.scramble_rate:
            if off.cw_no_qb.sum() > 0 and (off.qb_rush_j is None or rng.random() >= off.scramble_keep):
                return self._rush(res, no_qb=True)          # in game_sim this carry is a teammate's
            j = off.qb_rush_j
            yds = int(round(rng.gamma(off.rush_shape[j], off.rush_scale[j]) - gs.RUSH_SHIFT if j is not None
                            else rng.gamma(1.4, 5.0) - 1))              # no rusher at all on the roster
            d = DIRECTIONS[rng.choice(3, p=DIRECTION_P)]
            res.update(type="rush", primary=qb, yards=yds, direction=d,
                       desc=f"{qn} scrambles {_dir_text(d)} for {_yards(yds)}")
            credit = min(yds, int(100 - self.yardline))
            self._add(off_s, qb, car=1, rush_yds=credit)
            self._gain(res)
            if res["type"] == "touchdown":
                self._add(off_s, qb, rush_td=1)
                res["desc"] = res["desc"].replace(f"for {_yards(yds)}", f"for {_yards(credit)}")
            return self.rng.random() < OUT_OF_BOUNDS
        d = DIRECTIONS[rng.choice(3, p=DIRECTION_P)]
        self._add(off_s, qb, att=1)
        if len(off.recv) == 0 or rng.random() > p.target_rate:
            res.update(type="pass_incomplete", primary=qb, direction=d, air=int(rng.integers(5, 25)),
                       desc=f"{qn} pass incomplete, thrown away")
            return self._incomplete(res)
        j = int(rng.choice(len(off.recv), p=off.tw))
        r = off.recv_rows[j]
        rid, rn = str(r["gsis_id"]), short_name(r["player_name"])
        self._add(off_s, rid, tgt=1)
        if rng.random() < off.int_rate:
            air = int(round(rng.gamma(2.5, 5.5)))
            res.update(type="interception", primary=qb, secondary=rid, direction=d, air=air,
                       desc=f"{qn} pass {_depth(air)} {d} intended for {rn} INTERCEPTED")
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
                       desc=f"{qn} pass incomplete {_depth(air)} {d} intended for {rn}")
            return self._incomplete(res)
        sig = off.sig[j]
        yds = int(round(rng.lognormal(np.log(off.ypr[j]) - sig ** 2 / 2, sig)))
        yds = max(yds, -3)
        air = int(round(yds * rng.uniform(0.35, 0.85))) if yds > 0 else int(rng.integers(-3, 2))
        res.update(type="pass_complete", primary=qb, secondary=rid, direction=d, air=air,
                   desc=f"{qn} pass {_depth(air)} {d} to {rn} for {_yards(yds)}")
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
        w = off.cw_no_qb if no_qb else off.dw
        if len(off.rush) == 0 or w.sum() <= 0:
            return self._pass(res)
        j = int(rng.choice(len(off.rush), p=w))
        r = off.rush_rows[j]
        pid = str(r["gsis_id"])
        yds = int(round(rng.gamma(off.rush_shape[j], off.rush_scale[j]) - gs.RUSH_SHIFT))
        d = DIRECTIONS[rng.choice(3, p=(0.33, 0.34, 0.33))]
        res.update(type="rush", primary=pid, yards=yds, direction=d,
                   desc=f"{short_name(r['player_name'])} runs {_dir_text(d)} for {_yards(yds)}")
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
        res.update(type="punt", yards=0, kick=gross, desc=f"{self.side[off_s]} punts {gross} yards")
        self.team_box[off_s]["punts"] += 1
        landing = self.yardline + gross
        if landing >= 100:
            res["desc"] += ", touchback"
            self._new_possession(_other(off_s), TOUCHBACK_YARDLINE)
        else:
            ret = int(round(max(rng.normal(7, 6), 0))) if rng.random() < 0.55 else 0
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
            res.update(desc=f"{self.side[off_s]} {dist}-yard field goal is GOOD", score="fg")
            self._scored(off_s)
        else:
            res["desc"] = f"{self.side[off_s]} {dist}-yard field goal is NO GOOD"
            self._new_possession(_other(off_s), max(100 - (self.yardline - 7), TOUCHBACK_YARDLINE))
        return True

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
        to_go = 100 - pre["yardline"]
        first_down_y = pre["yardline"] + (pre["distance"] if pre["distance"] < to_go else to_go)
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
            "kick_yards": res.get("kick"), "yac_yards": yac,
            "passer_name": name(roles["passer"]), "receiver_name": name(roles["receiver"]),
            "rusher_name": name(roles["rusher"]),
            "scoring": res["score"], "description": res["desc"],
            "away_score": self.score["away"], "home_score": self.score["home"],
            "away_timeouts": self.timeouts["away"], "home_timeouts": self.timeouts["home"],
            "timeout_by": self._last_timeout,
            "box_score": {"away": copy.deepcopy(self.box["away"]), "home": copy.deepcopy(self.box["home"]),
                          "team": copy.deepcopy(self.team_box)},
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

    def closing(self) -> dict[str, Any]:
        """Everything the closing broadcast sequence needs, as one dict."""
        return {"quarter_scores": self.quarter_scores, "win_prob_history": self.win_prob_history,
                "kicking_stats": self.kicking_stats, "summary_10k": self.summary_10k,
                "away_score": self.away_score, "home_score": self.home_score}

    def openings(self, away_name: str | None = None, home_name: str | None = None) -> list[dict[str, Any]]:
        return openings(self.plays, away_name or self.away, home_name or self.home)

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


def openings(plays: Sequence[Mapping[str, Any]], away: str, home: str) -> list[dict[str, Any]]:
    """The animated openings of the replay: coin toss + kickoff before the first snap and the kickoff of the
    second half. Purely descriptive (no play, clock or statistic changes): who receives and where the
    return ends come from the drive the engine actually played.

    ``before_play``: index in ``plays`` of the snap it precedes. The toss winner defers, so he kicks off
    first and receives after half-time. ``kick_x`` / ``catch_x`` / ``start_x`` are field coordinates
    (yards from the away goal line, like ``field_x``)."""
    nick = {"away": away, "home": home}
    first = {q: next((i for i, p in enumerate(plays) if p["quarter"] == q), None) for q in ("Q1", "Q3")}
    out = []
    for q, i in first.items():
        if i is None:
            continue
        p = plays[i]
        rec, kick = str(p["possession"]), _other(str(p["possession"]))
        from_goal = lambda side, y: float(y if side == "away" else 100 - y)  # noqa: E731
        op: dict[str, Any] = {
            "before_play": i, "quarter": q, "kind": "coin_toss" if q == "Q1" else "kickoff",
            "kicking": kick, "receiving": rec, "kick_x": from_goal(kick, KICKOFF_YARDLINE),
            "catch_x": from_goal(rec, KICKOFF_CATCH_YARDLINE), "start_x": float(p["field_x"]),
            "kickoff_captions": [f"{nick[kick]} kick off to {nick[rec]}",
                                 f"{nick[rec]} return it to {p['yard_label']}"]}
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
        out = np.array([_summary(_Game(inp, seed + 10_000 * (r + 1) + i, record=False).run()) for i in range(n)])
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


def starter_targets(inp: SnapInputs) -> list[dict[str, Any]]:
    """The starters whose game_sim medians the typical game aims at, per team: the starting QB (pass
    yards, pass TDs and rush yards, so a pocket QB does not run for 50), RB1 (rush yards; most carry
    share) and WR1 / WR2 / TE1 (reception yards; most target share). Read from the current inputs, so after :func:`exclude_players` the next man up takes
    the role. Only players with a game_sim median (``inp.player_medians``) are listed."""
    out: list[dict[str, Any]] = []
    p = inp.players.assign(gsis_id=inp.players["gsis_id"].astype(str))
    for side, team in (("away", inp.away), ("home", inp.home)):
        r = p[p["team"] == team]
        picks: list[tuple[str, pd.Series, tuple[str, ...]]] = []
        qb = r[r["is_starting_qb"].astype(bool)]
        if len(qb):
            picks.append(("QB", qb.iloc[0], ("pass_yds", "pass_tds", "rush_yds")))
        for pos, n, col, stat in (("RB", 1, "carry_share", "rush_yds"), ("WR", 2, "target_share", "reception_yds"),
                                  ("TE", 1, "target_share", "reception_yds")):
            g = r[(r["position"] == pos) & (r[col] > 0)].sort_values(col, ascending=False, kind="stable").head(n)
            picks += [(f"{pos}{k + 1}", row, (stat,)) for k, (_, row) in enumerate(g.iterrows())]
        for role, row, stats in picks:
            med = inp.player_medians.get(row["gsis_id"], {})
            for stat in stats:
                if stat in med:
                    out.append({"side": side, "team": team, "role": role, "gsis_id": row["gsis_id"],
                                "name": row["player_name"], "stat": stat, "median": med[stat][0], "sd": med[stat][1]})
    return out


def typical_loss(g: "_Game", inp: SnapInputs, starters: Sequence[Mapping[str, Any]]) -> tuple[float, float, float]:
    """(loss, score error, starters error) of one game: ``TYPICAL_SCORE_WEIGHT`` x the RMS z of the two
    final scores against game_sim's median points plus ``TYPICAL_PLAYER_WEIGHT`` x the root mean square z
    of the starters' key stats against their game_sim medians (z = error / game_sim SD; the score term is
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
    perr = []
    for s in starters:
        if s["gsis_id"] in g.teams[s["side"]].sitting:
            continue
        row = g.box[s["side"]].get(s["gsis_id"])
        x = row[BOX_FIELDS.index(KEY_STATS[s["stat"]])] if row else 0
        perr.append((x - s["median"]) / s["sd"])
    if not perr:
        return score_err, score_err, float("nan")
    player_err = float(np.sqrt(np.mean(np.square(perr))))
    return TYPICAL_SCORE_WEIGHT * score_err + TYPICAL_PLAYER_WEIGHT * player_err, score_err, player_err


def _pick_typical(inp: SnapInputs, base: int, n: int) -> tuple[int, str]:
    """Of the ``n`` games from ``base``, the one with the lowest :func:`typical_loss` (first on ties).
    Without game_sim medians for the starters (no Monte Carlo run) it falls back to :func:`_distance`
    (score and plays)."""
    starters = starter_targets(inp)
    best, chosen = None, base
    for i in range(n):
        g = _Game(inp, base + i, record=False).run()
        d = typical_loss(g, inp, starters)[0] if starters else _distance(_summary(g), inp.targets)
        if best is None or d < best:
            best, chosen = d, base + i
    if not starters:
        return chosen, "el más cercano a la mediana del Monte Carlo"
    return chosen, "el más cercano a las medianas del Monte Carlo (marcador y titulares)"


def _pick_alternative(inp: SnapInputs, base: int, n: int) -> tuple[int, str]:
    """An upset: among games where the underdog wins, the one closest to the mirrored scoreline (the
    favourite's median for the underdog and vice versa). If none of the first ``n`` games is an upset,
    keeps drawing up to :data:`ALTERNATIVE_MAX_CANDIDATES`; failing that, the closest call."""
    dog = underdog(inp)
    fav_team, dog_team = (inp.home, inp.away) if dog == "away" else (inp.away, inp.home)
    best, chosen, closest = None, None, None
    for i in range(max(n, ALTERNATIVE_MAX_CANDIDATES)):
        if i >= n and chosen is not None:
            break
        s = _summary(_Game(inp, base + i, record=False).run())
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
                          n_candidates: int = MEDIAN_CANDIDATES, calibrate_points: bool = True,
                          excluded_players: Sequence[str] | None = None) -> SnapGame:
    """Play one full game snap by snap (4 quarters, overtime if tied).

    ``excluded_players`` (gsis ids or names): play the game without them, see :func:`exclude_players`;
    they record no play and do not appear in the box score, their teammates absorb the volume, and
    ``SnapGame.excluded`` lists them.

    Scenarios (``"median"`` is an alias of ``"typical"``):

    * ``"typical"``: of ``n_candidates`` games, the one with the lowest :func:`typical_loss`: 40% the
      final score against game_sim's median points, 60% the starters' key stats (QB pass yards / TDs / rush yards,
      RB1 rush yards, WR1 / WR2 / TE1 reception yards) against their game_sim medians, every error in
      game_sim SDs (without a Monte Carlo run: closest score and plays, :func:`_distance`);
    * ``"alternative"``: an upset, see :func:`_pick_alternative`;
    * ``"random"``: the game drawn from ``seed``.

    With ``seed=None`` typical and alternative use their fixed :func:`scenario_seed`, so the same inputs
    always give exactly the same game; random draws a fresh seed. The point / tempo calibration always
    uses the game's own ``scenario_seed(game_id, "calibration")``, so the scenarios share the same engine
    inputs and never depend on each other.

    Each play dict holds ``play_id``, ``quarter`` (Q1-Q4 / OT), ``clock`` (MM:SS at the snap), ``down``,
    ``distance``, ``yardline`` (offense's distance from its own goal, 0-100), ``possession``
    (away / home), ``play_type`` (pass_complete, pass_incomplete, rush, sack, interception, punt,
    field_goal, touchdown; ``play_family`` says whether a TD was a pass or a run), ``primary_player``,
    ``secondary_player`` (gsis ids, plus ``*_name``), ``passer_name`` / ``receiver_name`` / ``rusher_name``,
    ``yards_gained``, ``air_yards``, ``yac_yards`` (completions: yards after the catch),
    ``pass_direction``, ``away_score`` / ``home_score`` / timeouts after the play, ``win_prob_away``,
    ``description`` (the full play-by-play text, also shown by the replay) and the cumulative
    ``box_score`` (per side:
    gsis_id -> :data:`BOX_FIELDS` counts, plus team scoring counts).
    """
    scenario = "typical" if scenario == "median" else scenario
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    if seed is None:
        seed = new_random_seed() if scenario == "random" else scenario_seed(game_inputs.game_id, scenario)
    base = int(seed)
    game_inputs, excluded = exclude_players(game_inputs, list(excluded_players or []))
    if calibrate_points:
        calibrate(game_inputs, seed=scenario_seed(game_inputs.game_id, "calibration") % (2**31))
    if scenario == "typical":
        chosen, note = _pick_typical(game_inputs, base, n_candidates)
    elif scenario == "alternative":
        chosen, note = _pick_alternative(game_inputs, base, n_candidates)
    else:
        chosen, note = base, "un partido cualquiera de la distribución"
    g = _Game(game_inputs, chosen, record=True).run()
    p = game_inputs.players
    return SnapGame(game_id=game_inputs.game_id, away=game_inputs.away, home=game_inputs.home, seed=chosen,
                    scenario=scenario, plays=g.plays,
                    box_score={"away": g.box["away"], "home": g.box["home"], "team": g.team_box,
                               "kicking": kicking_stats(g.team_box)},
                    names=dict(zip(p["gsis_id"], p["player_name"])), positions=dict(zip(p["gsis_id"], p["position"])),
                    pregame_win_prob_away=win_prob_away(0, 3600, None, 25, g.pregame_margin),
                    targets=dict(game_inputs.targets), yards_scale=dict(game_inputs.yards_scale),
                    tempo_scale=dict(game_inputs.tempo_scale), note=note,
                    quarter_scores=quarter_scores(g.plays),
                    win_prob_history=win_prob_history(g.plays, win_prob_away(0, 3600, None, 25, g.pregame_margin)),
                    kicking_stats=kicking_stats(g.team_box),
                    summary_10k=dict(game_inputs.summary_10k) if game_inputs.summary_10k else None,
                    excluded=excluded)


def box_table(box: Mapping[str, Sequence[int]], names: Mapping[str, str], positions: Mapping[str, str]
              ) -> pd.DataFrame:
    """One side's box score as a DataFrame (one row per player, :data:`BOX_FIELDS` columns)."""
    rows = [{"gsis_id": pid, "player": names.get(pid, pid), "position": positions.get(pid, ""),
             **dict(zip(BOX_FIELDS, v))} for pid, v in box.items()]
    return pd.DataFrame(rows, columns=["gsis_id", "player", "position", *BOX_FIELDS])
