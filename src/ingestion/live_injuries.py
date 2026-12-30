"""Live injury / availability status from free public feeds (no API key).

Sources
-------
* **ESPN** league injuries (``site.web.api.espn.com``; the ``site.api`` host answers 403 to
  some clients): one entry per listed player with ``status`` = Out / Doubtful / Questionable /
  Injured Reserve / Suspension / Active (cleared) and a report timestamp.
* **Sleeper** NFL players directory (``api.sleeper.app/v1/players/nfl``): ``injury_status``
  (Out / IR / Questionable / Doubtful / PUP / Sus) plus roster ``status`` (Active / Inactive) and,
  for many players, the nflverse ``gsis_id``.

ESPN wins when both sources list a player (it is timestamped and includes cleared players);
Sleeper fills the gaps. Statuses are normalised to ``Out``, ``IR``, ``Doubtful``,
``Questionable``, ``Suspended``, ``Inactive``, ``PUP`` or ``Active``; :data:`AUTO_OUT_STATUSES`
are excluded from the simulations automatically.

Matching to the slate (:func:`match_to_players`) uses the Sleeper ``gsis_id`` when present, else
the entity-resolution name normaliser (``entity_resolution.normalize_name``) restricted to the
player's team, with a strict fuzzy fallback (score >= 92, unambiguous) on the same team.

Active rosters
--------------
:func:`fetch_live_rosters` reads every team's official roster from ESPN
(``.../teams/{team_id}/roster``; team ids from ``.../teams``) and keeps the skill players
(QB / RB / FB / WR / TE) with their current team, official position and roster group, mapped to
nflverse roster statuses: offense / defense / special teams -> ``ACT``, injured reserve / out ->
``RES``, suspended -> ``SUS``, practice squad -> ``DEV``; an active-roster player whose ESPN
injury designation is out (Out / IR / ...) is ``INA``. :func:`roster_index` turns the frame into
``{team: set(normalized names)}`` of active players plus the official position per
``(team, name)``. A team whose roster request fails is simply missing from the result, so it
never empties a team. ``player_usage`` overlays this snapshot on nflverse's ``rosters`` for
upcoming games, and the dashboard re-applies it (30-min cache, :func:`get_live_rosters`).

Returners
---------
:func:`fetch_live_returners` reads the depth charts (``.../teams/{team_id}/depthcharts``) of the teams asked for and
keeps the special teams' ``PR`` and ``KR`` in order, defensive players included, without those ruled out. They only
name who fields the kicks in the snap-by-snap replay; they never enter the simulated player pool.

Live data is only used for the dashboard's *upcoming* slate; it never enters historical
feature rows (rule 3). Under pytest a live request is refused unless an ``httpx.Client`` is
injected, like ``weather_client``. Setting ``NFL_LIVE_INJURIES=0`` disables the feeds.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any, Sequence

import httpx
import pandas as pd
import streamlit as st
from rapidfuzz import fuzz

from src.utils import entity_resolution as er

logger = logging.getLogger(__name__)

ESPN_URL = "https://site.web.api.espn.com/apis/site/v2/sports/football/nfl/injuries"
SLEEPER_URL = "https://api.sleeper.app/v1/players/nfl"
TIMEOUT_S = 20.0
CACHE_TTL_S = 900
SKILL_POSITIONS = {"QB", "RB", "FB", "WR", "TE"}
AUTO_OUT_STATUSES = ("Out", "IR", "Suspended", "Inactive", "PUP")
FUZZY_MIN_SCORE = 92.0
ESPN_TEAMS_URL = "https://site.web.api.espn.com/apis/site/v2/sports/football/nfl/teams"
ESPN_ROSTER_URL = "https://site.web.api.espn.com/apis/site/v2/sports/football/nfl/teams/{team_id}/roster"
ESPN_DEPTH_URL = "https://site.web.api.espn.com/apis/site/v2/sports/football/nfl/teams/{team_id}/depthcharts"
ROSTER_TTL_S = 1800
RETURNERS_TTL_S = 3600
RETURNERS_RETRY_S = 300          # an answer with errors is asked again after this long
RETURNERS_TIMEOUT_S = 6.0        # the replay waits for it
ESPN_GROUP_STATUS = {"offense": "ACT", "defense": "ACT", "specialteam": "ACT", "specialteams": "ACT",
                     "injuredreserveorout": "RES", "injuredreserve": "RES", "suspended": "SUS",
                     "practicesquad": "DEV"}
ROSTER_COLUMNS = ["team", "player_name", "norm_name", "position", "roster_status", "espn_group", "espn_id"]
COLUMNS = ["player_name", "norm_name", "team", "position", "status", "raw_status", "gsis_id", "source",
           "reported_at"]

_STATUS_MAP = {
    "out": "Out", "o": "Out",
    "injured reserve": "IR", "ir": "IR", "injured_reserve": "IR", "reserve/injured": "IR",
    "doubtful": "Doubtful", "d": "Doubtful",
    "questionable": "Questionable", "q": "Questionable",
    "suspension": "Suspended", "suspended": "Suspended", "sus": "Suspended",
    "inactive": "Inactive", "ina": "Inactive",
    "pup": "PUP", "physically unable to perform": "PUP", "nfi": "PUP",
    "active": "Active",
}


def normalize_status(raw: Any) -> str | None:
    """Feed status -> one of the canonical labels (None when unknown / empty)."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    s = str(raw).strip().lower()
    if s.startswith("injury_status_"):
        s = s.removeprefix("injury_status_").replace("_", " ")
    return _STATUS_MAP.get(s)


def normalize_player_name(name: Any) -> str:
    """Name key shared by ``player_features`` and the live feeds (``entity_resolution.normalize_name``):
    accents, case, periods, apostrophes, hyphens and extra spaces removed, generational suffixes
    (jr, sr, ii, iii, iv, v) dropped, common nicknames unified, so 'Michael Penix Jr.' ==
    'Michael Penix' and 'Brian Robinson Jr.' == 'Brian Robinson'."""
    return er.normalize_name(None if name is None else str(name))


def normalize_team(team: Any) -> str | None:
    """Team key (nflverse abbreviation): 'WSH' -> 'WAS', 'LAR' -> 'LA', 'JAC' -> 'JAX', names too."""
    return er.team_to_abbr(None if team is None else str(team))


def live_qbs(rosters: pd.DataFrame | None) -> dict[str, list[str]]:
    """team -> names of the QBs on the official active roster (for game_sim's emergency QB rule)."""
    if rosters is None or len(rosters) == 0:
        return {}
    a = rosters[(rosters["roster_status"] == "ACT") & (rosters["position"] == "QB")]
    return {t: sorted(g["player_name"]) for t, g in a.groupby("team")}


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS)


def parse_espn(payload: dict) -> pd.DataFrame:
    """ESPN league injuries JSON -> rows (skill positions only)."""
    rows = []
    for group in (payload or {}).get("injuries") or []:
        group_team = er.team_to_abbr(group.get("displayName"))
        for item in group.get("injuries") or []:
            a = item.get("athlete") or {}
            pos = ((a.get("position") or {}).get("abbreviation") or "").upper()
            if pos not in SKILL_POSITIONS:
                continue
            t = a.get("team") or {}
            team = er.team_to_abbr(t.get("abbreviation")) or er.team_to_abbr(t.get("displayName")) or group_team
            raw = item.get("status") or (item.get("type") or {}).get("name")
            status = normalize_status(raw)
            name = a.get("displayName")
            if not name or not team or status is None:
                continue
            rows.append({"player_name": name, "norm_name": er.normalize_name(name), "team": team, "position": pos,
                         "status": status, "raw_status": str(raw), "gsis_id": None, "source": "ESPN",
                         "reported_at": item.get("date")})
    return pd.DataFrame(rows, columns=COLUMNS) if rows else _empty()


def parse_sleeper(payload: dict) -> pd.DataFrame:
    """Sleeper players directory -> rows with an injury designation or an Inactive roster status."""
    rows = []
    for p in (payload or {}).values():
        if not isinstance(p, dict):
            continue
        pos = (p.get("position") or "").upper()
        team = er.team_to_abbr(p.get("team")) if p.get("team") else None
        if pos not in SKILL_POSITIONS or not team:
            continue
        status = normalize_status(p.get("injury_status"))
        if status is None and str(p.get("status") or "").lower() == "inactive":
            status = "Inactive"
        if status is None:
            continue
        name = p.get("full_name") or " ".join(x for x in (p.get("first_name"), p.get("last_name")) if x)
        if not name:
            continue
        gsis = (p.get("gsis_id") or "").strip() or None
        news = p.get("news_updated")
        reported = (datetime.fromtimestamp(news / 1000, timezone.utc).isoformat(timespec="minutes")
                    if isinstance(news, (int, float)) else None)
        rows.append({"player_name": name, "norm_name": er.normalize_name(name), "team": team, "position": pos,
                     "status": status, "raw_status": str(p.get("injury_status") or p.get("status")),
                     "gsis_id": gsis, "source": "Sleeper", "reported_at": reported})
    return pd.DataFrame(rows, columns=COLUMNS) if rows else _empty()


def combine(espn: pd.DataFrame, sleeper: pd.DataFrame) -> pd.DataFrame:
    """One row per (normalised name, team): ESPN first, Sleeper fills gaps (and lends its gsis_id)."""
    parts = [d for d in (espn, sleeper) if d is not None and not d.empty]
    if not parts:
        return _empty()
    d = pd.concat(parts, ignore_index=True)
    ids = (d.dropna(subset=["gsis_id"]).drop_duplicates(["norm_name", "team"])
           .set_index(["norm_name", "team"])["gsis_id"])
    d = d.drop_duplicates(["norm_name", "team"], keep="first").reset_index(drop=True)
    key = list(zip(d["norm_name"], d["team"]))
    d["gsis_id"] = [g if isinstance(g, str) else ids.get(k) for g, k in zip(d["gsis_id"], key)]
    return d[COLUMNS]


def live_enabled(client: httpx.Client | None = None) -> bool:
    if os.getenv("NFL_LIVE_INJURIES", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    return client is not None or "PYTEST_CURRENT_TEST" not in os.environ


def fetch_live_injuries(client: httpx.Client | None = None, sources: Sequence[str] = ("espn", "sleeper")
                        ) -> dict[str, Any]:
    """Uncached fetch: ``{"injuries": DataFrame, "fetched_at": iso, "sources": [...], "errors": [...]}``.

    A failing source is reported in ``errors`` and skipped; the other one still counts."""
    out: dict[str, Any] = {"injuries": _empty(), "fetched_at": None, "sources": [], "errors": []}
    if not live_enabled(client):
        out["errors"].append("live injuries disabled (pytest or NFL_LIVE_INJURIES=0)")
        return out
    own = client is None
    client = client or httpx.Client(timeout=TIMEOUT_S, follow_redirects=True,
                                    headers={"User-Agent": "nfl-prop-model/1.0"})
    frames: dict[str, pd.DataFrame] = {}
    try:
        for src, url, parser in (("espn", ESPN_URL, parse_espn), ("sleeper", SLEEPER_URL, parse_sleeper)):
            if src not in sources:
                continue
            try:
                r = client.get(url)
                r.raise_for_status()
                frames[src] = parser(r.json())
                out["sources"].append("ESPN" if src == "espn" else "Sleeper")
            except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
                logger.warning("live injuries: %s failed: %s", src, exc)
                out["errors"].append(f"{src}: {type(exc).__name__}")
    finally:
        if own:
            client.close()
    out["injuries"] = combine(frames.get("espn", _empty()), frames.get("sleeper", _empty()))
    out["fetched_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    logger.info("live injuries: %d skill-player designations from %s", len(out["injuries"]), out["sources"])
    return out


@st.cache_data(ttl=CACHE_TTL_S, show_spinner="Checking live injury reports (ESPN / Sleeper)…")
def get_live_injuries() -> dict[str, Any]:
    """Cached (15 min, shared across sessions) :func:`fetch_live_injuries`."""
    return fetch_live_injuries()


def match_to_players(injuries: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Attach the live designation to slate players.

    ``players`` needs ``gsis_id``, ``player_name``, ``team``. Returns one row per matched player:
    ``gsis_id``, ``live_status``, ``live_source``, ``live_reported_at``, ``auto_out``."""
    cols = ["gsis_id", "live_status", "live_source", "live_reported_at", "auto_out"]
    if injuries is None or injuries.empty or players is None or players.empty:
        return pd.DataFrame(columns=cols)
    p = players[["gsis_id", "player_name", "team"]].drop_duplicates("gsis_id").copy()
    p["norm_name"] = p["player_name"].map(er.normalize_name)
    by_id = dict(zip(p["gsis_id"], p["gsis_id"]))
    by_name = {}
    for r in p.itertuples(index=False):
        by_name.setdefault((r.norm_name, r.team), []).append(r.gsis_id)
    team_pool = {t: g for t, g in p.groupby("team")}
    found: dict[str, dict[str, Any]] = {}
    for r in injuries.itertuples(index=False):
        pid = by_id.get(r.gsis_id) if isinstance(r.gsis_id, str) else None
        if pid is not None and p.loc[p["gsis_id"] == pid, "team"].iloc[0] != r.team:
            pid = None          # traded since the feed's snapshot: never cross teams
        if pid is None:
            hits = by_name.get((r.norm_name, r.team), [])
            pid = hits[0] if len(hits) == 1 else None
        if pid is None and r.team in team_pool:
            pool = team_pool[r.team]
            scores = sorted(((fuzz.token_sort_ratio(r.norm_name, n), g) for n, g in zip(pool["norm_name"],
                                                                                       pool["gsis_id"])),
                            reverse=True)
            if scores and scores[0][0] >= FUZZY_MIN_SCORE and (len(scores) == 1 or scores[1][0] < scores[0][0] - 2):
                pid = scores[0][1]
        if pid is None or pid in found:
            continue
        found[pid] = {"gsis_id": pid, "live_status": r.status, "live_source": r.source,
                      "live_reported_at": r.reported_at, "auto_out": r.status in AUTO_OUT_STATUSES}
    return pd.DataFrame(list(found.values()), columns=cols)


# ======================================================================================
# Active rosters (ESPN)
# ======================================================================================
def parse_espn_teams(payload: dict) -> dict[str, str]:
    """ESPN teams JSON -> {nflverse team abbreviation: ESPN team id}."""
    out = {}
    for sport in (payload or {}).get("sports") or []:
        for league in sport.get("leagues") or []:
            for item in league.get("teams") or []:
                t = item.get("team") or {}
                abbr = er.team_to_abbr(t.get("abbreviation")) or er.team_to_abbr(t.get("displayName"))
                if abbr and t.get("id") is not None:
                    out[abbr] = str(t["id"])
    return out


def parse_espn_roster(payload: dict, team: str | None = None) -> pd.DataFrame:
    """One team's ESPN roster JSON -> skill-player rows (team, name, official position, status)."""
    t = (payload or {}).get("team") or {}
    team = team or er.team_to_abbr(t.get("abbreviation")) or er.team_to_abbr(t.get("displayName"))
    rows = []
    for group in (payload or {}).get("athletes") or []:
        key = str(group.get("position") or "").replace(" ", "").lower()
        status = ESPN_GROUP_STATUS.get(key)
        if status is None or not team:
            continue
        for a in group.get("items") or []:
            pos = ((a.get("position") or {}).get("abbreviation") or "").upper()
            name = a.get("fullName") or a.get("displayName")
            if pos not in SKILL_POSITIONS or not name:
                continue
            st_ = status
            injury = normalize_status(((a.get("injuries") or [{}])[0] or {}).get("status"))
            if st_ == "ACT" and injury in AUTO_OUT_STATUSES:
                st_ = "INA"              # on the active roster but ruled out (e.g. ESPN 'Out'): not playing
            rows.append({"team": team, "player_name": name, "norm_name": er.normalize_name(name), "position": pos,
                         "roster_status": st_, "espn_group": group.get("position"), "espn_id": str(a.get("id") or "")})
    return pd.DataFrame(rows, columns=ROSTER_COLUMNS) if rows else pd.DataFrame(columns=ROSTER_COLUMNS)


def fetch_live_rosters(client: httpx.Client | None = None, teams: Sequence[str] | None = None) -> dict[str, Any]:
    """Uncached fetch of the official rosters: ``{"rosters": DataFrame, "teams": [teams read],
    "fetched_at": iso, "errors": [...]}``. A failing team is reported and left out."""
    out: dict[str, Any] = {"rosters": pd.DataFrame(columns=ROSTER_COLUMNS), "teams": [], "fetched_at": None, "errors": []}
    if not live_enabled(client):
        out["errors"].append("live rosters disabled (pytest or NFL_LIVE_INJURIES=0)")
        return out
    own = client is None
    client = client or httpx.Client(timeout=TIMEOUT_S, follow_redirects=True,
                                    headers={"User-Agent": "nfl-prop-model/1.0"})
    frames = []
    try:
        try:
            r = client.get(ESPN_TEAMS_URL)
            r.raise_for_status()
            ids = parse_espn_teams(r.json())
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
            logger.warning("live rosters: team list failed: %s", exc)
            out["errors"].append(f"teams: {type(exc).__name__}")
            return out
        for team, tid in sorted(ids.items()):
            if teams is not None and team not in teams:
                continue
            try:
                r = client.get(ESPN_ROSTER_URL.format(team_id=tid))
                r.raise_for_status()
                df = parse_espn_roster(r.json(), team)
            except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
                logger.warning("live rosters: %s failed: %s", team, exc)
                out["errors"].append(f"{team}: {type(exc).__name__}")
                continue
            if (df["roster_status"] == "ACT").any():     # an empty parse never wipes a team
                frames.append(df)
                out["teams"].append(team)
    finally:
        if own:
            client.close()
    if frames:
        out["rosters"] = pd.concat(frames, ignore_index=True)
    out["fetched_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    logger.info("live rosters: %d skill players on %d teams (%d errors)", len(out["rosters"]), len(out["teams"]),
                len(out["errors"]))
    return out


@st.cache_data(ttl=ROSTER_TTL_S, show_spinner="Checking official active rosters (ESPN)…")
def get_live_rosters() -> dict[str, Any]:
    """Cached (30 min, shared across sessions) :func:`fetch_live_rosters`."""
    return fetch_live_rosters()


# ======================================================================================
# Punt and kick returners (ESPN depth charts)
# ======================================================================================
def parse_espn_returners(payload: dict) -> dict[str, list[dict[str, str]]]:
    """One team's depth chart JSON -> ``{"PR": [{"name", "espn_id"}, ...], "KR": [...]}``, starter first, without the
    players ruled out (Out, IR, ...)."""
    out: dict[str, list[dict[str, str]]] = {"PR": [], "KR": []}
    for chart in (payload or {}).get("depthchart") or []:
        for key, slot in (chart.get("positions") or {}).items():
            role = str(key).upper()
            if role not in out or out[role]:
                continue
            for a in (slot or {}).get("athletes") or []:
                name = a.get("displayName") or a.get("fullName")
                hurt = {normalize_status((i or {}).get("status")) for i in a.get("injuries") or []}
                if name and not hurt & set(AUTO_OUT_STATUSES):
                    out[role].append({"name": str(name), "espn_id": str(a.get("id") or "")})
    return out


def fetch_live_returners(teams: Sequence[str], client: httpx.Client | None = None) -> dict[str, Any]:
    """Uncached fetch: ``{"returners": {team: parse_espn_returners(...)}, "fetched_at": iso, "errors": [...]}``. A team
    that fails or lists nobody is left out: the caller falls back to its own data."""
    out: dict[str, Any] = {"returners": {}, "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "errors": []}
    if not live_enabled(client):
        out["errors"].append("live returners disabled (pytest or NFL_LIVE_INJURIES=0)")
        return out
    own = client is None
    client = client or httpx.Client(timeout=RETURNERS_TIMEOUT_S, follow_redirects=True,
                                    headers={"User-Agent": "nfl-prop-model/1.0"})
    try:
        try:
            r = client.get(ESPN_TEAMS_URL)
            r.raise_for_status()
            ids = parse_espn_teams(r.json())
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
            logger.warning("live returners: team list failed: %s", exc)
            out["errors"].append(f"teams: {type(exc).__name__}")
            return out
        for team in teams:
            try:
                r = client.get(ESPN_DEPTH_URL.format(team_id=ids[team]))
                r.raise_for_status()
                found = parse_espn_returners(r.json())
            except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
                logger.warning("live returners: %s failed: %s", team, exc)
                out["errors"].append(f"{team}: {type(exc).__name__}")
                continue
            if found["PR"] or found["KR"]:
                out["returners"][team] = found
    finally:
        if own:
            client.close()
    return out


@st.cache_data(ttl=RETURNERS_TTL_S, show_spinner="Consultando regresadores (ESPN)…")
def get_live_returners(teams: tuple[str, ...]) -> dict[str, Any]:
    """Cached (1 h, shared across sessions) :func:`fetch_live_returners`."""
    return fetch_live_returners(teams)


def roster_index(rosters: pd.DataFrame | None) -> dict[str, Any]:
    """``{"by_team": {team: set(normalized names of ACT players)}, "positions": {(team, name):
    position}, "status": {(team, name): roster status}}`` (every listed player for the last two)."""
    idx: dict[str, Any] = {"by_team": {}, "positions": {}, "status": {}}
    if rosters is None or len(rosters) == 0:
        return idx
    for r in rosters.itertuples(index=False):
        idx["by_team"].setdefault(r.team, set())
        if r.roster_status == "ACT":
            idx["by_team"][r.team].add(r.norm_name)
        idx["positions"][(r.team, r.norm_name)] = r.position
        idx["status"][(r.team, r.norm_name)] = r.roster_status
    return idx
