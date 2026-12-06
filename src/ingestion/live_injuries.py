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
