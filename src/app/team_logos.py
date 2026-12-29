"""Official team logo URLs (ESPN's public CDN, which answers ``Access-Control-Allow-Origin: *``).

Only URLs live here: the browser downloads the images, and every place that shows one falls back to the
team abbreviation when it does not load.
"""

from __future__ import annotations

from html import escape

ESPN_LOGO_URL = "https://a.espncdn.com/i/teamlogos/nfl/{variant}/{abbr}.png"
# nflverse abbreviation -> ESPN abbreviation
ESPN_ABBR: dict[str, str] = {
    "ARI": "ari", "ATL": "atl", "BAL": "bal", "BUF": "buf", "CAR": "car", "CHI": "chi", "CIN": "cin", "CLE": "cle",
    "DAL": "dal", "DEN": "den", "DET": "det", "GB": "gb", "HOU": "hou", "IND": "ind", "JAX": "jax", "KC": "kc",
    "LA": "lar", "LAC": "lac", "LV": "lv", "MIA": "mia", "MIN": "min", "NE": "ne", "NO": "no", "NYG": "nyg",
    "NYJ": "nyj", "PHI": "phi", "PIT": "pit", "SEA": "sea", "SF": "sf", "TB": "tb", "TEN": "ten", "WAS": "wsh",
}
_ALIASES = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX", "OAK": "LV", "SD": "LAC", "STL": "LA"}
# navy / green single-colour marks that vanish on the dark theme: ESPN's official dark-background version
_DARK_VARIANT = {"DAL", "LA", "NYG", "NYJ"}


def _logo_url(team: str) -> str:
    return ESPN_LOGO_URL.format(variant="500-dark" if team in _DARK_VARIANT else "500", abbr=ESPN_ABBR[team])


TEAM_LOGOS: dict[str, str] = {team: _logo_url(team) for team in ESPN_ABBR}


def team_logo_url(team: str | None) -> str | None:
    """Logo URL for an nflverse (or ESPN / legacy) abbreviation; None if the team is unknown."""
    t = str(team or "").strip().upper()
    return TEAM_LOGOS.get(_ALIASES.get(t, t))


def logo_img(team: str, size: int = 28) -> str:
    """``<img>`` for Streamlit markdown, '' for an unknown team. ``alt`` is empty because the team name
    is always written next to it (and so a blocked image leaves no broken-image text)."""
    url = team_logo_url(team)
    if not url:
        return ""
    return (f"<img class='team-logo' src='{escape(url, quote=True)}' alt='' width='{int(size)}' height='{int(size)}' "
            f"style='width:{int(size)}px;height:{int(size)}px;object-fit:contain;vertical-align:middle'>")
