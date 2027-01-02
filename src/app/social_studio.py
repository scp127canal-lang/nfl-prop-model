"""📱 X / Twitter Thread Studio: a 6-post thread, a box-score card and an exportable package for one game.

Every number comes from the app's own data: the Monte Carlo run (10,000 trials), the devigged market
(rule 5), the point-in-time defensive tables and the "typical" (or "dynamic") snap-by-snap game, i.e. the one the replay
tab records as video. Nothing is estimated for the text: a metric the database does not have (e.g.
man / zone coverage while nflverse has not published participation data) is left out.

* :func:`build_thread` writes the six posts (Spanish / English), each within X's 280 weighted characters;
* picks chosen automatically need a realistic edge (:data:`PUBLISH_EDGE_PCT`) and a defense that backs them
  (:func:`matchup_lean`); anything else is only used when the user picks it;
* :func:`box_score_card` draws the 1200x1350 PNG;
* :func:`render_prop_infographic_png` draws the 1080x2280 player-prop card (:func:`build_prop_card` collects its
  numbers) and :func:`props_package_zip` bundles up to four of them with the post that carries them;
* :func:`package_zip` bundles ``thread.json`` + the PNG for ``scripts/publish_x_thread.py``.

No function here posts anything or spends API credits.
"""

from __future__ import annotations

import io
import itertools
import json
import math
import re
import zipfile
import zlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.app.snap_replay_component import BRAND, team_colors, team_name
from src.app.team_logos import team_logo_url
from src.evaluation import devig as dv
from src.models import game_sim as gs
from src.models import snap_sim as ss

MAX_CHARS = 280
LANGS = {"Español": "es", "English": "en"}
PACKAGE_VERSION = 1
THREAD_FILE, CARD_FILE = "thread.json", "box_score.png"
CARD_SIZE = (1200, 1350)
RUSH_DEF_GAMES = 10
PUBLISH_EDGE_PCT = (3.5, 9.5)                    # auto-selected picks: smaller is noise, larger looks like model error
LEAN_MIN, PRESSURE_MIN = 0.05, 0.10              # a defense this far from the league average points somewhere
PROP_STATS = ("pass_yds", "rush_yds", "reception_yds")
STAT_LABEL = {"en": {"pass_yds": "pass yds", "rush_yds": "rush yds", "reception_yds": "rec yds"}}


# ======================================================================================
# X character count
# ======================================================================================
_LIGHT = ((0, 4351), (8192, 8205), (8208, 8223), (8242, 8247))      # twitter-text weighted ranges (weight 1)
_URL = re.compile(r"https?://\S+")


def tweet_length(text: str) -> int:
    """X's weighted length: URLs count 23, Latin text 1, emoji / CJK / other symbols 2 per code point
    (joined emoji are counted per code point, so this never underestimates)."""
    urls = len(_URL.findall(text))
    rest = _URL.sub("", text)
    return 23 * urls + sum(1 if any(a <= ord(c) <= b for a, b in _LIGHT) else 2 for c in rest)


def fit_lines(lines: Sequence[tuple[str, int]], limit: int = MAX_CHARS) -> str:
    """Join ``(line, priority)`` rows; while the text is too long, drop the row with the highest priority
    number (last one first). Priority 0 rows are never dropped."""
    rows = list(lines)
    while True:
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(t for t, _ in rows)).strip()
        if tweet_length(text) <= limit:
            return text
        worst = max(p for _, p in rows)
        if worst == 0:
            raise ValueError(f"post is {tweet_length(text)} characters and nothing more can be dropped: {text!r}")
        del rows[max(i for i, (_, p) in enumerate(rows) if p == worst)]


# ======================================================================================
# Numbers
# ======================================================================================
def game_market(odds: pd.DataFrame, game_id: str, method: str = "shin",
                sharp_priority: Sequence[str] = dv.SHARP_BOOKS, spread_line: float | None = None,
                total_line: float | None = None) -> dict[str, Any]:
    """Devigged market of a game: moneyline win probability and the market's probability at the spread and total.
    ``spread_line`` / ``total_line`` (``market_lines``: the same the simulation and the replay use) set the lines;
    without them, the one most books quote. ``spread`` is the home margin the market expects (nflverse sign: + =
    home favoured). No quote at that line: no market probability for it."""
    num = lambda v: None if v is None or pd.isna(v) else float(v)  # noqa: E731
    out: dict[str, Any] = {"p_home": None, "p_away": None, "spread": num(spread_line), "total": num(total_line),
                           "p_home_cover": None, "p_over": None, "source": None}
    if odds is None or odds.empty or "game_id" not in odds:
        return out
    d = odds[(odds["game_id"] == game_id) & odds["market_key"].isin(["h2h", "spreads", "totals"])]
    if d.empty:
        return out
    home, away = str(d["home_team"].iloc[0]), str(d["away_team"].iloc[0])
    fair = dv.fair_probabilities(d, method, sharp_priority)
    ml = fair[fair["market_key"] == "h2h"].set_index("outcome_name")["fair_prob"] if len(fair) else pd.Series(dtype=float)
    if home in ml.index and away in ml.index:
        out.update(p_home=float(ml[home]), p_away=float(ml[away]),
                   source=str(fair.loc[fair["market_key"] == "h2h", "fair_source"].iloc[0]))
    sp = fair[(fair["market_key"] == "spreads") & (fair["outcome_name"] == home)].dropna(subset=["outcome_point"])
    if out["spread"] is not None:
        sp = sp[sp["outcome_point"] == -out["spread"]]
    if len(sp):
        r = sp.sort_values("n_books", ascending=False).iloc[0]
        out.update(spread=0.0 - float(r["outcome_point"]), p_home_cover=float(r["fair_prob"]))
    to = fair[(fair["market_key"] == "totals") & (fair["outcome_name"] == "Over")].dropna(subset=["outcome_point"])
    if out["total"] is not None:
        to = to[to["outcome_point"] == out["total"]]
    if len(to):
        r = to.sort_values("n_books", ascending=False).iloc[0]
        out.update(total=float(r["outcome_point"]), p_over=float(r["fair_prob"]))
    return out


def distributions(away_pts: np.ndarray, home_pts: np.ndarray, spread: float | None = None,
                  total: float | None = None) -> dict[str, Any]:
    """Shares of the simulated games behind posts 1 and 6 (pushes excluded from cover and over)."""
    a, h = np.asarray(away_pts, float), np.asarray(home_pts, float)
    m, t = h - a, h + a
    share = lambda x: float(np.mean(x))  # noqa: E731
    no_push = lambda x, line: share(x[x != line] > line) if (x != line).any() else 0.5  # noqa: E731
    return {"n": len(m), "p_home": share(m > 0) + share(m == 0) / 2, "p_away": share(m < 0) + share(m == 0) / 2,
            "one_score": share(np.abs(m) <= 8), "home_14": share(m >= 14), "away_7": share(m <= -7),
            "margin": float(np.median(m)), "total": float(np.median(t)),
            "home_cover": None if spread is None else no_push(m, spread),
            "over": None if total is None else no_push(t, total)}


def in_publish_band(edge: float) -> bool:
    """An edge (percentage points over the devigged market) believable enough to post: 3.5 to 9.5."""
    return PUBLISH_EDGE_PCT[0] <= round(float(edge), 6) <= PUBLISH_EDGE_PCT[1]


def top_props(sim: gs.SimResult, lines: pd.DataFrame | None, leans: Mapping[tuple[str, str], str] | None = None,
              n: int = 3) -> list[dict[str, Any]]:
    """The ``n`` main-line yardage props worth posting, one per player, by edge: our probability beats the
    devigged market by a realistic margin (:func:`in_publish_band`) and the defense backs that side
    (``leans``: (gsis_id, stat) -> :func:`matchup_lean`). ``lines``: ``state.game_main_lines``."""
    if lines is None or lines.empty:
        return []
    meta = sim.players.set_index("gsis_id")
    rows = []
    for r in lines.itertuples():
        if r.stat not in PROP_STATS or r.gsis_id not in sim.stats or r.stat not in sim.stats[r.gsis_id] or pd.isna(r.market_prob):
            continue
        for side, name, p, mk in (("O", "over", sim.prob_over(r.gsis_id, r.stat, r.line), float(r.market_prob)),
                                  ("U", "under", sim.prob_under(r.gsis_id, r.stat, r.line), 1 - float(r.market_prob))):
            if in_publish_band(100 * (p - mk)) and (leans or {}).get((r.gsis_id, r.stat)) == name:
                rows.append({"gsis_id": r.gsis_id, "name": ss.short_name(meta.at[r.gsis_id, "player_name"]), "stat": r.stat,
                             "side": side, "line": float(r.line), "prob": p, "market": mk})
    rows.sort(key=lambda x: x["market"] - x["prob"])
    seen: set[str] = set()
    return [x for x in rows if not (x["gsis_id"] in seen or seen.add(x["gsis_id"]))][:n]


def td_chances(sim: gs.SimResult, n: int = 8) -> list[dict[str, Any]]:
    """The ``n`` likeliest touchdown scorers (rushing or receiving) of the simulation."""
    meta = sim.players.set_index("gsis_id")
    rows = [{"gsis_id": pid, "name": str(meta.at[pid, "player_name"]), "team": str(meta.at[pid, "team"]),
             "prob": float((sim.sample(pid, "anytime_td") >= 1).mean())}
            for pid, s in sim.stats.items() if "anytime_td" in s]
    return sorted(rows, key=lambda x: -x["prob"])[:n]


def rush_defense(con: duckdb.DuckDBPyConnection, game_id: str, games: int = RUSH_DEF_GAMES) -> dict[str, dict[str, float]]:
    """defense -> yards per carry allowed over its last ``games`` games strictly before ``game_id``'s date
    (rule 3), with the league average over the same dates."""
    have = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    if not {"player_weekly", "schedules"} <= have:
        return {}
    df = con.execute("""
        WITH g AS (SELECT game_date, home_team, away_team FROM schedules WHERE game_id = ?),
        r AS (SELECT s.game_id, s.game_date, CASE WHEN w.team = s.home_team THEN s.away_team ELSE s.home_team END AS defense,
                     SUM(w.carries) AS car, SUM(w.rushing_yards) AS yds
              FROM player_weekly w JOIN schedules s USING (game_id)
              WHERE s.game_date < (SELECT game_date FROM g) AND w.team IN (s.home_team, s.away_team) GROUP BY ALL),
        last AS (SELECT * FROM r WHERE defense IN (SELECT home_team FROM g UNION ALL SELECT away_team FROM g)
                 QUALIFY ROW_NUMBER() OVER (PARTITION BY defense ORDER BY game_date DESC, game_id DESC) <= ?)
        SELECT defense, COUNT(*) AS n, SUM(yds) / NULLIF(SUM(car), 0) AS ypc,
               (SELECT SUM(yds) / NULLIF(SUM(car), 0) FROM r WHERE game_date >= (SELECT MIN(game_date) FROM last)) AS league
        FROM last GROUP BY defense""", [game_id, games]).df()
    return {str(r.defense): {"games": int(r.n), "ypc": float(r.ypc), "league": float(r.league)}
            for r in df.itertuples() if pd.notna(r.ypc) and pd.notna(r.league) and r.league > 0}


def box_line(snap: ss.SnapGame, side: str, gsis_id: str) -> dict[str, int]:
    """A player's exact box-score line in the replayed game (zeros if he recorded nothing), with the sacks
    he took."""
    vals = snap.box_score[side].get(gsis_id) or [0] * len(ss.BOX_FIELDS)
    line = {k: int(v) for k, v in zip(ss.BOX_FIELDS, vals)}
    line["sk"] = sum(p["play_type"] == "sack" and p["primary_player"] == gsis_id for p in snap.plays)
    return line


# ======================================================================================
# Context
# ======================================================================================
@dataclass
class ThreadData:
    """Everything the thread needs. ``sim`` is the scenario of the video (the What-If run when ``out`` is
    not empty, else ``base``) and ``snap`` its replayed game, typical or dynamic."""
    game_id: str
    away: str
    home: str
    base: gs.SimResult
    sim: gs.SimResult
    snap: ss.SnapGame
    market: dict[str, Any] = field(default_factory=dict)
    lines: pd.DataFrame | None = None
    out: list[str] = field(default_factory=list)            # gsis ids
    rush_def: dict[str, dict[str, float]] = field(default_factory=dict)
    leans: dict[tuple[str, str], str] = field(default_factory=dict)              # (gsis_id, stat) -> matchup_lean
    history: dict[tuple[str, str], list[float]] = field(default_factory=dict)    # (gsis_id, stat) -> values, newest first

    @property
    def dynamic(self) -> bool:
        """The replayed game is the open-script one (⚡), which the posts must not call typical."""
        return self.snap.scenario == "dynamic"

    def name(self, pid: str, short: bool = True) -> str:
        for s in (self.base, self.sim):
            hit = s.players.loc[s.players["gsis_id"] == pid, "player_name"]
            if len(hit):
                return ss.short_name(hit.iloc[0]) if short else str(hit.iloc[0])
        return str(pid)

    def side(self, team: str) -> str:
        return "away" if team == self.away else "home"

    def dist(self, sim: gs.SimResult | None = None) -> dict[str, Any]:
        t = (sim or self.sim).teams
        return distributions(t[self.away]["points"], t[self.home]["points"], self.market.get("spread"), self.market.get("total"))


def _p(x: float) -> str:
    return f"{100 * x:.0f}%"


def _ok(*xs: Any) -> bool:
    try:
        return all(x is not None and np.isfinite(float(x)) for x in xs)
    except (TypeError, ValueError):
        return False


def _n(k: int, one: str, many: str) -> str:
    return f"{k} {one if k == 1 else many}"


def _names(names: Sequence[str], conj: str) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + f" {conj} {names[-1]}"


# ======================================================================================
# Posts
# ======================================================================================
def _compose(head: str, bodies: Sequence[str], tail: str) -> str:
    """Headline, body and closing line, with the first of ``bodies`` (longest first) that fits in a post."""
    texts = ["\n\n".join(x for x in (head, b, tail) if x) for b in bodies]
    fit = next((t for t in texts if tweet_length(t) <= MAX_CHARS), None)
    if fit is None:
        raise ValueError(f"no version of the post fits in {MAX_CHARS} characters: {texts[-1]!r}")
    return fit


# Editorial voice of FourthDown. Each game keeps its own opening (:func:`_rotate`). The "edge" and "value" ones claim
# something, so they only enter the rotation when the numbers back it.
OPENINGS = {
    "en": {"market": ("How we see {a} vs. {h} playing out before kickoff — FourthDown vs. the market: ⬇️",
                      "Breaking down {a} at {h} — our projections vs. the current lines: ⬇️",
                      "{a} at {h}: here's where we land next to the betting market: ⬇️"),
           "edge": ("Where our model sees the edge in {a} vs. {h}: ⬇️",),
           "no_market": ("How we see {a} vs. {h} playing out before kickoff: ⬇️", "Breaking down {a} at {h} — our projections: ⬇️",
                         "{a} at {h}: here's what we expect: ⬇️")},
    "es": {"market": ("Así proyectamos el {a} vs. {h} antes del kickoff — FourthDown frente al mercado: ⬇️",
                      "Radiografía de {a} en {h} — nuestras proyecciones vs. las líneas actuales: ⬇️",
                      "{a} en {h}: lo que vemos nosotros y lo que dicen las casas: ⬇️"),
           "edge": ("Dónde ve ventaja nuestro modelo en el {a} vs. {h}: ⬇️",),
           "no_market": ("Así proyectamos el {a} vs. {h} antes del kickoff: ⬇️", "Radiografía de {a} en {h} — nuestras proyecciones: ⬇️",
                         "{a} en {h}: esto es lo que esperamos: ⬇️")}}
CLOSINGS = {"en": ("How the game script breaks down:", "The ways this one could go:", "What kind of game to expect:"),
            "es": ("Así se reparten los escenarios del partido:", "Los caminos que puede tomar este partido:", "Qué tipo de partido esperar:")}
# carousel: (one pick, several, several when the four lines are too long for it)
CAROUSEL_OPENINGS = {
    "en": {"value": (("{k} spot where our projections see real value on today's board: ⬇️", "{k} spots where our projections see real value on today's board: ⬇️",
                      "{k} spots where we see real value today: ⬇️"),
                     ("{k} player prop standing out in our matchup model today: ⬇️", "{k} player props standing out in our matchup model today: ⬇️",
                      "{k} props standing out in our model today: ⬇️"),
                     ("{k} number we think the books have a little off today: ⬇️", "{k} numbers we think the books have a little off today: ⬇️",
                      "{k} lines that look a little off to us: ⬇️")),
           "plain": (("{k} player prop we're watching today — our number next to the market's: ⬇️", "{k} player props we're watching today — our numbers next to the market's: ⬇️",
                      "{k} props we're watching today: ⬇️"),
                     ("{k} prop on our radar, and how it stacks up against the line: ⬇️", "{k} props on our radar, and how they stack up against the lines: ⬇️",
                      "{k} props on our radar today: ⬇️"),
                     ("A closer look at {k} player prop on today's board: ⬇️", "A closer look at {k} player props on today's board: ⬇️",
                      "A closer look at {k} props: ⬇️"))},
    "es": {"value": (("{k} jugada donde nuestras proyecciones ven valor real en la cartelera de hoy: ⬇️", "{k} jugadas donde nuestras proyecciones ven valor real en la cartelera de hoy: ⬇️",
                      "{k} jugadas donde vemos valor hoy: ⬇️"),
                     ("{k} player prop que destaca hoy en nuestro modelo de enfrentamientos: ⬇️", "{k} player props que destacan hoy en nuestro modelo de enfrentamientos: ⬇️",
                      "{k} props que destacan hoy: ⬇️"),
                     ("{k} línea que, para nosotros, las casas tienen algo desajustada hoy: ⬇️", "{k} líneas que, para nosotros, las casas tienen algo desajustadas hoy: ⬇️",
                      "{k} líneas que vemos desajustadas: ⬇️")),
           "plain": (("{k} player prop que seguimos hoy — nuestro número frente al del mercado: ⬇️", "{k} player props que seguimos hoy — nuestros números frente a los del mercado: ⬇️",
                      "{k} props que seguimos hoy: ⬇️"),
                     ("{k} prop en nuestro radar y cómo queda frente a la línea: ⬇️", "{k} props en nuestro radar y cómo quedan frente a las líneas: ⬇️",
                      "{k} props en nuestro radar hoy: ⬇️"),
                     ("Una mirada a fondo a {k} player prop de la cartelera de hoy: ⬇️", "Una mirada a fondo a {k} player props de la cartelera de hoy: ⬇️",
                      "Una mirada a {k} props de hoy: ⬇️"))}}


def _rotate(options: Sequence[Any], game_id: str, post: str) -> Any:
    """The game's own option for ``post``: always the same for a game, spread evenly between games."""
    return options[zlib.crc32(f"{post}|{game_id}".encode()) % len(options)]


def _versus(p: float, market: float | None) -> str:
    return _p(p) + (f" vs {_p(market)}" if _ok(market) else "")


def _post_summary(d: ThreadData, es: bool) -> str:
    """The hook: every line is our share of the simulated games against the devigged market's probability."""
    x, mk = d.dist(), d.market
    home_fav = x["p_home"] >= x["p_away"]
    fav, pf, pm = (d.home, x["p_home"], mk.get("p_home")) if home_fav else (d.away, x["p_away"], mk.get("p_away"))
    lines, gaps = [(f"{team_name(fav)} {'ganan' if es else 'win'}: {_versus(pf, pm)}", 0)], [(pf, pm)]
    if x["home_cover"] is not None:
        s, mc = float(mk["spread"]), mk.get("p_home_cover")
        team, line, p, m = (d.home, -s, x["home_cover"], mc) if s >= 0 else \
            (d.away, s, 1 - x["home_cover"], 1 - mc if _ok(mc) else None)
        lines.append((f"{team_name(team)} {'cubren' if es else 'cover'} {'PK' if line == 0 else f'{line:+g}'}: {_versus(p, m)}", 0))
        gaps.append((p, m))
    if x["over"] is not None:
        mo = mk.get("p_over")
        side, p, m = ("Over", x["over"], mo) if x["over"] >= 0.5 else ("Under", 1 - x["over"], 1 - mo if _ok(mo) else None)
        lines.append((f"{side} {mk['total']:g}: {_versus(p, m)}", 0))
        gaps.append((p, m))
    props = top_props(d.sim, d.lines, d.leans)
    lines += [(f"{q['name']} {q['side']}{q['line']:g} {STAT_LABEL['en'][q['stat']]}: {_versus(q['prob'], q['market'])}", 1 + i)
              for i, q in enumerate(props)]
    priced = [100 * abs(p - m) for p, m in gaps if _ok(m)]
    say = OPENINGS["es" if es else "en"]
    edge = bool(props) or any(in_publish_band(g) for g in priced)
    opening = _rotate(say["no_market"] if not (priced or props) else say["market"] + (say["edge"] if edge else ()), d.game_id, "summary")
    rows = [(opening.format(a=team_name(d.away), h=team_name(d.home)), 0)]
    if opening in say["edge"]:                               # the other openings already say what the two numbers are
        rows.append(("Nuestro % vs. el del mercado" if es else "Our % vs. the market's", 8))
    if d.out:
        rows.append((f"{'Sin' if es else 'Without'} {_names([d.name(p) for p in d.out], 'y' if es else 'and')}.", 0))
    video = ("Nuestra simulación, en video" if es else "Our simulated game, on video") if d.dynamic else \
        "El partido típico, en video" if es else "The typical game, on video"
    rows += [("", 0), *lines, ("", 0), ("🎬 " + video, 9)]
    return fit_lines(rows)


def build_what_if_tweet(d: ThreadData, es: bool) -> str:
    """Post 2, next to the box-score card: every number in it is on the card (:func:`card_data`). With players out it
    quotes the replayed game's lines of those who gain the most work, not a comparison with another single game:
    two simulated games differ by luck far more than by one absence."""
    if not d.out:
        s, a, h = d.snap, team_name(d.away), team_name(d.home)
        ends = ("Así termina el partido que simulamos" if es else "How the game we simulated ends") if d.dynamic else \
            "Así termina nuestro partido típico" if es else "How our typical game ends"
        rows = [(f"{ends}: {a} {s.away_score}, {h} {s.home_score}.", 0),
                ("", 0), (f"{'Los que más cerca están de anotar' if es else 'The likeliest to find the end zone'}:", 0)]
        rows += [(f"• {ss.short_name(t['name'])} ({team_name(t['team'])}): {_p(t['prob'])}", max(0, i - 1))
                 for i, t in enumerate(td_chances(d.sim, 5))]
        rows += [("", 0), ("📊 " + ("El box score completo, en la imagen" if es else "Full box score in the image"), 5)]
        return fit_lines(rows)
    who = _names([d.name(p) for p in d.out], "y" if es else "and")
    plural = len(d.out) > 1
    card = card_data(d)
    rows = [(f"{'¿Y si' if es else 'What if'} {who} {('no juegan' if plural else 'no juega') if es else ('sit' if plural else 'sits')}? "
             + (("Así queda el partido que simulamos:" if es else "Here's how the game we simulated ends:") if d.dynamic else
                "Así queda nuestro partido típico:" if es else "Here's how our typical game ends:"), 0),
            (f"{team_name(d.away)} {card['score']['away']}, {team_name(d.home)} {card['score']['home']}", 0), ("", 0)]
    tds = {t["gsis_id"]: _p(t["prob"]) for t in card["tds"]}
    for i, (pid, kind) in enumerate(card["featured"]):
        chance = "" if kind == "pressure" else f" ({tds[pid]} {'de anotar' if es else 'to score'})"
        rows.append((f"• {d.name(pid)}: {', '.join(_stat_line(card['box'][pid], kind, es))}{chance}", i))
    rows += [("", 0), ("📊 " + ("El box score completo, en la imagen" if es else "Full box score in the image"), 5)]
    return fit_lines(rows)


def _stat_line(b: Mapping[str, int], kind: str, es: bool) -> list[str]:
    """The parts of a box-score line: "18 acarreos", "86 yds", "1 TD"."""
    if kind == "pressure":
        return [f"{b['cmp']}/{b['att']}", f"{b['pass_yds']} yds", f"{b['pass_td']} TD", f"{b['int']} INT"]
    if kind == "receiving":
        return [_n(b["rec"], *(("recepción", "recepciones") if es else ("catch", "catches"))), f"{b['rec_yds']} yds", f"{b['rec_td']} TD"]
    return [_n(b["car"], *(("acarreo", "acarreos") if es else ("carry", "carries"))), f"{b['rush_yds']} yds", f"{b['rush_td']} TD"]


# how each of posts 3 to 5 introduces the video's line; it always says that the game is simulated
VIDEO_LEAD = {"es": {"pressure": "En nuestro partido simulado", "receiving": "En el partido que simulamos", "rushing": "En el video de nuestra simulación"},
              "en": {"pressure": "In our simulated game", "receiving": "In the game we simulated", "rushing": "In our simulation video"}}


def _video(d: ThreadData, team: str, pid: str, kind: str, es: bool) -> str:
    """What he did in the replayed game, word for word from its box score."""
    b = box_line(d.snap, d.side(team), pid)
    yd = lambda k: _n(k, "yarda" if es else "yard", "yardas" if es else "yards")  # noqa: E731
    conj, head = "y" if es else "and", VIDEO_LEAD["es" if es else "en"][kind]
    if kind == "pressure":
        parts = [f"{b['cmp']}/{b['att']}", yd(b["pass_yds"]), f"{b['pass_td']} TD", f"{b['int']} INT",
                 _n(b["sk"], "sack", "sacks")]
    elif kind == "receiving":
        parts = [_n(b["rec"], *(("recepción", "recepciones") if es else ("catch", "catches"))), yd(b["rec_yds"]), f"{b['rec_td']} TD"]
    else:
        parts = [_n(b["car"], *(("acarreo", "acarreos") if es else ("carry", "carries"))), yd(b["rush_yds"]), f"{b['rush_td']} TD"]
    return f"🎬 {head}: {_names(parts, conj)}."


def _than_league(rel: float, es: bool) -> str:
    """"12% más que" / "12% more than" / "lo mismo que"."""
    k = f"{abs(100 * rel):.0f}"
    if k == "0":
        return "lo mismo que" if es else "the same as"
    return f"{k}% {'más' if rel > 0 else 'menos'} que" if es else f"{k}% {'more' if rel > 0 else 'less'} than"


def _leader(d: ThreadData, team: str, kind: str) -> str | None:
    p = d.sim.players
    p = p[(p["team"] == team) & p["active"].astype(bool) & p["gsis_id"].isin(list(d.sim.stats))]
    if kind == "pressure":
        p = p[p["is_starting_qb"].astype(bool)]
    elif kind == "receiving":
        p = p[p["position"].isin(["WR", "TE"])].sort_values("target_share", ascending=False)
    else:
        p = p[p["position"] == "RB"].sort_values("carry_share", ascending=False)
    return str(p["gsis_id"].iloc[0]) if len(p) else None


LEADER_STAT = {"pressure": "pass_yds", "receiving": "reception_yds", "rushing": "rush_yds"}
_YARDS = {"es": {"pass_yds": "yds de pase", "reception_yds": "yds por aire", "rush_yds": "yds por tierra"},
          "en": {"pass_yds": "passing yards", "reception_yds": "receiving yards", "rush_yds": "rushing yards"}}


def _recent_form(d: ThreadData, pid: str, stat: str, es: bool) -> str | None:
    """His hit rate over today's line in the last ten games ("superó 66.5 ... en 6 de sus últimos 10
    partidos"), or his average when no book has a line. No subject, so it chains after his name."""
    vals = list(d.history.get((pid, stat)) or [])[:HIT_GAMES]
    if not vals:
        return None
    unit, n = _YARDS["es" if es else "en"][stat], len(vals)
    ln = d.lines[(d.lines["gsis_id"] == pid) & (d.lines["stat"] == stat)] if d.lines is not None and len(d.lines) else ()
    if len(ln):
        x = float(ln["line"].iloc[0])
        k = sum(v > x for v in vals)
        return f"superó {x:g} {unit} en {k} de sus últimos {n} partidos" if es else f"topped {x:g} {unit} in {k} of the last {n} games"
    return f"promedia {np.mean(vals):.0f} {unit} en sus últimos {n} partidos" if es else f"has averaged {np.mean(vals):.0f} {unit} over the last {n} games"


def _matchup(d: ThreadData, team: str, kind: str, es: bool) -> tuple[float, str, str] | None:
    """(strength, gsis_id, post) of ``team``'s offense against the opposing defense, or None."""
    pid = _leader(d, team, kind)
    if pid is None:
        return None
    opp = d.home if team == d.away else d.away
    foe, who, s = team_name(opp), d.name(pid), d.sim.scheme.get(team) or {}
    me = d.sim.players.set_index("gsis_id").loc[pid]
    form = _recent_form(d, pid, LEADER_STAT[kind], es)
    extra, role = "", ""
    if kind == "pressure":
        if not s.get("usable") or not _ok(s.get("hit_sack_rate"), s.get("league_hit_sack_rate")) or float(s["league_hit_sack_rate"]) <= 0:
            return None
        rel = float(s["hit_sack_rate"]) / float(s["league_hit_sack_rate"]) - 1
        rate = _p(float(s["hit_sack_rate"]))
        head = f"🛡️ El duelo clave: {who} frente a la defensiva de los {foe}" if es else f"🛡️ The matchup: {who} vs. the {foe} defense"
        lg = _p(float(s["league_hit_sack_rate"]))
        fact = (f"Los {foe} capturan o golpean al QB en {rate} de los dropbacks (liga: {lg})." if es
                else f"The {foe} sack or hit the QB on {rate} of dropbacks (league: {lg}).")
    elif kind == "receiving":
        if not s.get("usable") or not _ok(s.get("short_ypa_ratio"), s.get("deep_ypa_ratio")):
            return None
        sh, dp = float(s["short_ypa_ratio"]) - 1, float(s["deep_ypa_ratio"]) - 1
        rel = max(sh, dp, key=abs)
        head = f"🎯 Por aire: {who} contra la secundaria de los {foe}" if es else f"🎯 Through the air: {who} against the {foe} secondary"
        fact = (f"Por intento, los {foe} ceden {_than_league(sh, es)} la liga en corto y {_than_league(dp, es).removesuffix(' que')} en profundo." if es
                else f"Per attempt, the {foe} give up {_than_league(sh, es)} the league on short throws and "
                     f"{_than_league(dp, es).removesuffix(' than').removesuffix(' as')} deep.")
        if _ok(s.get("man_coverage_rate"), s.get("zone_coverage_rate")):
            m, z = _p(float(s["man_coverage_rate"])), _p(float(s["zone_coverage_rate"]))
            extra = f" Juegan {m} man y {z} zona." if es else f" They play {m} man and {z} zone."
        role = f"recibe {_p(float(me['target_share']))} de los targets" if es else f"draws {_p(float(me['target_share']))} of the targets"
    else:
        r = d.rush_def.get(opp)
        if not r:
            return None
        rel = r["ypc"] / r["league"] - 1
        head = f"🏃 En las trincheras: {who} contra el frente de los {foe}" if es else f"🏃 In the trenches: {who} against the {foe} front"
        fact = (f"Los {foe} ceden {r['ypc']:.1f} yardas por acarreo en sus últimos {r['games']} juegos (liga: {r['league']:.1f})." if es
                else f"The {foe} allow {r['ypc']:.1f} yards per carry over their last {r['games']} games (league: {r['league']:.1f}).")
        role = f"lleva {_p(float(me['carry_share']))} de los acarreos" if es else f"takes {_p(float(me['carry_share']))} of the carries"
    say = lambda *xs: f" {who} " + (" y " if es else " and ").join(x for x in xs if x) + "." if any(xs) else ""  # noqa: E731
    bodies = [fact + extra + say(role, form), fact + extra + say(form), fact + say(role, form), fact + say(form), fact + say(role), fact]
    return abs(rel), pid, _compose(head, bodies, _video(d, team, pid, kind, es))


def _projection(d: ThreadData, team: str, kind: str, es: bool) -> tuple[float, str, str] | None:
    """Fallback without a usable defensive metric: the simulated median and 10-90% range next to the video line."""
    pid, stat = _leader(d, team, kind), LEADER_STAT[kind]
    if pid is None or stat not in d.sim.stats[pid]:
        return None
    lo, mid, hi = np.percentile(d.sim.sample(pid, stat), [10, 50, 90])
    who, foe, unit = d.name(pid), team_name(d.home if team == d.away else d.away), _YARDS["es" if es else "en"][stat]
    head = f"📈 Qué esperar de {who} contra los {foe}" if es else f"📈 What to expect from {who} against the {foe}"
    fact = (f"Proyectamos unas {mid:.0f} {unit}, con un rango realista de {lo:.0f} a {hi:.0f}." if es
            else f"We project about {mid:.0f} {unit}, with a realistic range of {lo:.0f} to {hi:.0f}.")
    form = _recent_form(d, pid, stat, es)
    return 0.0, pid, _compose(head, ([f"{fact} {who} {form}."] if form else []) + [fact], _video(d, team, pid, kind, es))


def _posts_matchups(d: ThreadData, es: bool) -> list[str]:
    """One post each on pass rush, coverage and run defense: the team facing the more extreme defense."""
    posts = []
    for kind in ("pressure", "receiving", "rushing"):
        found = [m for t in (d.away, d.home) if (m := _matchup(d, t, kind, es))] or \
                [m for t in (d.home, d.away) if (m := _projection(d, t, kind, es))]
        if not found:
            raise ValueError(f"no active player to write the {kind} post")
        posts.append(max(found, key=lambda m: m[0])[2])
    return posts


def _post_distribution(d: ThreadData, es: bool) -> str:
    x, a, h = d.dist(), team_name(d.away), team_name(d.home)
    m = x["margin"]
    who = h if m > 0 else a
    margin = ("empate" if es else "tie") if m == 0 else f"{who} {'por' if es else 'by'} {abs(m):g}"
    head = "📊 " + _rotate(CLOSINGS["es" if es else "en"], d.game_id, "distribution")
    if es:
        rows = [head, "", f"• Partido de 1 posesión: {_p(x['one_score'])}",
                f"• {h} ganan por 14+: {_p(x['home_14'])}", f"• {a} ganan por 7+: {_p(x['away_7'])}",
                f"• Margen típico: {margin}", f"• Total típico: {x['total']:g} puntos"]
    else:
        rows = [head, "", f"• One-score game: {_p(x['one_score'])}",
                f"• {h} win by 14+: {_p(x['home_14'])}", f"• {a} win by 7+: {_p(x['away_7'])}",
                f"• Typical margin: {margin}", f"• Typical total: {x['total']:g} points"]
    return fit_lines([(r, 0) for r in rows])


def build_thread(d: ThreadData, lang: str = "es") -> list[dict[str, Any]]:
    """The six posts: ``{"n", "kind", "text", "media"}`` (media: ``video`` / ``box_score`` / None)."""
    if lang not in LANGS.values():
        raise ValueError(f"lang must be one of {sorted(LANGS.values())}")
    es = lang == "es"
    texts = [_post_summary(d, es), build_what_if_tweet(d, es), *_posts_matchups(d, es), _post_distribution(d, es)]
    kinds = ["summary", "what_if" if d.out else "dynamic_box" if d.dynamic else "typical_box", "pass_rush", "coverage", "run_defense", "distribution"]
    media = ["video", "box_score", None, None, None, None]
    return [{"n": i + 1, "kind": k, "text": t, "media": m} for i, (k, t, m) in enumerate(zip(kinds, texts, media))]


# ======================================================================================
# Box-score card (PNG)
# ======================================================================================
FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"      # Teko and Inter, SIL Open Font License
BG, PANEL, TEXT, MUTED, GOLD = "#070A10", "#0F141D", "#E9EEF5", "#8A94A6", "#F2C14E"


@lru_cache(maxsize=128)
def _font(family: str, size: int, weight: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        f = ImageFont.truetype(str(FONT_DIR / f"{family}.ttf"), size)
        f.set_variation_by_axes([weight] if family == "Teko" else [14, weight])
        return f
    except OSError:
        return ImageFont.load_default(size)


def _rgb(h: str) -> tuple[int, int, int]:
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))  # type: ignore[return-value]


def _readable(h: str) -> tuple[int, int, int]:
    """Team colour lightened when it is too dark for text on the dark card."""
    c = _rgb(h)
    if (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255 >= 0.42:
        return c
    return tuple(round(v + (255 - v) * 0.55) for v in c)  # type: ignore[return-value]


def _shrink_text(draw: ImageDraw.ImageDraw, text: str, family: str, size: int, weight: int, width: float):
    while size > 12 and draw.textlength(text, font=_font(family, size, weight)) > width:
        size -= 1
    return _font(family, size, weight)


def _cut(draw: ImageDraw.ImageDraw, text: str, font, width: float) -> str:
    if draw.textlength(text, font=font) <= width:
        return text
    while len(text) > 1 and draw.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text + "…"


def _signature(dr: ImageDraw.ImageDraw, x: float, y: float, size: int) -> float:
    """The FourthDown signature on a dark footer, left-aligned at ``x`` and centred on ``y``; returns its right end."""
    font = _font("Teko", size, 700)
    for text, color in BRAND:
        dr.text((x, y), text, font=font, fill=color, anchor="lm")
        x += dr.textlength(text, font=font)
    return x


def card_title(d: ThreadData) -> str:
    if not d.out:
        return "DYNAMIC GAME SIM" if d.dynamic else "TYPICAL GAME SIM"
    names = [d.name(p).upper() for p in d.out]
    return f"IF {' & '.join(names)} {'SITS' if len(names) == 1 else 'SIT'}"


def card_tables(snap: ss.SnapGame, side: str) -> list[tuple[str, list[str], list[list[str]]]]:
    """(title, column heads, rows) of a side's complete PASSING / RUSHING / RECEIVING tables."""
    rows = {pid: box_line(snap, side, pid) for pid in snap.box_score[side]}
    name = lambda pid: _initial(snap.names.get(pid, pid))  # noqa: E731
    pick = lambda has, key: sorted((p for p in rows if rows[p][has] > 0), key=lambda p: (-rows[p][key], name(p)))  # noqa: E731
    get = lambda p, *ks: [str(rows[p][k]) for k in ks]  # noqa: E731
    passers = sorted((p for p in rows if rows[p]["att"] or rows[p]["sk"]), key=lambda p: -rows[p]["pass_yds"])
    return [("PASSING", ["C/ATT", "YDS", "TD", "INT", "SK"],
             [[name(p), f"{rows[p]['cmp']}/{rows[p]['att']}", *get(p, "pass_yds", "pass_td", "int", "sk")] for p in passers]),
            ("RUSHING", ["CAR", "YDS", "TD"], [[name(p), *get(p, "car", "rush_yds", "rush_td")] for p in pick("car", "rush_yds")]),
            ("RECEIVING", ["TGT", "REC", "YDS", "TD"],
             [[name(p), *get(p, "tgt", "rec", "rec_yds", "rec_td")] for p in pick("tgt", "rec_yds")])]


WHAT_IF_PLAYERS = 4


def card_data(d: ThreadData) -> dict[str, Any]:
    """What the box-score card draws: ``score`` and ``box`` (gsis_id -> integer line) of the replayed game, the same
    ``tables`` as strings, and ``tds``, the eight touchdown chances over all the simulations.

    ``featured`` (players out only): (gsis_id, kind of line) of the starting quarterback of the team that misses
    somebody and of the team-mates whose projection grows the most, if they have a line in this game. Post 2
    quotes them, so they are always among ``tds``."""
    snap, chances = d.snap, td_chances(d.sim, len(d.sim.stats))
    box = {pid: box_line(snap, side, pid) for side in ("away", "home") for pid in snap.box_score[side]}
    featured: list[tuple[str, str]] = []
    if d.out:
        pl = d.sim.players
        teams = list(dict.fromkeys(d.base.players.set_index("gsis_id").loc[d.out, "team"]))
        for team in teams:
            qb = pl[(pl["team"] == team) & pl["is_starting_qb"].astype(bool)]["gsis_id"]
            featured += [(str(x), "pressure") for x in qb if box.get(x, {}).get("att")][:1]
        imp = gs.what_if_impact(d.base, d.sim, d.out)
        if len(imp):
            imp = imp[imp["team"].isin(teams) & (imp["status"] != "OUT") & (imp["position"] != "QB") & (imp["delta_yds"] >= 0.5)]
            scored = {t["gsis_id"] for t in chances}
            for r in imp.sort_values("delta_yds", ascending=False).itertuples():
                b = box.get(r.gsis_id)
                if b and r.gsis_id in scored and (b["car"] or b["rec"]):
                    featured.append((r.gsis_id, "rushing" if b["car"] and (r.position == "RB" or not b["rec"]) else "receiving"))
        featured = featured[:WHAT_IF_PLAYERS]
    quoted = {pid for pid, kind in featured if kind != "pressure"}
    tds = [t for t in chances if t["gsis_id"] in quoted]
    tds += [t for t in chances if t["gsis_id"] not in quoted][:8 - len(tds)]
    return {"score": {"away": snap.away_score, "home": snap.home_score}, "box": box,
            "tables": {s: card_tables(snap, s) for s in ("away", "home")}, "featured": featured,
            "tds": sorted(tds, key=lambda t: -t["prob"]), "note": f"Simulated box score · TD% from {d.sim.n_trials:,} sims"}


def _initial(full: str) -> str:
    first = str(full).split(" ")[0]
    return f"{first[:1]}. {ss.short_name(full)}" if " " in str(full) else str(full)


def box_score_card(d: ThreadData, logo: Callable[[str], bytes | None] = lambda url: None) -> bytes:
    """The 1200x1350 PNG of :func:`card_data`: the box score of the replayed game. ``logo(url)`` returns the logo's bytes, or None to draw the abbreviation badge."""
    W, H = CARD_SIZE
    colors = {"away": team_colors(d.away, 0)[0], "home": team_colors(d.home, 1)[0]}
    teams = {"away": d.away, "home": d.home}
    img = Image.new("RGB", (W, H), BG)
    glow = Image.new("RGB", (W, H), BG)
    g = ImageDraw.Draw(glow)
    for side, cx in (("away", 190), ("home", W - 190)):
        g.ellipse((cx - 260, -40, cx + 260, 400), fill=tuple(round(v * 0.75) for v in _rgb(colors[side])))
    img = Image.blend(img, glow.filter(ImageFilter.GaussianBlur(110)), 0.8)
    dr = ImageDraw.Draw(img)
    teko, inter = (lambda s, w=700: _font("Teko", s, w)), (lambda s, w=600: _font("Inter", s, w))

    data = card_data(d)
    title = card_title(d)
    dr.text((W / 2, 62), title, font=_shrink_text(dr, title, "Teko", 84, 700, W - 120), fill=TEXT, anchor="mm")
    dr.text((W / 2, 112), f"SIMULATED BOX SCORE  ·  {team_name(d.away).upper()} @ {team_name(d.home).upper()}",
            font=inter(20, 700), fill=GOLD, anchor="mm")
    score = data["score"]
    for side, cx, sx in (("away", 190, 435), ("home", W - 190, W - 435)):
        team, pasted = teams[side], False
        url = team_logo_url(team)
        raw = logo(url) if url else None
        if raw:
            try:
                lg = Image.open(io.BytesIO(raw)).convert("RGBA")
                lg.thumbnail((170, 170), Image.Resampling.LANCZOS)
                img.paste(lg, (round(cx - lg.width / 2), round(222 - lg.height / 2)), lg)
                pasted = True
            except OSError:
                pass
        if not pasted:
            dr.rounded_rectangle((cx - 68, 154, cx + 68, 290), 28, fill=_rgb(colors[side]), outline="#FFFFFF", width=2)
            dr.text((cx, 228), team, font=teko(74), fill="#FFFFFF", anchor="mm")
        dr.text((cx, 322), team_name(team), font=inter(26, 700), fill=TEXT, anchor="mm")
        dr.text((sx, 236), str(score[side]), font=teko(176), anchor="mm",
                fill=TEXT if score[side] >= score["home" if side == "away" else "away"] else "#6B7486")
    dr.rectangle((W / 2 - 3, 200, W / 2 + 3, 262), fill="#3A4250")

    # tables: one column per team, the row height adapts so the longest side always fits
    top, bottom, gap, colw = 362, 1088, 24, (W - 40 * 2 - 24) // 2
    tables = data["tables"]
    units = max(sum(1.35 + max(len(rows), 1) for _, _, rows in t) for t in tables.values())
    rh = min(37.0, (bottom - top - 24 - 2 * 14) / units)
    fs = max(11, min(20, int(rh * 0.6)))
    for side, x in (("away", 40), ("home", 40 + colw + gap)):
        dr.rounded_rectangle((x, top, x + colw, bottom), 18, fill=PANEL, outline="#1D2430", width=1)
        dr.rounded_rectangle((x, top, x + colw, top + 6), 3, fill=_rgb(colors[side]))
        y = top + 16
        for name, heads, rows in tables[side]:
            cw = 62 if len(heads) == 5 else 66
            right = [x + colw - 18 - cw * (len(heads) - 1 - k) for k in range(len(heads))]
            dr.text((x + 18, y + rh * 0.7), name, font=_font("Teko", int(fs * 1.5), 700), fill=_readable(colors[side]), anchor="lm")
            for k, hd in enumerate(heads):
                dr.text((right[k], y + rh * 0.7), hd, font=inter(max(10, fs - 5), 700), fill=MUTED, anchor="rm")
            y += rh * 1.35
            first = min(right) - (74 if len(heads) == 5 else 56)
            for i, row in enumerate(rows or [["—"]]):
                if i % 2 == 0:
                    dr.rounded_rectangle((x + 10, y, x + colw - 10, y + rh), 6, fill="#141A25")
                f = inter(fs, 600)
                dr.text((x + 18, y + rh / 2), _cut(dr, row[0], f, first - x - 18), font=f, fill=TEXT, anchor="lm")
                for k, v in enumerate(row[1:]):
                    hot = heads[k] == "TD" and v != "0"
                    dr.text((right[k], y + rh / 2), v, font=inter(fs, 700 if hot else 500), fill=GOLD if hot else TEXT, anchor="rm")
                y += rh
            y += 14

    # touchdown bar
    y0 = 1108
    dr.text((40, y0 + 18), "CHANCE TO SCORE A TD", font=teko(38), fill=TEXT, anchor="lm")
    dr.text((W - 40, y0 + 18), f"{d.sim.n_trials:,} simulations", font=inter(18, 600), fill=MUTED, anchor="rm")
    cw, ch = (W - 80 - 3 * 12) / 4, 74
    for i, t in enumerate(data["tds"]):
        x, y = 40 + (i % 4) * (cw + 12), y0 + 44 + (i // 4) * (ch + 10)
        c = colors["away" if t["team"] == d.away else "home"]
        dr.rounded_rectangle((x, y, x + cw, y + ch), 12, fill=PANEL, outline="#1D2430", width=1)
        dr.text((x + 14, y + 28), _cut(dr, _initial(t["name"]), inter(19, 700), cw - 100), font=inter(19, 700), fill=TEXT, anchor="lm")
        dr.text((x + cw - 14, y + 30), _p(t["prob"]), font=teko(38), fill=_readable(c), anchor="rm")
        dr.rounded_rectangle((x + 14, y + 54, x + cw - 14, y + 62), 4, fill="#222A37")
        dr.rounded_rectangle((x + 14, y + 54, x + 14 + max(8, (cw - 28) * min(t["prob"], 1)), y + 62), 4, fill=_rgb(c))
    end = _signature(dr, 40, H - 17, 34)
    dr.text((W - 40, H - 20), data["note"], font=_shrink_text(dr, data["note"], "Inter", 16, 500, W - 60 - end), fill=MUTED, anchor="rm")
    out = io.BytesIO()
    img.save(out, "PNG", optimize=True)
    return out.getvalue()


# ======================================================================================
# Package for scripts/publish_x_thread.py
# ======================================================================================
def video_basename(away: str, home: str) -> str:
    """Name (without extension) of the file the replay's 'Exportar Video' button downloads."""
    return f"{away}_at_{home}_sim"


def thread_package(d: ThreadData, tweets: Sequence[Mapping[str, Any]], lang: str) -> dict[str, Any]:
    v = video_basename(d.away, d.home)
    return {"version": PACKAGE_VERSION, "game_id": d.game_id, "away": d.away, "home": d.home, "lang": lang,
            "n_trials": int(d.sim.n_trials), "scenario": "what_if" if d.out else "dynamic" if d.dynamic else "typical",
            "game_mode": "dynamic" if d.dynamic else "typical",
            "out": [d.name(p, short=False) for p in d.out],
            "video_score": {"away": d.snap.away_score, "home": d.snap.home_score, "seed": d.snap.seed},
            "media": {"box_score": CARD_FILE, "video": [f"{v}.mp4", f"{v}.webm"]},
            "tweets": [dict(t) for t in tweets]}


def package_zip(package: Mapping[str, Any], png: bytes) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(THREAD_FILE, json.dumps(package, ensure_ascii=False, indent=2))
        z.writestr(CARD_FILE, png)
    return out.getvalue()


# ======================================================================================
# Player-prop infographic (1080x2280 PNG)
# ======================================================================================
PROP_CARD_SIZE = (1080, 2280)
MAX_PROP_CARDS = 4                               # X takes up to four images per post
# stat -> (label on the card, short unit, player_weekly columns summed, ladder step, kind of volume)
PROP_CARD_STATS: dict[str, tuple[str, str, tuple[str, ...], float, str]] = {
    "pass_yds": ("passing yards", "pass yds", ("passing_yards",), 5, "pass"),
    "pass_tds": ("passing touchdowns", "pass TD", ("passing_tds",), 1, "pass"),
    "pass_completions": ("completions", "comp", ("completions",), 1, "pass"),
    "pass_attempts": ("pass attempts", "att", ("attempts",), 1, "pass"),
    "pass_interceptions": ("interceptions", "INT", ("passing_interceptions",), 1, "pass"),
    "rush_yds": ("rushing yards", "rush yds", ("rushing_yards",), 5, "rush"),
    "rush_attempts": ("rushing attempts", "carries", ("carries",), 1, "rush"),
    "reception_yds": ("receiving yards", "rec yds", ("receiving_yards",), 5, "rec"),
    "receptions": ("receptions", "rec", ("receptions",), 1, "rec"),
    "rush_reception_yds": ("rush + rec yards", "rush+rec yds", ("rushing_yards", "receiving_yards"), 5, "both"),
    "anytime_td": ("touchdowns", "TD", ("rushing_tds", "receiving_tds"), 1, "both"),
}
HIT_GAMES, SHARE_GAMES, MIN_DEF_GAMES = 10, 5, 4
SKILL_GAMES_TABLE = "skill_games"                # deploy DB: snap_counts reduced to who took an offensive snap
BOOKS = {"draftkings": "DraftKings", "fanduel": "FanDuel", "betmgm": "BetMGM", "williamhill_us": "Caesars", "betrivers": "BetRivers",
         "espnbet": "ESPN BET", "betonlineag": "BetOnline", "lowvig": "LowVig", "mybookieag": "MyBookie", "betus": "BetUS",
         "hardrockbet": "Hard Rock Bet", "ballybet": "Bally Bet", "betparx": "betPARX", "fliff": "Fliff"}
_DVP = {("QB", "pass"): "dvp_qb_pass_ratio", ("QB", "rush"): "dvp_qb_rush_ratio", ("RB", "rush"): "dvp_rb_rush_ratio",
        ("RB", "rec"): "dvp_rb_rec_ratio", ("WR", "rec"): "dvp_wr_rec_ratio", ("TE", "rec"): "dvp_te_rec_ratio"}


@dataclass
class Metric:
    """A big number with its bar: ``amount`` is drawn against ``base`` (the grey reference bar)."""
    value: str
    caption: str
    amount: float
    base: float
    base_label: str


@dataclass
class PropCard:
    """One prop's numbers, ready to draw. ``history``: the player's games before kickoff, newest first
    (``date``, ``season``, ``opp``, ``home``, ``value``); ``samples``: his simulated values."""
    game_id: str
    away: str
    home: str
    kickoff: str
    gsis_id: str
    player: str
    team: str
    position: str
    stat: str
    side: str                                    # Over | Under
    line: float
    american: float
    samples: np.ndarray
    history: pd.DataFrame
    season: int
    book: str | None = None
    fair_prob: float | None = None               # devigged market probability of the pick
    headline: str = ""
    metrics: list[Metric] = field(default_factory=list)                # the defense, the player's role
    context: list[tuple[str, str]] = field(default_factory=list)       # (label, value)
    weather: str = ""
    outs: dict[str, list[str]] = field(default_factory=dict)            # team -> "Name (POS)"
    doubts: str = ""                                                    # doubtful / questionable
    injury_report: bool = False                                         # False: none published for the week yet
    headshots: list[str] = field(default_factory=list)                 # candidate URLs, best first

    @property
    def opponent(self) -> str:
        return self.home if self.team == self.away else self.away

    @property
    def label(self) -> str:
        return PROP_CARD_STATS[self.stat][0]

    def hit(self, value: float) -> bool:
        return value > self.line if self.side == "Over" else value < self.line

    def prob(self, line: float | None = None) -> float:
        """Share of the simulations on the picked side of ``line`` (a push is on neither)."""
        x, ln = self.samples, self.line if line is None else line
        return float(np.mean(x > ln if self.side == "Over" else x < ln))

    @property
    def break_even(self) -> float:
        return float(1 / dv.american_to_decimal(self.american))

    def ladder(self) -> list[tuple[float, float]]:
        """Four (line, probability) rows: two steps under the line, one step under, the line, one over.
        Lines below 0.5 do not exist, so low lines continue upwards instead."""
        step = PROP_CARD_STATS[self.stat][3]
        lines = [self.line + k * step for k in (-2, -1, 0, 1, 2, 3)]
        return [(ln, self.prob(ln)) for ln in [v for v in lines if v >= 0.5][:4]]


def _have(con: duckdb.DuckDBPyConnection) -> set[str]:
    return {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}


def _sum_expr(con: duckdb.DuckDBPyConnection, columns: Sequence[str]) -> str | None:
    """SQL sum of the ``player_weekly`` columns that exist, None when none does."""
    have = {r[0] for r in con.execute("DESCRIBE player_weekly").fetchall()}
    return " + ".join(f"COALESCE(w.{c}, 0)" for c in columns if c in have) or None


def prop_history(con: duckdb.DuckDBPyConnection, gsis_id: str, stat: str, game_id: str) -> pd.DataFrame:
    """Every game he played strictly before ``game_id``'s date (rule 3), newest first. nflverse has no stat
    row for a game he played without a target or a carry: those come from the snap counts and count as 0."""
    expr = _sum_expr(con, PROP_CARD_STATS[stat][2])
    if expr is None:
        return pd.DataFrame({c: [] for c in ("date", "season", "opp", "home", "value", "game_id", "team")})
    have = _have(con)
    snaps = f"SELECT game_id, team FROM {SKILL_GAMES_TABLE} WHERE gsis_id = $pid" if SKILL_GAMES_TABLE in have else \
        "SELECT game_id, team FROM snap_counts WHERE gsis_id = $pid AND offense_snaps > 0" if "snap_counts" in have else None
    zeros = f"UNION ALL SELECT z.game_id, z.team, 0 FROM ({snaps}) z WHERE z.game_id NOT IN (SELECT game_id FROM w)" if snaps else ""
    return con.execute(f"""
        WITH w AS (SELECT w.game_id, w.team, {expr} AS value FROM player_weekly w WHERE w.gsis_id = $pid),
        a AS (SELECT * FROM w {zeros})
        SELECT CAST(s.game_date AS DATE) AS date, s.season, CASE WHEN a.team = s.home_team THEN s.away_team ELSE s.home_team END AS opp,
               a.team = s.home_team AS home, CAST(a.value AS DOUBLE) AS value, a.game_id, a.team
        FROM a JOIN schedules s USING (game_id)
        WHERE s.game_date < (SELECT game_date FROM schedules WHERE game_id = $gid) AND a.team IN (s.home_team, s.away_team)
        ORDER BY s.game_date DESC, a.game_id""", {"pid": gsis_id, "gid": game_id}).df()


def allowed_to_position(con: duckdb.DuckDBPyConnection, stat: str | Sequence[str], position: str, game_id: str) -> pd.DataFrame:
    """defense -> games, ``per_game`` of ``stat`` (or of the sum of ``player_weekly`` columns) allowed to the position, ``ratio`` to the league average and
    ``rank`` (1 = allows the most): this season before the game, or the last 365 days until every defense has
    :data:`MIN_DEF_GAMES` games."""
    empty = pd.DataFrame(columns=["games", "per_game", "ratio", "rank", "this_season"])
    expr = _sum_expr(con, PROP_CARD_STATS[stat][2] if isinstance(stat, str) else stat)
    if expr is None:
        return empty
    pos = "w.position IN ('RB', 'FB')" if position == "RB" else "w.position = $pos"
    params = {"gid": game_id} | ({} if position == "RB" else {"pos": position})
    df = con.execute(f"""
        WITH g AS (SELECT season, game_date FROM schedules WHERE game_id = $gid)
        SELECT CASE WHEN w.team = s.home_team THEN s.away_team ELSE s.home_team END AS defense, s.game_id, s.season,
               SUM(CASE WHEN {pos} THEN {expr} ELSE 0 END) AS v
        FROM player_weekly w JOIN schedules s USING (game_id), g
        WHERE s.game_date < g.game_date AND s.game_date >= g.game_date - INTERVAL 365 DAY AND w.team IN (s.home_team, s.away_team)
        GROUP BY ALL""", params).df()
    if df.empty:
        return empty
    season = con.execute("SELECT season FROM schedules WHERE game_id = ?", [game_id]).fetchone()[0]
    now = df[df["season"] == season]
    use_now = len(now) > 0 and now.groupby("defense").size().min() >= MIN_DEF_GAMES
    out = (now if use_now else df).groupby("defense")["v"].agg(games="size", per_game="mean")
    out["ratio"] = out["per_game"] / max(float(out["per_game"].mean()), 1e-9)
    out["rank"] = out["per_game"].rank(ascending=False, method="min").astype(int)
    return out.assign(this_season=use_now)


def matchup_signals(con: duckdb.DuckDBPyConnection, stat: str, position: str, defense: str, game_id: str) -> list[tuple[str, float, int]]:
    """What stands out in the defense for this market, all before the game: (source, difference from the league,
    +1 backs the over / -1 the under). Sources: ``allowed`` (this stat, to the position), ``dvp``
    (opponent-adjusted yards; not for attempts or interceptions) and ``pressure`` (sack or hit rate; the
    quarterback's passing markets except attempts). Man / zone rates alone favour neither side, so they are left out."""
    pos = "RB" if position == "FB" else position
    out: list[tuple[str, float, int]] = []

    def vote(source: str, rel: float, least: float, sign: int = 1) -> None:
        if abs(rel) >= least:
            out.append((source, rel, sign if rel > 0 else -sign))
    allowed = allowed_to_position(con, stat, pos, game_id)
    if defense in allowed.index:
        vote("allowed", float(allowed.loc[defense, "ratio"]) - 1, LEAN_MIN)
    have, kind = _have(con), PROP_CARD_STATS[stat][4]
    dvp = _DVP.get((pos, "rush" if kind == "both" and pos == "RB" else "rec" if kind == "both" else kind))
    if dvp and "defense_vs_position" in have and stat not in ("pass_interceptions", "pass_attempts", "rush_attempts"):
        r = con.execute(f"SELECT {dvp} FROM defense_vs_position WHERE game_id = ? AND team = ?", [game_id, defense]).fetchone()
        if r and _ok(r[0]):
            vote("dvp", float(r[0]) - 1, LEAN_MIN)
    if kind == "pass" and stat != "pass_attempts" and "defense_scheme" in have:
        r = con.execute("SELECT hit_sack_rate, league_hit_sack_rate FROM defense_scheme WHERE game_id = ? AND team = ?",
                        [game_id, defense]).fetchone()
        if r and _ok(*r) and float(r[1]) > 0:
            vote("pressure", float(r[0]) / float(r[1]) - 1, PRESSURE_MIN, 1 if stat == "pass_interceptions" else -1)
    return out


def matchup_lean(con: duckdb.DuckDBPyConnection, stat: str, position: str, defense: str, game_id: str) -> str:
    """The side the defense backs (:func:`matchup_signals`): ``over`` / ``under``, ``mixed`` when its numbers
    disagree, ``neutral`` when none stands out."""
    sides = {s for *_, s in matchup_signals(con, stat, position, defense, game_id)}
    return "neutral" if not sides else "mixed" if len(sides) > 1 else "over" if sides == {1} else "under"


def prop_lean(con: duckdb.DuckDBPyConnection, game_id: str, gsis_id: str, stat: str) -> str:
    """:func:`matchup_lean` for a player of ``game_id``; ``neutral`` if he is not in the game's features."""
    r = con.execute("""SELECT f.position, CASE WHEN f.team = s.home_team THEN s.away_team ELSE s.home_team END
                       FROM player_features f JOIN schedules s USING (game_id) WHERE f.game_id = ? AND f.gsis_id = ? LIMIT 1""",
                    [game_id, gsis_id]).fetchone()
    return matchup_lean(con, stat, str(r[0]), str(r[1]), game_id) if r and stat in PROP_CARD_STATS else "neutral"


def recent_share(con: duckdb.DuckDBPyConnection, hist: pd.DataFrame, gsis_id: str, column: str, n: int = SHARE_GAMES) -> float | None:
    """His share of the team's ``column`` (targets / carries) over his last ``n`` games."""
    g = hist.head(n)
    if g.empty:
        return None
    mine, team = con.execute(f"""
        SELECT SUM(CASE WHEN w.gsis_id = $pid THEN w.{column} ELSE 0 END), SUM(w.{column})
        FROM player_weekly w JOIN (SELECT UNNEST($games) AS game_id, UNNEST($teams) AS team) g USING (game_id, team)""",
        {"pid": gsis_id, "games": g["game_id"].astype(str).tolist(), "teams": g["team"].astype(str).tolist()}).fetchone()
    return float(mine or 0) / float(team) if team else None


def _absences(con: duckdb.DuckDBPyConnection, sim: gs.SimResult, game_id: str, out_ids: Sequence[str] = ()
              ) -> tuple[dict[str, tuple[str, str, str, str]], dict[str, float]]:
    """(gsis_id -> (name, position, team, status), gsis_id -> recent target + carry share)."""
    p = sim.players
    role = {str(r.gsis_id): float(np.nan_to_num(r.target_share_ewm5) + np.nan_to_num(r.carry_share_ewm5)) for r in p.itertuples()} \
        if {"target_share_ewm5", "carry_share_ewm5"} <= set(p.columns) else {}
    found: dict[str, tuple[str, str, str, str]] = {}
    if "injuries" in _have(con):
        cols = {r[0] for r in con.execute("DESCRIBE injuries").fetchall()}
        name_col, pos_col = ("i.full_name" if "full_name" in cols else "NULL"), ("i.position" if "position" in cols else "NULL")
        known = p.set_index(p["gsis_id"].astype(str))
        for pid, name, pos, team, status in con.execute(f"""
                SELECT i.gsis_id, {name_col}, {pos_col}, i.team, i.report_status FROM injuries i JOIN schedules s
                ON i.season = s.season AND i.week = s.week AND i.team IN (s.home_team, s.away_team)
                WHERE s.game_id = ? AND i.report_status IN ('Out', 'Doubtful', 'Questionable')""", [game_id]).fetchall():
            if name is None and str(pid) in known.index:
                name, pos = known.loc[str(pid), ["player_name", "position"]]
            if name is not None:
                found[str(pid)] = (str(name), str(pos or "—"), str(team), str(status))
    for r in p[p["gsis_id"].astype(str).isin([str(x) for x in out_ids])].itertuples():
        if role and role.get(str(r.gsis_id), 0) < 0.03 and str(r.gsis_id) not in found and r.position != "QB":
            continue                                       # practice squad and long-term absences nobody would miss
        found[str(r.gsis_id)] = (str(r.player_name), str(r.position), str(r.team), "Out")
    return found, role


def injury_report(con: duckdb.DuckDBPyConnection, sim: gs.SimResult, game_id: str, out_ids: Sequence[str] = ()
                  ) -> tuple[dict[str, list[str]], str, bool]:
    """(team -> "Z. Charbonnet (RB)" of who is out, "Doubtful: ... · Questionable: ...", whether there is a report):
    the week's official designations plus the players the simulation ran without (live ESPN report or by hand)
    who had a role. The biggest roles first."""
    found, role = _absences(con, sim, game_id, out_ids)
    by = lambda status: sorted((x for x in found.items() if x[1][3] == status), key=lambda x: (-role.get(x[0], 0), x[1][0]))  # noqa: E731
    outs: dict[str, list[str]] = {}
    for _, (name, pos, team, _s) in by("Out"):
        outs.setdefault(team, []).append(f"{_initial(name)} ({pos})")
    doubts = [f"{status}: " + ", ".join(f"{_initial(n)} ({pos}, {t})" for _, (n, pos, t, _s) in who)
              for status in ("Doubtful", "Questionable") if (who := by(status))]
    known = bool(found) or bool(out_ids) or ("injuries" in _have(con) and con.execute(
        "SELECT COUNT(*) FROM injuries i JOIN schedules s ON i.season = s.season AND i.week = s.week WHERE s.game_id = ?",
        [game_id]).fetchone()[0] > 0)
    return outs, " · ".join(doubts), known


def games_without_teammate(con: duckdb.DuckDBPyConnection, sim: gs.SimResult, season: pd.DataFrame, gsis_id: str, column: str,
                           out_ids: Sequence[str] = ()) -> tuple[str, pd.DataFrame] | None:
    """(name, his games this season without him) for the teammate who is out with the largest recent share of
    ``column`` (10% or more), when there are at least two such games and some with the teammate."""
    p, share = sim.players, "target_share_ewm5" if column == "targets" else "carry_share_ewm5"
    if share not in p.columns or season.empty:
        return None
    out = {pid for pid, x in _absences(con, sim, sim.game_id, out_ids)[0].items() if x[3] == "Out"} - {gsis_id}
    team = p.loc[p["gsis_id"].astype(str) == gsis_id, "team"].iloc[0]
    mates = p[p["gsis_id"].astype(str).isin(out) & (p["team"] == team) & (p[share] >= 0.10)].sort_values(share, ascending=False)
    for m in mates.itertuples():
        his = set(prop_history(con, str(m.gsis_id), "receptions", sim.game_id)["game_id"])
        without = season[~season["game_id"].isin(his)]
        if 2 <= len(without) < len(season):
            return ss.short_name(m.player_name), without
    return None


def headshot_urls(con: duckdb.DuckDBPyConnection, gsis_id: str) -> list[str]:
    """The official photo: nflverse's (NFL.com, asked for as an 800 px PNG), then ESPN's."""
    if "players" not in _have(con):
        return []
    cols = {r[0] for r in con.execute("DESCRIBE players").fetchall()}
    get = [c if c in cols else f"NULL AS {c}" for c in ("headshot", "espn_id")]
    r = con.execute(f"SELECT {', '.join(get)} FROM players WHERE gsis_id = ? LIMIT 1", [gsis_id]).fetchone()
    shot, espn = r or (None, None)
    out = [str(shot).replace("f_auto,q_auto", "f_png,w_800")] if shot and str(shot).startswith("https://") else []
    espn = str(espn or "").removesuffix(".0")
    return out + ([f"https://a.espncdn.com/i/headshots/nfl/players/full/{espn}.png"] if espn.isdigit() else [])


def _ord(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _num(x: float) -> str:
    return f"{x:.1f}".removesuffix(".0")


def _american(x: float) -> str:
    return f"{x:+.0f}"


def _kickoff(gameday: Any, gametime: Any) -> str:
    d = pd.Timestamp(gameday)
    text = f"{d:%a %b} {d.day}"
    try:
        t = pd.Timestamp(f"2000-01-01 {gametime}")
    except ValueError:
        return text
    return text if pd.isna(t) else f"{text} · {t.hour % 12 or 12}:{t:%M %p} ET"


def build_prop_card(con: duckdb.DuckDBPyConnection, sim: gs.SimResult, pick: Mapping[str, Any],
                    out_ids: Sequence[str] = (), weather: Mapping[str, Any] | None = None) -> PropCard:
    """Collect one card. ``pick``: ``gsis_id``, ``stat``, ``side`` (Over / Under), ``line``, ``american`` and
    optionally ``book`` and ``fair_prob`` (devigged). History and defense use only games before this one."""
    pid, stat, side = str(pick["gsis_id"]), str(pick["stat"]), str(pick["side"])
    if stat not in PROP_CARD_STATS or side not in ("Over", "Under"):
        raise ValueError(f"no infographic for {side} {stat}")
    if pid not in sim.stats or stat not in sim.stats[pid]:
        raise ValueError(f"{pid} has no simulated {stat} in {sim.game_id}")
    gid = sim.game_id
    have = {r[0] for r in con.execute("DESCRIBE schedules").fetchall()}
    away, home, season, day, clock = con.execute(
        f"SELECT away_team, home_team, season, game_date, {'gametime' if 'gametime' in have else 'NULL'} FROM schedules WHERE game_id = ?",
        [gid]).fetchone()
    me = sim.players.set_index("gsis_id").loc[pid]
    team, pos = str(me["team"]), "RB" if me["position"] == "FB" else str(me["position"])
    opp, kind, label = home if team == away else away, PROP_CARD_STATS[stat][4], PROP_CARD_STATS[stat][0]
    hist = prop_history(con, pid, stat, gid)
    line = float(pick["line"])
    fair = pick.get("fair_prob")
    c = PropCard(gid, str(away), str(home), _kickoff(day, clock), pid, str(me["player_name"]), team, pos, stat, side, line,
                 float(pick["american"]), np.asarray(sim.get(pid, stat), float), hist, int(season), pick.get("book"),
                 float(fair) if _ok(fair) else None, headshots=headshot_urls(con, pid))

    # matchup: what the defense gives up to the position, the player's role and the game's environment
    nick, group = team_name(opp), f"{pos}s"
    volume = {"rec": "targets", "rush": "carries", "pass": None, "both": "carries" if pos in ("RB", "QB") else "targets"}[kind]
    allowed = allowed_to_position(con, stat, pos, gid)
    if opp in allowed.index:
        a = allowed.loc[opp]
        per, rel, n, rank = float(a["per_game"]), float(a["ratio"]) - 1, len(allowed), int(a["rank"])
        spot = rank if rank <= n / 2 else n + 1 - rank
        place = ("" if spot == 1 else f"{_ord(spot)} ") + ("most" if rank <= n / 2 else "fewest")
        avg = per / max(float(a["ratio"]), 1e-9)
        ints = stat == "pass_interceptions"
        small = lambda v: f"{v:.2f}" if avg < 3 else _num(v)  # noqa: E731
        c.metrics.append(Metric(small(per), (f"interceptions per game · {place} in NFL" if ints else
                                             f"{'attempts' if stat == 'pass_attempts' else PROP_CARD_STATS[stat][1]} per game allowed to {group} · {place} in NFL")
                                + ("" if a["this_season"] else ", last 12 months"), per, avg, f"NFL avg: {small(avg)}"))
        c.headline = f"{nick} {'intercept passes at a league-average rate' if ints else f'allow a league-average number of {label} to {group}'}"
    signals = matchup_signals(con, stat, pos, opp, gid)
    if signals:                                                 # the same signals the automatic selection uses
        source, rel, toward = next((x for x in signals if x[0] == "allowed"), max(signals, key=lambda x: abs(x[1])))
        pct, more = f"{abs(100 * rel):.0f}%", "more" if rel > 0 else "fewer"
        if source == "pressure":
            c.headline = f"{nick} sack or hit the QB {pct} {'more' if rel > 0 else 'less'} often than the league average"
        elif source == "dvp":
            c.headline = f"{nick} allow {pct} {more} yards to {group} than their opponents usually gain"
        else:
            c.headline = f"{nick} {'pick off' if stat == 'pass_interceptions' else 'allow'} {pct} {more} " + \
                ("passes than the league average" if stat == "pass_interceptions" else f"{label} to {group} than the league average")
        if toward != (1 if side == "Over" else -1):
            c.headline += ". That leans against this pick"
    now = hist[hist["season"] == int(season)]
    k = min(len(hist), SHARE_GAMES)
    if volume is None:
        att = prop_history(con, pid, "pass_attempts", gid)
        if len(att):
            this = att[att["season"] == int(season)]["value"]
            last, avg = float(att["value"].head(SHARE_GAMES).mean()), float((this if len(this) else att["value"]).mean())
            c.metrics.append(Metric(_num(last), f"pass attempts per game, last {k} games", last, avg,
                                    f"{'Season' if len(this) else 'Career'} avg: {_num(avg)}"))
    else:
        word, base = volume.removesuffix("s").replace("carrie", "carry"), now if len(now) else hist
        alone = games_without_teammate(con, sim, now, pid, volume, out_ids)
        share, when = (recent_share(con, alone[1], pid, volume, len(alone[1])), f"{len(alone[1])} games without {alone[0]}") if alone else \
            (recent_share(con, hist, pid, volume), f"last {k} games")
        avg = recent_share(con, base, pid, volume, len(base))
        if share is not None and avg is not None:
            c.metrics.append(Metric(f"{100 * share:.1f}%", f"{word} share, {when}", share, avg,
                                    f"{'Season' if len(now) else 'Career'} avg: {100 * avg:.1f}%"))
    t = sim.teams[opp]
    if {"plays", "dropbacks"} <= set(t):
        c.context.append((f"{nick} pace · pass rate (projected)",
                          f"{float(np.mean(t['plays'])):.0f} plays · {_p(float(np.sum(t['dropbacks'])) / max(float(np.sum(t['plays'])), 1))} pass"))
    yards = {"pass": ("passing_yards",), "rush": ("rushing_yards",), "rec": ("receiving_yards",), "both": ("rushing_yards", "receiving_yards")}[kind]
    parts = [f"{_num(float(d.loc[opp, 'per_game']))} {u}" for cols, u in ((yards, "yds"), ((volume or "attempts",), volume or "attempts"))
             if opp in (d := allowed_to_position(con, cols, pos, gid)).index]
    if parts:
        c.context.append((f"Allowed to {group} per game", " · ".join(parts)))
    c.weather = str((weather or {}).get("summary") or "").replace(" (Controlled)", "")
    c.outs, c.doubts, c.injury_report = injury_report(con, sim, gid, out_ids)
    return c


# ---------------------------------------------------------------------------------- drawing
PAGE, INK, SOFT, RULE, MISS = "#F6F7F9", "#10151F", "#667085", "#DDE1E7", "#C5CBD4"


def _contrast_white(h: str) -> float:
    lin = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in (x / 255 for x in _rgb(h))]
    return 1.05 / (0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] + 0.05)


def prop_colors(team: str) -> tuple[str, str]:
    """(main, trim): the primary colour, or the secondary when white text would not read on the primary
    (Steelers, Saints, Raiders, Seahawks); the trim is the other one."""
    a, b = team_colors(team, 0)
    return (a, b) if _contrast_white(a) >= 3 or _contrast_white(b) < 3 else (b, a)


def ink_on_light(team: str) -> str:
    """The team's colour for text on the light page: the primary, the secondary when that one is too pale
    (white, yellow, silver), and the primary darkened when both are."""
    for h in team_colors(team, 0)[:2]:
        if _contrast_white(h) >= 3.3:                       # large bold text
            return h
    h, k = team_colors(team, 0)[0], 1.0
    while _contrast_white(h) < 4.5:
        k -= 0.05
        h = "#%02X%02X%02X" % _shade(team_colors(team, 0)[0], k)
    return h


def _shade(h: str, k: float) -> tuple[int, int, int]:
    return tuple(round(v * k) for v in _rgb(h))  # type: ignore[return-value]


def _open_photo(raw: bytes | None) -> Image.Image | None:
    """The cut-out photo trimmed to the player; None unless it is an image with a transparent background."""
    if not raw:
        return None
    try:
        im = Image.open(io.BytesIO(raw)).convert("RGBA")
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    box = im.getchannel("A").point(lambda v: 255 if v > 16 else 0).getbbox()
    return im.crop(box) if box and min(box[2] - box[0], box[3] - box[1]) >= 40 else None


def _wrap(dr: ImageDraw.ImageDraw, text: str, font, width: float, lines: int) -> list[str]:
    out, cur = [], ""
    for w in text.split():
        t = f"{cur} {w}".strip()
        if cur and dr.textlength(t, font=font) > width:
            out.append(cur)
            cur = w
        else:
            cur = t
    out.append(cur)
    if len(out) > lines:
        out = out[:lines - 1] + [_cut(dr, " ".join(out[lines - 1:]), font, width)]
    return out


def _tint(im: Image.Image, opacity: float) -> Image.Image:
    im = im.copy()
    im.putalpha(im.getchannel("A").point(lambda v: round(v * opacity)))
    return im


def render_prop_infographic_png(card: PropCard, fetch: Callable[[str], bytes | None] = lambda url: None) -> bytes:
    """The 1080x2280 card. ``fetch(url)`` returns an image's bytes or None: without a photo the header shows the
    player's initials, without a logo it has no watermark."""
    W, H = PROP_CARD_SIZE
    main, trim = prop_colors(card.team)
    M, R = 48, W - 48
    img = Image.new("RGB", (W, H), PAGE)
    dr = ImageDraw.Draw(img)
    teko, inter = (lambda s, w=700: _font("Teko", s, w)), (lambda s, w=600: _font("Inter", s, w))
    unit = PROP_CARD_STATS[card.stat][1]

    # ---- header
    HH = 400
    grad = Image.new("RGB", (1, HH))
    for y in range(HH):
        grad.putpixel((0, y), _shade(main, 1.0 - 0.5 * y / HH))
    img.paste(grad.resize((W, HH)), (0, 0))
    url = team_logo_url(card.team)
    logo = _open_photo(fetch(url)) if url else None
    if logo:
        lg = logo.resize((round(logo.width * 560 / logo.height), 560), Image.Resampling.LANCZOS)
        mark = _tint(lg, 0.13)
        layer = Image.new("RGBA", (W, HH))
        layer.paste(mark, (round(W * 0.60 - mark.width / 2), (HH - 560) // 2))
        img.paste(layer.convert("RGB"), (0, 0), layer.getchannel("A"))
    photo = next((p for u in card.headshots if (p := _open_photo(fetch(u)))), None)
    if photo:
        k = min(345 / photo.height, 440 / photo.width)
        photo = photo.resize((round(photo.width * k), round(photo.height * k)), Image.Resampling.LANCZOS)
        px = min(R - photo.width + 16, W - photo.width)
        img.paste(photo, (px, HH - photo.height), photo)
        text_r = px - 8
    else:
        cx, cy, r = R - 140, HH - 185, 135
        dr.ellipse((cx - r, cy - r, cx + r, cy + r), fill=_shade(main, 0.45), outline="#FFFFFF", width=4)
        initials = "".join(w[0] for w in card.player.replace(".", " ").split()[:2]).upper()
        dr.text((cx, cy + 12), initials, font=teko(150), fill="#FFFFFF", anchor="mm")
        text_r = cx - r - 20
    dr.text((M, 50), f"{card.away} @ {card.home}", font=teko(46), fill="#FFFFFF", anchor="lm")
    gx = M + dr.textlength(f"{card.away} @ {card.home}", font=teko(46)) + 18
    dr.text((gx, 46), card.kickoff, font=inter(24, 600), fill="#E6EAF0", anchor="lm")
    first, _, last = card.player.partition(" ")
    if not last:
        first, last = "", first
    tw = text_r - M
    dr.text((M, 118), first, font=_shrink_text(dr, first, "Teko", 62, 600, tw), fill="#FFFFFF", anchor="lm")
    dr.text((M, 208), last.upper(), font=_shrink_text(dr, last.upper(), "Teko", 150, 700, tw), fill="#FFFFFF", anchor="lm")
    sel = f"{card.side} {_num(card.line)} {card.label}".upper()
    dr.text((M, 298), sel, font=_shrink_text(dr, sel, "Teko", 60, 700, tw), fill="#FFFFFF", anchor="lm")
    odds = _american(card.american)
    ow = dr.textlength(odds, font=teko(42)) + 32
    dr.rounded_rectangle((M, 330, M + ow, 378), 24, fill="#FFFFFF")
    dr.text((M + ow / 2, 357), odds, font=teko(42), fill=_shade(main, 0.75), anchor="mm")
    meta = f"{card.position} · {team_name(card.team)}" + (f" · best price at {BOOKS.get(card.book, card.book.title())}" if card.book else "")
    dr.text((M + ow + 16, 354), _cut(dr, meta, inter(22, 600), max(tw - ow - 16, 60)), font=inter(22, 600), fill="#E6EAF0", anchor="lm")
    dr.rectangle((0, HH, W, HH + 7), fill=trim)

    def section(y: int, title: str, note: str) -> None:
        dr.rounded_rectangle((M, y, M + 9, y + 36), 4, fill=main)
        dr.text((M + 24, y + 22), title, font=teko(46), fill=INK, anchor="lm")
        dr.text((R, y + 19), note, font=inter(22, 600), fill=SOFT, anchor="rm")

    def rows(y: int, items: Sequence[tuple[str, str]], step: int) -> int:
        for i, (k, v) in enumerate(items):
            dr.line((M, y, R, y), fill=RULE, width=2)
            vw = dr.textlength(v, font=inter(24, 700))
            dr.text((M, y + step / 2), _cut(dr, k, inter(24, 500), R - M - vw - 24), font=inter(24, 500), fill=SOFT, anchor="lm")
            dr.text((R, y + step / 2), v, font=inter(24, 700), fill=INK, anchor="rm")
            y += step
        return y

    # ---- 1. hit rate
    y = 432
    last10, season = card.history.head(HIT_GAMES), card.history[card.history["season"] == card.season]
    hits = lambda d: sum(card.hit(v) for v in d["value"])  # noqa: E731
    section(y, "HIT RATE", f"last {len(last10)} games played" if len(last10) else "no NFL games on record")
    big = f"{hits(last10)} of {len(last10)}" if len(last10) else "—"
    dr.text((M, y + 120), big, font=teko(150), fill=main, anchor="lm")
    for cx, cap, d in ((R - 330, "last 5", card.history.head(5)), (R - 100, "this season", season)):
        dr.text((cx, y + 96), f"{hits(d)} of {len(d)}" if len(d) else "—", font=teko(68), fill=INK, anchor="mm")
        dr.text((cx, y + 142), cap, font=inter(23, 600), fill=SOFT, anchor="mm")
    top, base = y + 222, y + 398
    if len(last10):
        vals = list(last10["value"])[::-1]
        peak = max(max(vals), card.line, 1) * 1.02
        slot = (R - M) / len(vals)
        bw = min(slot * 0.68, 90)
        ly = base - (base - top) * card.line / peak
        for i, r in enumerate(last10.iloc[::-1].itertuples()):
            cx, v = M + slot * (i + 0.5), float(r.value)
            hy = base - max((base - top) * max(v, 0) / peak, 4)
            dr.rounded_rectangle((cx - bw / 2, hy, cx + bw / 2, base), min(8, (base - hy) / 2), fill=main if card.hit(v) else MISS,
                                 corners=(True, True, False, False))
            dr.text((cx, base + 22), f"{pd.Timestamp(r.date).month}/{pd.Timestamp(r.date).day}", font=inter(21, 600), fill=INK, anchor="mm")
            dr.text((cx, base + 48), f"{'vs' if r.home else '@'} {r.opp}", font=inter(20, 500), fill=SOFT, anchor="mm")
        for x in range(M, R, 18):                                   # the line, over the bars
            dr.line((x, ly, min(x + 10, R), ly), fill=INK, width=3)
        for i, v in enumerate(vals):                                # values last: readable over the dashes
            cx, hy = M + slot * (i + 0.5), base - max((base - top) * max(v, 0) / peak, 4)
            clash, tall = abs(hy - 18 - ly) < 20, base - hy >= 36            # the label would sit on the dashes: inside the bar
            if clash and tall:
                dr.text((cx, hy + 20 + (12 if 0 <= ly - hy < 34 else 0)), _num(v), font=inter(24, 800),
                        fill="#FFFFFF" if card.hit(v) else INK, anchor="mm")
            else:
                dr.text((cx, ly - 20 if clash else hy - 18), _num(v), font=inter(24, 800), fill=INK, anchor="mm")
        dr.line((M, base, R, base), fill=INK, width=2)
    else:
        dr.text((W / 2, (top + base) / 2), "No previous games to chart", font=inter(26, 600), fill=SOFT, anchor="mm")
    avg = lambda d: _num(float(d["value"].mean())) if len(d) else "—"  # noqa: E731
    at_home = season["home"].astype(bool) if len(season) else season["home"]
    n10 = len(last10) or HIT_GAMES
    rows(y + 464, [(f"Average, last {n10}", avg(last10)), (f"Median, last {n10}", _num(float(last10["value"].median())) if len(last10) else "—"),
                   ("Average, this season", avg(season)),
                   ("Home / away average, this season", f"{avg(season[at_home])} / {avg(season[~at_home])}" if len(season) else "—")], 36)

    # ---- 2. matchup
    y = 1076
    section(y, "MATCHUP", f"vs. {team_name(card.opponent)}" + (f" · {card.weather}" if card.weather else ""))
    f = _shrink_text(dr, card.headline, "Inter", 29, 700, R - M)
    f = f if dr.textlength(card.headline, font=f) <= R - M and getattr(f, "size", 29) >= 25 else inter(29, 700)      # one line if it stays large
    for i, t in enumerate(_wrap(dr, card.headline or f"{card.player} against {team_name(card.opponent)}.", f, R - M, 2)):
        dr.text((M, y + 72 + 37 * i), t, font=f, fill=INK, anchor="lm")
    gap, cw = 20, (R - M - 20) / 2
    for i, m in enumerate(card.metrics[:2]):
        x = M + i * (cw + gap)
        dr.rounded_rectangle((x, y + 132, x + cw, y + 314), 14, fill="#FFFFFF", outline=RULE, width=2)
        big = _shrink_text(dr, m.value, "Teko", 100, 700, cw * 0.48)
        dr.text((x + 20, y + 186), m.value, font=big, fill=main, anchor="lm")
        vw = dr.textlength(m.value, font=big)
        ls = _wrap(dr, m.caption, inter(20, 600), cw - vw - 54, 3)
        for k, t in enumerate(ls):
            dr.text((x + 36 + vw, y + 178 + 25 * (k - (len(ls) - 1) / 2)), t, font=inter(20, 600), fill=SOFT, anchor="lm")
        full = cw - 40                                              # the longer of the two bars spans the card
        top_v = max(m.amount, m.base, 1e-9)
        dr.rounded_rectangle((x + 20, y + 230, x + 20 + full, y + 250), 10, fill="#EDEFF3")
        if m.amount > 0:
            dr.rounded_rectangle((x + 20, y + 230, x + 20 + max(20, full * m.amount / top_v), y + 250), 10, fill=main)
        if m.base > 0:
            dr.rounded_rectangle((x + 20, y + 257, x + 20 + max(12, full * m.base / top_v), y + 269), 6, fill=MISS)
        dr.text((x + 20, y + 292), m.base_label, font=inter(21, 700), fill=SOFT, anchor="lm")
    yy = rows(y + 326, card.context[:2], 33)
    dr.line((M, yy, R, yy), fill=RULE, width=2)
    yy += 28
    for team in (card.away, card.home):
        ink, tag, names = ink_on_light(team), f"{team_name(team)} Out:", card.outs.get(team, [])
        dr.text((M, yy), tag, font=inter(23, 800), fill=ink, anchor="lm")
        tx = M + dr.textlength(tag, font=inter(23, 800)) + 10
        if names:                                              # whole names only; the rest as "+N"
            text = lambda n: ", ".join(names[:n]) + (f" +{len(names) - n}" if n < len(names) else "")  # noqa: E731
            fit = next((n for n in range(len(names), 1, -1) if dr.textlength(text(n), font=inter(22, 600)) <= R - tx), 1)
            dr.text((tx, yy), _cut(dr, text(fit), inter(22, 600), R - tx), font=inter(22, 600), fill=ink, anchor="lm")
        else:
            dr.text((tx, yy), "No key injuries" if card.injury_report else "No injury report yet", font=inter(22, 500), fill=SOFT, anchor="lm")
        yy += 36
    if card.doubts:
        dr.text((M, yy), _cut(dr, card.doubts, inter(20, 500), R - M), font=inter(20, 500), fill=SOFT, anchor="lm")

    # ---- 3. simulations
    y = 1624
    x = card.samples
    section(y, "OUR SIMS", f"{len(x):,} simulated games")
    pr = card.prob()
    pt = f"{100 * pr:.0f}%"
    dr.text((M, y + 108), pt, font=teko(140), fill=main, anchor="lm")
    tx = M + dr.textlength(pt, font=teko(140)) + 26
    dr.text((tx, y + 86), f"of our sims went {card.side.lower()} {_num(card.line)}", font=inter(28, 700), fill=INK, anchor="lm")
    sub = f"{100 * card.break_even:.1f}% to break even at {odds}"
    if card.fair_prob is not None:
        sub += f" · market without vig {100 * card.fair_prob:.0f}%"
    dr.text((tx, y + 124), _cut(dr, sub, inter(23, 600), R - tx), font=inter(23, 600), fill=SOFT, anchor="lm")
    # histogram: a bin edge sits on the line, so every bar is wholly on one side of it
    top, base = y + 192, y + 330
    lo, hi = float(min(x.min(), card.line)), float(max(np.percentile(x, 99.5), card.line + 1))
    bw = next(b for b in (1, 2, 4, 5, 10, 20, 50) if (hi - lo) / b <= 40)
    edge = card.line + (0 if card.line % 1 else 0.5 if card.side == "Over" else -0.5)     # a push counts on the losing side
    edges = edge + bw * np.arange(math.floor((lo - edge) / bw) - (lo == edge), math.ceil((hi - edge) / bw) + 1)
    cnt, _ = np.histogram(x, edges)
    sx = lambda v: M + (R - M) * (v - edges[0]) / (edges[-1] - edges[0])  # noqa: E731
    for k, n in enumerate(cnt):
        if n:
            won = edges[k] >= edge if card.side == "Over" else edges[k + 1] <= edge
            hy = base - max((base - top) * n / cnt.max(), 2)
            dr.rectangle((sx(edges[k]) + 1.5, hy, sx(edges[k + 1]) - 1.5, base), fill=main if won else MISS)
    dr.line((M, base, R, base), fill=INK, width=2)
    lx = sx(edge)
    for yy in range(top - 12, base, 14):
        dr.line((lx, yy, lx, min(yy + 8, base)), fill=INK, width=3)
    lab = f"Line {_num(card.line)}"
    lw = dr.textlength(lab, font=inter(22, 700)) / 2 + 4
    dr.text((min(max(lx, M + lw), R - lw), top - 26), lab, font=inter(22, 700), fill=INK, anchor="mm")
    step = next(s for s in (1, 2, 5, 10, 20, 25, 50, 100) if (hi - lo) / s <= 8)
    v = math.ceil(edges[0] / step) * step
    while v <= edges[-1]:
        if M + 8 <= sx(v) <= R - 8:
            dr.text((sx(v), base + 18), f"{v:g}", font=inter(20, 500), fill=SOFT, anchor="mm")
        v += step
    p10, p90 = np.percentile(x, [10, 90])
    for i, (cap, v) in enumerate((("Average in our sims", f"{_num(float(x.mean()))} {unit}"),
                                  ("8 in 10 sims land between", f"{p10:.0f} and {p90:.0f}"))):
        bx = M + i * (cw + gap)
        dr.rounded_rectangle((bx, y + 366, bx + cw, y + 420), 12, fill="#FFFFFF", outline=RULE, width=2)
        dr.text((bx + 18, y + 393), cap, font=inter(21, 600), fill=SOFT, anchor="lm")
        dr.text((bx + cw - 18, y + 393), v, font=inter(25, 800), fill=INK, anchor="rm")
    dr.text((M, y + 448), "IF YOUR LINE IS DIFFERENT", font=teko(32), fill=INK, anchor="lm")
    x0, x1 = M + 190, R - 90
    for i, (ln, q) in enumerate(card.ladder()):
        cy, mine = y + 484 + 34 * i, ln == card.line
        dr.text((M, cy), f"{card.side} {_num(ln)}", font=inter(23, 800 if mine else 600), fill=INK if mine else SOFT, anchor="lm")
        dr.rounded_rectangle((x0, cy - 9, x1, cy + 9), 9, fill="#E4E7EC")
        if q > 0:
            dr.rounded_rectangle((x0, cy - 9, x0 + max(18, (x1 - x0) * q), cy + 9), 9, fill=main if mine else tuple(round(v + (255 - v) * 0.45) for v in _rgb(main)))
        dr.text((R, cy), f"{100 * q:.0f}%", font=inter(24, 800 if mine else 600), fill=INK, anchor="rm")

    # ---- footer
    dr.rectangle((0, H - 44, W, H), fill=INK)
    _signature(dr, M, H - 19, 34)
    dr.text((R, H - 22), "Model estimates from simulations, not guarantees · 21+", font=inter(18, 600), fill="#AAB2C0", anchor="rm")
    out = io.BytesIO()
    img.save(out, "PNG", optimize=True)
    return out.getvalue()


# ---------------------------------------------------------------------------------- post and pack
# full names of the markets for the post: stat -> (Spanish, English)
CAROUSEL_STAT = {"pass_yds": ("yardas de pase", "passing yards"), "pass_tds": ("pases de touchdown", "touchdown passes"),
                 "pass_completions": ("pases completos", "completions"), "pass_attempts": ("intentos de pase", "pass attempts"),
                 "pass_interceptions": ("intercepciones", "INTs"), "rush_yds": ("yardas por tierra", "rushing yards"),
                 "rush_attempts": ("acarreos", "rush attempts"), "reception_yds": ("yardas por recepción", "receiving yards"),
                 "receptions": ("recepciones", "receptions"), "rush_reception_yds": ("yardas totales", "scrimmage yards"),
                 "anytime_td": ("touchdowns", "touchdowns")}


def build_props_carousel_tweet(cards: Sequence[PropCard], lang: str = "es") -> str:
    """The post that carries the images: one line per pick, our share of the simulated games against the
    devigged market's probability.

    The fullest version that fits in 280 characters. What gives way, in this order: the closing line, "market"
    after the first line, first names, the long headline, the bullets, the odds and, only with four very
    long lines, the market (both are on the cards). Market names are never abbreviated."""
    if not cards:
        raise ValueError("no props selected")
    es, k = lang == "es", len(cards)
    value = all(c.fair_prob is not None and c.prob() > c.fair_prob for c in cards)         # hand-picked props may not have any
    group = CAROUSEL_OPENINGS[lang]["value" if value else "plain"]
    ids = "|".join(sorted({c.game_id for c in cards}))
    one, *several = _rotate(group, ids, "carousel")
    heads = [h.format(k=k) for h in (several if k > 1 else [one])]
    feet = ["Hit rates, ventajas del duelo y líneas alternativas en cada tarjeta 👇", "El análisis, en cada tarjeta 👇", ""] if es else \
        ["Full hit rates, matchup edges & alt lines inside each card 👇", "Full breakdown inside each card 👇", ""]
    side = {"Over": "Más de", "Under": "Menos de"} if es else {"Over": "Over", "Under": "Under"}

    def line(i: int, c: PropCard, full: bool, every: bool, odds: bool, dot: str, market: bool) -> str:
        who = c.player if full else ss.short_name(c.player)
        text = f"{dot}{who} {side[c.side]} {_num(c.line)} {CAROUSEL_STAT[c.stat][0 if es else 1]}" + (f" ({_american(c.american)})" if odds else "")
        source = (" del mercado" if es else " market") if every or i == 0 else ""
        return f"{text} — {_p(c.prob())}" + (f" vs {_p(c.fair_prob)}{source}" if market and c.fair_prob is not None else "")

    for market, odds, dot, head, full, every, foot in itertools.product((True, False), (True, False), ("• ", ""), heads, (True, False), (True, False), feet):
        text = "\n\n".join(x for x in (head, "\n".join(line(i, c, full, every, odds, dot, market) for i, c in enumerate(cards)), foot) if x)
        if tweet_length(text) <= MAX_CHARS:
            return text
    raise ValueError(f"the post does not fit in {MAX_CHARS} characters")


def prop_file(i: int, card: PropCard) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", f"{card.player}_{card.side}_{_num(card.line).replace('.', '-')}_{card.stat}").strip("_")
    return f"{i}_{slug}.png"


def props_package_zip(cards: Sequence[PropCard], pngs: Sequence[bytes], hook: str, lang: str = "es") -> bytes:
    """The PNGs, ``tweet.txt`` and a ``thread.json`` that ``scripts/publish_x_thread.py`` posts as one post
    with every image attached."""
    if not 1 <= len(cards) <= MAX_PROP_CARDS or len(cards) != len(pngs):
        raise ValueError(f"a pack has 1 to {MAX_PROP_CARDS} images")
    names = [prop_file(i, c) for i, c in enumerate(cards, 1)]
    pkg = {"version": PACKAGE_VERSION, "kind": "props", "lang": lang, "n_trials": len(cards[0].samples),
           "props": [{"game_id": c.game_id, "gsis_id": c.gsis_id, "player": c.player, "stat": c.stat, "side": c.side, "line": c.line,
                      "american": c.american, "book": c.book, "sim_prob": round(c.prob(), 4)} for c in cards],
           "media": {"props": names}, "tweets": [{"n": 1, "kind": "props", "text": hook, "media": "props"}]}
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(THREAD_FILE, json.dumps(pkg, ensure_ascii=False, indent=2))
        z.writestr("tweet.txt", hook)
        for name, png in zip(names, pngs):
            z.writestr(name, png)
    return out.getvalue()
