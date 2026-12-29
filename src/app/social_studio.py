"""📱 X / Twitter Thread Studio: a 6-post thread, a box-score card and an exportable package for one game.

Every number comes from the app's own data: the Monte Carlo run (10,000 trials), the devigged market
(rule 5), the point-in-time defensive tables and the "typical" snap-by-snap game, i.e. the one the replay
tab records as video. Nothing is estimated for the text: a metric the database does not have (e.g.
man / zone coverage while nflverse has not published participation data) is left out.

* :func:`build_thread` writes the six posts (Spanish / English), each within X's 280 weighted characters;
* :func:`box_score_card` draws the 1200x1350 PNG;
* :func:`package_zip` bundles ``thread.json`` + the PNG for ``scripts/publish_x_thread.py``.

No function here posts anything or spends API credits.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.app.snap_replay_component import team_colors, team_name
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
PROP_STATS = ("pass_yds", "rush_yds", "reception_yds")
STAT_LABEL = {"es": {"pass_yds": "yds pase", "rush_yds": "yds tierra", "reception_yds": "yds rec"},
              "en": {"pass_yds": "pass yds", "rush_yds": "rush yds", "reception_yds": "rec yds"}}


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
    """Devigged market of a game: moneyline win probability, main spread and total (the line most books
    quote). ``spread`` is the home margin the market expects (nflverse sign: + = home favoured). Without
    odds, the schedule's ``spread_line`` / ``total_line`` are used and there are no market probabilities."""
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
    if len(sp):
        r = sp.sort_values("n_books", ascending=False).iloc[0]
        out.update(spread=-float(r["outcome_point"]), p_home_cover=float(r["fair_prob"]))
    to = fair[(fair["market_key"] == "totals") & (fair["outcome_name"] == "Over")].dropna(subset=["outcome_point"])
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


def top_props(sim: gs.SimResult, lines: pd.DataFrame | None, n: int = 3) -> list[dict[str, Any]]:
    """The ``n`` main-line yardage props with the highest simulated probability on either side, one per
    player (``lines``: ``state.game_main_lines``; the market probability is already devigged)."""
    if lines is None or lines.empty:
        return []
    meta = sim.players.set_index("gsis_id")
    rows = []
    for r in lines.itertuples():
        if r.stat not in PROP_STATS or r.gsis_id not in sim.stats or r.stat not in sim.stats[r.gsis_id]:
            continue
        over, under = sim.prob_over(r.gsis_id, r.stat, r.line), sim.prob_under(r.gsis_id, r.stat, r.line)
        side, p = ("O", over) if over >= under else ("U", under)
        mk = float(r.market_prob) if pd.notna(r.market_prob) else None
        rows.append({"gsis_id": r.gsis_id, "name": ss.short_name(meta.at[r.gsis_id, "player_name"]), "stat": r.stat,
                     "side": side, "line": float(r.line), "prob": p,
                     "market": None if mk is None else mk if side == "O" else 1 - mk})
    rows.sort(key=lambda x: -x["prob"])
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
    not empty, else ``base``) and ``snap`` its typical game."""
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
def _post_summary(d: ThreadData, es: bool) -> str:
    x, mk = d.dist(), d.market
    fav, pf = (d.home, x["p_home"]) if x["p_home"] >= x["p_away"] else (d.away, x["p_away"])
    pm = mk.get("p_home" if fav == d.home else "p_away")
    a, h = team_name(d.away), team_name(d.home)
    rows = [(f"🏈 {a} @ {h}: {x['n']:,} " + ("simulaciones vs. las casas" if es else "simulations vs. the books"), 0)]
    if d.out:
        who = _names([d.name(p) for p in d.out], "y" if es else "and")
        rows.append((f"⚠️ {'Sin' if es else 'Without'} {who}", 0))
    rows.append(("", 0))
    rows.append((f"{'Gana' if es else 'Win'} {fav}: {_p(pf)}" + (f" ({'mercado' if es else 'market'} {_p(pm)})" if _ok(pm) else ""), 0))
    if x["home_cover"] is not None:
        s = float(mk["spread"])
        team, line, p = (d.home, -s, x["home_cover"]) if s >= 0 else (d.away, s, 1 - x["home_cover"])
        rows.append((f"{'Cubre' if es else 'Cover'} {team} {'PK' if line == 0 else f'{line:+g}'}: {_p(p)}", 0))
    if x["over"] is not None:
        side, p = ("Over", x["over"]) if x["over"] >= 0.5 else ("Under", 1 - x["over"])
        rows.append((f"{side} {mk['total']:g}: {_p(p)}", 0))
    props = top_props(d.sim, d.lines)
    if props:
        rows += [("", 0), ("Top props:", 0)]
        lab = STAT_LABEL["es" if es else "en"]
        rows += [(f"• {q['name']} {q['side']}{q['line']:g} {lab[q['stat']]}: {_p(q['prob'])}", i) for i, q in enumerate(props)]
    rows += [("", 0), ("🎬 " + ("El partido típico, en video" if es else "The typical game, on video"), 4)]
    return fit_lines(rows)


def _post_whatif(d: ThreadData, es: bool) -> str:
    if not d.out:
        s = d.snap
        rows = [(f"📊 Box score {'simulado del partido típico' if es else 'of the simulated typical game'}:", 0),
                (f"{team_name(d.away)} {s.away_score} – {s.home_score} {team_name(d.home)}", 0), ("", 0),
                ("% de anotar TD:" if es else "Chance to score a TD:", 0)]
        rows += [(f"• {ss.short_name(t['name'])} ({t['team']}): {_p(t['prob'])}", max(0, i - 1))
                 for i, t in enumerate(td_chances(d.sim, 5))]
        return fit_lines(rows)
    who = _names([d.name(p) for p in d.out], "y" if es else "and")
    plural = len(d.out) > 1
    rows = [(f"🧪 {'¿Y si' if es else 'What if'} {who} {('no juegan' if plural else 'no juega') if es else ('sit' if plural else 'sits')}?", 0),
            (f"Base → {'sin' if es else 'without'} {who}", 3), ("", 0)]
    b, w = d.dist(d.base), d.dist()
    fav, k = (d.home, "p_home") if b["p_home"] >= b["p_away"] else (d.away, "p_away")
    if abs(w[k] - b[k]) >= 0.005:                       # the model moves volume more than points: often unchanged
        rows.append((f"{'Gana' if es else 'Win'} {fav}: {_p(b[k])} → {_p(w[k])}", 1))
    imp = gs.what_if_impact(d.base, d.sim, d.out)
    imp = imp[(imp["status"] != "OUT") & (imp["delta_yds"].abs() >= 0.5)] if len(imp) else imp
    td = lambda s, pid: float((s.sample(pid, "anytime_td") >= 1).mean()) if pid in s.stats else 0.0  # noqa: E731
    for i, r in enumerate(imp.head(4).itertuples()):
        rows.append((f"• {ss.short_name(r.player_name)}: {r.base_mean:.0f} → {r.wi_mean:.0f} yds · TD {_p(td(d.base, r.gsis_id))} → "
                     f"{_p(td(d.sim, r.gsis_id))}", i))
    rows += [("", 0), ("📊 " + ("Box score simulado 👇" if es else "Simulated box score 👇"), 2)]
    return fit_lines(rows)


def _video(d: ThreadData, team: str, pid: str, kind: str, es: bool) -> str:
    b = box_line(d.snap, d.side(team), pid)
    yd = lambda k: _n(k, "yarda" if es else "yard", "yardas" if es else "yards")  # noqa: E731
    conj, head = ("y", "En el video") if es else ("and", "In the video")
    if kind == "pressure":
        parts = [f"{b['cmp']}/{b['att']}", yd(b["pass_yds"]), f"{b['pass_td']} TD", f"{b['int']} INT",
                 _n(b["sk"], "sack", "sacks")]
    elif kind == "receiving":
        parts = [_n(b["rec"], *(("recepción", "recepciones") if es else ("catch", "catches"))), yd(b["rec_yds"]), f"{b['rec_td']} TD"]
    else:
        parts = [_n(b["car"], *(("acarreo", "acarreos") if es else ("carry", "carries"))), yd(b["rush_yds"]), f"{b['rush_td']} TD"]
    return f"🎬 {head}: {_names(parts, conj)}"


def _vs(rel: float, es: bool) -> str:
    if abs(rel) < 0.005:
        return "igual que la liga" if es else "in line with the league"
    return (f"{abs(100 * rel):.0f}% {'más' if rel > 0 else 'menos'} que la liga" if es
            else f"{abs(100 * rel):.0f}% {'more' if rel > 0 else 'less'} than the league")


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


def _matchup(d: ThreadData, team: str, kind: str, es: bool) -> tuple[float, str, list[tuple[str, int]]] | None:
    """(strength, gsis_id, text rows) of ``team``'s offense against the opposing defense, or None."""
    pid = _leader(d, team, kind)
    if pid is None:
        return None
    opp = d.home if team == d.away else d.away
    dname, who, s = team_name(opp), d.name(pid), d.sim.scheme.get(team) or {}
    share = d.sim.players.set_index("gsis_id").loc[pid]
    if kind == "pressure":
        if not s.get("usable") or not _ok(s.get("hit_sack_rate"), s.get("league_hit_sack_rate")) or float(s["league_hit_sack_rate"]) <= 0:
            return None
        rel = float(s["hit_sack_rate"]) / float(s["league_hit_sack_rate"]) - 1
        rate = f"{100 * float(s['hit_sack_rate']):.1f}%"
        rows = [(f"🛡️ {who} vs. {'la presión de ' if es else 'the '}{dname}{'' if es else ' pass rush'}", 0), ("", 0),
                ((f"Sack o golpe al QB en {rate} de los dropbacks: {_vs(rel, es)}." if es
                  else f"Sack or QB hit on {rate} of dropbacks: {_vs(rel, es)}."), 0)]
    elif kind == "receiving":
        if not s.get("usable") or not _ok(s.get("short_ypa_ratio"), s.get("deep_ypa_ratio")):
            return None
        sh, dp = float(s["short_ypa_ratio"]) - 1, float(s["deep_ypa_ratio"]) - 1
        rel = max(sh, dp, key=abs)
        rows = [(f"🎯 {who} vs. {'la secundaria de ' if es else 'the '}{dname}{'' if es else ' secondary'}", 0), ("", 0),
                (("Yardas por intento permitidas:" if es else "Yards per attempt allowed:"), 0),
                (f"• {'Pase corto' if es else 'Short'}: {_vs(sh, es)}", 0),
                (f"• {'Profundo' if es else 'Deep'} ({gs._tr.DEEP_AIR_YARDS}+): {_vs(dp, es)}", 0)]
        if _ok(s.get("man_coverage_rate"), s.get("zone_coverage_rate")):
            rows.append((f"• {'Cobertura' if es else 'Coverage'}: {_p(float(s['man_coverage_rate']))} man / "
                         f"{_p(float(s['zone_coverage_rate']))} zone", 2))
        rows.append(((f"{who} recibe {_p(float(share['target_share']))} de los targets." if es
                      else f"{who} gets {_p(float(share['target_share']))} of the targets."), 1))
    else:
        r = d.rush_def.get(opp)
        if not r:
            return None
        rel = r["ypc"] / r["league"] - 1
        rows = [(f"🏃 {who} vs. {'el frente de ' if es else 'the '}{dname}{'' if es else ' front'}", 0), ("", 0),
                ((f"{r['ypc']:.1f} yardas por acarreo permitidas en {r['games']} juegos (liga {r['league']:.1f})." if es
                  else f"{r['ypc']:.1f} yards per carry allowed over {r['games']} games (league {r['league']:.1f})."), 0),
                ((f"{who} lleva {_p(float(share['carry_share']))} de los acarreos." if es
                  else f"{who} takes {_p(float(share['carry_share']))} of the carries."), 1)]
    return abs(rel), pid, rows + [("", 0), (_video(d, team, pid, kind, es), 0)]


def _projection(d: ThreadData, team: str, kind: str, es: bool) -> tuple[float, str, list[tuple[str, int]]] | None:
    """Fallback without a usable defensive metric: the simulated range next to the video line."""
    pid = _leader(d, team, kind)
    stat = {"pressure": "pass_yds", "receiving": "reception_yds", "rushing": "rush_yds"}[kind]
    if pid is None or stat not in d.sim.stats[pid]:
        return None
    x = d.sim.sample(pid, stat)
    lo, mid, hi = np.percentile(x, [10, 50, 90])
    unit = STAT_LABEL["es" if es else "en"][stat]
    rows = [(f"📈 {d.name(pid)} ({team})", 0), ("", 0),
            ((f"Mediana de {mid:.0f} {unit} en {d.sim.n_trials:,} simulaciones; 8 de cada 10 caen entre {lo:.0f} y {hi:.0f}." if es
              else f"Median of {mid:.0f} {unit} across {d.sim.n_trials:,} simulations; 8 in 10 land between {lo:.0f} and {hi:.0f}."), 0),
            ("", 0), (_video(d, team, pid, kind, es), 0)]
    return 0.0, pid, rows


def _posts_matchups(d: ThreadData, es: bool) -> list[str]:
    """One post each on pass rush, coverage and run defense: the team facing the more extreme defense."""
    posts = []
    for kind in ("pressure", "receiving", "rushing"):
        found = [m for t in (d.away, d.home) if (m := _matchup(d, t, kind, es))] or \
                [m for t in (d.home, d.away) if (m := _projection(d, t, kind, es))]
        if not found:
            raise ValueError(f"no active player to write the {kind} post")
        posts.append(fit_lines(max(found, key=lambda m: m[0])[2]))
    return posts


def _post_distribution(d: ThreadData, es: bool) -> str:
    x, a, h = d.dist(), team_name(d.away), team_name(d.home)
    m = x["margin"]
    who = d.home if m > 0 else d.away
    margin = ("empate" if es else "tie") if m == 0 else f"{who} {'por' if es else 'by'} {abs(m):g}"
    if es:
        rows = [f"📊 En las {x['n']:,} simulaciones:", "", f"• Partido de 1 posesión: {_p(x['one_score'])}",
                f"• {h} gana por 14+: {_p(x['home_14'])}", f"• {a} gana por 7+: {_p(x['away_7'])}",
                f"• Margen típico: {margin}", f"• Total típico: {x['total']:g} puntos"]
    else:
        rows = [f"📊 Across the {x['n']:,} simulations:", "", f"• One-score game: {_p(x['one_score'])}",
                f"• {h} win by 14+: {_p(x['home_14'])}", f"• {a} win by 7+: {_p(x['away_7'])}",
                f"• Typical margin: {margin}", f"• Typical total: {x['total']:g} points"]
    return fit_lines([(r, 0) for r in rows])


def build_thread(d: ThreadData, lang: str = "es") -> list[dict[str, Any]]:
    """The six posts: ``{"n", "kind", "text", "media"}`` (media: ``video`` / ``box_score`` / None)."""
    if lang not in LANGS.values():
        raise ValueError(f"lang must be one of {sorted(LANGS.values())}")
    es = lang == "es"
    texts = [_post_summary(d, es), _post_whatif(d, es), *_posts_matchups(d, es), _post_distribution(d, es)]
    kinds = ["summary", "what_if" if d.out else "typical_box", "pass_rush", "coverage", "run_defense", "distribution"]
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


def card_title(d: ThreadData) -> str:
    if not d.out:
        return "TYPICAL GAME SIM"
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


def _initial(full: str) -> str:
    first = str(full).split(" ")[0]
    return f"{first[:1]}. {ss.short_name(full)}" if " " in str(full) else str(full)


def box_score_card(d: ThreadData, logo: Callable[[str], bytes | None] = lambda url: None) -> bytes:
    """The 1200x1350 PNG. ``logo(url)`` returns the logo's bytes, or None to draw the abbreviation badge."""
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

    title = card_title(d)
    dr.text((W / 2, 62), title, font=_shrink_text(dr, title, "Teko", 84, 700, W - 120), fill=TEXT, anchor="mm")
    dr.text((W / 2, 112), f"SIMULATED BOX SCORE  ·  {team_name(d.away).upper()} @ {team_name(d.home).upper()}",
            font=inter(20, 700), fill=GOLD, anchor="mm")
    score = {"away": d.snap.away_score, "home": d.snap.home_score}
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
    tables = {s: card_tables(d.snap, s) for s in ("away", "home")}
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
    for i, t in enumerate(td_chances(d.sim, 8)):
        x, y = 40 + (i % 4) * (cw + 12), y0 + 44 + (i // 4) * (ch + 10)
        c = colors["away" if t["team"] == d.away else "home"]
        dr.rounded_rectangle((x, y, x + cw, y + ch), 12, fill=PANEL, outline="#1D2430", width=1)
        dr.text((x + 14, y + 28), _cut(dr, _initial(t["name"]), inter(19, 700), cw - 100), font=inter(19, 700), fill=TEXT, anchor="lm")
        dr.text((x + cw - 14, y + 30), _p(t["prob"]), font=teko(38), fill=_readable(c), anchor="rm")
        dr.rounded_rectangle((x + 14, y + 54, x + cw - 14, y + 62), 4, fill="#222A37")
        dr.rounded_rectangle((x + 14, y + 54, x + 14 + max(8, (cw - 28) * min(t["prob"], 1)), y + 62), 4, fill=_rgb(c))
    dr.text((W / 2, H - 20), "Simulation, not an actual result", font=inter(16, 500), fill=MUTED, anchor="mm")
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
            "n_trials": int(d.sim.n_trials), "scenario": "what_if" if d.out else "typical",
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
