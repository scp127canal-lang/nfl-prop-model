"""Coin toss / kickoff openings, the X thread studio and ``scripts/publish_x_thread.py`` (no network)."""

from __future__ import annotations

import dataclasses
import io
import json
import re
import socket
import zipfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from scripts import publish_x_thread as px
from src.app import snap_replay_component as sr
from src.app import social_studio as so
from src.app import state
from src.models import game_sim as gs
from src.models import snap_sim as ss
from tests.test_features import LEAGUE, UPCOMING_WEEK
from tests.test_models import build_db, enrich

N = 2000


JARGON = r"\b(sims|vig|implied|implícit\w*|median\w*)\b|\d,\d{3}|simulations|simulaciones"      # never in a post


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(socket, "create_connection", boom)


@pytest.fixture(scope="module")
def con(tmp_path_factory):
    c = build_db(enrich(LEAGUE), tmp_path_factory.mktemp("social") / "social.duckdb")
    yield c
    c.close()


@pytest.fixture(scope="module")
def game_row(con):
    return con.execute("SELECT game_id, home_team, away_team FROM schedules WHERE week = ? ORDER BY game_id LIMIT 1",
                       [UPCOMING_WEEK]).fetchone()


def _snap(con, gid, home, away, depth):
    sim = gs.simulate_game(gid, con=con, seed=3, n_trials=N, depth=depth)
    inp = ss.snap_inputs(gs.prepare_game(gid, con=con, depth=depth), away, home, sim)
    ss.calibrate(inp, seed=1)
    return sim, ss.simulate_snap_by_snap(inp, seed=5, scenario="random", calibrate_points=False)


@pytest.fixture(scope="module")
def data(con, game_row):
    gid, home, away = game_row
    sim, snap = _snap(con, gid, home, away, {})
    pl = sim.players[sim.players["active"].astype(bool)]
    lines = pd.DataFrame([{"gsis_id": r.gsis_id, "stat": "reception_yds", "line": 30.5 + 10 * i, "market_prob": 0.5, "book": "x"}
                          for i, r in enumerate(pl[pl["position"] == "WR"].head(4).itertuples())])
    market = {"p_home": 0.6, "p_away": 0.4, "spread": 2.5, "total": 44.5, "p_home_cover": 0.5, "p_over": 0.5, "source": "pinnacle"}
    return so.ThreadData(gid, away, home, sim, sim, snap, market, lines, [], so.rush_defense(con, gid))


@pytest.fixture(scope="module")
def what_if(con, data):
    p = data.base.players
    star = p[(p["team"] == data.home) & (p["position"] == "WR") & p["active"].astype(bool)].sort_values("target_share")["gsis_id"].iloc[-1]
    sim, snap = _snap(con, data.game_id, data.home, data.away, state.what_if_spec(p, {}, [star]))
    return dataclasses.replace(data, sim=sim, snap=snap, out=[star])


def test_a_dynamic_game_is_never_called_typical(data, what_if):
    for d in (data, what_if):
        dyn = dataclasses.replace(d, snap=dataclasses.replace(d.snap, scenario="dynamic"))
        for lang, word in (("es", "típico,|partido típico"), ("en", "typical game")):
            posts = so.build_thread(dyn, lang)
            assert all(so.tweet_length(p["text"]) <= so.MAX_CHARS for p in posts)
            assert not any(re.search(word, p["text"]) for p in posts[:2])
            assert re.search(word, " ".join(p["text"] for p in so.build_thread(d, lang)[:2]))
        pack = so.thread_package(dyn, so.build_thread(dyn), "es")
        assert pack["game_mode"] == "dynamic" and pack["scenario"] == ("what_if" if d.out else "dynamic")
    dyn = dataclasses.replace(data, snap=dataclasses.replace(data.snap, scenario="dynamic"))
    assert so.card_title(dyn) == "DYNAMIC GAME SIM" and so.build_thread(dyn)[1]["kind"] == "dynamic_box"


# ======================================================================================
# Openings
# ======================================================================================
def test_openings_describe_the_drives_that_were_played(data):
    ops = data.snap.openings("Aways", "Homes")
    assert [(o["quarter"], o["kind"]) for o in ops] == [("Q1", "coin_toss"), ("Q3", "kickoff")]
    nick = {"away": "Aways", "home": "Homes"}
    for o in ops:
        p = data.snap.plays[o["before_play"]]
        assert o["receiving"] == p["possession"] != o["kicking"] and o["start_x"] == p["field_x"]
        assert o["kick_x"] == (35 if o["kicking"] == "away" else 65)
        assert o["kickoff_captions"] == [f"{nick[o['kicking']]} kick off to {nick[o['receiving']]}",
                                         f"{nick[o['receiving']]} return it to {p['yard_label']}"]
    first, half = ops
    assert first["before_play"] == 0 and data.snap.plays[half["before_play"] - 1]["quarter"] == "Q2"
    assert first["winner"] == first["kicking"] == half["receiving"]         # winner defers -> gets the second half
    w, r = nick[first["winner"]], nick[first["receiving"]]
    assert first["coin_captions"] == ["Coin toss", "The coin is in the air", f"{w} win the toss and defer", f"{r} will receive"]


def test_replay_plays_the_openings_live_and_in_the_export(data):
    payload = sr.replay_payload(data.snap)
    assert payload["openings"] == json.loads(json.dumps(data.snap.openings(sr.team_name(data.away), sr.team_name(data.home))))
    assert len(payload["plays"]) == len(data.snap.plays)                    # openings are not plays
    html = sr.replay_html(data.snap)
    fn = lambda name: html.split(f"function {name}(", 1)[1].split("\nfunction ", 1)[0]  # noqa: E731
    assert "introFrame(op, el); setCaption(introCaption(op, el))" in fn("stage") and "stage(cur, ph)" in fn("loop")
    export = fn("exportVideo")
    assert "composeAt(c, i, ph)" in export and "compose(c, i, 0, i - 1, ph.op, ph.ms / 1000)" in fn("composeAt")
    assert fn("phaseAt").index('"open"') < fn("phaseAt").index('"play"')                            # before the snap
    assert "if (op) introFrame(op, el); else" in fn("renderFieldTo") and "else frame(p, t);" in fn("renderFieldTo")
    assert 'badge: "KICKOFF", color: KICK_ORANGE' in fn("introCaption")
    assert "putBall(" in fn("kickFrame") and "airTrail(at, fly)" in fn("kickFrame") and "logos[face]" in fn("coin")
    form = fn("kickFormation")
    cover, blocks, deep = (len(x.split("]")[0].split(",")) for x in form.split("for (const y of [")[1:4])
    assert (cover + 1, blocks + deep + form.count('role: "RET')) == (11, 11)


# ======================================================================================
# Thread
# ======================================================================================
@pytest.mark.parametrize("lang", ["es", "en"])
@pytest.mark.parametrize("which", ["data", "what_if"])
def test_thread_has_six_posts_within_the_limit(which, lang, request):
    d = request.getfixturevalue(which)
    posts = so.build_thread(d, lang)
    assert [p["n"] for p in posts] == [1, 2, 3, 4, 5, 6]
    assert [p["media"] for p in posts] == ["video", "box_score", None, None, None, None]
    assert [p["kind"] for p in posts] == ["summary", "what_if" if d.out else "typical_box", "pass_rush", "coverage",
                                          "run_defense", "distribution"]
    assert all(p["text"] and so.tweet_length(p["text"]) <= 280 and not re.search(r"\bnan\b", p["text"].lower()) for p in posts)
    leads = [f"🎬 {x}: " for x in so.VIDEO_LEAD[lang].values()]
    assert len(set(leads)) == 3 and all(v in p["text"] for v, p in zip(leads, posts[2:5]))
    assert not re.search(JARGON, "\n".join(p["text"] for p in posts), re.I)


@pytest.mark.parametrize("lang", ["es", "en"])
def test_openings_rotate_by_game_and_only_claim_an_edge_that_exists(data, cards, lang):
    longest = dict(away="WAS", home="TB")                                             # Commanders, Buccaneers
    sim = dataclasses.replace(data.sim, teams={longest[k]: data.sim.teams[getattr(data, k)] for k in longest})
    x = data.dist()
    fair = {"p_home": x["p_home"], "p_away": x["p_away"], "p_home_cover": x["home_cover"], "p_over": x["over"]}
    say, seen = so.OPENINGS[lang], {}
    for kind, market, allowed in (("edge", data.market | fair | {"p_over": x["over"] - 0.06}, say["market"] + say["edge"]),
                                  ("even", data.market | fair, say["market"]),
                                  ("far", data.market | fair | {"p_over": x["over"] - 0.3}, say["market"]),    # model error, not an edge
                                  ("none", {}, say["no_market"])):
        firsts, lasts = [], []
        for i in range(60):
            d = dataclasses.replace(data, game_id=f"2026_{i // 16 + 1:02d}_{i}", **longest, sim=sim, market=market, lines=None)
            one, six = so._post_summary(d, lang == "es"), so._post_distribution(d, lang == "es")
            assert one == so._post_summary(d, lang == "es") and max(map(so.tweet_length, (one, six))) <= 280
            assert not re.search(JARGON, one + six, re.I)
            firsts.append(one.split("\n")[0])
            lasts.append(six.split("\n")[0])
        assert set(firsts) == {o.format(a="Commanders", h="Buccaneers") for o in allowed}
        assert set(lasts) == {f"📊 {c}" for c in so.CLOSINGS[lang]}
        seen[kind] = max(firsts.count(f) for f in set(firsts))
    assert max(seen.values()) <= 32                                                   # no opening takes over
    long = [dataclasses.replace(cards[0], player=n, stat=s, line=14.5, american=-115) for n, s in (
        ("Jacory Croskey-Merritt", "rush_attempts"), ("Marquez Valdes-Scantling", "reception_yds"),
        ("JuJu Smith-Schuster", "receptions"), ("Trevor Lawrence", "pass_interceptions"))]
    for fair_prob, kind in ((0.0, "value"), (1.0, "plain")):
        posts = [so.build_props_carousel_tweet([dataclasses.replace(c, game_id=f"2026_17_{i}", fair_prob=fair_prob) for c in long], lang)
                 for i in range(60)]
        assert len({p.split("\n")[0] for p in posts}) >= 3 and max(map(so.tweet_length, posts)) <= 280    # varied even when short
        used = {so.build_props_carousel_tweet([dataclasses.replace(cards[0], game_id=f"2026_17_{i}", fair_prob=fair_prob)], lang).split("\n")[0]
                for i in range(60)}
        assert used == {o[0].format(k=1) for o in so.CAROUSEL_OPENINGS[lang][kind]}


def test_summary_and_distribution_match_the_simulation(data):
    m = data.sim.teams[data.home]["points"] - data.sim.teams[data.away]["points"]
    t = data.sim.teams[data.home]["points"] + data.sim.teams[data.away]["points"]
    posts = so.build_thread(data, "es")
    one, six = posts[0]["text"], posts[5]["text"]
    ph = np.mean(m > 0) + np.mean(m == 0) / 2
    fav, p, mk = (data.home, ph, "60%") if ph >= 0.5 else (data.away, 1 - ph, "40%")
    assert f"{so.team_name(fav)} ganan: {100 * p:.0f}% vs {mk}" in one
    assert f"{so.team_name(data.home)} cubren -2.5: {100 * np.mean(m > 2.5):.0f}% vs 50%" in one
    over = np.mean(t[t != 44.5] > 44.5)
    assert f"{'Over' if over >= 0.5 else 'Under'} 44.5: {100 * max(over, 1 - over):.0f}% vs 50%" in one
    assert so.team_name(data.home) in one.split("\n")[0] and one.split("\n")[0].endswith(": ⬇️")
    english = so.build_thread(data, "en")[0]["text"]
    assert f"{so.team_name(fav)} win: {100 * p:.0f}% vs {mk}" in english
    assert f"Partido de 1 posesión: {100 * np.mean(np.abs(m) <= 8):.0f}%" in six
    assert f"ganan por 14+: {100 * np.mean(m >= 14):.0f}%" in six and f"ganan por 7+: {100 * np.mean(m <= -7):.0f}%" in six
    assert f"Total típico: {np.median(t):g} puntos" in six


def test_video_line_is_the_players_exact_box_score(data):
    pid = so._leader(data, data.away, "receiving")
    b = data.snap.box_score["away"].get(pid) or [0] * 12
    f = dict(zip(ss.BOX_FIELDS, b))
    line = so._video(data, data.away, pid, "receiving", True)
    assert line.startswith(f"🎬 En el partido que simulamos: {f['rec']} recepci") and f"{f['rec_yds']} yarda" in line and line.endswith(f"y {f['rec_td']} TD.")
    qb = so._leader(data, data.away, "pressure")
    sacks = sum(p["play_type"] == "sack" and p["possession"] == "away" for p in data.snap.plays)
    assert so.box_line(data.snap, "away", qb)["sk"] == sacks


def test_what_if_post_and_card_quote_the_replayed_box_score(what_if, monkeypatch):
    snap, card = what_if.snap, so.card_data(what_if)
    assert card["score"] == {"away": snap.away_score, "home": snap.home_score}
    raw = {pid: dict(zip(ss.BOX_FIELDS, v)) for side in ("away", "home") for pid, v in snap.box_score[side].items()}
    assert set(card["box"]) == set(raw) and not set(what_if.out) & set(raw)
    for pid, line in card["box"].items():
        assert all(type(v) is int for v in line.values()) and {k: line[k] for k in ss.BOX_FIELDS} == raw[pid]
    drawn, text_fn = [], so.ImageDraw.ImageDraw.text
    monkeypatch.setattr(so.ImageDraw.ImageDraw, "text", lambda self, xy, t, *a, **k: drawn.append(t) or text_fn(self, xy, t, *a, **k))
    so.box_score_card(what_if)
    assert f"Simulated box score · TD% from {N:,} sims" in drawn and "CHANCE TO SCORE A TD" in drawn
    assert drawn.count(str(snap.away_score)) and drawn.count(str(snap.home_score))
    cells = [v for side in card["tables"].values() for _, _, rows in side for r in rows for v in r[1:]]
    assert all(re.fullmatch(r"-?\d+(/\d+)?", v) for v in cells)                              # whole numbers only
    full = {what_if.name(pid): pid for pid, _ in card["featured"]}
    bar = drawn[drawn.index("CHANCE TO SCORE A TD"):]
    assert len(card["tds"]) == 8 and card["featured"]
    for lang in ("es", "en"):
        text = so.build_thread(what_if, lang)[1]["text"]
        assert f"{so.team_name(what_if.away)} {snap.away_score}, {so.team_name(what_if.home)} {snap.home_score}" in text
        lines = re.findall(r"^• (.+?): (.+)$", text, re.M)
        assert lines and "→" not in text
        for name, rest in lines:
            pid, kind = next((p, k) for p, k in card["featured"] if p == full[name])
            b, nums = raw[pid], [int(x) for x in re.findall(r"\d+", rest)]
            keys = {"pressure": ["cmp", "att", "pass_yds", "pass_td", "int"], "receiving": ["rec", "rec_yds", "rec_td"],
                    "rushing": ["car", "rush_yds", "rush_td"]}[kind]
            assert nums[:len(keys)] == [abs(b[k]) for k in keys]
            who = so._initial(what_if.name(pid, short=False))
            section = {"pressure": "PASSING", "receiving": "RECEIVING", "rushing": "RUSHING"}[kind]
            row = next(r for side in card["tables"].values() for t_, _, rows in side if t_ == section for r in rows if r[0] == who)
            assert all(v in "/".join(row).split("/") for v in (str(b[k]) for k in keys))     # the same cells of the card
            if kind != "pressure":                                                          # and the same chance in its bar
                assert bar[bar.index(who) + 1] == f"{nums[-1]}%" == so._p((what_if.sim.sample(pid, "anytime_td") >= 1).mean())


def test_replay_and_video_carry_no_what_if_badge(what_if):
    snap = dataclasses.replace(what_if.snap, excluded=["Some Player"])
    html = sr.replay_html(snap)
    page = html.split("const D = ", 1)[0] + html.split(";\nconst P", 1)[1]
    for part in ("What-If", "wibadge", "WIBadge", "Sin: "):
        assert part not in page, part


def test_coverage_shares_only_when_the_database_has_them(data):
    team = data.away
    s = {"usable": True, "short_ypa_ratio": 1.1, "deep_ypa_ratio": 0.8, "man_coverage_rate": float("nan"),
         "zone_coverage_rate": float("nan")}
    with_s = lambda **k: dataclasses.replace(data, sim=dataclasses.replace(data.sim, scheme={team: {**s, **k}}))  # noqa: E731
    text = so.build_thread(with_s(), "es")[3]["text"]
    assert "10% más que la liga en corto y 20% menos en profundo" in text and " man y " not in text
    assert "Juegan 31% man y 69% zona." in so.build_thread(with_s(man_coverage_rate=0.31, zone_coverage_rate=0.69), "es")[3]["text"]


def test_thread_still_has_six_posts_without_defense_or_market(data):
    d = dataclasses.replace(data, sim=dataclasses.replace(data.sim, scheme={}), rush_def={}, lines=None,
                            market=so.game_market(pd.DataFrame(), data.game_id))
    posts = so.build_thread(d, "es")
    assert len(posts) == 6 and " vs" not in posts[0]["text"] and all("Proyectamos unas" in p["text"] for p in posts[2:5])


def test_posts_name_teams_by_their_nickname_and_tell_the_recent_form(data, what_if):
    real = lambda d, a, h: dataclasses.replace(d, away=a, home=h, **{  # noqa: E731
        k: dataclasses.replace(s, teams={a: s.teams[d.away], h: s.teams[d.home]}, scheme={}, players=s.players.replace({"team": {d.away: a, d.home: h}}))
        for k, s in (("base", d.base), ("sim", d.sim))}, rush_def={h: {"games": 10, "ypc": 4.9, "league": 4.2}})
    for d in (real(data, "BAL", "CIN"), real(what_if, "CIN", "BAL")):
        pid = so._leader(d, d.away, "rushing")
        d.history = {(pid, "rush_yds"): [80, 10, 60, 70, 20, 30, 90, 40, 45, 50, 999]}
        d.lines = pd.DataFrame([{"gsis_id": pid, "stat": "rush_yds", "line": 44.5, "market_prob": 0.5, "book": "x"}])
        for lang, form in (("es", "superó 44.5 yds por tierra en 6 de sus últimos 10 partidos"), ("en", "topped 44.5 rushing yards in 6 of the last 10 games")):
            posts = [p["text"] for p in so.build_thread(d, lang)]
            assert not re.search(r"\b(BAL|CIN)\b", "\n".join(posts))
            assert "Bengals" in posts[0] and "Ravens" in posts[0] and form in posts[4] and d.name(pid) in posts[4]
            assert all(so.tweet_length(p) <= 280 for p in posts)


def test_posted_props_need_a_realistic_edge_and_a_defense_that_backs_them(data):
    pid = data.lines["gsis_id"].iloc[0]
    x = data.sim.sample(pid, "reception_yds")
    line = float(np.floor(np.median(x))) + 0.5
    over = float((x > line).mean())
    def picks(market, lean):
        lines = pd.DataFrame([{"gsis_id": pid, "stat": "reception_yds", "line": line, "market_prob": market, "book": "x"}])
        return [(p["side"], round(p["prob"] - p["market"], 3)) for p in so.top_props(data.sim, lines, {(pid, "reception_yds"): lean})]
    assert picks(over - 0.06, "over") == [("O", 0.06)] and picks(over + 0.06, "under") == [("U", pytest.approx(0.06, abs=0.002))]
    assert not picks(over - 0.12, "over") and not picks(over - 0.02, "over")         # unreal, and no edge
    assert not picks(over - 0.06, "under") and not picks(over - 0.06, "mixed") and not picks(over - 0.06, "neutral")
    lo, hi = so.PUBLISH_EDGE_PCT
    assert (lo, hi) == (3.5, 9.5) and [so.in_publish_band(e) for e in (3.49, 3.5, 9.5, 9.51)] == [False, True, True, False]


def test_matchup_lean_reads_the_defense(monkeypatch):
    import duckdb
    m = duckdb.connect()
    m.execute("CREATE TABLE defense_vs_position AS SELECT 'g' AS game_id, 'CIN' AS team, 1.0 AS dvp_qb_pass_ratio, 1.10 AS dvp_wr_rec_ratio, "
              "1.0 AS dvp_te_rec_ratio, 1.0 AS dvp_rb_rush_ratio")
    m.execute("CREATE TABLE defense_scheme AS SELECT 'g' AS game_id, 'CIN' AS team, 0.20 AS hit_sack_rate, 0.15 AS league_hit_sack_rate")
    rel = {}
    monkeypatch.setattr(so, "allowed_to_position", lambda *a: pd.DataFrame({"ratio": rel}))
    lean = lambda stat, pos, r: (rel.clear(), rel.update(CIN=r), so.matchup_lean(m, stat, pos, "CIN", "g"))[-1]  # noqa: E731
    assert lean("receptions", "WR", 1.21) == "over" and lean("receptions", "WR", 0.8) == "mixed" and lean("receptions", "WR", 1.0) == "over"
    assert lean("receptions", "TE", 1.02) == "neutral" and lean("rush_attempts", "RB", 0.7) == "under"
    assert lean("pass_yds", "QB", 1.0) == "under" and lean("pass_yds", "QB", 1.2) == "mixed"          # 33% more pressure
    assert lean("pass_interceptions", "QB", 1.2) == "over" and lean("pass_attempts", "QB", 1.0) == "neutral"


def test_rush_defense_is_point_in_time(con, data):
    before = so.rush_defense(con, data.game_id)
    assert set(before) == {data.away, data.home}
    con.execute("BEGIN")
    try:                                                                   # the target week itself must not matter
        con.execute("UPDATE player_weekly SET rushing_yards = 9999 WHERE game_id IN (SELECT game_id FROM schedules WHERE "
                    "game_date >= (SELECT game_date FROM schedules WHERE game_id = ?))", [data.game_id])
        assert so.rush_defense(con, data.game_id) == before
    finally:
        con.execute("ROLLBACK")


def test_game_market_is_devigged_and_sharp_first():
    row = lambda bk, mk, name, price, pt=None: {"event_id": "e", "game_id": "g", "home_team": "Home", "away_team": "Away",  # noqa: E731
                                              "bookmaker_key": bk, "market_key": mk, "outcome_name": name,
                                              "outcome_description": None, "outcome_point": pt, "price_american": price}
    odds = pd.DataFrame([row("pinnacle", "h2h", "Home", -150), row("pinnacle", "h2h", "Away", 135),
                         row("fanduel", "h2h", "Home", -300), row("fanduel", "h2h", "Away", 250),
                         row("pinnacle", "spreads", "Home", -110, -3.0), row("pinnacle", "spreads", "Away", -110, 3.0),
                         row("pinnacle", "totals", "Over", -110, 47.5), row("pinnacle", "totals", "Under", -110, 47.5)])
    m = so.game_market(odds, "g")
    assert m["p_home"] + m["p_away"] == pytest.approx(1) and m["p_home"] < 0.6 and m["source"] == "pinnacle"   # raw: 60%
    assert (m["spread"], m["total"], m["p_over"]) == (3.0, 47.5, pytest.approx(0.5))
    assert so.game_market(odds, "other", spread_line=1.5, total_line=40)["spread"] == 1.5


def test_tweet_length_and_line_dropping():
    assert so.tweet_length("ñandú → 5") == 10 and so.tweet_length("🏈 a") == 4
    assert so.tweet_length("ver https://example.com/" + "x" * 90) == 27
    assert so.fit_lines([("a" * 200, 0), ("b" * 100, 1), ("c" * 60, 0)]) == "a" * 200 + "\n" + "c" * 60
    with pytest.raises(ValueError):
        so.fit_lines([("a" * 300, 0)])


# ======================================================================================
# Card and package
# ======================================================================================
def test_card_is_a_1200x1350_png_with_complete_tables(data, what_if):
    logo = io.BytesIO()
    Image.new("RGBA", (500, 500), "red").save(logo, "PNG")
    asked = []
    for d, fetch in ((data, lambda u: asked.append(u) or logo.getvalue()), (what_if, lambda u: None), (data, lambda u: b"not an image")):
        img = Image.open(io.BytesIO(so.box_score_card(d, fetch)))
        assert (img.format, img.size) == ("PNG", (1200, 1350))
    assert so.card_title(data) == "TYPICAL GAME SIM"
    assert so.card_title(what_if) == f"IF {what_if.name(what_if.out[0]).upper()} SITS"
    for side in ("away", "home"):
        t = {name: (heads, rows) for name, heads, rows in so.card_tables(data.snap, side)}
        assert {k: v[0] for k, v in t.items()} == {"PASSING": ["C/ATT", "YDS", "TD", "INT", "SK"], "RUSHING": ["CAR", "YDS", "TD"],
                                                   "RECEIVING": ["TGT", "REC", "YDS", "TD"]}
        box = [dict(zip(ss.BOX_FIELDS, v)) for v in data.snap.box_score[side].values()]
        assert sum(int(r[2]) for r in t["RUSHING"][1]) == sum(b["rush_yds"] for b in box)
        assert sum(int(r[3]) for r in t["RECEIVING"][1]) == sum(b["rec_yds"] for b in box)
    td = so.td_chances(data.sim)
    assert len(td) == 8 and [x["prob"] for x in td] == sorted((x["prob"] for x in td), reverse=True)


@pytest.fixture
def package(data, tmp_path):
    p = tmp_path / "thread.zip"
    p.write_bytes(so.package_zip(so.thread_package(data, so.build_thread(data, "es"), "es"), so.box_score_card(data)))
    return p


def test_package_round_trip(package, data):
    with zipfile.ZipFile(package) as z:
        assert sorted(z.namelist()) == ["box_score.png", "thread.json"]
    pkg, png = px.load_package(package)
    assert pkg["tweets"] == so.build_thread(data, "es") and png[:4] == b"\x89PNG"
    assert pkg["media"]["video"][0] == f"{data.away}_at_{data.home}_sim.mp4"
    assert f"{data.away}_at_{data.home}_sim" == so.video_basename(data.away, data.home)
    folder = package.parent / "dir"
    with zipfile.ZipFile(package) as z:
        z.extractall(folder)
    assert px.load_package(folder) == px.load_package(folder / "thread.json") == (pkg, png)


# ======================================================================================
# Publishing script
# ======================================================================================
class FakeX:
    def __init__(self, fail_at=None):
        self.uploads, self.posts, self.fail_at = [], [], fail_at

    def upload(self, media):
        self.uploads.append((media.kind, media.mime, b"".join(media.chunks(3))))
        return f"m{len(self.uploads)}"

    def post(self, text, media_ids, reply_to):
        if len(self.posts) == self.fail_at:
            raise px.PublishError("rate limit")
        self.posts.append((text, media_ids, reply_to))
        return f"t{len(self.posts)}{'b' if self.fail_at is None else 'a'}"


@pytest.fixture
def video(package, data):
    v = package.with_name(f"{data.away}_at_{data.home}_sim.mp4")
    v.write_bytes(b"0123456789")
    return v


def test_dry_run_is_the_default_and_needs_nothing(package, video, monkeypatch, capsys):
    for k in px.ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(px, "read_credentials", lambda: pytest.fail("credentials read in a dry run"))
    never = lambda: pytest.fail("client built in a dry run")  # noqa: E731
    assert px.main([str(package)], never) == 0 and px.main([str(package), "--dry-run"], never) == 0
    out = capsys.readouterr().out
    assert "6/6" in out and video.name in out and "box_score.png" in out and "nothing was posted" in out
    assert not px.state_path(package).exists()
    with pytest.raises(SystemExit):
        px.main([str(package), "--dry-run", "--publish"], never)


def test_dry_run_reports_problems(package, tmp_path, capsys):
    assert px.main([str(package)]) == 1 and "needs the video" in capsys.readouterr().err
    assert px.main([str(package), "--no-video"]) == 0
    assert px.main([str(package), "--video", str(tmp_path / "no.mp4")]) == 1
    assert px.main([str(tmp_path / "missing.zip")]) == 1
    pkg, png = px.load_package(package)
    pkg["tweets"][2]["text"] = "x" * 281
    long = tmp_path / "long"
    long.mkdir()
    (long / "thread.json").write_text(json.dumps(pkg), encoding="utf-8")
    x = FakeX()
    capsys.readouterr()
    assert px.main([str(long), "--no-video", "--publish"], lambda: x) == 1 and not x.posts and not x.uploads
    err = capsys.readouterr().err
    assert "post 3 has 281 characters" in err and "missing from the package" in err


def test_publish_chains_replies_and_never_posts_twice(package, video, data):
    x = FakeX()
    assert px.main([str(package), "--publish"], lambda: x) == 0
    assert [(k, m) for k, m, _ in x.uploads] == [("video", "video/mp4"), ("box_score", "image/png")]
    assert x.uploads[0][2] == b"0123456789"
    assert [p[2] for p in x.posts] == [None, "t1b", "t2b", "t3b", "t4b", "t5b"]
    assert [p[1] for p in x.posts] == [["m1"], ["m2"], None, None, None, None]
    assert [p[0] for p in x.posts] == [t["text"] for t in so.build_thread(data, "es")]
    again = FakeX()
    assert px.main([str(package), "--publish"], lambda: again) == 1 and not again.posts


def test_publish_resumes_after_a_failure(package, video):
    first, second = FakeX(fail_at=3), FakeX()
    assert px.main([str(package), "--publish"], lambda: first) == 1 and len(first.posts) == 3
    assert px.main([str(package), "--publish"], lambda: second) == 0
    assert len(second.posts) == 3 and second.posts[0][2] == "t3a" and not second.uploads     # media already posted


def test_missing_credentials_name_the_variables_only(monkeypatch):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    monkeypatch.setenv("X_API_KEY", "secret-value")
    for k in px.ENV_KEYS[1:]:
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(px.PublishError) as e:
        px.read_credentials()
    assert all(k in str(e.value) for k in px.ENV_KEYS[1:]) and "secret-value" not in str(e.value)


def test_upload_uses_the_v2_chunked_endpoints_signed_with_oauth1(tmp_path, monkeypatch):
    pytest.importorskip("tweepy")
    import requests
    x = px.TweepyX(dict.fromkeys(px.ENV_KEYS, "k"), sleep=lambda s: None)
    sent, states = [], iter(["in_progress", "succeeded"])

    def send(self, req, **kw):
        assert req.headers["Authorization"].lstrip().lower().startswith(("oauth", "b'oauth")) or b"OAuth" in req.headers["Authorization"]
        sent.append((req.method, req.url, req.body))
        r = requests.Response()
        r.status_code = 200
        body = {"data": {"id": "77"}}
        if "finalize" in req.url:
            body["data"]["processing_info"] = {"state": "pending", "check_after_secs": 1}
        if "STATUS" in req.url:
            body["data"]["processing_info"] = {"state": next(states), "check_after_secs": 1}
        r._content = json.dumps(body).encode()
        return r

    monkeypatch.setattr(requests.Session, "send", send)
    v = tmp_path / "v.webm"
    v.write_bytes(b"z" * (px.CHUNK + 5))
    assert x.upload(px.Media("video", v.name, path=v)) == "77"
    base = "https://api.x.com/2/media/upload"
    assert [(m, u.split("?")[0]) for m, u, _ in sent] == [("POST", f"{base}/initialize"), ("POST", f"{base}/77/append"),
                                                          ("POST", f"{base}/77/append"), ("POST", f"{base}/77/finalize"),
                                                          ("GET", base), ("GET", base)]
    assert json.loads(sent[0][2]) == {"media_type": "video/webm", "total_bytes": px.CHUNK + 5, "media_category": "tweet_video"}


# ======================================================================================
# Pace and phone-size type of the replay
# ======================================================================================
def test_openings_run_at_broadcast_pace(data):
    html = sr.replay_html(data.snap)
    num = lambda name: float(re.search(rf"\b{name} = ([\d.]+)", html).group(1))  # noqa: E731
    assert 5.5 <= num("COIN_S") <= 6.0 and "Math.min(3, Math.floor(u * 4))" in html      # four equal captions
    assert (num("FORM_S"), num("FLY_S"), num("RUN_S")) == (1.0, 1.8, 1.8)
    assert "KICK_S = FORM_S + FLY_S + RUN_S + 0.2;" in html


def test_replay_type_is_legible_on_a_phone(data):
    html = sr.replay_html(data.snap)
    scale = 1920 / 1600                                              # design units -> 1080p pixels
    css = lambda sel: float(re.search(rf"\n{re.escape(sel)} {{[^}}]*?font-size:([\d.]+)px", html).group(1))  # noqa: E731
    assert css("#lp") >= 26 and css("#dd") >= 26 and 17 <= css("#desc") <= 19
    assert "--fs:16px" in html
    pt = float(re.search(r"BOX_PT = ([\d.]+)", html).group(1)) * scale
    assert 22 <= pt - scale and pt <= 26
    ticker = html.split("function drawTickerC(", 1)[1].split("\nconst FCAN", 1)[0]
    assert 26 <= float(re.search(r"size = ([\d.]+)", ticker).group(1)) * scale <= 28
    assert 38 <= float(re.search(r"700 (\d+)px \$\{TEKO\}`; track", ticker).group(1)) * scale <= 42
    assert "…" not in ticker and "fit(" not in ticker                 # the description is never cut


# ======================================================================================
# Floating layout of the replay
# ======================================================================================
def test_field_is_wide_and_the_cards_float_over_it(data):
    html = sr.replay_html(data.snap)
    num = lambda name: float(re.search(rf"\b{name} = ([\d.]+)", html).group(1))  # noqa: E731
    assert 0.76 <= num("FIELD_W") <= 0.80 and "grid-template-columns" not in html
    css = html.split("\n.box {", 1)[1].split("}", 1)[0]
    for part in ("position:absolute", "height:auto", "rgba(11, 15, 23, 0.86)", "1px solid rgba(255,255,255,0.08)", "0 18px 40px rgba(0,0,0,0.65)"):
        assert part in css, part
    compose = html.split("function compose(", 1)[1].split("\nfunction ", 1)[0]
    assert compose.index("renderFieldTo(EW, EH") < compose.index("drawBoxC(c, s, q") < compose.index("drawTickerC(")


def test_box_score_headers_carry_the_logo_with_a_badge_fallback(data):
    html = sr.replay_html(data.snap)
    assert '$(side[0] + "BoxLogo").replaceChildren(head)' in html                              # live, once the logo is proven readable
    assert '$(k + "BoxLogo").innerHTML = `<span class="chip"' in html                          # until then / if it fails
    card = html.split("function drawBoxC(", 1)[1].split("\nfunction ", 1)[0]
    assert "if (logos[side]) drawLogo(c, side, x + 14 + 17.5, y + 31, 35);" in card and "abbr[side]" in card     # 42 px at 1080p
    assert "if (logos[side]) drawLogo(c, side, x0 + 21, y, 42); else badge(" in html.split("function outroBox(", 1)[1]


def test_box_score_filters(data):
    html = sr.replay_html(data.snap)
    assert 'carried = v => g(v,"car") >= 1, caughtOne = v => g(v,"rec") >= 1;' in html and "REC_TOP = 6;" in html
    live = html.split("function boxData(", 1)[1].split("\nfunction ", 1)[0]
    final = html.split("function finalRows(", 1)[1].split("\nfunction ", 1)[0]
    for part in (live, final):                              # same rule in the cards, the video and the closing slide
        assert "carried," in part and "caughtOne," in part and part.count("REC_TOP") == 1


def test_last_play_is_narrated_under_the_field(data):
    html = sr.replay_html(data.snap)
    css = html.split("\n#ticker {", 1)[1].split("}", 1)[0]
    assert "bottom:" in css and "justify-content:center" in css
    ticker = html.split('<div id="ticker"', 1)[1].split("</div>", 1)[0]
    assert ticker.index('id="pbar"') < ticker.index('id="dd"') < ticker.index('id="desc"')       # bar, down & distance, text
    assert '$("pbar").style.background = accent[p.possession];' in html
    compose = html.split("function compose(", 1)[1].split("\nfunction ", 1)[0]
    assert "ty = EH - 14 - TICKER_H" in compose and "ty - 16, i, fx)" in compose                        # the turf ends above it


def test_cards_stack_name_over_stat_and_the_scorebug_is_bigger(data):
    html = sr.replay_html(data.snap)
    for part in (".row .nm { display:block;", ".row .st { display:block;", "BUG = 1.25"):
        assert part in html, part
    card = html.split("function drawBoxC(", 1)[1].split("\nfunction ", 1)[0]
    assert "yy + rh * 0.29" in card and "yy + rh * 0.74" in card


def test_field_glows_in_the_home_colour_and_the_coin_is_large(data):
    html = sr.replay_html(data.snap)
    assert "lum(col.home[0]) < 0.12 ? accent.home : col.home[0]" in html
    assert "platform();" in html.split("function drawField(p){", 1)[1][:120]
    assert "let COIN_R = 75;" in html and "R = COIN_R," in html
    coin = float(re.search(r"spread\(w, false, (\d+)\)", html).group(1))
    assert coin * 1920 / 1600 == pytest.approx(115, abs=1)


# ======================================================================================
# Player-prop infographics
# ======================================================================================
def _pick(sim, pos="WR", stat="receptions", side="Over", line=3.5):
    p = sim.players[(sim.players["position"] == pos) & sim.players["active"].astype(bool)]
    pid = p.sort_values("target_share" if pos != "RB" else "carry_share")["gsis_id"].iloc[-1]
    return {"gsis_id": pid, "stat": stat, "side": side, "line": line, "american": -110, "book": "draftkings", "fair_prob": 0.5}


@pytest.fixture(scope="module")
def cards(con, data):
    picks = [_pick(data.sim), _pick(data.sim, "RB", "rush_yds", "Under", 44.5), _pick(data.sim, "TE", "reception_yds", "Over", 8.5),
             _pick(data.sim, "QB", "pass_yds", "Under", 230)]
    import duckdb
    full = duckdb.connect()                                  # the test league has no passing columns: add them
    for t in ("schedules", "player_weekly", "snap_counts", "injuries"):
        full.register("t", con.execute(f"SELECT * FROM {t}").df())
        full.execute(f"CREATE TABLE {t} AS SELECT * FROM t")
    for c, v in (("passing_yards", 231), ("attempts", 33)):
        full.execute(f"ALTER TABLE player_weekly ADD COLUMN IF NOT EXISTS {c} DOUBLE")
        full.execute(f"UPDATE player_weekly SET {c} = {v} WHERE position = 'QB'")
    return [so.build_prop_card(full, data.sim, p) for p in picks]


def _photo(color=(200, 30, 30), alpha=0):
    im = Image.new("RGBA", (800, 576), (0, 0, 0, alpha))
    im.paste(color + (255,), (200, 100, 600, 576))
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def test_prop_card_numbers_match_the_simulation_and_the_games(con, data, cards):
    c = cards[0]
    x = data.sim.get(c.gsis_id, "receptions")
    assert c.prob() == pytest.approx((x > 3.5).mean()) and c.break_even == pytest.approx(110 / 210)
    assert [ln for ln, _ in c.ladder()] == [1.5, 2.5, 3.5, 4.5] and dict(c.ladder())[3.5] == c.prob()
    assert [ln for ln, _ in cards[1].ladder()] == [34.5, 39.5, 44.5, 49.5]
    assert [ln for ln, _ in cards[2].ladder()] == [3.5, 8.5, 13.5, 18.5]          # no negative lines
    push = cards[3]                                                               # whole-number line
    assert push.prob() == pytest.approx((push.samples < 230).mean())
    day = con.execute("SELECT game_date FROM schedules WHERE game_id = ?", [data.game_id]).fetchone()[0]
    for k in cards:
        h = k.history
        assert len(h) and (pd.to_datetime(h["date"]) < pd.Timestamp(day)).all() and h["date"].is_monotonic_decreasing   # rule 3
        assert len(k.metrics) == 2 and len(k.context) == 2 and k.headline and set(k.outs) <= {data.away, data.home}      # + the injury / weather row
        assert all(m.amount >= 0 and m.base > 0 and m.base_label.split(":")[0] in ("NFL avg", "Season avg", "Career avg") for m in k.metrics)
    real = con.execute("SELECT receptions FROM player_weekly WHERE gsis_id = ? AND game_id = ?", [c.gsis_id, c.history["game_id"][0]]).fetchone()
    assert c.history["value"][0] == real[0]
    with pytest.raises(ValueError):
        so.build_prop_card(con, data.sim, _pick(data.sim) | {"stat": "reception_longest"})


def test_card_headline_says_when_the_defense_leans_against_the_pick(con, data):
    p = _pick(data.sim, "RB", "rush_yds", "Over", 44.5)
    sides = {s: so.build_prop_card(con, data.sim, p | {"side": s}) for s in ("Over", "Under")}
    team = str(data.sim.players.set_index("gsis_id").loc[p["gsis_id"], "team"])
    lean = so.matchup_lean(con, "rush_yds", "RB", data.home if team == data.away else data.away, data.game_id)
    against = {s: "leans against this pick" in c.headline for s, c in sides.items()}
    assert sum(against.values()) == (lean != "neutral") and (lean in ("neutral", "mixed") or not against[lean.title()])


def test_role_without_the_absent_teammate(data, con):
    p = data.sim.players
    mate = p[(p["position"] == "WR") & (p["team"] == data.away)].sort_values("target_share").iloc[-1]
    me = p[(p["position"] == "WR") & (p["team"] == data.away) & (p["gsis_id"] != mate["gsis_id"])].iloc[0]["gsis_id"]
    players = p.assign(target_share_ewm5=0.2)
    sim = dataclasses.replace(data.sim, players=players)
    hist = so.prop_history(con, me, "receptions", data.game_id)
    his = so.prop_history(con, mate["gsis_id"], "receptions", data.game_id)["game_id"].tolist()
    season = pd.concat([hist.assign(game_id=his[:1]) if len(hist) == 1 else hist.head(3).assign(game_id=[his[0], "x1", "x2"])])
    name, games = so.games_without_teammate(con, sim, season, me, "targets", [mate["gsis_id"]])
    assert name == ss.short_name(mate["player_name"]) and games["game_id"].tolist() == ["x1", "x2"]
    assert so.games_without_teammate(con, sim, season, me, "targets", []) is None


def test_games_without_a_stat_row_count_as_zero(con, cards):
    import duckdb
    c = cards[0]
    gone = c.history["game_id"][1]
    m = duckdb.connect()
    m.register("s", con.execute("SELECT * FROM schedules").df())
    m.register("w", con.execute("SELECT * FROM player_weekly").df())
    m.execute("CREATE TABLE schedules AS SELECT * FROM s")
    m.execute("CREATE TABLE player_weekly AS SELECT * FROM w WHERE NOT (gsis_id = ? AND game_id = ?)", [c.gsis_id, gone])
    assert gone not in set(so.prop_history(m, c.gsis_id, "receptions", c.game_id)["game_id"])
    m.execute("CREATE TABLE skill_games AS SELECT gsis_id, game_id, team FROM w WHERE gsis_id = ?", [c.gsis_id])
    h = so.prop_history(m, c.gsis_id, "receptions", c.game_id)
    assert len(h) == len(c.history) and h.set_index("game_id")["value"][gone] == 0


def test_prop_infographic_is_a_1080x2280_png(cards):
    asked = []
    for i, c in enumerate(cards):
        c = dataclasses.replace(c, headshots=["https://x/a.png", "https://x/b.png"])
        def fetch(url, i=i):
            asked.append(url)
            return _photo() if i == 0 or url.endswith("b.png") else None if i == 1 else b"broken"
        for f in (fetch, lambda url: None):                                       # photo, and the fallback without any image
            png = so.render_prop_infographic_png(c, f)
            img = Image.open(io.BytesIO(png))
            img.load()
            assert (img.format, img.size, png[:8]) == ("PNG", (1080, 2280), b"\x89PNG\r\n\x1a\n") and len(png) < px.MAX_IMAGE_BYTES
        assert Image.open(io.BytesIO(so.render_prop_infographic_png(c, fetch))).getpixel((900, 380)) == (200, 30, 30)   # the photo
    assert "https://x/b.png" in asked                                             # second source tried when the first fails
    rookie = dataclasses.replace(cards[0], history=cards[0].history.iloc[:0], metrics=[], context=[], headline="", player="Mononym")
    assert Image.open(io.BytesIO(so.render_prop_infographic_png(rookie))).size == (1080, 2280)
    for t in sr.TEAM_COLORS:
        assert so._contrast_white(so.prop_colors(t)[0]) >= 3, t                   # white text reads on every header


def test_injury_report_lists_who_is_out_by_team(con, data):
    p = data.sim.players[data.sim.players["active"].astype(bool)].iloc[0]
    outs, _, known = so.injury_report(con, data.sim, data.game_id, [p["gsis_id"]])
    assert known and f"{so._initial(p['player_name'])} ({p['position']})" in outs[p["team"]]


def test_absences_are_written_in_each_teams_colour(cards):
    many = [f"P. Playername{i} (WR)" for i in range(12)]
    c = dataclasses.replace(cards[0], away="PIT", home="CIN", team="CIN", outs={"PIT": many, "CIN": ["J. Mixon (RB)"]}, doubts="Questionable: " + ", ".join(many))
    zone = (0, 1440, 1080, 1622)                                 # between the context rows and OUR SIMS
    def colours(card):
        im = Image.open(io.BytesIO(so.render_prop_infographic_png(card))).convert("RGB")
        assert im.crop((1034, 1440, 1080, 1622)).getcolors() == [(46 * 182, so._rgb(so.PAGE))]      # nothing runs past the margin
        assert im.crop((0, 1606, 1080, 1622)).getcolors() == [(1080 * 16, so._rgb(so.PAGE))]        # clear of the next section
        return {k for _, k in im.crop(zone).getcolors(1 << 20)}
    pit, cin = (so._rgb(so.ink_on_light(t)) for t in ("PIT", "CIN"))
    assert pit != cin and {pit, cin} <= colours(c)
    assert so._rgb(so.SOFT) in colours(dataclasses.replace(c, outs={}, doubts="", injury_report=True))
    for t in sr.TEAM_COLORS:
        assert so._contrast_white(so.ink_on_light(t)) >= 3.3, t


def test_carousel_tweet_reads_naturally_and_fits(cards):
    make = lambda name, stat, side, line, odds, fair, p: dataclasses.replace(  # noqa: E731
        cards[0], player=name, stat=stat, side=side, line=line, american=odds, fair_prob=fair,
        samples=np.where(np.arange(10_000) < 10_000 * p, line + (1 if side == "Over" else -1), line + (-1 if side == "Over" else 1)))
    four = [make("Sam Darnold", "pass_completions", "Over", 19.5, -104, .48, .57), make("Trevor Lawrence", "pass_interceptions", "Over", .5, 109, .46, .54),
            make("Jacory Croskey-Merritt", "rush_attempts", "Under", 14.5, -119, .52, .59), make("Chase Brown", "receptions", "Under", 3.5, -160, .59, .66)]
    openings = lambda lang, kind, k=4: [h.format(k=k) for o in so.CAROUSEL_OPENINGS[lang][kind] for h in (o[1:] if k > 1 else o[:1])]  # noqa: E731
    en, es = (so.build_props_carousel_tweet(four, x) for x in ("en", "es"))
    assert en.split("\n")[0] in openings("en", "value") and "Darnold Over 19.5 completions (-104) — 57% vs 48% market" in en
    assert "Croskey-Merritt Under 14.5 rush attempts (-119) — 59% vs 52%" in en
    assert es.split("\n")[0] in openings("es", "value") and "Darnold Más de 19.5 pases completos (-104) — 57% vs 48% del mercado" in es
    assert "Brown Menos de 3.5 recepciones (-160) — 66% vs 59%" in es
    two = so.build_props_carousel_tweet(four[:2], "en")                             # room for everything
    assert "• Trevor Lawrence Over 0.5 INTs (+109) — 54% vs 46% market" in two and two.endswith("alt lines inside each card 👇")
    against = so.build_props_carousel_tweet([make("Sam Darnold", "pass_yds", "Over", 219.5, -110, .5, .4)], "en")
    assert against.split("\n")[0] in openings("en", "plain", 1) and "40% vs 50% market" in against               # no claim the numbers do not back
    for stat in so.PROP_CARD_STATS:
        for lang in ("es", "en"):
            for k in (1, 2, 3, 4):
              for p in (.59, .4):
                text = so.build_props_carousel_tweet([make("Jacory Croskey-Merritt", stat, "Under", 114.5, -119, .52, p)] * k, lang)
                assert so.tweet_length(text) <= 280 and not re.search(JARGON, text, re.I) and not re.search(r"\b(comp|rec|att)\b", text)


def test_props_pack_is_one_post_with_every_image(cards, tmp_path, capsys):
    pngs = [so.render_prop_infographic_png(c) for c in cards]
    for lang in ("es", "en"):
        assert so.tweet_length(so.build_props_carousel_tweet(cards, lang)) <= so.MAX_CHARS
    hook = so.build_props_carousel_tweet(cards)
    assert all(so.ss.short_name(c.player) in hook for c in cards)
    z = tmp_path / "props.zip"
    z.write_bytes(so.props_package_zip(cards, pngs, hook))
    with zipfile.ZipFile(z) as f:
        names = [n for n in f.namelist() if n.endswith(".png")]
        assert len(names) == 4 and f.read("tweet.txt").decode() == hook
        f.extractall(tmp_path / "dir")
    x = FakeX()
    assert px.main([str(z)], lambda: pytest.fail("posted in a dry run")) == 0 and all(n in capsys.readouterr().out for n in names[:1])
    assert px.main([str(z), "--publish"], lambda: x) == 0
    assert x.posts == [(hook, ["m1", "m2", "m3", "m4"], None)] and [b for *_, b in x.uploads] == pngs
    assert {(k, m) for k, m, _ in x.uploads} == {("prop", "image/png")}
    folder = FakeX()
    assert px.main([str(tmp_path / "dir"), "--publish"], lambda: folder) == 0 and folder.posts == x.posts
    (tmp_path / "dir" / names[2]).unlink()
    pkg, png = px.load_package(tmp_path / "dir")
    _, problems = px.build_plan(pkg, png, None, images=px.load_images(tmp_path / "dir", pkg))
    assert problems == [f"post 1 needs {names[2]}, missing from the package"]
    pkg["media"]["props"] = names + ["extra.png"]
    assert any("1 to 4 images" in p for p in px.build_plan(pkg, None, None, images=dict.fromkeys(pkg["media"]["props"], b"x"))[1])
    with pytest.raises(ValueError):
        so.props_package_zip(cards + cards[:1], pngs + pngs[:1], hook)


def test_prop_pool_recommends_realistic_edges_with_a_favorable_matchup():
    row = {"game_id": "g", "game": "A @ B", "market_key": "player_receptions", "outcome_name": "Over", "is_alternate": False, "is_bet": True,
           "edge_pct": 5.0, "n_books": 6, "hist_games": 20, "manual_depth": False, "line": 3.5, "selection": "P", "best_american": -110,
           "market_category": "Receptions", "best_book": "x"}
    rows = [row | {"gsis_id": "a", "selection_key": "a1"}, row | {"gsis_id": "a", "selection_key": "a2", "edge_pct": 9.0, "market_key": "player_reception_yds"},
            row | {"gsis_id": "b", "selection_key": "b1", "edge_pct": 40.0}, row | {"gsis_id": "c", "selection_key": "c1", "n_books": 1},
            row | {"gsis_id": "d", "selection_key": "d1", "outcome_name": "Yes", "market_key": "player_anytime_td", "line": np.nan},
            row | {"gsis_id": "e", "selection_key": "e1", "is_bet": False}, row | {"gsis_id": None, "selection_key": "t", "market_key": "totals"},
            row | {"gsis_id": "f", "selection_key": "f1", "is_alternate": True}]
    rows += [row | {"gsis_id": "h", "selection_key": "h1", "edge_pct": 9.6}, row | {"gsis_id": "i", "selection_key": "i1", "edge_pct": 3.4},
             row | {"gsis_id": "j", "selection_key": "j1", "edge_pct": 8.0, "raw_model_prob": 0.65, "fair_prob": 0.50, "model_prob": 0.58},
             row | {"gsis_id": "k", "selection_key": "k1", "edge_pct": 8.5}, row | {"gsis_id": "m", "selection_key": "m1", "edge_pct": 8.6}]
    rows = [r | {"raw_model_prob": r.get("raw_model_prob", 0.5 + r["edge_pct"] / 100), "fair_prob": 0.5, "model_prob": 0.5} for r in rows]
    lean = lambda g, pid, stat: {"k": "under", "m": "mixed"}.get(pid, "over")  # noqa: E731
    pool, rec = state.prop_pool(pd.DataFrame(rows), 4, lean)
    assert rec == ["a2", "d1"]          # h, i: edge out of 3.5-9.5; j: the card would print +15; k, m: the defense does not back it
    assert set(pool["selection_key"]) == {"a1", "a2", "b1", "c1", "d1", "e1", "h1", "i1", "j1", "k1", "m1"}        # by hand, all of them
    assert state.prop_pool(pd.DataFrame(rows), 1, lean)[1] == ["a2"] and state.prop_pool(pd.DataFrame(rows))[1] == []
    assert pool.set_index("selection_key").loc["d1", ["stat", "pick_side", "line"]].tolist() == ["anytime_td", "Over", 0.5]


def test_every_card_and_closing_screen_is_signed_fourthdown(data, what_if, cards):
    green, white = (16, 185, 129), (255, 255, 255)
    assert sr.BRAND == (("Fourth", "#FFFFFF"), ("Down", "#10B981"))
    for png in (so.box_score_card(data), so.box_score_card(what_if), so.render_prop_infographic_png(cards[0])):
        im = Image.open(io.BytesIO(png)).convert("RGB")
        foot = np.asarray(im.crop((0, im.height - 40, 260, im.height)))
        where = [np.flatnonzero((foot == c).all(axis=2).any(axis=0)) for c in (white, green)]
        assert all(len(w) > 20 for w in where) and where[0].max() < where[1].min()          # white "Fourth", then green "Down"
    html = sr.replay_html(data.snap)
    assert 'const BRAND = [["Fourth","#FFFFFF"],["Down","#10B981"]];' in html
    outro = html.split("function drawOutro(c, el){", 1)[1].split("\n}", 1)[0]
    assert outro.rstrip().endswith("signature(c);")                                         # over the three screens, live and in the video
