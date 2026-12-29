"""Coin toss / kickoff openings, the X thread studio and ``scripts/publish_x_thread.py`` (no network)."""

from __future__ import annotations

import dataclasses
import io
import json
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
    assert "introFrame(op, el); setCaption(introCaption(op, el))" in fn("loop")
    export = fn("exportVideo")
    assert "compose(c, i, 0, i - 1, op, oe)" in export
    assert export.index("compose(c, i, 0, i - 1, op, oe)") < export.index("const el = ts - start")   # before the snap
    assert "if (op) introFrame(op, el); else frame(p, t);" in fn("renderFieldTo")
    assert 'badge: "KICKOFF", color: KICK_ORANGE' in fn("introCaption")
    assert "putBall(" in fn("kickFrame") and "arc(fly)" in fn("kickFrame") and "logos[face]" in fn("coin")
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
    assert all(p["text"] and so.tweet_length(p["text"]) <= 280 and "nan" not in p["text"].lower() for p in posts)
    video = "🎬 En el video:" if lang == "es" else "🎬 In the video:"
    assert all(video in p["text"] for p in posts[2:5])
    assert f"{N:,}" in posts[0]["text"] and f"{N:,}" in posts[5]["text"]    # the real number of trials


def test_summary_and_distribution_match_the_simulation(data):
    m = data.sim.teams[data.home]["points"] - data.sim.teams[data.away]["points"]
    t = data.sim.teams[data.home]["points"] + data.sim.teams[data.away]["points"]
    posts = so.build_thread(data, "es")
    one, six = posts[0]["text"], posts[5]["text"]
    ph = np.mean(m > 0) + np.mean(m == 0) / 2
    fav, p, mk = (data.home, ph, "60%") if ph >= 0.5 else (data.away, 1 - ph, "40%")
    assert f"Gana {fav}: {100 * p:.0f}% (mercado {mk})" in one
    assert f"Cubre {data.home} -2.5: {100 * np.mean(m > 2.5):.0f}%" in one
    assert one.count("•") == 3
    assert f"Partido de 1 posesión: {100 * np.mean(np.abs(m) <= 8):.0f}%" in six
    assert f"gana por 14+: {100 * np.mean(m >= 14):.0f}%" in six and f"gana por 7+: {100 * np.mean(m <= -7):.0f}%" in six
    assert f"Total típico: {np.median(t):g} puntos" in six


def test_video_line_is_the_players_exact_box_score(data):
    pid = so._leader(data, data.away, "receiving")
    b = data.snap.box_score["away"].get(pid) or [0] * 12
    f = dict(zip(ss.BOX_FIELDS, b))
    line = so._video(data, data.away, pid, "receiving", True)
    assert line.startswith(f"🎬 En el video: {f['rec']} recepci") and f"{f['rec_yds']} yarda" in line and line.endswith(f"y {f['rec_td']} TD")
    qb = so._leader(data, data.away, "pressure")
    sacks = sum(p["play_type"] == "sack" and p["possession"] == "away" for p in data.snap.plays)
    assert so.box_line(data.snap, "away", qb)["sk"] == sacks


def test_what_if_post_compares_base_with_the_scenario(what_if):
    text = so.build_thread(what_if, "es")[1]["text"]
    who = what_if.name(what_if.out[0])
    assert f"¿Y si {who} no juega?" in text and "→" in text and "TD" in text
    imp = gs.what_if_impact(what_if.base, what_if.sim, what_if.out)
    top = imp[(imp["status"] != "OUT") & (imp["delta_yds"].abs() >= 0.5)].iloc[0]
    assert f"{top['base_mean']:.0f} → {top['wi_mean']:.0f} yds" in text


def test_coverage_shares_only_when_the_database_has_them(data):
    team = data.away
    s = {"usable": True, "short_ypa_ratio": 1.1, "deep_ypa_ratio": 0.8, "man_coverage_rate": float("nan"),
         "zone_coverage_rate": float("nan")}
    with_s = lambda **k: dataclasses.replace(data, sim=dataclasses.replace(data.sim, scheme={team: {**s, **k}}))  # noqa: E731
    text = so.build_thread(with_s(), "es")[3]["text"]
    assert "10% más que la liga" in text and "20% menos que la liga" in text and "man /" not in text
    assert "31% man / 69% zone" in so.build_thread(with_s(man_coverage_rate=0.31, zone_coverage_rate=0.69), "es")[3]["text"]


def test_thread_still_has_six_posts_without_defense_or_market(data):
    d = dataclasses.replace(data, sim=dataclasses.replace(data.sim, scheme={}), rush_def={}, lines=None,
                            market=so.game_market(pd.DataFrame(), data.game_id))
    posts = so.build_thread(d, "es")
    assert len(posts) == 6 and "mercado" not in posts[0]["text"] and all("Mediana de" in p["text"] for p in posts[2:5])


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
