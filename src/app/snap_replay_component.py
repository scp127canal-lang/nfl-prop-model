"""Broadcast-style replay of one ``snap_sim`` game: a self-contained HTML5 Canvas player in an iframe.

Layout (modern sports-broadcast look, Teko for numbers / clock / down & distance, Inter for text):

* a compact centred scorebug (away block with abbreviation, nickname, gold possession dot and three
  timeout bars, big score boxes in team colours, a dark quarter / clock box, the mirrored home block)
  and right under it a ``WIN PROBABILITY`` line: away % left, a two-colour curve with a glowing dot on
  the current play, home % right;
* the last play narrated under the field, centred: a thick bar in the colour of the team with the ball,
  down & distance and the play's full ``description``, exactly as in the play-by-play table (never
  shortened or truncated);
* the field is the protagonist: it spans the whole stage, its near sideline ``FIELD_W`` of the width, with
  everything else floating over it, on a platform rimmed with a soft glow in the home colour. A 2.5D field on dark night-stadium turf (#0F1815 / #16231F with radial light), faint lines every
  yard and stronger ones every 5, end zones in team colours, yellow goalposts and 22 players. Passes
  animate in two phases (dashed ball flight from the QB, then the tag moves to the receiver and a solid
  YAC line; ``INCOMPLETE`` stops at the target); runs draw a solid path to the ball carrier. Passes of ``ARC_AIR`` air
  yards or more and every kick draw their line through the air, along the ball's own parabola, the shadow on the turf;
* two floating box-score cards in the top corners, as tall as their content: official logo, nickname and
  ``TD · FG``, then each player on two lines (name, ``17/24 · 229 yds · 2 TD`` / ``3 car · 36 yds``), the
  active ones lit in the team colour. Rushing lists everyone with a carry (0 or negative yards too: it counts for the
  attempts prop), receiving the top ``REC_TOP`` with at least one catch;
* a compact translucent HUD over the bottom of the field with only the controls (prev, play / pause,
  next, 1x / 1.5x / 2x / 4x, scrubber, ``1 / 137`` counter; space and arrow keys too) and ``🎬 Exportar
  Video``: it replays the whole game at the speed selected in the player (special scenes at 1x, as live) on a
  fixed 1920x1080 compositor canvas that redraws every element above each frame (the layout is designed
  in 1600x900 units and drawn at a 1.2 scale, the field rendered natively at 1080p, so the size of the
  browser window never matters), records ``captureStream(60)`` with ``MediaRecorder`` at 12 Mbps (MP4
  / H.264 first, else WebM VP9 / VP8), shows ``⏺ Grabando 1080p (1.5x)... Jugada n / N`` and a
  ``⏹ Detener / Guardar`` button that stops early and downloads what was recorded; at the end it
  downloads ``{away}_at_{home}_sim.mp4`` (or ``.webm``). Recording runs in real time (about 4.5 s per
  play at 1x, ~12-13 min for a full game; less at 1.5x / 2x / 4x), keeps the video in memory until it is saved, and needs the tab to
  stay visible. ``🔊 Música ON / 🔇 OFF`` (remembered by the browser) puts :data:`MUSIC_FILE` under the video, looped at
  :data:`MUSIC_GAIN`; it only goes into the recording, the page itself is silent.

A touchdown holds a giant slanted ``TOUCHDOWN`` in the colour of the team that scored, then its extra point is kicked
(``PAT_MS``); meanwhile that side of the scorebug and its box-score card pulse in the team colour. Sacks, interceptions
(defence's colour) and good field goals (kicking team's) have their sign too, see ``signOf``. The card in front of the posts
fades while a ball is kicked at them. Routes glow on the turf.

Before each snap (``SET_MS``) the formation is named over the line of scrimmage and the strip shows the last play dimmed
under ``LAST PLAY``; from the snap on it types the new one letter by letter (``tell``). Big gains, 4th-down attempts
and changes of possession hold ``BEAT_MS`` longer.

Between plays the formation slides to the next snap (``GLIDE_MS``) while the last play fades out; the closest
defender runs down every ball carrier; accepted penalties throw a ``FLAG`` (a play they wiped out is shown first) and
gold pills next to the narration say ``First down``, ``Going for it`` or how the foul was enforced. Each quarter ends
on a card over the empty field (``End of Q1`` ... ``Final``).

Openings (``SnapGame.openings``): a coin toss at the 50 and the kickoff before the first snap, and the
kickoff of the second half, live and in the export (:data:`COIN_S` + :data:`KICK_S` seconds in the JS).

The game data is embedded as JSON; text values are escaped in JS before being written into the DOM.
Network requests: the Google Fonts stylesheet (system fallbacks if it is blocked) and the two official
team logos from ESPN's CDN (scorebug, box-score cards, both end zones, midfield, FINAL screen). Logos are requested with CORS and checked
on a scratch canvas before use, so they can never taint the recorded canvas; one that fails or takes
longer than ``LOGO_TIMEOUT`` leaves the abbreviation look. The export waits for them before recording.
Embedded with ``st.iframe`` (``streamlit.components.v1.html`` is deprecated in Streamlit 1.67), whose
sandbox allows downloads.
"""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any

import streamlit as st
from streamlit import runtime

from src.app.team_logos import team_logo_url
from src.models import snap_sim as ss

logger = logging.getLogger(__name__)

HEIGHT = 780
BRAND = (("Fourth", "#FFFFFF"), ("Down", "#10B981"))      # signature of the closing screens and of every PNG card: text, colour
MUSIC_FILE = Path(__file__).resolve().parents[2] / "assets" / "audio" / "nfl_bg_music.wav"   # scripts/generate_broadcast_music.py
MUSIC_GAIN = 0.22                # background level in the exported video
# Primary / secondary colours (hex) by nflverse abbreviation
TEAM_COLORS: dict[str, tuple[str, str]] = {
    "ARI": ("#97233F", "#FFB612"), "ATL": ("#A71930", "#A5ACAF"), "BAL": ("#241773", "#9E7C0C"),
    "BUF": ("#00338D", "#C60C30"), "CAR": ("#0085CA", "#BFC0BF"), "CHI": ("#C83803", "#0B162A"),
    "CIN": ("#FB4F14", "#000000"), "CLE": ("#FF3C00", "#311D00"), "DAL": ("#003594", "#869397"),
    "DEN": ("#FB4F14", "#002244"), "DET": ("#0076B6", "#B0B7BC"), "GB": ("#203731", "#FFB612"),
    "HOU": ("#A71930", "#03202F"), "IND": ("#002C5F", "#A2AAAD"), "JAX": ("#006778", "#D7A22A"),
    "KC": ("#E31837", "#FFB81C"), "LAC": ("#0080C6", "#FFC20E"), "LA": ("#003594", "#FFA300"),
    "LAR": ("#003594", "#FFA300"), "LV": ("#A5ACAF", "#000000"), "MIA": ("#008E97", "#FC4C02"),
    "MIN": ("#4F2683", "#FFC62F"), "NE": ("#002244", "#C60C30"), "NO": ("#D3BC8D", "#101820"),
    "NYG": ("#0B2265", "#A71930"), "NYJ": ("#125740", "#FFFFFF"), "PHI": ("#004C54", "#A5ACAF"),
    "PIT": ("#FFB612", "#101820"), "SF": ("#AA0000", "#B3995D"), "SEA": ("#69BE28", "#002244"),
    "TB": ("#D50A0A", "#FF7900"), "TEN": ("#4B92DB", "#0C2340"), "WAS": ("#5A1414", "#FFB612"),
}
DEFAULT_COLORS = ("#58A6FF", "#FF7B72")
TEAM_NAMES: dict[str, str] = {
    "ARI": "Cardinals", "ATL": "Falcons", "BAL": "Ravens", "BUF": "Bills", "CAR": "Panthers", "CHI": "Bears",
    "CIN": "Bengals", "CLE": "Browns", "DAL": "Cowboys", "DEN": "Broncos", "DET": "Lions", "GB": "Packers",
    "HOU": "Texans", "IND": "Colts", "JAX": "Jaguars", "KC": "Chiefs", "LAC": "Chargers", "LA": "Rams",
    "LAR": "Rams", "LV": "Raiders", "MIA": "Dolphins", "MIN": "Vikings", "NE": "Patriots", "NO": "Saints",
    "NYG": "Giants", "NYJ": "Jets", "PHI": "Eagles", "PIT": "Steelers", "SF": "49ers", "SEA": "Seahawks",
    "TB": "Buccaneers", "TEN": "Titans", "WAS": "Commanders",
}


def team_colors(team: str, fallback: int = 0) -> tuple[str, str]:
    return TEAM_COLORS.get(str(team).upper(), (DEFAULT_COLORS[fallback], "#8B949E"))


def team_name(team: str) -> str:
    return TEAM_NAMES.get(str(team).upper(), str(team))


def replay_payload(game: ss.SnapGame) -> dict[str, Any]:
    """JSON-serialisable data for the player: teams, names, plays (box snapshots included)."""
    plays = []
    for p in game.plays:
        q = {k: v for k, v in p.items() if k != "box_score"}
        q["box"] = p["box_score"]
        plays.append(q)
    return {"away": game.away, "home": game.home, "away_name": team_name(game.away), "home_name": team_name(game.home),
            "away_logo": team_logo_url(game.away), "home_logo": team_logo_url(game.home),
            "away_colors": team_colors(game.away, 0),
            "home_colors": team_colors(game.home, 1), "names": {k: ss.short_name(v) for k, v in game.names.items()},
            "full_names": game.names, "positions": game.positions, "fields": list(ss.BOX_FIELDS),
            "pregame_wp": game.pregame_win_prob_away, "scenario": game.scenario, "seed": game.seed, "plays": plays,
            "openings": game.openings(team_name(game.away), team_name(game.home)),
            "closing": game.closing(), "excluded": list(game.excluded)}


def _json_for_script(data: Any) -> str:
    """JSON safe to embed inside <script>: no '</' or HTML comment openers."""
    return (json.dumps(data, separators=(",", ":"), default=float)
            .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))


def music_url(path: Path = MUSIC_FILE) -> str:
    """Address of the background music for the replay's iframe, "" without the file. Streamlit serves it (as it does
    for ``st.audio``), so its 5.6 MB are not sent again inside the HTML of every replay; if that fails it is embedded."""
    if not path.is_file():
        return ""
    try:
        if runtime.exists():
            # relative to the page, so it also works when the app is served under a sub-path
            return runtime.get_instance().media_file_mgr.add(str(path), "audio/wav", "snap_replay_music").lstrip("/")
    except Exception:  # noqa: BLE001 - internal API: never lose the replay over its music
        logger.exception("could not serve the replay music; embedding it")
    return "data:audio/wav;base64," + base64.b64encode(path.read_bytes()).decode()


def replay_html(game: ss.SnapGame, height: int = HEIGHT, music: str = "") -> str:
    """The whole player. ``music``: :func:`music_url`; without it the video has no sound and the switch is off."""
    return (_TEMPLATE.replace("__HEIGHT__", str(int(height))).replace("__MUSIC_GAIN__", str(MUSIC_GAIN))
            .replace("__MUSIC__", _json_for_script(music)).replace("__BRAND__", _json_for_script(BRAND)).replace("__DATA__", _json_for_script(replay_payload(game))))


def render_snap_replay(game: ss.SnapGame, height: int = HEIGHT) -> None:
    st.iframe(replay_html(game, height, music_url()), height=height,
              alt=f"Repetición jugada por jugada simulada de {game.away} en {game.home}")


_TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=Teko:wght@600;700&display=swap">
<style>
:root { --bg:#070A10; --panel:#0B0E14; --pline:rgba(255,255,255,0.07); --line:rgba(255,255,255,0.10); --text:#E9EEF5;
        --muted:#8A94A6; --gold:#F2C14E;
        --teko:"Teko","Bahnschrift SemiBold Condensed","Roboto Condensed","Arial Narrow",sans-serif;
        --inter:"Inter","Segoe UI",system-ui,sans-serif; }
* { box-sizing:border-box; }
html,body { margin:0; height:__HEIGHT__px; color:var(--text); overflow:hidden; font-family:var(--inter);
            background:radial-gradient(ellipse at 50% 30%,#0f1620 0%,#06080c 75%); }
#app { position:relative; height:100%; --card:clamp(150px,13.4vw,226px); }   /* its inner edge stays outside the goalposts */
/* floating box scores: as tall as their content */
.box { position:absolute; top:10px; z-index:2; width:var(--card); height:auto; max-height:calc(100% - 60px); overflow-y:auto; padding:9px 8px;
       background:rgba(11, 15, 23, 0.86); border:1px solid rgba(255,255,255,0.08); border-radius:14px; box-shadow:0 18px 40px rgba(0,0,0,0.65);
       --fs:16px; font-size:var(--fs); scrollbar-width:thin; scrollbar-color:#1c2230 transparent; }
#boxA { left:10px; } #boxH { right:10px; }
.blg { flex:none; display:flex; } .blg canvas { width:34px; height:34px; display:block; }
.bh { display:flex; align-items:center; gap:9px; padding:0 6px 7px; margin-bottom:2px; border-bottom:1px solid var(--pline); }
.bhc { min-width:0; display:flex; flex-direction:column; }
.chip { font-family:var(--teko); font-weight:700; font-size:22px; line-height:1; padding:4px 7px 1px; border-radius:6px; color:#fff;
        text-shadow:0 1px 2px rgba(0,0,0,0.5); }
.bn { font-weight:700; font-size:17px; line-height:1.15; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.bt { font-family:var(--teko); font-weight:600; font-size:19px; line-height:1; padding-top:3px; color:#C9D1DC; letter-spacing:0.03em; white-space:nowrap; }
.box h4 { margin:9px 0 2px 6px; font-size:calc(var(--fs) - 1px); line-height:1.25; letter-spacing:0.08em; text-transform:uppercase; font-weight:700; }
.row { padding:2px 8px; line-height:1.2; border-radius:6px; font-variant-numeric:tabular-nums; transition:background 0.25s; }
.row .nm { display:block; color:#E9EEF5; font-weight:700; overflow-wrap:anywhere; }
.row .st { display:block; color:#FFFFFF; font-weight:600; font-size:calc(var(--fs) - 1px); }
.row.hl .nm, .row.hl .st { color:#FFFFFF; font-weight:800; }
.empty { color:var(--muted); padding:3px 7px; }
/* center column */
#center { position:absolute; top:8px; left:50%; transform:translateX(-50%); z-index:3; width:calc(100% - 2 * var(--card) - 40px);
          display:flex; flex-direction:column; gap:5px; }
#bug { align-self:center; display:flex; align-items:stretch; gap:4px; height:73px; filter:drop-shadow(0 8px 18px rgba(0,0,0,0.45)); }
.tb { display:flex; flex-direction:column; justify-content:center; gap:7px; padding:0 15px; background:var(--panel);
      border:1px solid var(--pline); min-width:188px; }
.tb.away { border-radius:10px 0 0 10px; } .tb.home { border-radius:0 10px 10px 0; align-items:flex-end; }
.tb { position:relative; }
.lg { display:none; position:absolute; top:50%; width:52px; height:52px; transform:translateY(-50%); }
.lg img { width:100%; height:100%; object-fit:contain; display:block; }
.tb.haslogo .lg { display:block; }
.tb.away .lg { left:9px; } .tb.home .lg { right:9px; }
.tb.away.haslogo { padding-left:72px; } .tb.home.haslogo { padding-right:72px; }
.tn { display:flex; align-items:center; gap:7px; }
.tb.home .tn { flex-direction:row-reverse; }
.ab { font-family:var(--teko); font-weight:700; font-size:34px; line-height:0.9; letter-spacing:0.02em; padding-top:3px; }
.nick { font-size:15px; font-weight:600; color:var(--muted); }
.pdot { width:8px; height:8px; border-radius:50%; background:var(--gold); box-shadow:0 0 8px var(--gold); visibility:hidden; }
.pdot.on { visibility:visible; }
.tos { display:flex; gap:4px; }
.to { width:23px; height:5px; border-radius:2px; background:var(--gold); }
.to.used { background:rgba(255,255,255,0.12); }
.sc { min-width:94px; display:flex; align-items:center; justify-content:center; font-family:var(--teko); font-weight:700;
      font-size:66px; line-height:1; padding-top:8px; color:#fff; text-shadow:0 2px 4px rgba(0,0,0,0.45);
      font-variant-numeric:tabular-nums; }
#clock { min-width:150px; background:#04060A; border:1px solid var(--pline); display:flex; flex-direction:column;
         align-items:center; justify-content:center; }
#fin { font-size:12px; font-weight:700; letter-spacing:0.16em; color:var(--gold); line-height:1; display:none; }
#fin.on { display:block; }
#qc { font-family:var(--teko); font-weight:600; font-size:39px; line-height:1; padding-top:6px; letter-spacing:0.03em;
      text-transform:uppercase; font-variant-numeric:tabular-nums; }
#wpline { display:flex; align-items:center; align-self:center; gap:12px; height:46px; width:100%; max-width:1000px; padding:0 4px; }
.pct { font-family:var(--teko); font-weight:700; font-size:32px; line-height:1; padding-top:4px; min-width:104px;
       font-variant-numeric:tabular-nums; }
.pct.h { text-align:right; }
#wpwrap { flex:1; display:flex; flex-direction:column; align-items:center; gap:2px; height:46px; min-width:0; }
#wplbl { font-size:11.5px; font-weight:700; letter-spacing:0.22em; color:var(--muted); line-height:1; }
#wp { width:100%; flex:1; min-height:0; display:block; }
/* the last play, narrated under the field: bar in the colour of the team with the ball, down and distance, whole description */
#ticker { position:absolute; left:50%; bottom:48px; transform:translateX(-50%); z-index:3; width:calc(100% - 24px); min-height:40px;
          display:flex; align-items:center; justify-content:center; gap:12px; }
#pbar { flex:none; align-self:stretch; width:7px; min-height:34px; border-radius:3px; background:var(--gold); }
#lp { background:var(--gold); color:#0B0F14; font-family:var(--teko); font-weight:700; letter-spacing:0.05em; font-size:26px;
      line-height:1; border-radius:6px; padding:5px 10px 1px; white-space:nowrap; flex:none; }
#lp:empty { display:none; }
#dd { font-family:var(--teko); font-weight:700; font-size:30px; line-height:1; padding-top:4px; letter-spacing:0.03em;
      text-transform:uppercase; white-space:nowrap; flex:none; }
#dd:empty { display:none; }
#desc { font-size:18px; font-weight:600; line-height:1.25; color:#FFFFFF; min-width:0; flex:0 1 auto; overflow-wrap:anywhere; }
#dd:not(:empty) ~ #desc::before { content:"— "; color:var(--muted); }
#ticker.pat #dd:not(:empty) ~ #desc::before { content:"· "; }
#ticker.last #dd:not(:empty) ~ #desc::before { content:""; }
#lastp { display:none; flex:none; border:1px solid rgba(255,255,255,0.28); border-radius:5px; color:#AEB7C4; font-size:11px; font-weight:700;
         letter-spacing:0.12em; line-height:1; padding:5px 7px; white-space:nowrap; }
#ticker.last #lastp { display:block; }
#desc, #pills { transition:opacity .2s ease; } #ticker.last #desc, #ticker.last #pills { opacity:0.5; }
#desc .todo { visibility:hidden; } #desc .caret { box-shadow:2px 0 0 var(--gold); } #pills.wait { visibility:hidden; }
#pills { display:flex; gap:6px; flex:none; }
#pills:empty { display:none; }
.pill { border:2px solid var(--gold); border-radius:999px; color:#FFD75E; background:rgba(242,193,78,0.10); font-size:15px; font-weight:700;
        line-height:1; padding:6px 14px; white-space:nowrap; text-align:center; }
#fieldwrap { position:absolute; inset:0; overflow:hidden; background:radial-gradient(ellipse 46% 85% at 0% 42%, var(--glowA, transparent), transparent),
             radial-gradient(ellipse 46% 85% at 100% 42%, var(--glowH, transparent), transparent), radial-gradient(ellipse at 50% 45%,#121c19 0%,#06080a 80%); }
#field { width:100%; height:100%; display:block; }
#banner { position:absolute; top:10px; left:50%; transform:translateX(-50%); padding:4px 24px 0; border-radius:999px;
          font-family:var(--teko); font-weight:700; letter-spacing:0.14em; font-size:30px; display:none; color:#fff;
          box-shadow:0 6px 24px rgba(0,0,0,0.45); text-shadow:0 1px 2px rgba(0,0,0,0.5); }
#recbadge { position:absolute; bottom:94px; right:12px; z-index:4; display:none; align-items:center; gap:8px; padding:6px 12px;
            border-radius:999px; background:rgba(10,14,22,0.85); border:1px solid rgba(255,92,92,0.5); font-size:12.5px;
            font-weight:700; color:#fff; }
#recbadge.on { display:flex; }
#recbadge.msg { border-color:rgba(255,255,255,0.18); } #recbadge.msg i { display:none; }
#recbadge i { display:none; }
#recbadge:not(.msg) #rectxt { animation:pulse 1.6s infinite; }
@keyframes pulse { 50% { opacity:0.55; } }
/* celebration (touchdown and its extra point): the scoring side of the scorebug and its card pulse in the team colour */
.cheer { animation:cheer 0.9s ease-in-out infinite alternate; }
.tb.cheer, .sc.cheer { position:relative; z-index:1; }
@keyframes cheer { from { box-shadow:0 0 8px 1px var(--team); border-color:var(--team); } to { box-shadow:0 0 34px 8px var(--team); border-color:var(--team); } }
.box { transition:opacity .3s ease; } .box.dim { opacity:0.1; }      /* the card in front of the posts during a kick at them */
#hud { position:absolute; left:10px; right:10px; bottom:6px; z-index:4; background:rgba(10,14,22,0.78); backdrop-filter:blur(12px);
       -webkit-backdrop-filter:blur(12px); border:1px solid rgba(255,255,255,0.12); border-radius:10px; padding:3px 6px;
       box-shadow:0 10px 30px rgba(0,0,0,0.35); }
#ctrl { display:flex; align-items:center; gap:6px; }
.btn { background:rgba(255,255,255,0.06); color:var(--text); border:1px solid rgba(255,255,255,0.10); border-radius:8px;
       height:26px; min-width:32px; padding:0 9px; font-size:13px; cursor:pointer; font-family:inherit; line-height:1; }
.btn:hover { border-color:var(--gold); }
.btn:disabled { opacity:0.4; cursor:default; border-color:rgba(255,255,255,0.10); }
.btn:focus-visible, #slider:focus-visible { outline:2px solid var(--gold); outline-offset:1px; }
#play { min-width:40px; font-weight:700; background:var(--gold); color:#0B0F14; border-color:var(--gold); }
#speeds { display:flex; border:1px solid rgba(255,255,255,0.10); border-radius:8px; overflow:hidden; }
#speeds .btn { border:0; border-radius:0; min-width:30px; padding:0 7px; font-size:12px; }
#speeds .btn.on { background:rgba(242,193,78,0.22); color:var(--gold); font-weight:700; }
#slider { flex:1; accent-color:var(--gold); min-width:60px; }
#pos { font-size:12px; color:var(--muted); min-width:58px; text-align:right; font-variant-numeric:tabular-nums; }
#exp, #music { font-weight:700; white-space:nowrap; }
#music[aria-pressed="false"] { color:var(--muted); font-weight:400; }
#exp.rec { background:rgba(255,77,77,0.18); border-color:rgba(255,77,77,0.6); }
/* closing broadcast sequence (full-frame overlay over the whole player) */
#outrowrap { position:fixed; inset:0; z-index:40; background:#000; opacity:0; pointer-events:none; transition:opacity .6s ease; }
#outrowrap.on { opacity:1; pointer-events:auto; }
#outro { width:100%; height:100%; display:block; }
#outrobar { position:absolute; top:12px; right:14px; display:flex; gap:8px; }
#outrobar .btn { background:rgba(10,14,22,0.78); border:1px solid rgba(255,255,255,0.12); }
@media (max-width: 1200px) { .tb.haslogo { min-width:0; } .tb.haslogo .nick { display:none; } #desc { font-size:17px; } }
@media (max-width: 1120px) {
  #bug { height:58px; } .tb { min-width:0; gap:5px; } .lg { width:32px; height:32px; } .ab { font-size:27px; } .to { width:18px; height:4px; }
  .tb.away.haslogo { padding-left:46px; } .tb.home.haslogo { padding-right:46px; }
  .sc { min-width:60px; font-size:46px; } #clock { min-width:102px; } #qc { font-size:28px; } .pct { font-size:26px; min-width:84px; }
}
@media (max-width: 900px) {
  .box { display:none; } #center { width:calc(100% - 20px); } .nick, #pos { display:none; }
  .tb { min-width:0; padding:0 8px; } .sc { min-width:54px; font-size:40px; } #clock { min-width:90px; }
  #lp { font-size:22px; } #dd { font-size:26px; } #desc { font-size:17px; }
  #exp, #summary { font-size:0; } #exp::before, #summary::before { content:"🎬"; font-size:13px; } #exp.rec::before { content:"⏹ Detener"; }
}
</style></head>
<body>
<div id="app">
  <div class="box" id="boxA"><div class="bh"><span class="blg" id="aBoxLogo"></span><div class="bhc"><span class="bn" id="aBoxNick"></span><span class="bt" id="aBoxTot"></span></div></div><div id="aBoxRows"></div></div>
  <div id="center">
    <div id="bug" role="group" aria-label="Marcador">
      <div class="tb away"><span class="lg" id="aLogo"></span><div class="tn"><span class="ab" id="aAbbr"></span><span class="nick" id="aNick"></span><span class="pdot" id="aPoss" title="Posesión"></span></div>
        <div class="tos" id="aTO"></div></div>
      <div class="sc" id="aSc"><span id="aScore">0</span></div>
      <div id="clock"><span id="qc">Q1 15:00</span><span id="fin">FINAL</span></div>
      <div class="sc" id="hSc"><span id="hScore">0</span></div>
      <div class="tb home"><span class="lg" id="hLogo"></span><div class="tn"><span class="ab" id="hAbbr"></span><span class="nick" id="hNick"></span><span class="pdot" id="hPoss" title="Posesión"></span></div>
        <div class="tos" id="hTO"></div></div>
    </div>
    <div id="wpline"><span class="pct" id="aPct">50%</span>
      <div id="wpwrap"><span id="wplbl">WIN PROBABILITY</span>
        <svg id="wp" viewBox="0 0 400 30" preserveAspectRatio="none" role="img" aria-label="Win Prob"></svg></div>
      <span class="pct h" id="hPct">50%</span></div>
  </div>
  <div id="ticker" role="status" aria-label="LAST PLAY"><span id="pbar"></span><span id="lp"></span><span id="dd">1ST &amp; 10</span><span id="lastp">LAST PLAY</span><span id="desc"></span><span id="pills"></span></div>
  <div id="fieldwrap"><canvas id="field"></canvas><div id="banner"></div>
      <div id="recbadge" role="status"><i></i><span id="rectxt"></span></div>
      <div id="hud">
        <div id="ctrl">
          <button class="btn" id="prev" aria-label="Prev" title="Jugada anterior (←)">&#9198;</button>
          <button class="btn" id="play" aria-label="Play" title="Reproducir / pausar (espacio)">&#9654;</button>
          <button class="btn" id="next" aria-label="Next" title="Siguiente jugada (→)">&#9197;</button>
          <div id="speeds" role="group" aria-label="Velocidad">
            <button class="btn on" data-s="1">1x</button><button class="btn" data-s="1.5">1.5x</button><button class="btn" data-s="2">2x</button><button class="btn" data-s="4">4x</button></div>
          <input type="range" id="slider" min="0" value="0" aria-label="Saltar a jugada">
          <span id="pos"></span>
          <button class="btn" id="summary" title="Salta a la secuencia de cierre: Final con la curva de Win Probability, Box score completo y el resumen de todas las simulaciones.">🎬 Ver Resumen Final</button>
          <button class="btn" id="music" aria-pressed="true" title="Música de fondo del video exportado (suave, en bucle). Aquí no suena: solo va en la grabación.">🔊 Música ON</button>
          <button class="btn" id="exp" title="Graba el partido completo (jugada 1 a la última) en video 1080p a la velocidad seleccionada (1x: ~4.5 s por jugada; las escenas especiales van siempre a 1x) y lo descarga. Puedes detenerlo antes y guardar lo grabado. Mantén esta pestaña visible mientras graba.">🎬 Exportar Video</button>
        </div>
      </div></div>
  <div class="box" id="boxH"><div class="bh"><span class="blg" id="hBoxLogo"></span><div class="bhc"><span class="bn" id="hBoxNick"></span><span class="bt" id="hBoxTot"></span></div></div><div id="hBoxRows"></div></div>
</div>
<div id="outrowrap" role="dialog" aria-label="Resumen final"><canvas id="outro"></canvas>
  <div id="outrobar"><button class="btn" id="outroreplay" title="Repetir el resumen">↻ Repetir</button>
    <button class="btn" id="outroclose" title="Volver al partido (Esc)">✕ Volver al partido</button></div></div>
<script>
const D = __DATA__;
const P = D.plays, N = P.length, F = D.fields;
const $ = id => document.getElementById(id);
const esc = s => String(s == null ? "" : s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const col = { away: D.away_colors, home: D.home_colors };
const nick = { away: D.away_name || "", home: D.home_name || "" };
const abbr = { away: D.away, home: D.home };
const other = s => s === "away" ? "home" : "away";
function rgb(h){ h = h.replace("#",""); return [0,2,4].map(i => parseInt(h.substr(i,2),16)); }
function alpha(h, a){ const [r,g,b] = rgb(h); return `rgba(${r},${g},${b},${a})`; }
function cdist(a,b){ const x=rgb(a), y=rgb(b); return Math.hypot(x[0]-y[0],x[1]-y[1],x[2]-y[2]); }
function lum(h){ const [r,g,b] = rgb(h); return (0.2126*r + 0.7152*g + 0.0722*b) / 255; }
function shade(h, m){ const [r,g,b] = rgb(h); return `rgb(${Math.round(r*m)},${Math.round(g*m)},${Math.round(b*m)})`; }
function readable(h){ if (lum(h) >= 0.42) return h; const [r,g,b] = rgb(h), m = 0.55;
  return `rgb(${Math.round(r+(255-r)*m)},${Math.round(g+(255-g)*m)},${Math.round(b+(255-b)*m)})`; }
const jersey = { home: col.home[0], away: cdist(col.away[0], col.home[0]) < 90 ? col.away[1] : col.away[0] };
const accent = { away: readable(col.away[0]), home: readable(col.home[0]) };
// the primary colour, only as much lighter as it needs to glow on the dark turf (same hue and saturation)
function vividOf(h){
  const [r, g, b] = rgb(h).map(v => v / 255), mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn; let l = (mx + mn) / 2;
  const s = d ? d / (1 - Math.abs(2 * l - 1)) : 0, H = !d ? 0 : mx === r ? ((g - b) / d + 6) % 6 : mx === g ? (b - r) / d + 2 : (r - g) / d + 4;
  const hex = L => { const f = n => { const k = (n + H * 2) % 12; return L - s * Math.min(L, 1 - L) * Math.max(-1, Math.min(k - 3, 9 - k, 1)); };
    return "#" + [f(0), f(8), f(4)].map(v => Math.round(255 * v).toString(16).padStart(2, "0")).join(""); };
  while (l < 0.9 && lum(hex(l)) < 0.3) l += 0.01;
  return hex(l);
}
const vivid = { away: vividOf(col.away[0]), home: vividOf(col.home[0]) }, GOLD_GLOW = "#FFD43B";
const scrimmage = { away: vividOf(jersey.away), home: vividOf(jersey.home) };   // as the players: two teams alike never share it
for (const s of ["away", "home"]) for (const e of [document.querySelector(".tb." + s), $(s[0] + "Sc"), $(s === "away" ? "boxA" : "boxH")]) e.style.setProperty("--team", vivid[s]);
const AMBIENT = 0.12;                                      // each team's colour washing in from its side of the dark background
$("fieldwrap").style.setProperty("--glowA", alpha(vivid.away, AMBIENT)); $("fieldwrap").style.setProperty("--glowH", alpha(vivid.home, AMBIENT));
const ORD = ["1ST","2ND","3RD","4TH"];
const TEKO = `"Teko","Bahnschrift SemiBold Condensed","Arial Narrow",sans-serif`, INTER = `"Inter","Segoe UI",sans-serif`;

// ------------------------------------------------------------------ official logos (ESPN CDN)
// logos[side] is a square canvas once the image is loaded and proven readable, else null: every drawing
// function then keeps the abbreviation look. Nothing changes while a video is being recorded.
const LOGO_SRC = { away: D.away_logo, home: D.home_logo }, LOGO_TIMEOUT = 4000, LOGO_PX = 512;
const logos = { away: null, home: null }, minis = {}, art = {}, logoJobs = {}, TURF = new Map();
// square w x w copy of an image of size iw x ih, halved step by step: one big downscale looks jagged
function shrink(src, iw, ih, w){
  let m = Math.max(iw, ih), out = src;
  do {
    const n = m / 2 > w ? Math.round(m / 2) : w, f = n / Math.max(iw, ih), k = document.createElement("canvas");
    k.width = k.height = n; const x = k.getContext("2d"); x.imageSmoothingQuality = "high";
    if (out === src) x.drawImage(src, (n - iw * f) / 2, (n - ih * f) / 2, iw * f, ih * f); else x.drawImage(out, 0, 0, n, n);
    out = k; m = n;
  } while (m > w);
  return out;
}
// the logo without its transparent margins, so every team fills its painted area equally
function trim(k){
  const w = k.width, d = k.getContext("2d").getImageData(0, 0, w, w).data; let x0 = w, y0 = w, x1 = -1, y1 = -1;
  for (let y = 0; y < w; y++) for (let x = 0; x < w; x++) if (d[(y * w + x) * 4 + 3] > 16) {
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  if (x1 < 0) return k;
  const o = document.createElement("canvas"); o.width = x1 - x0 + 1; o.height = y1 - y0 + 1;
  o.getContext("2d").drawImage(k, -x0, -y0); return o;
}
function adoptLogo(side, img){
  if (logos[side] || rec) return;
  let big, small, cut;
  try {
    big = shrink(img, img.naturalWidth, img.naturalHeight, LOGO_PX); small = shrink(big, LOGO_PX, LOGO_PX, 128);
    cut = trim(big);                                      // reads pixels: throws if the image would taint the video canvas
  } catch (e) { return; }
  logos[side] = big; minis[side] = small; art[side] = cut; TURF.clear();
  const el = $(side[0] + "Logo"); img.alt = ""; el.replaceChildren(img); el.parentElement.classList.add("haslogo");
  const head = document.createElement("canvas"); head.width = head.height = 128; head.getContext("2d").drawImage(small, 0, 0);
  $(side[0] + "BoxLogo").replaceChildren(head);            // box-score header: the logo instead of the abbreviation
  if (N && !playing) frame(P[cur], lastT);
  if (outro && outro.done) paintOutro(OUTRO_DUR);
}
function loadLogo(side){
  if (logos[side] || !LOGO_SRC[side]) return Promise.resolve();
  return logoJobs[side] = logoJobs[side] || new Promise(resolve => {
    const done = () => { clearTimeout(timer); delete logoJobs[side]; resolve(); };
    const timer = setTimeout(done, LOGO_TIMEOUT);
    const img = new Image(); img.crossOrigin = "anonymous";
    img.onload = () => { adoptLogo(side, img); done(); };
    img.onerror = done;
    img.src = LOGO_SRC[side];
  });
}
const loadLogos = () => Promise.all([loadLogo("away"), loadLogo("home")]);
function drawLogo(c, side, x, y, size){ c.imageSmoothingQuality = "high";
  c.drawImage(size <= 64 ? minis[side] : logos[side], x - size / 2, y - size / 2, size, size); }

// ------------------------------------------------------------------ scorebug
for (const s of ["away","home"]) { const k = s[0];
  $(k + "Abbr").textContent = abbr[s]; $(k + "Abbr").style.color = accent[s]; $(k + "Nick").textContent = nick[s];
  $(k + "BoxNick").textContent = nick[s]; $(k + "BoxLogo").innerHTML = `<span class="chip" style="background:${col[s][0]}">${esc(abbr[s])}</span>`;
  $(k + "Sc").style.background = `linear-gradient(180deg, ${col[s][0]} 0%, ${shade(col[s][0], 0.62)} 100%)`; }
function tos(el, n){ el.innerHTML = [0,1,2].map(i => `<div class="to${i < n ? "" : " used"}"></div>`).join(""); }

const svg = $("wp");
const WPTS = [D.pregame_wp].concat(P.map(p => p.win_prob_away));
function wpChart(i){
  const W = 400, H = 30, x = k => k / Math.max(WPTS.length - 1, 1) * W, y = v => 2 + (1 - v) * (H - 4);
  const path = arr => arr.map((v,k) => `${k ? "L" : "M"}${x(k).toFixed(1)},${y(v).toFixed(1)}`).join("");
  const cur = WPTS[i + 1], seen = path(WPTS.slice(0, i + 2));
  svg.innerHTML = `<defs><clipPath id="ct"><rect x="0" y="0" width="${W}" height="${H/2}"/></clipPath>
      <clipPath id="cb"><rect x="0" y="${H/2}" width="${W}" height="${H/2}"/></clipPath>
      <filter id="gl"><feGaussianBlur stdDeviation="1.6"/></filter></defs>
    <line x1="0" y1="${H/2}" x2="${W}" y2="${H/2}" stroke="rgba(255,255,255,0.16)" stroke-dasharray="2 3"/>
    <path d="${path(WPTS)}" fill="none" stroke="rgba(255,255,255,0.10)" stroke-width="1.2"/>
    <path d="${seen}" fill="none" stroke="${accent.away}" stroke-width="2" clip-path="url(#ct)" stroke-linejoin="round"/>
    <path d="${seen}" fill="none" stroke="${accent.home}" stroke-width="2" clip-path="url(#cb)" stroke-linejoin="round"/>
    <circle cx="${x(i+1)}" cy="${y(cur)}" r="5" fill="#fff" opacity="0.55" filter="url(#gl)"/>
    <circle cx="${x(i+1)}" cy="${y(cur)}" r="3" fill="#fff"/>`;
  $("aPct").textContent = `${abbr.away} ${Math.round(100 * cur)}%`; $("aPct").style.color = accent.away;
  $("hPct").textContent = `${Math.round(100 * (1 - cur))}% ${abbr.home}`; $("hPct").style.color = accent.home;
}

// ------------------------------------------------------------------ box scores
const fi = k => F.indexOf(k);
const g = (v,k) => v[fi(k)];
const REC_TOP = 6;                                         // receivers listed (at least one catch), by yards
const carried = v => g(v,"car") >= 1, caughtOne = v => g(v,"rec") >= 1;   // a carry for 0 or fewer yards is still an attempt
function boxData(side, q){
  const b = q.box[side] || {}, hl = new Set([q.primary_player, q.secondary_player].filter(Boolean));
  const sec = (title, cond, fmt, key, top) => ({ title, rows: Object.entries(b).filter(([id,v]) => cond(v))
      .sort((a,c) => g(c[1],key) - g(a[1],key)).slice(0, top)
      .map(([id,v]) => ({ id, name: D.names[id] || id, stat: fmt(v), hl: hl.has(id) })) });
  const td = n => n > 0 ? ` · ${n} TD` : "";
  return [
    sec("Passing", v => g(v,"att") > 0,
        v => `${g(v,"cmp")}/${g(v,"att")} · ${g(v,"pass_yds")} yds${td(g(v,"pass_td"))}${g(v,"int") > 0 ? ` · ${g(v,"int")} INT` : ""}`, "pass_yds"),
    sec("Rushing", carried, v => `${g(v,"car")} car · ${g(v,"rush_yds")} yds${td(g(v,"rush_td"))}`, "rush_yds"),
    sec("Receiving", caughtOne, v => `${g(v,"rec")} rec · ${g(v,"rec_yds")} yds${td(g(v,"rec_td"))}`, "rec_yds", REC_TOP),
  ];
}
function boxHtml(side, q){                                // the card below its header
  const c = col[side][0];
  return boxData(side, q).map(s => `<h4 style="color:${accent[side]}">${s.title}</h4>` + (s.rows.map(r =>
      `<div class="row${r.hl ? " hl" : ""}"${r.hl ? ` style="background:linear-gradient(90deg, ${alpha(c, 0.80)} 0%, ${alpha(c, 0.25)} 70%, transparent 100%); box-shadow:inset 4px 0 0 ${accent[side]}"` : ""}>
       <span class="nm">${esc(r.name)}</span><span class="st">${esc(r.stat).replace(/(\S) (?=[A-Za-z])/g, "$1\u00a0")}</span></div>`).join("") || `<div class="empty">—</div>`)).join("");
}
const boxTotals = (side, q) => { const t = q.box.team[side]; return `TD ${t.td + t.def_td} · FG ${t.fg}`; };
// largest type (16 -> 14 px) at which the whole box score fits above the controls; beyond that the card scrolls
function fitBox(el){ for (let f = 16; f >= 14; f -= 0.5) { el.style.setProperty("--fs", f + "px"); if (el.scrollHeight <= el.clientHeight) break; } }

// ------------------------------------------------------------------ field (2.5D, night-stadium turf)
const cv = $("field"), hud = $("hud");
let ctx = cv.getContext("2d");
let CW = 0, CH = 0, TOP = 0, BOT = 0, PS = 1;             // PS: size of players, ball and tags on a wide field
const FIELD_W = 0.78, FAR_W = 0.58;                        // near / far sideline over the stage width (0.94 / 0.64 on phones: no cards)
let COIN_R = 75;                                           // radius of the coin toss coin: 75 px live, 96 units = 115 px in the video
const spread = (w, wide, coin) => { COIN_R = coin; [NEAR, FAR] = wide ? [0.94, 0.64] : [FIELD_W, FAR_W]; PS = Math.min(1.45, Math.max(1, w * NEAR / 900)); };
let NEAR = FIELD_W, FAR = FAR_W;
function resize(){ const r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  CW = r.width; CH = r.height; cv.width = Math.round(CW * dpr); cv.height = Math.round(CH * dpr); ctx.setTransform(dpr,0,0,dpr,0,0);
  spread(CW, window.innerWidth <= 900, 75);
  const strip = $("wpline").getBoundingClientRect().bottom - r.top; $("banner").style.top = `${strip + 1}px`;
  TOP = strip + 20; BOT = $("ticker").getBoundingClientRect().top - r.top - 18; COIN_R = Math.min(75, (BOT - TOP) * 0.2); }
// x = yards from the away goal line (-10..110 incl. end zones), y = across (0 far .. 53.3 near)
function proj(x, y){ const v = Math.max(0, Math.min(1, y / 53.3)), w = CW * (FAR + (NEAR - FAR) * v);
  return [CW / 2 + ((x + 10) / 120 - 0.5) * w, TOP + (BOT - TOP) * v, (0.74 + 0.46 * v) * PS, w / 120]; }
function poly(pts){ ctx.beginPath(); pts.forEach((p,i) => { const q = proj(p[0], p[1]); i ? ctx.lineTo(q[0],q[1]) : ctx.moveTo(q[0],q[1]); }); ctx.closePath(); }
function quad(x0, x1, fill){ poly([[x0,0],[x1,0],[x1,53.3],[x0,53.3]]); ctx.fillStyle = fill; ctx.fill(); }
function yline(x, color, w, glow){ const a = proj(x,0), b = proj(x,53.3); ctx.save();
  if (glow) { ctx.shadowColor = color; ctx.shadowBlur = 8; }
  ctx.beginPath(); ctx.moveTo(a[0],a[1]); ctx.lineTo(b[0],b[1]); ctx.strokeStyle = color; ctx.lineWidth = w; ctx.stroke(); ctx.restore(); }
function goalpost(x){
  const base = proj(x, 26.65), ppy = base[3];
  const bar = 3.33 * ppy * 2.2, up = 9 * ppy * 2.2, l = proj(x, 26.65 - 3.08), r = proj(x, 26.65 + 3.08);
  ctx.beginPath(); ctx.ellipse(base[0], base[1] + 2, 7 * base[2], 2.2 * base[2], 0, 0, Math.PI * 2); ctx.fillStyle = "rgba(0,0,0,0.5)"; ctx.fill();
  ctx.save(); ctx.strokeStyle = "#FFD60A"; ctx.lineCap = "round"; ctx.shadowColor = "rgba(255,214,10,0.6)"; ctx.shadowBlur = 8;
  ctx.lineWidth = Math.max(3, 4.5 * base[2]);
  ctx.beginPath(); ctx.moveTo(base[0], base[1]); ctx.lineTo(base[0], base[1] - bar); ctx.stroke();
  ctx.lineWidth = Math.max(2.4, 3.4 * base[2]);
  ctx.beginPath(); ctx.moveTo(l[0], l[1] - bar); ctx.lineTo(r[0], r[1] - bar); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(l[0], l[1] - bar); ctx.lineTo(l[0], l[1] - bar - up);
  ctx.moveTo(r[0], r[1] - bar); ctx.lineTo(r[0], r[1] - bar - up); ctx.stroke(); ctx.restore();
}
// Logos painted on the turf. The artwork (turned rot quarter-turns) is mapped row by row through proj(), the
// field's own projection, so its sides converge exactly like the yard lines and the end-zone borders around
// it (a single affine skew could only match one of the two sides). w x h: size in px on the row through
// (xc, 26.65). Built once per field size and cached; alpha is applied to the finished picture.
const EZ_ALPHA = 0.82, EZ_YDS = 8.2, EZ_MAX_RATIO = 2.4, MID_ALPHA = 0.25, MID_YDS = 34, MID_SCALE_Y = 0.65;
function turfLogo(side, xc, w, h, rot, a){
  const px = ctx.getTransform().a || 1, key = [side, xc, w, h, CW, CH, TOP, BOT, px].map(v => v.toFixed ? v.toFixed(2) : v).join();
  let m = TURF.get(key);
  if (!m) {
    if (TURF.size > 11) TURF.clear();
    const L = art[side], turned = rot % 2 !== 0; let src = document.createElement("canvas");
    src.width = turned ? L.height : L.width; src.height = turned ? L.width : L.height;
    let x = src.getContext("2d"); x.translate(src.width / 2, src.height / 2); x.rotate(rot * Math.PI / 2);
    x.drawImage(L, -L.width / 2, -L.height / 2);
    while (src.width > 2 * w * px && src.height > 2 * h * px) { const k = document.createElement("canvas");   // halve: no jagged edges
      k.width = Math.ceil(src.width / 2); k.height = Math.ceil(src.height / 2); x = k.getContext("2d"); x.imageSmoothingQuality = "high";
      x.drawImage(src, 0, 0, k.width, k.height); src = k; }
    const mid = proj(xc, 26.65), hy = w / mid[3] / 2, top = mid[1] - h / 2, yard = r => (top + r - TOP) / (BOT - TOP) * 53.3;
    const ends = [yard(0), yard(h)].flatMap(y => [proj(xc - hy, y)[0], proj(xc + hy, y)[0]]), left = Math.min(...ends), wide = Math.max(...ends) - left;
    const k = document.createElement("canvas"); k.width = Math.max(1, Math.ceil(wide * px)); k.height = Math.max(1, Math.round(h * px));
    x = k.getContext("2d"); x.imageSmoothingQuality = "high"; const sh = src.height / k.height;
    for (let r = 0; r < k.height; r++) { const y = yard((r + 0.5) / k.height * h), l = proj(xc - hy, y)[0], e = proj(xc + hy, y)[0];
      x.drawImage(src, 0, r * sh, src.width, sh, (l - left) * px, r, (e - l) * px, 1); }
    m = {k, x: left, y: top, w: k.width / px, h}; TURF.set(key, m);
  }
  ctx.save(); ctx.globalAlpha = a; ctx.drawImage(m.k, m.x, m.y, m.w, m.h); ctx.restore();
}
// visitor (left, turned -90 deg) and home (right, +90 deg) logos fill the 10-yard end zones
function endzoneLogo(side, xc){
  const L = art[side]; if (!L) return false;
  const across = EZ_YDS * proj(xc, 26.65)[3], f = Math.min(across / L.height, EZ_MAX_RATIO * across / L.width);
  turfLogo(side, xc, L.height * f, L.width * f, xc < 50 ? -1 : 1, EZ_ALPHA); return true;
}
// home logo at the 50, flattened to MID_SCALE_Y of its height as seen from the stands
function midLogo(){
  const L = art.home; if (!L) return;
  const W = MID_YDS * proj(50, 26.65)[3], f = Math.min(W / L.width, W * 0.9 / L.height);
  turfLogo("home", 50, L.width * f, L.height * f * MID_SCALE_Y, 0, MID_ALPHA);
}
// platform under the turf: a rim just outside the sidelines glowing in the home colour (lightened if nearly black)
const GLOW = lum(col.home[0]) < 0.12 ? accent.home : col.home[0];
function platform(){                                       // drawn once per field size: a wide blur is slow to repeat
  const px = ctx.getTransform().a || 1, key = ["rim", CW, CH, TOP, BOT, NEAR, px].join(); let k = TURF.get(key);
  if (!k) {
    k = document.createElement("canvas"); k.width = Math.ceil(CW * px); k.height = Math.ceil(CH * px);
    const x = k.getContext("2d"), a = proj(-10, 0), b = proj(110, 0), d = proj(110, 53.3), e = proj(-10, 53.3), m = 5;
    x.setTransform(px, 0, 0, px, 0, 0); x.lineJoin = "round"; x.beginPath();
    x.moveTo(a[0] - m, a[1] - m); x.lineTo(b[0] + m, b[1] - m); x.lineTo(d[0] + m * 1.3, d[1] + m * 2); x.lineTo(e[0] - m * 1.3, e[1] + m * 2); x.closePath();
    x.fillStyle = shade(col.home[0], 0.35); x.strokeStyle = GLOW; x.lineWidth = 2; x.shadowColor = GLOW;   // blur is in device pixels
    x.shadowBlur = 36 * px; x.globalAlpha = 0.6; x.fill(); x.shadowBlur = 10 * px; x.globalAlpha = 0.7; x.stroke();
    TURF.set(key, k);
  }
  ctx.drawImage(k, 0, 0, k.width / px, k.height / px);
}
function drawField(p){
  ctx.clearRect(0, 0, CW, CH);
  platform();
  for (let k = 0; k < 20; k++) quad(k*5, k*5+5, k % 2 ? "#0F1815" : "#121D19");
  quad(-10, 0, shade(col.away[0], 0.85)); quad(100, 110, shade(col.home[0], 0.85));
  ctx.save(); poly([[-10,0],[110,0],[110,53.3],[-10,53.3]]); ctx.clip();
  const c = proj(50, 28), gr = ctx.createRadialGradient(c[0], c[1], 10, c[0], c[1], CW * 0.6);
  gr.addColorStop(0, "rgba(46,74,64,0.55)"); gr.addColorStop(0.5, "rgba(22,35,31,0.25)"); gr.addColorStop(1, "rgba(0,0,0,0.5)");
  ctx.fillStyle = gr; ctx.fillRect(0, 0, CW, CH); ctx.restore();
  midLogo();                                              // under the yard lines and the players
  for (let x = 1; x < 100; x++) if (x % 5) yline(x, "rgba(255,255,255,0.055)", 1);          // faint 1-yard lines
  for (let x = 5; x < 100; x += 5) yline(x, x % 10 ? "rgba(255,255,255,0.26)" : "rgba(255,255,255,0.42)", x === 50 ? 2.2 : x % 10 ? 1.1 : 1.5);
  ctx.strokeStyle = "rgba(255,255,255,0.22)"; ctx.lineWidth = 1;
  for (let x = 1; x < 100; x++) if (x % 5) for (const yy of [23.6, 29.7]) {
    const a = proj(x, yy - 0.5), b = proj(x, yy + 0.5); ctx.beginPath(); ctx.moveTo(a[0],a[1]); ctx.lineTo(b[0],b[1]); ctx.stroke(); }
  poly([[-10,0],[110,0],[110,53.3],[-10,53.3]]); ctx.strokeStyle = "rgba(255,255,255,0.75)"; ctx.lineWidth = 2; ctx.stroke();
  yline(0, "rgba(255,255,255,0.85)", 2.2); yline(100, "rgba(255,255,255,0.85)", 2.2);
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  for (let x = 10; x <= 90; x += 10) { const n = x <= 50 ? x : 100 - x;
    for (const yy of [9, 44.3]) { const q = proj(x, yy), fs = Math.round(22 * q[2]);
      ctx.font = `700 ${fs}px ${TEKO}`; ctx.fillStyle = "rgba(255,255,255,0.55)";
      ctx.fillText(String(n), Math.round(q[0]), Math.round(q[1]) + fs * 0.08); } }
  for (const [x, t, s] of [[-5, D.away, "away"], [105, D.home, "home"]]) { if (endzoneLogo(s, x)) continue;
    const q = proj(x, 26.65);                              // no logo: abbreviation, as painted text
    ctx.save(); ctx.translate(q[0], q[1]); ctx.rotate(x < 0 ? -Math.PI / 2 : Math.PI / 2);
    ctx.font = `700 ${Math.round(36 * q[2])}px ${TEKO}`; ctx.fillStyle = "rgba(255,255,255,0.9)"; ctx.fillText(t, 0, 3); ctx.restore(); }
  goalpost(-10); goalpost(110);
  if (!p) return;
  yline(p.field_x, scrimmage[p.possession], 3, true);     // line of scrimmage: the team with the ball
  if (p.fdAlpha != null) ctx.globalAlpha = p.fdAlpha;      // fading in or out between plays
  if (!isKick(p) && p.first_down_x != null && Math.abs(p.first_down_x - p.field_x) > 0.1)
    yline(p.first_down_x, "#FFE14D", 3, true);
  ctx.globalAlpha = 1;
}

// ------------------------------------------------------------------ formations & play animation
// lineup: the call the teams line up for (a foul before the snap keeps it in p.intended)
const lineup = p => p.intended || p.play_type, isKick = p => ["punt", "field_goal", "extra_point"].includes(lineup(p));
const isTD = p => p.scoring === "td" || p.scoring === "def_td", isPAT = p => p.play_type === "extra_point";
const hasReturn = p => p.play_type === "punt" && p.return_yards > 0;
function formation(p){
  const dir = p.possession === "away" ? 1 : -1, L = p.field_x, C = 26.65, o = [], d = [];
  const call = lineup(p), kick = isKick(p);
  for (const dy of [-4,-2,0,2,4]) o.push({x:L-dir*0.8, y:C+dy, role:"OL"});
  if (call === "punt") { o.push({x:L-dir*14, y:C, role:"K"}); o.push({x:L-dir*1, y:C+7, role:"W"}); o.push({x:L-dir*1, y:C-7, role:"W"});
    o.push({x:L-dir*5, y:C+2, role:"PP"}); o.push({x:L-dir*1, y:3, role:"G"}); o.push({x:L-dir*1, y:50.3, role:"G"}); }
  else if (call === "field_goal" || call === "extra_point") { o.push({x:L-dir*7, y:C, role:"H"}); o.push({x:L-dir*9.5, y:C-1.5, role:"K"});
    for (const dy of [-6,6,-8,8]) o.push({x:L-dir*1, y:C+dy, role:"W"}); }
  else {                                                   // the called package: RBs, TEs and the rest wide, from the gun or under center
    const under = p.alignment === "under_center", nrb = p.personnel ? +p.personnel[0] : 1, nte = p.personnel ? +p.personnel[1] : 1;
    const backs = under ? nrb > 1 ? [[4.4, 0], [7.2, 0], [6, 3]] : [[6.8, 0]] : [[6.5, 2.5], [6.5, -2.5], [8.5, 0]];
    o.push({x:L-dir*(under ? 1.9 : 5), y:C, role:"QB"});
    if (nrb > 1 && under) backs.unshift(backs.splice(1, 1)[0]);                                   // the deep back of the I gets the ball
    for (const [dx, dy] of backs.slice(0, nrb)) o.push({x:L-dir*dx, y:C+dy, role:"RB"});
    for (const dy of [6, -6, 8, -8, 10].slice(0, nte)) o.push({x:L-dir*1.3, y:C+dy, role:"TE"});
    for (const [dx, y] of [[1, 4], [1, 49.3], [1.5, 13], [1.5, 41], [1.8, 17]].slice(0, 5 - nrb - nte)) o.push({x:L-dir*dx, y, role:"WR"}); }
  for (const dy of [-3,-1,1,3]) d.push({x:L+dir*1.2, y:C+dy, role:"DL"});
  if (kick) { for (const dy of [-5,5,-7]) d.push({x:L+dir*1.5, y:C+dy}); d.push({x:L+dir*12, y:C-8}); d.push({x:L+dir*12, y:C+8});
    d.push({x:L+dir*(call === "punt" ? Math.min(p.kick_yards || 40, 45) : 6), y:C, role:"RET"}); d.push({x:L+dir*8, y:C}); }
  else { for (const dy of [-5,0,5]) d.push({x:L+dir*5, y:C+dy}); d.push({x:L+dir*7, y:4}); d.push({x:L+dir*7, y:49.3});
    d.push({x:L+dir*13, y:18}); d.push({x:L+dir*13, y:35.3}); }
  return {o, d, dir, L};
}
const lerp = (a,b,t) => a + (b - a) * t;
const cubic = t => t < 0.5 ? 4*t*t*t : 1 - Math.pow(-2*t + 2, 3) / 2;      // easeInOutCubic
const ease = t => t < 0.5 ? 2*t*t : 1 - Math.pow(-2*t + 2, 2) / 2;
const outCubic = t => 1 - Math.pow(1 - t, 3);              // at full speed from the start, braking into the contact
const flight = k => k + 0.35 * Math.sin(2 * Math.PI * k) / (2 * Math.PI);    // a ball in the air: a third slower at the top of its arc
const along = (pts, u) => {                                // [route so far] at share u of a polyline's length: the last point is where he is
  const len = pts.slice(1).map((q, n) => Math.hypot(q[0] - pts[n][0], q[1] - pts[n][1])); let left = u * len.reduce((a, b) => a + b, 0); const out = [pts[0]];
  for (let n = 0; n < len.length; n++) { if (left < len[n]) { out.push(lp(pts[n], pts[n + 1], left / len[n])); return out; } out.push(pts[n + 1]); left -= len[n]; }
  return out; };
const airTrail = (at, u) => Array.from({length: 25}, (_, n) => at(u * n / 24));      // the parabola flown so far, as [x, y, height]
const seg = (t, a, b) => Math.max(0, Math.min(1, (t - a) / (b - a)));
const clampX = x => Math.max(-9.5, Math.min(109.5, x));
const laneY = (d, dir) => 26.65 + ({left:-1, middle:0, right:1}[d || "middle"]) * dir * 14;
const lp = (a, b, t) => [lerp(a[0], b[0], t), lerp(a[1], b[1], t)];

function dot(x, y, fill, r){ const q = proj(x, y), R = r * q[2];
  ctx.beginPath(); ctx.ellipse(q[0], q[1] + R * 0.85, R * 1.05, R * 0.35, 0, 0, Math.PI * 2); ctx.fillStyle = "rgba(0,0,0,0.5)"; ctx.fill();
  ctx.beginPath(); ctx.arc(q[0], q[1], R, 0, Math.PI * 2); ctx.fillStyle = fill; ctx.fill();
  ctx.lineWidth = 1.7; ctx.strokeStyle = "#fff"; ctx.stroke(); }
function tag(x, y, text, opts){ if (!text) return; const q = proj(x, y), o = opts || {};
  ctx.font = `700 ${Math.round((o.size || 12) * PS)}px ${INTER}`; const w = ctx.measureText(text).width + 14, h = Math.round(19 * PS);
  const lift = o.lift != null ? o.lift : 9 * q[2] + 12, bx = q[0] - w / 2, by = q[1] - lift - h;
  ctx.fillStyle = o.bg || "rgba(10,14,22,0.92)"; ctx.strokeStyle = o.border || "#F2C14E"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.roundRect(bx, by, w, h, 7); ctx.fill(); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(q[0] - 4, by + h); ctx.lineTo(q[0] + 4, by + h); ctx.lineTo(q[0], by + h + 5); ctx.closePath(); ctx.fill();
  ctx.fillStyle = o.color || "#fff"; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(text, q[0], by + h / 2 + 0.5); }
// Vector football centred on (x, y), nose towards angle (screen radians): 15 x 9 px at scale 1. In flight the
// shadow stays on the turf, lift px below the ball (lift follows the flight parabola), smaller the higher it is.
function drawFootball(ctx, x, y, angle, isAirborne, scale = 1, lift = isAirborne ? 12 : 0, spin = 0){      // spin: end-over-end turn of a place kick
  const up = isAirborne ? Math.max(0, lift) : 0, sh = Math.max(0.6, 1 - up / 160);
  ctx.save(); ctx.translate(x, y); ctx.scale(scale, scale);
  ctx.beginPath(); ctx.ellipse(0, 5 + up / scale, 7 * sh, 2.6 * sh, 0, 0, Math.PI * 2); ctx.fillStyle = "rgba(0, 0, 0, 0.45)"; ctx.fill();
  ctx.rotate(angle); if (Math.cos(angle) < 0) ctx.scale(1, -1);        // laces and light stay on top when it goes left
  if (spin) ctx.rotate(spin);                              // after the mirror: the same turn in both directions
  const body = () => { ctx.beginPath(); ctx.moveTo(-7.5, 0); ctx.bezierCurveTo(-4, -6, 4, -6, 7.5, 0); ctx.bezierCurveTo(4, 6, -4, 6, -7.5, 0); ctx.closePath(); };
  const leather = ctx.createLinearGradient(0, -4.5, 0, 4.5); leather.addColorStop(0, "#9E4B18"); leather.addColorStop(1, "#5E2A0B");
  body(); ctx.fillStyle = leather; ctx.fill();
  ctx.save(); body(); ctx.clip(); ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.1;   // curved stripes near the tips
  for (const e of [-1, 1]) { ctx.beginPath(); ctx.moveTo(e * 4.4, -5); ctx.quadraticCurveTo(e * 5.6, 0, e * 4.4, 5); ctx.stroke(); }
  ctx.restore();
  ctx.strokeStyle = "#fff"; ctx.lineCap = "round"; ctx.lineWidth = 0.9;              // laces: seam + 3 stitches
  ctx.beginPath(); ctx.moveTo(-2.9, -0.8); ctx.lineTo(2.9, -0.8);
  for (const k of [-1.7, 0, 1.7]) { ctx.moveTo(k, -2.2); ctx.lineTo(k, 0.6); } ctx.stroke();
  body(); ctx.lineJoin = "round"; ctx.lineWidth = 1.2; ctx.strokeStyle = "rgba(255, 255, 255, 0.85)"; ctx.stroke();
  ctx.restore();
}
const BALL_UP = 6, arc = k => 4 * k * (1 - k);             // px per height unit; flight parabola (0 -> 1 -> 0)
const ballXY = b => { const q = proj(b[0], b[1]); return [q[0], q[1] - (b[2] || 0) * BALL_UP * q[2], q[2]]; };
// ball = [x, y, height] on the field; aim = two such points giving its heading; held: tucked at the carrier's side
function putBall(ball, aim, air, held, spin){
  const q = ballXY(ball), a = ballXY(aim[0]), b = ballXY(aim[1]), ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
  const side = held ? (Math.cos(ang) < 0 ? -6 : 6) * q[2] : 0;
  drawFootball(ctx, q[0] + side, q[1] + (held ? 5 * q[2] : 0), ang, air, q[2], ball[2] * BALL_UP * q[2], spin);
}
function stroke(points, color, width, dash, glow){           // a route on the turf or [x, y, height] in the air, with a soft neon glow
  if (points.length < 2) return; ctx.save(); ctx.setLineDash(dash || []); const px = ctx.getTransform().a || 1;      // blur is in device pixels
  ctx.lineCap = "round"; ctx.lineJoin = "round"; ctx.strokeStyle = color; ctx.lineWidth = width; ctx.shadowColor = glow || GOLD_GLOW; ctx.shadowBlur = 14 * px;
  ctx.beginPath(); points.forEach((p, i) => { const q = ballXY(p); i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); });
  ctx.stroke(); ctx.shadowBlur = 5 * px; ctx.stroke(); ctx.restore(); }                  // wide halo + bright core

const isPass = p => ["pass_complete","pass_incomplete","interception"].includes(p.play_type) || (p.play_type === "touchdown" && p.play_family === "pass");
const isRush = p => p.play_type === "rush" || (p.play_type === "touchdown" && p.play_family === "rush");
const nearest = (arr, pt) => arr.reduce((a, z) => Math.hypot(z.x - pt[0], z.y - pt[1]) < Math.hypot(a.x - pt[0], a.y - pt[1]) ? z : a);

// a yellow flag on the turf at (x, y), k in [0, 1] of its throw, with its FLAG label
function drawFlag(x, y, k){
  const q = proj(x, y), z = q[2], h = (1 - ease(k)) * 60 * z;
  ctx.save(); ctx.globalAlpha *= Math.min(1, k * 3);
  ctx.beginPath(); ctx.ellipse(q[0], q[1] + 3 * z, 9 * z, 3 * z, 0, 0, Math.PI * 2); ctx.fillStyle = "rgba(0,0,0,0.45)"; ctx.fill();
  ctx.save(); ctx.translate(q[0], q[1] - h); ctx.rotate((1 - k) * 5); ctx.scale(z, z);
  ctx.beginPath(); ctx.moveTo(-9, -5); ctx.quadraticCurveTo(-3, -9, 2, -5); ctx.quadraticCurveTo(6, -2, 10, -5);
  ctx.lineTo(8, 4); ctx.quadraticCurveTo(3, 7, -1, 3); ctx.quadraticCurveTo(-5, 0, -8, 3); ctx.closePath();
  ctx.fillStyle = "#FFD400"; ctx.fill(); ctx.lineWidth = 1; ctx.strokeStyle = "#8A6A00"; ctx.stroke(); ctx.restore();
  if (k >= 1) tag(x, y, "FLAG", {bg: "#FFD400", border: "#FFF3B0", color: "#14110A", size: 14, lift: 14 * z});
  ctx.restore();
}
// Everything on the field at progress t in [0, 1] of play p, in field yards; nothing is drawn here. A play wiped
// out by a flag is animated as it happened (p.nullified).
const PRE = 0.14, DOWNED = 0.92, ARC_AIR = 8, RIPPLE_MS = 300;    // snap; ball carrier down (shares of the play); air yards that draw an arc
function scene(play, t, ms){                               // ms: time since the play ended, null once it is long over
  const p = play.nullified ? {...play, ...play.nullified} : play;
  let tackle = null, flag = null, hit = null;              // tackle: where the ball carrier is and ends
  const f = formation(p), dir = f.dir, L = f.L;
  const pos = new Map(); f.o.concat(f.d).forEach(z => pos.set(z, [z.x, z.y]));
  const moved = new Set();
  const put = (z, v) => { pos.set(z, v); moved.add(z); };
  const qb = f.o.find(z => z.role === "QB"), rb = f.o.find(z => z.role === "RB") || f.o[10];
  const tdExtra = p.play_type === "touchdown" ? dir * 3 : 0;
  const endX = clampX((p.end_x != null ? p.end_x : L + dir * (p.yards_gained || 0)) + tdExtra);
  let ball = null, aim = null, air = false, held = true, label = null, chip = null, dashed = [], solid = [], complete = false, made = false, spin = 0;   // made: a good kick, same change in the team colour; complete: the pass was caught, its line turns solid
  if (isPass(p)) {
    const airYds = p.air_yards != null ? p.air_yards : 8, cy = laneY(p.pass_direction, dir);
    const catchP = [clampX(L + dir * airYds), cy], endP = [endX, cy + ((p.play_id * 37) % 7 - 3) * 0.4];
    const spot = {RB: "RB", FB: "RB", HB: "RB", TE: "TE"}[D.positions[p.secondary_player]] || "WR", men = f.o.filter(z => z.role === spot);
    const rz = nearest(men.length ? men : f.o.filter(z => z.role === "WR" || z.role === "TE"), [L, cy]);
    const drop = [qb.x - dir * (p.alignment === "under_center" ? 5.5 : 2), qb.y];      // under center: the full drop
    const caught = p.play_type === "pass_complete" || p.play_type === "touchdown";
    put(qb, lp([qb.x, qb.y], drop, ease(seg(t, PRE, 0.30))));
    put(rz, lp([rz.x, rz.y], catchP, ease(seg(t, PRE, 0.60))));
    if (p.alignment === "under_center") f.o.filter(z => z.role === "RB" && z !== rz).forEach((z, n) =>          // the backs step up to block, out of his way
      put(z, lp([z.x, z.y], [L - dir * 3.2, qb.y + (n ? -4 : 4)], ease(seg(t, PRE, 0.22)))));
    const H = 2 + Math.abs(airYds) * 0.12, at = z => [...lp(drop, catchP, z), arc(z) * H], deep = airYds >= ARC_AIR;
    const line = u => deep ? airTrail(at, u) : [drop, lp(drop, catchP, u)];                       // short passes keep it on the turf
    if (caught) tackle = {now: catchP, end: endP, at: DOWNED};
    else if (p.play_type !== "interception") tackle = {now: catchP, end: catchP, at: 0.62, miss: true};   // contested
    flag = /Roughing/.test(p.penalty_type || "") ? [drop, 0.62] : [catchP, 0.62];
    if (t < 0.30) { ball = [...pos.get(qb), 0.4]; label = [pos.get(qb), p.passer_name]; }
    else if (t < 0.60) {                                   // phase 1: ball in flight on a dashed line
      const u = flight(seg(t, 0.30, 0.60));
      ball = at(u); air = true; held = false; aim = [at(u - 0.02), at(u + 0.02)];                 // nose up, then down
      dashed = line(u); label = [drop, p.passer_name];
    } else if (caught) {                                   // phase 2: catch, tag on the receiver, solid YAC line
      dashed = line(1); complete = true; const r = lp(catchP, endP, outCubic(seg(t, 0.62, DOWNED))); put(rz, r);
      ball = [r[0], r[1], 0.5]; solid = [catchP, r]; label = [r, p.receiver_name]; tackle.now = r;
    } else if (p.play_type === "interception") {
      dashed = line(1); const dfn = nearest(f.d, catchP);
      const r = lp(catchP, [clampX(catchP[0] - dir * 7), catchP[1]], ease(seg(t, 0.62, 1))); put(dfn, r); ball = [r[0], r[1], 0.5]; aim = [endP, drop];
      chip = [catchP, "INTERCEPTED", "#FF5C5C"]; label = [catchP, p.receiver_name];
    } else {                                               // incomplete: the dashed line stops at the target
      dashed = line(1); const k2 = seg(t, 0.60, 0.8); ball = [catchP[0] + dir * 1.5 * k2, catchP[1] + 1.5 * k2, (1 - k2) * 0.8]; held = false; aim = [drop, catchP];
      chip = [catchP, "INCOMPLETE", "#FF9F43"];
    }
  } else if (isRush(p)) {
    const qbRun = /scrambles|kneels/.test(p.description || "") || D.positions[p.primary_player] === "QB", under = p.alignment === "under_center",
      job = {WR: "WR", TE: "TE"}[D.positions[p.primary_player]], men = job ? f.o.filter(z => z.role === job) : [],      // a sweep: the receiver runs from his own spot
      back = men.length ? nearest(men, [L, 26.65]) : rb, runner = qbRun ? qb : back, start = [runner.x, runner.y];
    const cy = laneY(p.pass_direction, dir) * 0.45 + 26.65 * 0.55, hand = under ? [L - dir * 4.4, qb.y + 0.9] : [qb.x - dir * 1, qb.y + 1.2];
    flag = [[endX, cy], 0.9]; tackle = {now: start, end: [endX, cy], at: DOWNED};
    if (under && !qbRun) put(qb, lp([qb.x, qb.y], [L - dir * 3.4, qb.y], ease(seg(t, PRE, 0.28))));    // turns and hands it off
    if (/kneels/.test(p.description || "")) tackle = null;
    const endP = [endX, cy], via = [L + dir * 0.5, lerp(job ? hand[1] : runner.y, cy, 0.5)];
    if (qbRun) {
      const r = lp(start, endP, ease(seg(t, PRE, DOWNED))); put(qb, r); ball = [r[0], r[1], 0.5];
      solid = [start, r]; label = [r, p.rusher_name]; if (tackle) tackle.now = r;
    } else if (t < 0.30) {                                 // handoff: solid line QB -> rusher
      const r = lp(start, hand, ease(seg(t, PRE, 0.30))); put(back, r); ball = [...pos.get(qb), 0.4];
      if (t > PRE) solid = [pos.get(qb), r]; label = [r, p.rusher_name];
    } else {
      const path = along([hand, via, endP], ease(seg(t, 0.30, DOWNED))), r = path[path.length - 1];      // one burst, no stop at the line
      put(back, r); ball = [r[0], r[1], 0.5]; solid = [pos.get(qb), ...path];
      label = [r, p.rusher_name]; tackle.now = r;
    }
  } else if (p.play_type === "sack") {
    const r = lp([qb.x, qb.y], [clampX(L + dir * (p.yards_gained || -6)), qb.y], ease(seg(t, PRE, 0.8)));
    put(qb, r); ball = [r[0], r[1], 0.4]; label = [r, p.passer_name]; if (t > 0.75) chip = [r, "SACK", "#FF5C5C"];
    flag = [r, 0.8]; tackle = {now: r, end: [clampX(L + dir * (p.yards_gained || -6)), qb.y], at: 0.8, rush: true};
  } else if (p.play_type === "penalty") {                  // foul before the snap: somebody jumps, the ball stays
    const own = p.penalty_team === p.possession, z = own ? f.o[1] : f.d[1];
    if (p.penalty_type !== "Delay of game") put(z, [z.x + (own ? dir * 1.1 : -dir * 2.4) * ease(seg(t, 0.12, 0.3)), z.y]);
    ball = [L, 26.65, 0]; held = false; flag = [[L - dir * 3, 15], 0.3];
    for (const w of f.o.concat(f.d)) moved.add(w);
  } else if (p.play_type === "punt") {                     // phase 1: flight to the returner; phase 2: his return
    const kicker = f.o.find(z => z.role === "K"), ret = f.d.find(z => z.role === "RET"), back = hasReturn(p) ? p.return_yards : 0;
    const KICK = PRE + 0.06, CAUGHT = back ? 0.55 : 0.8, from = [kicker.x, kicker.y];
    const deep = dir > 0 ? 106 : -6, far = L + dir * (p.kick_yards || 40);                       // a touchback comes down in the end zone
    const to = [dir > 0 ? Math.min(far, deep) : Math.max(far, deep), 26.65 + ((p.play_id * 37) % 17 - 8) * 0.8];
    const end = [clampX(to[0] - dir * back), to[1] + ((p.play_id * 13) % 7 - 3) * Math.min(1, back / 6)];
    const k = flight(seg(t, KICK, CAUGHT)), run = back ? ease(seg(t, CAUGHT, DOWNED)) : 0, r = lp(to, end, run), caught = t >= CAUGHT;
    put(ret, caught ? r : lp([ret.x, ret.y], to, ease(seg(t, PRE, CAUGHT - 0.06))));             // waits under the ball
    const at = z => [...lp(from, to, z), arc(z) * 10];
    if (!caught) { ball = at(k); air = k > 0; held = false; aim = [at(k - 0.02), at(k + 0.02)]; }
    else { ball = [r[0], r[1], back ? 0.5 : 0]; held = back > 0; aim = back ? [to, end] : [[r[0], r[1]], [r[0] - dir, r[1]]]; }
    if (t > KICK) dashed = airTrail(at, caught ? 1 : k);
    if (back && caught) solid = [to, r];
    for (const z of f.o) if (z !== kicker) {               // coverage: gunners first, the line last
      const gap = z.role === "G" ? 5 : z.role === "OL" ? 17 : 11, stop = [to[0] - dir * gap, lerp(z.y, to[1], z.role === "G" ? 0.75 : 0.4)];
      const q = (stop[0] - z.x) * dir > 0 ? lp([z.x, z.y], stop, ease(seg(t, z.role === "G" ? PRE : KICK, CAUGHT))) : [z.x, z.y];
      put(z, lp(q, [r[0] - dir * 2, r[1]], 0.35 * run));
    }
    // one gunner makes the tackle: from the front on a short return, chasing him down on a longer one
    if (back) tackle = {now: r, end, at: DOWNED, from: CAUGHT, by: f.o.filter(z => z.role === "G"), side: back > 6 ? 1.2 : -1.2};
    if (caught) { label = [r, p.returner_name || "Returner"];
      if (!back || t > 0.92) chip = [[Math.max(9, Math.min(91, r[0])), r[1]], `PUNT ${p.kick_yards || ""} · ` + (back ? `RETURN ${back}` : /touchback/.test(p.description || "") ? "TOUCHBACK" : "FAIR CATCH"), "#F2C14E", 48]; }
  } else {                                                 // field goal / extra point: over the bar, or wide of a post
    const kicker = f.o.find(z => z.role === "K"), pat = isPAT(p);
    const good = pat ? p.pat_good : /GOOD/.test(p.description || "") && !/NO GOOD/.test(p.description || "");
    const to = [dir > 0 ? 110 : -10, 26.65 + (good ? 0 : p.play_id % 2 ? 6.5 : -6.5)], post = proj(to[0], 26.65);
    const over = (3.33 + 9 * 0.3) * 2.2 * post[3] / (BALL_UP * post[2]);                          // height of a third of the uprights, see goalpost()

    const k = seg(t, PRE + 0.06, 0.9), u = flight(k), at = z => [...lp([kicker.x, kicker.y], to, z), arc(z) * 6 + z * over];
    ball = at(u); air = k > 0 && k < 1; held = false; aim = [at(u - 0.02), at(u + 0.02)];
    spin = -k * Math.PI * 5; made = good && k >= 1;          // 2.5 backward turns up to the posts
    if (t > PRE + 0.06) dashed = airTrail(at, u);
    if (pat && t < 0.6) label = [[kicker.x, kicker.y], p.kicker_name];
    chip = t > 0.9 ? [to, `${pat ? "XP" : `FG ${p.kick_yards}`} · ${good ? "GOOD" : "NO GOOD"}`, good ? "#00D47E" : "#FF5C5C"] : null;
  }
  const bg = ball ? [ball[0], ball[1]] : [L, 26.65];
  for (const z of f.d) if (!moved.has(z)) pos.set(z, lp([z.x, z.y], bg, ease(seg(t, PRE, 1)) * (z.role === "DL" ? 0.55 : 0.42)));
  if (tackle) {                                            // the closest defender runs down the ball carrier
    const z = nearest(tackle.by || f.d.filter(w => tackle.rush ? w.role === "DL" : !w.role), tackle.end), td = p.play_type === "touchdown";
    const side = tackle.side ? tackle.side : td ? -2.6 : (z.x - tackle.end[0]) * dir >= 0 ? 1.2 : -1.2, sy = z.y >= tackle.end[1] ? 0.45 : -0.45;   // from the front or chasing
    const spot = [clampX(tackle.now[0] + dir * side), tackle.now[1] + sy];
    pos.set(z, lp(pos.get(z), spot, cubic(seg(t, tackle.from || PRE + 0.06, tackle.at))));
    const since = (t - tackle.at) * playLen(play) + (t < 1 ? 0 : ms == null ? 1e4 : ms);          // ripple of the contact, also into the hold
    if (!td && !tackle.miss && since > 0 && since < RIPPLE_MS) hit = [lp(tackle.now, spot, 0.5), since / RIPPLE_MS];
  }
  if (p.play_type !== "penalty") for (const z of f.o) if (z.role === "OL" && !moved.has(z)) pos.set(z, [z.x + dir * 0.9 * ease(seg(t, PRE, 0.5)), z.y]);
  for (const z of f.o) if ((z.role === "WR" || z.role === "TE") && !moved.has(z)) pos.set(z, [z.x + dir * 7 * ease(seg(t, PRE, 1)), z.y]);
  if (/holding on|formation/.test(`${p.penalty_type} on`) && p.penalty_team === p.possession) flag = [[L - dir * 3, 15], 0.45];
  if (!p.is_penalty || !flag || t <= flag[1]) flag = null;
  else flag = [flag[0][0], Math.min(50, flag[0][1] + (p.play_type === "penalty" ? 0 : 5)), seg(t, flag[1], Math.min(1, flag[1] + 0.1))];
  if (signOf(play)) chip = null;                           // its giant sign says it; a play wiped out by a flag has none and keeps the tag
  const at = z => pos.get(z);
  return {side: p.possession, complete, made, spin, L, dir, ball, aim, air, held, dashed, solid, hit, flag, chip, label: t >= PRE ? label : null,
          [p.possession]: f.o.map(at), [other(p.possession)]: f.d.map(at)};
}
function paintDots(sides){                                 // sides: {away: [[x, y] x 11], home: [...]}; far players first
  const all = ["away", "home"].flatMap(s => sides[s].map(q => [q, jersey[s]])).sort((a, b) => a[0][1] - b[0][1]);
  for (const [q, c] of all) dot(q[0], q[1], c, 7);
}
function paintLines(s){ if (s.made) stroke(s.dashed, scrimmage[s.side], 3, null, scrimmage[s.side]); else stroke(s.dashed, "rgba(255,255,255,0.92)", s.complete ? 2.5 : 2, s.complete ? null : [6, 6], vivid[s.side]); stroke(s.solid, "#FFD43B", 3, null, GOLD_GLOW); }
function paintBall(s){
  const {ball, aim, air, held, solid, L, dir, spin} = s;
  if (ball) {                                              // carried: nose along the last stretch of the run
    const n = solid.length, ran = n > 1 && Math.hypot(solid[n-1][0] - solid[n-2][0], solid[n-1][1] - solid[n-2][1]) > 0.3;
    putBall(ball, aim || (ran ? [solid[n-2], solid[n-1]] : [[L, 26.65], [L + dir, 26.65]]), air, held, spin);
  }
}
function paintTags(s){
  const {hit, label, chip, flag} = s;
  if (hit) { const q = proj(hit[0][0], hit[0][1]); ctx.save(); ctx.globalAlpha *= 1 - hit[1];                      // contact: two rings opening on the turf
    for (const [color, w, r] of [["#fff", 2.5, 9 + 19 * outCubic(hit[1])], ["#FFD43B", 1.6, 6 + 13 * outCubic(hit[1])]]) {
      ctx.strokeStyle = color; ctx.lineWidth = w; ctx.beginPath(); ctx.ellipse(q[0], q[1], r * q[2], r * 0.72 * q[2], 0, 0, Math.PI * 2); ctx.stroke(); } ctx.restore(); }
  if (label && label[1]) tag(label[0][0], label[0][1], label[1]);
  if (chip) tag(chip[0][0], chip[0][1], chip[1], {bg: chip[2], border: chip[2], color: "#0B0F14", lift: chip[3] || 36});
  if (flag) drawFlag(...flag);
}
// one animation frame of play p at progress t in [0, 1]
let lastT = 1;
// the called formation, small, on the far sideline over the line of scrimmage; gone as the ball is snapped
function formationTag(p, a){
  if (!p.formation_label || a <= 0) return; const q = proj(p.field_x, 0), h = 20 * PS;
  ctx.save(); ctx.globalAlpha *= a; ctx.font = `600 ${Math.round(12.5 * PS)}px ${INTER}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
  const w = ctx.measureText(p.formation_label).width + 22, x = Math.max(CW * 0.2 + w / 2, Math.min(CW * 0.8 - w / 2, q[0])), y = q[1] - 4;
  ctx.fillStyle = "rgba(8,12,18,0.88)"; ctx.beginPath(); ctx.roundRect(x - w / 2, y - h / 2, w, h, 5); ctx.fill();
  ctx.fillStyle = scrimmage[p.possession]; ctx.fillRect(x - w / 2, y - h / 2, 3, h);
  ctx.fillStyle = "#E9EEF5"; ctx.fillText(p.formation_label, x + 2, y + 0.5); ctx.restore();
}
function frame(p, t, ms, set){                             // ms: time since the play ended (hold); set: formation label before the snap
  lastT = t;
  drawField(p);
  if (!p) return;
  const s = scene(p, t, ms); paintLines(s); paintDots(s); paintBall(s); paintTags(s);
  if (t < 1) formationTag(p, set != null ? set : 1 - seg(t, PRE, PRE + 0.1));
  if (t >= 1 && signOf(p)) giantSign(p, ms == null ? 1e4 : ms, 1);
}
// between two plays, k in [0, 1]: what the last one left on the turf fades out while the 22 players and the two
// lines slide to the next snap
function glideFrame(i, k){
  const A = P[i - 1], B = P[i], a = scene(A, 1), b = scene(B, 0), e = cubic(k), fd = p => isKick(p) ? null : p.first_down_x, x = fd(A), y = fd(B);
  drawField({play_type: "rush", possession: B.possession, field_x: lerp(A.field_x, B.field_x, e), first_down_x: x == null ? y : y == null ? x : lerp(x, y, e),
             fdAlpha: x == null ? e : y == null ? 1 - e : 1});
  const old = Math.max(0, 1 - k / 0.6), same = A.possession === B.possession && isKick(A) === isKick(B), byY = l => l.slice().sort((u, v) => u[1] - v[1]);
  ctx.globalAlpha = old; if (old) paintLines(a); ctx.globalAlpha = 1;
  const mix = s => { const u = same ? a[s] : byY(a[s]), v = same ? b[s] : byY(b[s]); return u.map((q, n) => lp(q, v[n], e)); };
  paintDots({away: mix("away"), home: mix("home")});
  if (old && signOf(A)) giantSign(A, 1e4, old);
  if (old && !signOf(A)) { ctx.globalAlpha = old; paintBall(a); paintTags(a); } else if (!old) { ctx.globalAlpha = (k - 0.6) / 0.4; paintBall(b); }
  ctx.globalAlpha = 1;
}
function dimTurf(a){ poly([[-10,0],[110,0],[110,53.3],[-10,53.3]]); ctx.fillStyle = `rgba(3,7,7,${a})`; ctx.fill(); }
const SKEW = Math.tan(-10 * Math.PI / 180);                // skewX(-10deg): Teko has no italic
function slant(a, g){ ctx.globalAlpha *= a; ctx.translate(CW / 2, (TOP + BOT) / 2); ctx.transform(g, 0, SKEW * g, g, 0, 0); }
// the plays with a giant sign and whose it is: the team that scores or kicks, the defence on a sack or a pick
const isPosts = p => isPAT(p) || p.play_type === "field_goal";
const signOf = p => isTD(p) ? "TOUCHDOWN" : p.play_type === "sack" ? "SACK" : p.play_type === "interception" ? "INTERCEPTION"
  : p.scoring === "fg" ? "FIELD GOAL" : "";                // a miss is only told at the posts, like an extra point
const signSide = p => p.play_type === "sack" || p.play_type === "interception" ? other(p.possession) : scoreSide(p);
// giant slanted sign over the darkened field in that team's colour; ms since the play ended
function giantSign(p, ms, a){
  const c = vivid[signSide(p)], px = ctx.getTransform().a || 1, text = signOf(p), k = Math.min(1, ms / 280);
  ctx.save(); ctx.font = `700 100px ${TEKO}`;              // as wide as the room between the two cards (no cards on phones)
  const size = Math.min((BOT - TOP) * 0.5, CW * (NEAR > 0.9 ? 0.8 : 0.62) / (ctx.measureText(text).width / 100 + 0.18));
  ctx.globalAlpha = a * k; dimTurf(0.62);
  slant(1, 1.35 - 0.35 * easeOut(k)); ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.lineJoin = "round";
  ctx.font = `700 ${Math.round(size)}px ${TEKO}`; const y = size * 0.06;
  ctx.shadowColor = "rgba(0,0,0,0.9)"; ctx.shadowBlur = 30 * px; ctx.shadowOffsetY = 10 * px;       // deep shadow, then the team glow
  ctx.lineWidth = size * 0.05; ctx.strokeStyle = "#05070A"; ctx.strokeText(text, 0, y); ctx.shadowOffsetY = 0;
  ctx.shadowColor = c; ctx.shadowBlur = (20 + 14 * pulse(ms)) * px; ctx.fillStyle = c; ctx.fillText(text, 0, y); ctx.restore();
}
const pulse = ms => 0.5 - 0.5 * Math.cos(ms / 900 * Math.PI);        // 0 -> 1 in 0.9 s and back, like the CSS animation
// who is celebrating at this instant (his touchdown, the way to the extra point and the kick; a sack, a pick or a good
// field goal while its sign is up) and how far the card in front of the posts is faded (0..1)
function cheerAt(i, ph){
  const p = P[i], A = P[i - 1], {kind, k} = ph;
  if (kind === "glide") return {side: isTD(A) ? scoreSide(A) : null, dim: isPosts(p) && isPosts(A) ? 1 : isPosts(p) ? k : isPosts(A) ? 1 - k : 0, v: pulse(ph.ms), pat: isPosts(p) ? p : A};
  const live = kind === "play" || kind === "hold", on = isPAT(p) && live || kind === "hold" && signOf(p);
  return {side: on ? signSide(p) : null, dim: live && isPosts(p) ? 1 : 0, v: pulse(ph.ms || 0), pat: p};
}
let cheering = "";
function setCheer(ch){                                     // live page: CSS classes, only when something changes
  const far = ch.dim > 0.01 ? other(ch.pat.possession) : null, key = `${ch.side}|${far}`; if (key === cheering) return; cheering = key;
  for (const s of ["away", "home"]) { const box = $(s === "away" ? "boxA" : "boxH");
    for (const e of [document.querySelector(".tb." + s), $(s[0] + "Sc"), box]) e.classList.toggle("cheer", ch.side === s);
    box.classList.toggle("dim", far === s); }
}
// full-field card on the empty turf: End of Q1 / Q2 / Q3 (Q4 before overtime) and Final
function cardFrame(text, ms){
  drawField(null); dimTurf(0.55);
  const a = Math.min(1, ms / 250, text === "Final" ? 1 : Math.max(0, (CARD_MS - ms) / 250)), size = Math.min(CW * 0.115, (BOT - TOP) * 0.4);
  const sub = text === "End of Q2" ? "HALFTIME" : text === "End of Q4" ? "OVERTIME" : "";
  ctx.save(); slant(a, 0.92 + 0.08 * ease(Math.min(1, ms / 350)));
  ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.shadowColor = "rgba(0,0,0,0.7)"; ctx.shadowBlur = 24;
  ctx.font = `700 ${Math.round(size)}px ${TEKO}`; ctx.fillStyle = "#fff"; ctx.fillText(text, 0, size * 0.06);
  if (sub) { ctx.font = `700 ${Math.round(size * 0.3)}px ${TEKO}`; ctx.fillStyle = "#F2C14E"; ctx.fillText(sub, 0, size * 0.62); }
  ctx.restore();
}

// ------------------------------------------------------------------ openings: coin toss + kickoff
// introFrame(op, el) paints the opening at el seconds on the current field context (live canvas or the 1080p
// one), introCaption(op, el) words the LAST PLAY bar and introLen(op) is its length in seconds.
const OPEN = new Map((D.openings || []).map(o => [o.before_play, o])), KICK_ORANGE = "#FF8A1F";
// broadcast pace, in seconds: four coin-toss captions of ~1.4 s; formation, ball flight, return and a beat on the spot
const COIN_S = 5.7, FORM_S = 1.0, FLY_S = 1.8, RUN_S = 1.8, KICK_S = FORM_S + FLY_S + RUN_S + 0.2;
const KICK_AT = FORM_S / KICK_S, CATCH = (FORM_S + FLY_S) / KICK_S, DOWN = (FORM_S + FLY_S + RUN_S) / KICK_S;
const introLen = op => (op.kind === "coin_toss" ? COIN_S : 0) + KICK_S;
function coin(x, y, s, face, R){                           // s: cos of the spin about the vertical axis
  const w = Math.max(0.06, Math.abs(s)), edge = R * 0.16 * Math.sqrt(Math.max(0, 1 - s * s));
  ctx.save(); ctx.translate(x, y);
  ctx.fillStyle = "#8A6414"; ctx.beginPath(); ctx.ellipse(edge, 0, R * w, R, 0, 0, Math.PI * 2); ctx.fill();   // rim thickness
  ctx.fillRect(0, -R * 0.98, edge, R * 1.96);
  const g = ctx.createLinearGradient(0, -R, 0, R); g.addColorStop(0, "#FFF1B8"); g.addColorStop(0.45, "#F2C14E"); g.addColorStop(1, "#A87716");
  ctx.scale(w, 1); ctx.beginPath(); ctx.arc(0, 0, R, 0, Math.PI * 2); ctx.fillStyle = g; ctx.fill();          // gold border
  ctx.beginPath(); ctx.arc(0, 0, R * 0.84, 0, Math.PI * 2); ctx.fillStyle = "#10151F"; ctx.fill();
  if (logos[face]) { ctx.imageSmoothingQuality = "high"; ctx.drawImage(R > 48 ? logos[face] : minis[face], -R * 0.62, -R * 0.62, R * 1.24, R * 1.24); }
  else { ctx.beginPath(); ctx.arc(0, 0, R * 0.78, 0, Math.PI * 2); ctx.fillStyle = shade(col[face][0], 0.9); ctx.fill();
    ctx.font = `700 ${Math.round(R * 0.8)}px ${TEKO}`; ctx.fillStyle = "#fff"; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(abbr[face], 0, R * 0.07); }
  ctx.restore();
}
function coinFrame(op, u){                                 // u in [0, 1]
  drawField(null);
  for (const [s, d] of [["away", -1], ["home", 1]]) for (const y of [21, 26.65, 32.3]) dot(50 + d * 17, y, jersey[s], 7);   // captains
  const k = seg(u, 0.25, 0.50), q = proj(50, 26.65), R = COIN_R, up = arc(k) * Math.min(150, Math.max(0, (q[1] - TOP - R) * 0.85));
  const turns = 3 * 2 * Math.PI + (op.winner === "home" ? Math.PI : 0), s = Math.cos(turns * k);
  ctx.beginPath(); ctx.ellipse(q[0], q[1] + R * 1.05, R * (1 - up / 260), R * 0.22 * (1 - up / 260), 0, 0, Math.PI * 2); ctx.fillStyle = "rgba(0,0,0,0.5)"; ctx.fill();
  coin(q[0], q[1] - up, s, s >= 0 ? "away" : "home", R);
}
// 11 v 11 on the current kickoff rules: kicker at his 35, ten cover men on the receivers' 40, the return
// team's nine blockers in the 30-35 set-up zone and two returners in the landing zone
function kickFormation(op){
  const dir = op.kicking === "away" ? 1 : -1, K = op.kick_x, k = [{x: K - dir * 8, y: 24.5, role: "K"}], r = [];
  for (const y of [4, 9, 14, 19, 24, 29.3, 34.3, 39.3, 44.3, 49.3]) k.push({x: K + dir * 25, y, role: "COV"});
  for (const y of [5, 12, 19, 26.65, 34.3, 41.3, 48.3]) r.push({x: K + dir * 30, y, role: "BLK"});
  for (const y of [17, 36.3]) r.push({x: K + dir * 34, y, role: "BLK"});
  r.push({x: op.catch_x, y: 22, role: "RET"}); r.push({x: op.catch_x - dir * 4, y: 36, role: "RET2"});
  return {k, r, dir};
}
function kickFrame(op, u){
  drawField(null);
  const f = kickFormation(op), dir = f.dir, tee = [op.kick_x, 26.65];
  yline(op.kick_x, scrimmage[op.kicking], 3, true);
  const catchP = [op.catch_x, 24], endP = [op.start_x, 30], fly = flight(seg(u, KICK_AT, CATCH)), run = ease(seg(u, CATCH, DOWN));
  const carrier = lp(catchP, endP, run), kicked = u >= KICK_AT, caught = u >= CATCH, all = [];
  for (const z of f.k) {
    let q = [z.x, z.y];
    if (z.role === "K") q = kicked ? [tee[0] + dir * 5 * seg(u, KICK_AT, CATCH), tee[1]] : lp(q, [tee[0] - dir * 0.8, tee[1] - 0.6], Math.pow(seg(u, KICK_AT * 0.45, KICK_AT), 1.3));
    else q = lp(q, [carrier[0] - dir * 2, carrier[1] + (z.y - carrier[1]) * 0.35], 0.8 * run);                 // cover men wait for the catch
    all.push([q, jersey[op.kicking]]);
  }
  for (const z of f.r) {
    let q = [z.x, z.y];
    if (z.role === "RET") q = caught ? carrier : lp(q, catchP, ease(seg(u, KICK_AT, CATCH - 0.04)));
    else if (z.role === "RET2") q = lp(q, [carrier[0] - dir * 3, carrier[1] + 6], 0.7 * run);
    else q = lp(q, [z.x - dir * 3, z.y + (endP[1] - z.y) * 0.15], run);
    all.push([q, jersey[op.receiving]]);
  }
  const at = z => [...lp(tee, catchP, z), arc(z) * 12];
  if (kicked && !caught) stroke(airTrail(at, fly), "rgba(255,255,255,0.92)", 2, [6, 6], vivid[op.kicking]);
  if (caught) stroke([catchP, carrier], "#FFD43B", 3, null, GOLD_GLOW);
  all.sort((a, b) => a[0][1] - b[0][1]).forEach(([q, c]) => dot(q[0], q[1], c, 7));
  if (!kicked) putBall([tee[0], tee[1], 0], [tee, [tee[0] + dir, tee[1]]], false, false);
  else if (!caught) putBall(at(fly), [at(fly - 0.02), at(fly + 0.02)], true, false);
  else putBall([carrier[0], carrier[1], 0.5], [catchP, endP], false, true);
  if (caught && op.returner) tag(carrier[0], carrier[1], op.returner);
}
function introFrame(op, el){
  const c = op.kind === "coin_toss" ? COIN_S : 0;
  if (el < c) coinFrame(op, clamp01(el / c)); else kickFrame(op, clamp01((el - c) / KICK_S));
}
function introCaption(op, el){                             // LAST PLAY bar during the opening
  const c = op.kind === "coin_toss" ? COIN_S : 0, u = el < c ? el / c : (el - c) / KICK_S;
  if (el < c) return {badge: "", text: op.coin_captions[Math.min(3, Math.floor(u * 4))]};
  return {badge: "KICKOFF", color: KICK_ORANGE, text: op.kickoff_captions[u < CATCH ? 0 : 1]};
}
// the description keeps 18 px unless it needs more than two lines of the strip
function fitDesc(){ const e = $("desc"); e.style.fontSize = ""; for (let f = 17; f >= 14 && e.scrollHeight > 2.6 * 1.25 * parseFloat(getComputedStyle(e).fontSize); f--) e.style.fontSize = f + "px"; }
function setCaption(cap){                                  // narration of the live view during an opening
  $("lp").textContent = cap.badge; $("lp").style.background = $("pbar").style.background = cap.color || "";
  $("dd").textContent = ""; $("desc").textContent = cap.text; $("pills").innerHTML = ""; $("ticker").classList.remove("last", "pat"); $("ticker").style.opacity = 1; fitDesc();
  const p = P[cur], live = cap.badge === "KICKOFF";                      // no possession dot before the toss is decided
  $("aPoss").classList.toggle("on", live && p.possession === "away"); $("hPoss").classList.toggle("on", live && p.possession === "home");
}

// ------------------------------------------------------------------ results shown after play i
// (i = -1: kickoff state). During an animation they still show the previous play, so a catch or a
// score is not given away before it happens.
function stateAt(i){
  if (i >= 0) return P[i];
  const z = P[0].box.team, zero = o => Object.fromEntries(Object.keys(o).map(k => [k, 0]));
  return {away_score:0, home_score:0, away_timeouts:3, home_timeouts:3, primary_player:null, secondary_player:null,
          scoring:null, box:{away:{}, home:{}, team:{away:zero(z.away), home:zero(z.home)}}};
}
const scoreLabel = sc => sc === "safety" ? "SAFETY" : "";                         // touchdowns and field goals have their giant sign
const scoreSide = p => p.scoring === "def_td" || p.scoring === "safety" ? other(p.possession) : p.possession;
function results(i){
  const q = stateAt(i);
  $("aScore").textContent = q.away_score; $("hScore").textContent = q.home_score;
  tos($("aTO"), q.away_timeouts); tos($("hTO"), q.home_timeouts);
  for (const s of ["away","home"]) { $(s[0] + "BoxRows").innerHTML = boxHtml(s, q); $(s[0] + "BoxTot").textContent = boxTotals(s, q); }
  fitBox($("boxA")); fitBox($("boxH"));
  wpChart(i);
  const ban = $("banner"), sc = i >= 0 && i === cur && scoreLabel(q.scoring) ? q.scoring : null;   // not over the next play; touchdowns have their sign
  ban.style.display = sc ? "block" : "none"; ban.textContent = scoreLabel(sc);
  if (sc) ban.style.background = jersey[scoreSide(q)];
}
const clockText = p => `${p.quarter} ${p.clock}`;
function setClock(p, done){ $("qc").textContent = clockText(p); $("fin").classList.toggle("on", !!(p.final && done)); }
const ddText = p => { if (isPAT(p)) return "EXTRA POINT"; const goal = p.yardline + p.distance >= 100 && !["punt","field_goal"].includes(p.play_type);
  return `${ORD[p.down - 1]} & ${goal ? "GOAL" : p.distance} · ${p.yard_label}`; };
// gold pills next to the narration: the 4th-down gamble, the enforcement of a flag or a new set of downs
const isClockPlay = p => ["kneel", "spike"].includes(lineup(p)) || /\b[Kk]neel|\bspike/.test(p.description || "");   // same rule as snap_sim.goes_for_it
const goesForIt = p => p.down === 4 && !isKick(p) && !isClockPlay(p);          // read from the play itself, so games cached earlier show it too
const pillsOf = p => [goesForIt(p) && "Going for it", p.is_penalty ? p.penalty_summary : p.is_first_down && "First down"].filter(Boolean);
// What the strip says at an instant, shared by the live page and the video: until the snap the last play dimmed under
// LAST PLAY next to the new down and distance, then the new one typed letter by letter. n: letters written; a: opacity.
const TYPE_MS = 16, TYPE_MAX = 1000;                       // per letter; whole text at most
function lastTold(i){
  const op = OPEN.get(i); if (op) return {text: op.kickoff_captions[1], pills: []};
  return i > 0 ? {text: P[i - 1].description, pills: pillsOf(P[i - 1])} : null;
}
const whole = i => ({i, text: P[i].description, pills: pillsOf(P[i]), n: Infinity, last: false, a: 1});
function tell(i, ph){
  const {kind, k} = ph, p = P[i], since = ph.ms - PRE * playLen(p);
  if (kind === "glide" && k < 0.35) return {...whole(i - 1), a: 1 - 0.8 * k / 0.35};
  if (kind === "glide" || kind === "set" || kind === "play" && since < 0) { const last = lastTold(i);
    return {...whole(i), ...(last || {pills: []}), n: last ? Infinity : 0, last: !!last, a: kind === "glide" ? 0.2 + 0.8 * (k - 0.35) / 0.65 : 1}; }
  if (kind !== "play") return whole(i);
  const all = p.description.length; return {...whole(i), n: Math.min(all, Math.ceil(all * since / Math.min(TYPE_MAX, TYPE_MS * all)))};
}
let told = null;                                           // what the live narration shows
function narrate(say, done){
  const i = say.i, p = P[i], key = `p${i}${say.last}`; $("ticker").style.opacity = say.a;
  if (told === key) { typeOut(say); return; } told = key;
  $("aPoss").classList.toggle("on", p.possession === "away"); $("hPoss").classList.toggle("on", p.possession === "home");
  setClock(p, done);
  const dd = $("dd"); dd.textContent = ddText(p); dd.style.color = accent[p.possession]; $("lp").textContent = ""; $("pbar").style.background = accent[p.possession];
  $("ticker").classList.toggle("pat", isPAT(p)); $("ticker").classList.toggle("last", say.last);
  $("pills").innerHTML = say.pills.map(x => `<span class="pill">${esc(x)}</span>`).join(""); typed = -1; typeOut(say); fitDesc();
}
let typed = -1;
function typeOut(say){                                     // the letters to come keep their room, so the strip never moves
  const n = Math.min(say.n, say.text.length); if (n === typed) return; typed = n; const all = n >= say.text.length, d = $("desc");
  if (all) d.textContent = say.text;
  else d.innerHTML = `<span${n ? ` class="caret"` : ""}>${esc(say.text.slice(0, n))}</span><span class="todo">${esc(say.text.slice(n))}</span>`;
  $("pills").classList.toggle("wait", !all);
}
function show(i, t){
  cur = Math.max(0, Math.min(N - 1, i)); const p = P[cur], done = t == null || t >= 1;
  slider.value = cur; $("pos").textContent = `${cur + 1} / ${N}`;
  told = null; narrate(done ? whole(cur) : tell(cur, {kind: "play", k: 0, ms: 0}), done);
  results(done ? cur : cur - 1);
  frame(p, t == null ? 1 : t); setCheer(cheerAt(cur, {kind: done ? "hold" : "play", k: t, ms: 0}));
}

// ------------------------------------------------------------------ playback
// Timeline of play i in ms at 1x, shared by the live view and the export: [opening | glide from the last play],
// the teams set in their formation, the play, its result held for a moment and, when a quarter ends there, the card.
const DUR = 2600, PAT_MS = 1200, TD_HOLD_MS = 1700, PUNT_MS = 3600, FOUL_MS = 1900, GLIDE_MS = 450, HOLD_MS = 700, SET_MS = 400, SIGN_MS = 1400, BEAT_MS = 350, CARD_MS = 1800, FINAL_MS = 2000;
const quarterCard = i => i === N - 1 ? "Final" : P[i + 1].quarter !== P[i].quarter ? `End of ${P[i].quarter}` : "";
const playLen = p => p.play_type === "penalty" && !p.nullified ? FOUL_MS : isPAT(p) ? PAT_MS : hasReturn(p) ? PUNT_MS : DUR;
// a dramatic beat: a completion of 20+ yards, a 4th-down attempt or the ball changing hands
const bigMoment = i => { const p = P[i], next = P[i + 1];
  return p.play_type === "pass_complete" && p.yards_gained >= 20 || goesForIt(p) && p.play_type !== "penalty" || !!next && next.possession !== p.possession && !isPAT(p); };
const holdLen = i => isTD(P[i]) ? TD_HOLD_MS : (signOf(P[i]) ? SIGN_MS : HOLD_MS) + (bigMoment(i) ? BEAT_MS : 0);
function phaseAt(i, ms, glide){
  const op = OPEN.get(i), card = quarterCard(i), list = [];
  if (op) list.push(["open", introLen(op) * 1000]); else if (glide && i > 0 && !quarterCard(i - 1)) list.push(["glide", GLIDE_MS]);
  if (P[i].formation_label) list.push(["set", SET_MS]);    // with the PRE share of the play: ~0.75 s to read the formation
  list.push(["play", playLen(P[i])], ["hold", holdLen(i)]);
  if (card) list.push(["card", card === "Final" ? FINAL_MS : CARD_MS]);
  for (const [kind, len] of list) { if (ms < len) return {kind, ms, k: ms / len, op, card}; ms -= len; }
  return null;                                             // over: on to the next play
}
const setAlpha = ph => Math.min(1, ph.ms / 150);           // formation label fading in
const cardPlay = (i, card) => card === "Final" && P[i].quarter === "OT" ? P[i] : {...P[i], clock: "0:00"};
const cardCaption = i => ({badge: "", color: "#F2C14E", text: `${nick.away} ${P[i].away_score} – ${P[i].home_score} ${nick.home}`});
function stage(i, ph){                                     // the live page at one instant of the timeline
  const {kind, k, op} = ph, el = ph.ms / 1000; setCheer(cheerAt(i, ph));
  if (kind === "open") { introFrame(op, el); setCaption(introCaption(op, el)); told = null; return; }
  if (kind === "glide") { glideFrame(i, k); narrate(tell(i, ph), false); return; }
  if ((kind === "hold" || kind === "card") && settled !== i) { settled = i; results(i); setClock(P[i], true); }
  if (kind === "card") { cardFrame(ph.card, ph.ms); $("banner").style.display = "none";
    if (told !== "card") { told = "card"; setCaption(cardCaption(i)); setClock(cardPlay(i, ph.card), true); } return; }
  narrate(tell(i, ph), kind === "hold");
  kind === "set" ? frame(P[i], 0, null, setAlpha(ph)) : kind === "play" ? frame(P[i], k) : frame(P[i], 1, ph.ms);
}
// 1.5x / 2x / 4x only hurry regular plays, touchdown plays included. Coin toss, kickoffs, the touchdown celebration,
// extra points, field goals, sacks and interceptions from the hit or the pick on (TURN), quarter cards and Final always run at
// 1x; the closing sequence has its own clock, also 1x.
const TURN = 0.6;
const isSpecial = (i, ph) => ph.kind === "open" || ph.kind === "card" || isPosts(P[i]) || !!signOf(P[i]) && ph.kind === "hold"
  || ["sack", "interception"].includes(P[i].play_type) && ph.kind === "play" && ph.k >= TURN;
const effectiveSpeed = (i, ph) => isSpecial(i, ph) ? 1 : speed;
let cur = 0, playing = false, lastTs = 0, playMs = 0, speed = 1, settled = -1, glide = false;   // settled: play whose result is shown
const slider = $("slider"); slider.max = Math.max(N - 1, 0);
function loop(ts){
  if (!playing) return;
  const dt = lastTs ? Math.min(ts - lastTs, 250) : 0; lastTs = ts;      // time adds up frame by frame: a speed change never jumps
  let ph = phaseAt(cur, playMs, glide);
  if (ph) { playMs += dt * effectiveSpeed(cur, ph); ph = phaseAt(cur, playMs, glide); }
  if (!ph) {
    if (cur >= N - 1) { startOutro(); return; }            // Final -> closing sequence
    playMs = 0; glide = true; settled = -1; show(cur + 1, 0); ph = phaseAt(cur, 0, true); }
  stage(cur, ph);
  requestAnimationFrame(loop);
}
function setPlaying(v){ const was = playing; playing = v && N > 0 && !rec; settled = -1; glide = false;
  if (was && !playing) show(cur);                    // paused mid-play: jump to the play's result
  $("play").innerHTML = playing ? "&#9208;" : "&#9654;";
  $("play").setAttribute("aria-label", playing ? "Pause" : "Play");
  if (playing) { closeOutro(); show(cur >= N - 1 ? 0 : cur, 0); lastTs = playMs = 0; requestAnimationFrame(loop); } }
$("play").onclick = () => setPlaying(!playing);
$("prev").onclick = () => { setPlaying(false); show(cur - 1); };
$("next").onclick = () => { setPlaying(false); show(cur + 1); };
document.querySelectorAll("#speeds .btn").forEach(b => b.onclick = () => { speed = Number(b.dataset.s) || 1;
  document.querySelectorAll("#speeds .btn").forEach(x => x.classList.toggle("on", x === b)); });
slider.oninput = e => { setPlaying(false); show(Number(e.target.value)); };
document.addEventListener("keydown", e => { if (e.target === slider || rec) return;
  if (outro && e.key === "Escape") { closeOutro(); return; }
  if (e.code === "Space") { e.preventDefault(); setPlaying(!playing); }
  else if (e.key === "ArrowRight") { setPlaying(false); show(cur + 1); } else if (e.key === "ArrowLeft") { setPlaying(false); show(cur - 1); } });

// ------------------------------------------------------------------ video export (compositor canvas)
// Every frame redraws the whole broadcast on one fixed 1920x1080 canvas (scorebug, win probability,
// LAST PLAY bar with the full description, both box scores and the animated field) and MediaRecorder
// records captureStream(60) of it at 12 Mbps; nothing leaves the browser. The layout is written in
// 1600x900 design units (LW x LH) and drawn with a uniform ES = 1.2 transform: text and shapes stay
// vector-sharp, and the field is rendered offscreen at native 1080p pixels (no upscaling).
const EXPORT_FPS = 60, EXPORT_BPS = 12000000, EXPORT_AUDIO_BPS = 192000;
const EXPORT_OUTRO_FADE = 600, EXPORT_OUTRO_TAIL = 2500;  // ms: crossfade into the closing sequence; last frame held (stopping drops the frames still being encoded)
const EW = 1920, EH = 1080, LW = 1600, LH = 900, ES = EW / LW;
let rec = null, preparing = false;
// Background music: decoded once, looped sample by sample and mixed only into the recorded stream (never the speakers).
const MUSIC_URL = __MUSIC__, MUSIC_GAIN = __MUSIC_GAIN__, MUSIC_KEY = "snap_replay_music";
let musicOn = !!MUSIC_URL, musicData = null;
try { if (localStorage.getItem(MUSIC_KEY) === "off") musicOn = false; } catch (e) {}      // storage can be blocked
function musicUI(){ const b = $("music"); b.textContent = musicOn ? "🔊 Música ON" : "🔇 Música OFF"; b.setAttribute("aria-pressed", musicOn);
  b.disabled = !MUSIC_URL || !!rec || preparing; }
$("music").onclick = () => { musicOn = !musicOn; try { localStorage.setItem(MUSIC_KEY, musicOn ? "on" : "off"); } catch (e) {} musicUI(); };
async function openMusic(){                                // {track, start, fade, close} ready to record
  const ctx = new AudioContext({sampleRate: 44100});       // the file's own rate: the loop keeps its exact length
  try {
    if (!musicData) { const r = await fetch(new URL(MUSIC_URL, document.baseURI)); if (!r.ok) throw new Error("HTTP " + r.status);
      musicData = await ctx.decodeAudioData(await r.arrayBuffer()); }
    await ctx.resume();
    const src = ctx.createBufferSource(), gain = ctx.createGain(), out = ctx.createMediaStreamDestination();
    src.buffer = musicData; src.loop = true; gain.gain.value = 0; src.connect(gain).connect(out);
    return { track: out.stream.getAudioTracks()[0], close: () => ctx.close(),
      start: () => { src.start(); gain.gain.setValueAtTime(0, ctx.currentTime); gain.gain.linearRampToValueAtTime(MUSIC_GAIN, ctx.currentTime + 0.4); },
      fade: s => { gain.gain.setValueAtTime(MUSIC_GAIN, ctx.currentTime); gain.gain.linearRampToValueAtTime(0, ctx.currentTime + s); } };
  } catch (e) { ctx.close(); throw e; }
}
musicUI();
function rr(c, x, y, w, h, r){ c.beginPath(); c.roundRect(x, y, w, h, r); }
function fit(c, s, maxW){ if (c.measureText(s).width <= maxW) return s;
  while (s.length > 1 && c.measureText(s + "…").width > maxW) s = s.slice(0, -1); return s + "…"; }
function wrap(c, text, maxW){ const out = []; let line = "";
  for (const w of String(text).split(" ")) { const t = line ? line + " " + w : w;
    if (c.measureText(t).width > maxW && line) { out.push(line); line = w; } else line = t; }
  if (line) out.push(line); return out; }
function track(c, px){ if ("letterSpacing" in c) c.letterSpacing = px + "px"; }
// Floating box-score card, two lines per player. Type in design units (x 1.2 in the video: names 23.4 px, numbers
// ~22 px); a crowded card first tightens its rows, then shrinks the type.
const BOX_PT = 19.5, BOX_TOP = 66, BOX_MAX = 740;
const boxCache = {};
function boxLayout(c, side, q, w){
  const hit = boxCache[side]; if (hit && hit.q === q) return hit;
  const secs = boxData(side, q), n = secs.reduce((k, s) => k + s.rows.length, 0), none = secs.filter(s => !s.rows.length).length; let lay;
  for (let pt = BOX_PT; ; pt -= 0.5) {
    const head = pt * 1.6, rh = Math.min(pt * 2.4, (BOX_MAX - BOX_TOP - 10 - head * secs.length - none * pt * 1.3) / Math.max(n, 1));
    lay = {q, secs, pt, rh, head, h: BOX_TOP + head * secs.length + none * pt * 1.3 + rh * n + 10};
    if (rh >= pt * 2.15 || pt <= 12) break;
  }
  return boxCache[side] = lay;
}
let CH_ = {side: null, dim: 0, v: 0};                      // cheerAt() of the frame being composed
function glowRect(c, x, y, w, h, r, side){                 // pulsing outer glow in the team colour
  c.save(); c.shadowColor = vivid[side]; c.strokeStyle = vivid[side]; c.lineWidth = 2.5;
  for (const b of [12 + 34 * CH_.v, 8]) { c.shadowBlur = b * ES; rr(c, x, y, w, h, r); c.stroke(); } c.restore(); }
function drawBoxC(c, side, q, x, y, w){
  const tc = col[side][0], L = boxLayout(c, side, q, w), {pt, rh, h} = L;
  const text = (s, wt, size, color, tx, ty, room) => { c.fillStyle = color;   // the rare line wider than the card is set smaller, never cut
    for (let z = size; ; z -= 0.5) { c.font = `${wt} ${z}px ${INTER}`; if (z <= 11 || c.measureText(s).width <= room) break; } c.fillText(s, tx, ty); };
  c.save(); c.shadowColor = "rgba(0,0,0,0.65)"; c.shadowBlur = 40 * ES; c.shadowOffsetY = 18 * ES;
  rr(c, x, y, w, h, 14); c.fillStyle = "rgba(11, 15, 23, 0.86)"; c.fill(); c.restore();
  c.strokeStyle = "rgba(255,255,255,0.08)"; c.lineWidth = 1; rr(c, x, y, w, h, 14); c.stroke();
  if (CH_.side === side) glowRect(c, x, y, w, h, 14, side);
  c.save(); rr(c, x, y, w, h, 14); c.clip();
  c.textBaseline = "middle"; c.textAlign = "left"; let tx = x + 14 + 35 + 10;      // logo: 35 units = 42 px in the video
  if (logos[side]) drawLogo(c, side, x + 14 + 17.5, y + 31, 35);
  else { c.font = `700 34px ${TEKO}`; const aw = c.measureText(abbr[side]).width + 18;
    rr(c, x + 14, y + 13, aw, 37, 7); c.fillStyle = tc; c.fill(); c.fillStyle = "#fff"; c.fillText(abbr[side], x + 23, y + 34); tx = x + 14 + aw + 9; }
  text(nick[side], 700, 20, "#fff", tx, y + 22, x + w - 10 - tx);
  c.font = `600 24px ${TEKO}`; c.fillStyle = "#C9D1DC"; c.fillText(boxTotals(side, q), tx, y + 45);
  c.fillStyle = "rgba(255,255,255,0.07)"; c.fillRect(x + 12, y + 61, w - 24, 1);
  let yy = y + BOX_TOP;
  for (const s of L.secs) {
    c.font = `700 ${pt - 2}px ${INTER}`; track(c, 1.5); c.fillStyle = accent[side];
    c.fillText(s.title.toUpperCase(), x + 14, yy + L.head * 0.58); track(c, 0); yy += L.head;
    if (!s.rows.length) { c.font = `600 ${pt}px ${INTER}`; c.fillStyle = "#8A94A6"; c.fillText("—", x + 16, yy + pt * 0.6); yy += pt * 1.3; }
    for (const r of s.rows) {
      if (r.hl) { const gr = c.createLinearGradient(x + 6, 0, x + w - 6, 0);
        gr.addColorStop(0, alpha(tc, 0.80)); gr.addColorStop(0.7, alpha(tc, 0.25)); gr.addColorStop(1, "rgba(0,0,0,0)");
        rr(c, x + 6, yy, w - 12, rh - 1, 7); c.fillStyle = gr; c.fill(); c.fillStyle = accent[side]; c.fillRect(x + 6, yy + 2, 4, rh - 5); }
      text(r.name, r.hl ? 800 : 700, pt, r.hl ? "#FFFFFF" : "#E9EEF5", x + 16, yy + rh * 0.29, w - 26);
      text(r.stat, r.hl ? 800 : 600, pt - 1, "#FFFFFF", x + 16, yy + rh * 0.74, w - 26);
      yy += rh;
    }
  }
  c.restore();
}
function drawBugC(c, p, q, cx, y, done){
  const H = 72, LG = 48, tw = logos.away || logos.home ? 250 : 200, sw = 88, cw = 140, gap = 4, W = tw * 2 + sw * 2 + cw + gap * 4; let x = cx - W / 2;
  c.save(); c.shadowColor = "rgba(0,0,0,0.5)"; c.shadowBlur = 20; c.shadowOffsetY = 8;
  rr(c, x, y, W, H, 12); c.fillStyle = "#0B0E14"; c.fill(); c.restore();
  const block = (side, bx, right) => {
    c.fillStyle = "#0B0E14"; rr(c, bx, y, tw, H, right ? [0, 12, 12, 0] : [12, 0, 0, 12]); c.fill();
    c.strokeStyle = "rgba(255,255,255,0.07)"; c.stroke();
    const pad = logos[side] ? 16 + LG + 8 : 16;           // text starts after the mini logo
    if (logos[side]) drawLogo(c, side, right ? bx + tw - 12 - LG / 2 : bx + 12 + LG / 2, y + H / 2, LG);
    c.textBaseline = "middle"; c.font = `700 34px ${TEKO}`; c.fillStyle = accent[side];
    const a = abbr[side], aw = c.measureText(a).width;
    c.font = `600 14px ${INTER}`; const nw = c.measureText(nick[side]).width;
    const ax = right ? bx + tw - pad - aw : bx + pad, nx = right ? ax - 8 - nw : ax + aw + 8;
    c.font = `700 34px ${TEKO}`; c.textAlign = "left"; c.fillText(a, ax, y + 30);
    c.font = `600 14px ${INTER}`; c.fillStyle = "#8A94A6"; c.fillText(nick[side], nx, y + 28);
    if (p.possession === side) { const dx = right ? nx - 12 : nx + nw + 12;
      c.save(); c.shadowColor = "#F2C14E"; c.shadowBlur = 10; c.beginPath(); c.arc(dx, y + 28, 5, 0, Math.PI * 2);
      c.fillStyle = "#F2C14E"; c.fill(); c.restore(); }
    const n = q[`${side}_timeouts`];
    for (let k = 0; k < 3; k++) { const bw = 22, tx = right ? bx + tw - pad - (k + 1) * (bw + 5) + 5 : bx + pad + k * (bw + 5);
      c.fillStyle = k < n ? "#F2C14E" : "rgba(255,255,255,0.12)"; rr(c, tx, y + 52, bw, 5, 2); c.fill(); }
  };
  const score = (side, sx) => { const gr = c.createLinearGradient(0, y, 0, y + H);
    gr.addColorStop(0, col[side][0]); gr.addColorStop(1, shade(col[side][0], 0.62));
    c.fillStyle = gr; c.fillRect(sx, y, sw, H);
    c.font = `700 62px ${TEKO}`; c.fillStyle = "#fff"; c.textAlign = "center"; c.textBaseline = "middle";
    c.fillText(String(q[`${side}_score`]), sx + sw / 2, y + H / 2 + 5); };
  block("away", x, false); x += tw + gap; score("away", x); x += sw + gap;
  c.fillStyle = "#04060A"; c.fillRect(x, y, cw, H);
  c.font = `600 36px ${TEKO}`; c.fillStyle = "#E9EEF5"; c.textAlign = "center"; c.textBaseline = "middle";
  c.fillText(clockText(p), x + cw / 2, y + H / 2 + (p.final && done ? -4 : 4));
  if (p.final && done) { c.font = `700 13px ${INTER}`; c.fillStyle = "#F2C14E"; c.fillText("FINAL", x + cw / 2, y + H - 12); }
  x += cw + gap; score("home", x); x += sw + gap; block("home", x, true);
  if (CH_.side) { const home = CH_.side === "home", gw = tw + gap + sw; glowRect(c, home ? cx + W / 2 - gw : cx - W / 2, y, gw, H, home ? [0, 12, 12, 0] : [12, 0, 0, 12], CH_.side); }
}
function drawWPC(c, i, x, y, w, h){
  const cur = WPTS[i + 1], pw = 150;
  c.textBaseline = "middle"; c.font = `700 40px ${TEKO}`;
  c.textAlign = "left"; c.fillStyle = accent.away; c.fillText(`${abbr.away} ${Math.round(100 * cur)}%`, x, y + h / 2 + 3);
  c.textAlign = "right"; c.fillStyle = accent.home; c.fillText(`${Math.round(100 * (1 - cur))}% ${abbr.home}`, x + w, y + h / 2 + 3);
  const gx = x + pw + 10, gw = w - 2 * pw - 20, X = k => gx + k / Math.max(WPTS.length - 1, 1) * gw, Y = v => y + 3 + (1 - v) * (h - 6);
  c.font = `700 14px ${INTER}`; track(c, 4); c.fillStyle = "#8A94A6"; c.textAlign = "center"; c.fillText("WIN PROBABILITY", gx + gw / 2, y - 4); track(c, 0);
  c.strokeStyle = "rgba(255,255,255,0.16)"; c.setLineDash([3, 4]); c.beginPath(); c.moveTo(gx, Y(0.5)); c.lineTo(gx + gw, Y(0.5)); c.stroke(); c.setLineDash([]);
  const line = (n, color, width) => { c.beginPath(); for (let k = 0; k < n; k++) k ? c.lineTo(X(k), Y(WPTS[k])) : c.moveTo(X(k), Y(WPTS[k]));
    c.strokeStyle = color; c.lineWidth = width; c.lineJoin = "round"; c.stroke(); };
  line(WPTS.length, "rgba(255,255,255,0.10)", 1.4);
  for (const [s, top] of [["away", true], ["home", false]]) { c.save(); c.beginPath();
    c.rect(gx - 2, top ? y - 10 : Y(0.5), gw + 4, top ? Y(0.5) - y + 10 : h); c.clip(); line(i + 2, accent[s], 2.4); c.restore(); }
  c.save(); c.shadowColor = "#fff"; c.shadowBlur = 12; c.beginPath(); c.arc(X(i + 1), Y(cur), 4.5, 0, Math.PI * 2); c.fillStyle = "#fff"; c.fill(); c.restore();
}
// The last play narrated under the field, centred on cx: thick bar in the colour of the team with the ball, down and
// distance (Teko, 41 px in the video) and the whole description at ~27 px (smaller or on two lines only if it must)
const TICKER_H = 52;
function drawTickerC(c, p, cx, y, w, cap, say){           // cap: opening caption instead of the play; say: see tell()
  const mid = y + TICKER_H / 2, down = cap ? "" : ddText(p), badge = cap ? cap.badge : ""; let pw = 0, dw = 0;
  c.textBaseline = "middle"; c.textAlign = "left";
  if (badge) { c.font = `700 32px ${TEKO}`; track(c, 1); pw = c.measureText(badge).width + 22; track(c, 0); }
  if (down) { c.font = `700 34px ${TEKO}`; dw = c.measureText(down).width; }
  const pills = cap ? [] : say.pills, last = !cap && say.last; let left = cap ? Infinity : say.n; c.font = `700 17px ${INTER}`;
  const pl = pills.length ? Math.max(...pills.map(s => c.measureText(s).width)) + 34 : 0;
  const lead = 7 + 13 + (pl ? pl + 16 : 0) + (pw ? pw + 14 : 0) + (dw ? dw + (last ? 118 : 38) : 0);
  let size = 22.5, lines; for (; ; size -= 0.5) { c.font = `600 ${size}px ${INTER}`; lines = wrap(c, cap ? cap.text : say.text, w - lead);
    if (lines.length === 1 || lines.length === 2 && size <= 20 || size <= 12) break; }
  const tw = Math.max(...lines.map(l => c.measureText(l).width)); let x = cx - (lead + tw) / 2;
  rr(c, x, mid - 21, 7, 42, 3); c.fillStyle = cap ? cap.color || "#F2C14E" : accent[p.possession]; c.fill(); x += 20;
  if (badge) { rr(c, x, mid - 19, pw, 38, 7); c.fillStyle = cap.color; c.fill();
    c.font = `700 32px ${TEKO}`; track(c, 1); c.fillStyle = "#0B0F14"; c.fillText(badge, x + 12, mid + 3); track(c, 0); x += pw + 14; }
  if (down) { c.font = `700 34px ${TEKO}`; c.fillStyle = accent[p.possession]; c.fillText(down, x, mid + 3);
    if (last) { rr(c, x + dw + 13, mid - 12, 92, 24, 5); c.strokeStyle = "rgba(255,255,255,0.28)"; c.lineWidth = 1; c.stroke();
      c.font = `700 12px ${INTER}`; track(c, 1.2); c.fillStyle = "#AEB7C4"; c.fillText("LAST PLAY", x + dw + 21, mid + 1); track(c, 0); x += dw + 118; }
    else { c.font = `600 22px ${INTER}`; c.fillStyle = "#8A94A6"; c.fillText(isPAT(p) ? "·" : "—", x + dw + (isPAT(p) ? 15 : 8), mid); x += dw + 38; } }
  if (last) c.globalAlpha *= 0.5;
  c.font = `600 ${size}px ${INTER}`; c.fillStyle = "#FFFFFF";
  lines.forEach((l, k) => { const ly = mid + 1 + (k - (lines.length - 1) / 2) * size * 1.2, s = l.slice(0, Math.max(0, left));   // typed so far
    c.fillText(s, x, ly); if (left > 0 && left < l.length) { c.fillStyle = "#F2C14E"; c.fillRect(x + c.measureText(s).width + 2, ly - size * 0.5, 2.5, size); c.fillStyle = "#FFFFFF"; }
    left -= l.length + 1; });
  if (left >= -1) pills.forEach((s, k) => { const ph = pills.length > 1 ? 25 : 32, py = mid + (k - (pills.length - 1) / 2) * 28;   // gold pills
    rr(c, x + tw + 16, py - ph / 2, pl, ph, ph / 2); c.fillStyle = "rgba(242,193,78,0.12)"; c.fill(); c.strokeStyle = "#F2C14E"; c.lineWidth = 2; c.stroke();
    c.font = `700 17px ${INTER}`; c.fillStyle = "#FFD75E"; c.textAlign = "center"; c.fillText(s, x + tw + 16 + pl / 2, py + 1); c.textAlign = "left"; });
}
const FCAN = document.createElement("canvas");
// draw the field for a w x h design-unit box onto an offscreen canvas of (w*scale) x (h*scale) pixels
function renderFieldTo(w, h, p, t, scale, op, el, top, bot, i, fx){
  const pw = Math.round(w * scale), ph = Math.round(h * scale);
  if (FCAN.width !== pw || FCAN.height !== ph) { FCAN.width = pw; FCAN.height = ph; }
  const keep = [ctx, CW, CH, TOP, BOT, lastT, PS, NEAR, FAR, COIN_R];
  ctx = FCAN.getContext("2d"); ctx.setTransform(scale, 0, 0, scale, 0, 0); CW = w; CH = h; TOP = top; BOT = bot; spread(w, false, 96);
  try { if (op) introFrame(op, el); else if (fx && fx.kind === "glide") glideFrame(i, fx.k); else if (fx && fx.kind === "card") cardFrame(fx.card, fx.ms); else if (fx && fx.kind === "set") frame(p, 0, null, setAlpha(fx)); else if (fx) frame(p, 1, fx.ms); else frame(p, t); } finally { [ctx, CW, CH, TOP, BOT, lastT, PS, NEAR, FAR, COIN_R] = keep; }
  return FCAN;
}
function compose(c, i, t, ri, op, el, fx){                 // fx: the glide, hold or card phase of the timeline
  const card = fx && fx.kind === "card", say = SAY && !op && !card ? SAY : whole(i), ti = say.i;
  const cap = op ? introCaption(op, el) : card ? cardCaption(i) : null, q = stateAt(ri), done = ri === i;
  const p = cap && cap.badge !== "KICKOFF" ? {...(card ? cardPlay(i, fx.card) : P[i]), possession: null} : P[ti];   // no possession dot before the toss is decided
  c.setTransform(1, 0, 0, 1, 0, 0); c.fillStyle = "#06080C"; c.fillRect(0, 0, c.canvas.width, c.canvas.height);
  c.setTransform(ES, 0, 0, ES, 0, 0);                     // everything below is in 1600x900 design units
  const EW = LW, EH = LH;
  const bg = c.createRadialGradient(EW / 2, 260, 40, EW / 2, 260, 1000); bg.addColorStop(0, "rgba(22,32,44,0.9)"); bg.addColorStop(1, "rgba(6,8,12,0)");
  c.fillStyle = bg; c.fillRect(0, 0, EW, EH);
  for (const [s, x] of [["away", 0], ["home", EW]]) {     // each team's colour from its side
    c.save(); c.translate(x, EH * 0.42); c.scale(1, 1.04); const g = c.createRadialGradient(0, 0, 0, 0, 0, EW * 0.46);
    g.addColorStop(0, alpha(vivid[s], AMBIENT)); g.addColorStop(1, alpha(vivid[s], 0)); c.fillStyle = g; c.fillRect(-EW, -EH, 2 * EW, 2 * EH); c.restore(); }
  // the field spans the whole frame; scorebug, win probability, strip and cards float over it
  const SW = 216, M = 14, cx0 = M + SW + 40, cw = EW - 2 * cx0, BUG = 1.25, ty = EH - 14 - TICKER_H, fy = 162;
  c.drawImage(renderFieldTo(EW, EH, p, t, ES, op, el, fy + 22, ty - 16, i, fx), 0, 0, EW, EH);   // 1:1 with output pixels under the ES transform
  for (const [s, x] of [["away", M], ["home", EW - M - SW]]) {
    c.globalAlpha = CH_.dim && other(CH_.pat.possession) === s ? 1 - 0.9 * CH_.dim : 1; drawBoxC(c, s, q, x, M, SW); }
  c.globalAlpha = 1;
  c.save(); c.translate(EW / 2, 10); c.scale(BUG, BUG); drawBugC(c, p, q, 0, 0, done); c.restore();
  drawWPC(c, ri, cx0, 119, cw, 40);
  c.globalAlpha = cap ? 1 : say.a; drawTickerC(c, p, EW / 2, ty, EW - 150, cap, say); c.globalAlpha = 1;
  if (done && (!fx || fx.kind === "hold") && scoreLabel(p.scoring)) { const label = scoreLabel(p.scoring);
    c.font = `700 40px ${TEKO}`; track(c, 5); const lw = c.measureText(label).width + 56;
    rr(c, EW / 2 - lw / 2, fy, lw, 46, 23); c.fillStyle = jersey[scoreSide(p)]; c.fill();
    c.fillStyle = "#fff"; c.textAlign = "center"; c.textBaseline = "middle"; c.fillText(label, EW / 2, fy + 27); track(c, 0); }
  c.font = `600 13px ${INTER}`; c.fillStyle = "rgba(233,238,245,0.45)"; c.textAlign = "right"; c.textBaseline = "alphabetic";
  c.fillText(`${i + 1} / ${N}`, EW - M, EH - M - 4);
  c.setTransform(1, 0, 0, 1, 0, 0);
}
let SAY = null;                                            // tell() of the frame being composed
function composeAt(c, i, ph){                              // the same instant as stage(), on the 1080p canvas
  CH_ = cheerAt(i, ph); SAY = tell(i, ph);
  if (ph.kind === "open") compose(c, i, 0, i - 1, ph.op, ph.ms / 1000);
  else if (ph.kind === "glide" || ph.kind === "set") compose(c, i, 0, i - 1, null, 0, ph);
  else if (ph.kind === "card") compose(c, i, 1, i, null, 0, ph);
  else if (ph.kind === "hold") compose(c, i, 1, i, null, 0, ph);
  else compose(c, i, ph.k, i - 1);
}
function recUI(on, text){
  $("recbadge").classList.toggle("on", on); $("recbadge").classList.remove("msg"); $("rectxt").textContent = text || "";
  const b = $("exp"); b.classList.toggle("rec", on); b.textContent = on ? "⏹ Detener / Guardar" : "🎬 Exportar Video";
  b.title = on ? "Detiene la grabación y descarga lo grabado hasta ahora" : b.dataset.title;
  for (const id of ["prev", "play", "next", "slider", "summary"]) $(id).disabled = on;
  document.querySelectorAll("#speeds .btn").forEach(x => x.disabled = on);
  musicUI();
}
function flash(text){ recUI(false); $("recbadge").classList.add("on", "msg"); $("rectxt").textContent = text;
  setTimeout(() => { if (!rec) $("recbadge").classList.remove("on"); }, 4500); }
function pickMime(sound){
  for (const m of ["video/mp4;codecs=avc1", "video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"]) {
    const full = sound && m.includes("codecs") ? m + (m.includes("mp4") ? ",mp4a.40.2" : ",opus") : m;      // AAC in MP4: what X accepts
    if (MediaRecorder.isTypeSupported(full)) return full;
  }
  return "";
}
async function exportVideo(){
  if (rec) { if (rec.mr.state !== "inactive") { rec.stopping = true; rec.mr.stop(); } return; }   // Detener / Guardar
  if (!N) return;
  if (!window.MediaRecorder || !HTMLCanvasElement.prototype.captureStream) { flash("Este navegador no puede grabar video (MediaRecorder)."); return; }
  if (preparing) return;
  preparing = true; $("exp").disabled = true;              // fonts and logos first (never longer than LOGO_TIMEOUT)
  musicUI();
  let music = null, muted = "";
  try { await document.fonts.ready; await loadLogos(); } catch (e) {}
  if (musicOn) try { music = await openMusic(); } catch (e) { muted = " · sin música (no se pudo cargar)"; console.warn("music", e); }
  preparing = false; $("exp").disabled = false; musicUI();
  setPlaying(false);
  const E = document.createElement("canvas"); E.width = EW; E.height = EH;
  const c = E.getContext("2d"), mime = pickMime(!!music), ext = mime.includes("mp4") ? "mp4" : "webm";
  compose(c, 0, 0, -1, OPEN.get(0), 0);
  const stream = E.captureStream(EXPORT_FPS);
  if (music) stream.addTrack(music.track);
  let mr;
  try { mr = new MediaRecorder(stream, {...(mime && {mimeType: mime}), videoBitsPerSecond: EXPORT_BPS, audioBitsPerSecond: EXPORT_AUDIO_BPS}); }
  catch (e) { if (music) music.close(); flash("No se pudo iniciar la grabación: " + e.message); return; }
  const chunks = [];
  rec = {mr, stopping: false};
  mr.ondataavailable = e => { if (e.data && e.data.size) chunks.push(e.data); };
  mr.onstop = () => {
    const r = rec; rec = null; stream.getTracks().forEach(tr => tr.stop()); if (music) music.close();
    if (!chunks.length) { flash("No se grabó ningún fotograma."); show(cur); return; }
    const blob = new Blob(chunks, {type: mime || "video/webm"}), url = URL.createObjectURL(blob);
    const a = document.createElement("a"); a.href = url; a.download = `${D.away}_at_${D.home}_sim.${ext}`;
    document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 60000);
    flash(`✅ Video ${r && r.stopping ? "guardado (detenido)" : "listo"}: ${a.download} (${(blob.size / 1048576).toFixed(1)} MB)${muted}`); show(cur);
  };
  mr.start(500); if (music) music.start();
  const t0rec = performance.now(), last = {kind: "card", card: "Final", ms: FINAL_MS, k: 1}; let i = 0, prev = null, ms = 0, sec = -1;
  let outroAt = null, fading = false;                                     // timestamp the closing sequence started
  const mmss = ms => { const x = Math.floor(ms / 1000); return `${Math.floor(x / 60)}:${String(x % 60).padStart(2, "0")}`; };
  settled = -1; show(0, 0);
  const step = ts => {
    if (!rec || rec.stopping) return;
    const dt = prev === null ? 0 : Math.min(ts - prev, 250); prev = ts;
    const now = Math.floor((performance.now() - t0rec) / 1000);
    if (outroAt !== null) {                               // closing sequence: 3 screens, then save
      const oe = ts - outroAt;
      if (sec !== now) { sec = now; recUI(true, `⏺ Grabando 1080p (${speed}x)... Resumen final · ${mmss(performance.now() - t0rec)}`); }
      if (oe < EXPORT_OUTRO_FADE) composeAt(c, N - 1, last);
      c.setTransform(ES, 0, 0, ES, 0, 0); c.globalAlpha = Math.min(1, oe / EXPORT_OUTRO_FADE);
      drawOutro(c, Math.min(oe / 1000, OUTRO_DUR)); c.globalAlpha = 1; c.setTransform(1, 0, 0, 1, 0, 0);
      if (music && !fading && oe >= OUTRO_DUR * 1000) { fading = true; music.fade(EXPORT_OUTRO_TAIL / 1000 - 0.3); }     // over the held last frame
      if (oe >= OUTRO_DUR * 1000 + EXPORT_OUTRO_TAIL) { mr.stop(); return; }
      requestAnimationFrame(step); return;
    }
    let ph = phaseAt(i, ms, true);                         // same clock as loop(); the speed buttons are locked while recording
    if (ph) { ms += dt * effectiveSpeed(i, ph); ph = phaseAt(i, ms, true); }
    if (!ph) {
      if (i === N - 1) { outroAt = ts; requestAnimationFrame(step); return; }
      i += 1; ms = 0; settled = -1; sec = -1; show(i, 0); ph = phaseAt(i, 0, true);
    }
    if (sec !== now) { sec = now; recUI(true, `⏺ Grabando 1080p (${speed}x)... ${ph.kind === "open" ? "Kickoff" : `Jugada ${i + 1} / ${N}`} · ${mmss(performance.now() - t0rec)}`); }
    stage(i, ph); composeAt(c, i, ph);
    requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
$("exp").dataset.title = $("exp").title;
$("exp").onclick = exportVideo;

// ------------------------------------------------------------------ closing broadcast sequence (3 screens)
// drawOutro(c, el) paints the outro at el seconds on a 1600x900 design-unit context: used by the live
// overlay (scaled to the iframe) and by the 1080p video compositor (ES transform), so both look the same.
const CL = D.closing || {}, QS = CL.quarter_scores || {quarters: [], away: [], home: []};
const WPH = CL.win_prob_history || {away: WPTS, home: WPTS.map(v => 1 - v), winner: null, start_win_prob: WPTS[0],
                                    lowest_win_prob: Math.min(...WPTS), quarter_starts: {}};
const KICK = CL.kicking_stats || {}, SUM = CL.summary_10k || null;
const OUTRO_S1 = 4.5, OUTRO_S2 = 9.0, OUTRO_DUR = SUM ? 13.0 : 9.0, OUTRO_FADE = 0.45;
const clamp01 = v => Math.max(0, Math.min(1, v));
const easeOut = t => 1 - Math.pow(1 - clamp01(t), 3);
function screenAlpha(el, a, b){ return Math.min(clamp01((el - a) / OUTRO_FADE), b >= OUTRO_DUR ? 1 : clamp01((b - el) / OUTRO_FADE)); }
function outroBg(c){
  c.fillStyle = "#000"; c.fillRect(0, 0, LW, LH);
  for (const [s, x] of [["away", LW * 0.18], ["home", LW * 0.82]]) {
    const g = c.createRadialGradient(x, LH * 0.35, 20, x, LH * 0.35, 760);
    g.addColorStop(0, alpha(col[s][0], 0.30)); g.addColorStop(0.55, alpha(col[s][0], 0.06)); g.addColorStop(1, "rgba(0,0,0,0)");
    c.fillStyle = g; c.fillRect(0, 0, LW, LH);
  }
}
function badge(c, side, x, y, size){
  rr(c, x - size / 2, y - size / 2, size, size, size * 0.22);
  const g = c.createLinearGradient(0, y - size / 2, 0, y + size / 2);
  g.addColorStop(0, col[side][0]); g.addColorStop(1, shade(col[side][0], 0.6)); c.fillStyle = g; c.fill();
  c.strokeStyle = "rgba(255,255,255,0.18)"; c.lineWidth = 2; c.stroke();
  c.font = `700 ${Math.round(size * 0.52)}px ${TEKO}`; c.fillStyle = "#fff"; c.textAlign = "center"; c.textBaseline = "middle";
  c.fillText(abbr[side], x, y + size * 0.06);
}
// FINAL screen: the official logo over a soft glow in the team's primary colour (or the abbreviation badge)
function crest(c, side, x, y){
  if (!logos[side]) { badge(c, side, x, y, 108); return; }
  const R = 165, g = c.createRadialGradient(x, y, 10, x, y, R);
  g.addColorStop(0, alpha(col[side][0], 0.75)); g.addColorStop(0.5, alpha(col[side][0], 0.32)); g.addColorStop(1, alpha(col[side][0], 0));
  c.fillStyle = g; c.fillRect(x - R, y - R, 2 * R, 2 * R);
  drawLogo(c, side, x, y - 8, 150);
}
const ttl = (c, text, x, y, size, color, spacing) => { c.font = `700 ${size}px ${INTER}`; track(c, spacing || 0);
  c.fillStyle = color || "#8A94A6"; c.textAlign = "center"; c.textBaseline = "middle"; c.fillText(text, x, y); track(c, 0); };
function outroFinal(c, el){                      // screen 1: Final, score, quarters, WP every snap
  const fin = P[N - 1], aw = fin.away_score, hm = fin.home_score, rise = (1 - easeOut(el / 0.6)) * 18;
  c.save(); c.translate(0, rise);
  ttl(c, "FINAL", LW / 2, 64, 20, "#F2C14E", 8);
  crest(c, "away", 470, 168); crest(c, "home", 1130, 168);
  c.font = `600 20px ${INTER}`; c.fillStyle = "#C9D1DC"; c.textAlign = "center";
  c.fillText(nick.away, 470, 248); c.fillText(nick.home, 1130, 248);
  c.font = `700 168px ${TEKO}`; c.textBaseline = "middle";
  c.fillStyle = aw >= hm ? "#fff" : "#6B7486"; c.textAlign = "right"; c.fillText(String(aw), 740, 186);
  c.fillStyle = hm >= aw ? "#fff" : "#6B7486"; c.textAlign = "left"; c.fillText(String(hm), 860, 186);
  c.fillStyle = "rgba(255,255,255,0.25)"; c.fillRect(797, 150, 6, 60);
  // quarter table
  const qs = QS.quarters, cw = 64, tw = 90 + cw * (qs.length + 1), x0 = LW / 2 - tw / 2, y0 = 300;
  c.font = `700 13px ${INTER}`; track(c, 2); c.fillStyle = "#8A94A6"; c.textAlign = "center";
  qs.concat(["T"]).forEach((q, k) => c.fillText(q, x0 + 90 + cw * k + cw / 2, y0)); track(c, 0);
  for (const [r, s] of [[0, "away"], [1, "home"]]) {
    const y = y0 + 34 + r * 34;
    c.font = `700 24px ${TEKO}`; c.fillStyle = accent[s]; c.textAlign = "left"; c.fillText(abbr[s], x0, y + 2);
    c.font = `600 20px ${INTER}`; c.fillStyle = "#E9EEF5"; c.textAlign = "center";
    (QS[s] || []).forEach((v, k) => c.fillText(String(v), x0 + 90 + cw * k + cw / 2, y));
    c.font = `700 20px ${INTER}`; c.fillText(String(s === "away" ? aw : hm), x0 + 90 + cw * qs.length + cw / 2, y);
  }
  c.fillStyle = "rgba(255,255,255,0.08)"; c.fillRect(x0, y0 + 16, tw, 1);
  // win probability, every snap (the winner's, drawn progressively)
  const win = WPH.winner || "away", ser = WPH[win], n = ser.length;
  const gx = 220, gw = 1160, gy = 470, gh = 330, X = k => gx + k / Math.max(n - 1, 1) * gw, Y = v => gy + (1 - v) * gh;
  c.font = `700 22px ${INTER}`; c.fillStyle = "#E9EEF5"; c.textAlign = "left"; c.fillText("Win probability, every snap", gx, gy - 34);
  const pct = v => `${Math.round(100 * v)}%`;
  c.font = `600 18px ${INTER}`; c.fillStyle = accent[win]; c.textAlign = "right";
  c.fillText(WPH.winner ? `${nick[win]} started at ${pct(WPH.start_win_prob)} · lowest ${pct(WPH.lowest_win_prob)}`
                        : `Tie · ${nick.away} started at ${pct(WPH.start_win_prob)}`, gx + gw, gy - 34);
  c.strokeStyle = "rgba(255,255,255,0.14)"; c.setLineDash([4, 6]); c.lineWidth = 1;
  c.beginPath(); c.moveTo(gx, Y(0.5)); c.lineTo(gx + gw, Y(0.5)); c.stroke(); c.setLineDash([]);
  c.font = `600 13px ${INTER}`; c.fillStyle = "#6B7486"; c.textAlign = "right";
  for (const v of [0, 0.5, 1]) c.fillText(pct(v), gx - 10, Y(v));
  c.textAlign = "center";
  for (const [q, k] of Object.entries(WPH.quarter_starts || {})) {
    c.fillStyle = "rgba(255,255,255,0.08)"; c.fillRect(X(k - 1), gy, 1, gh); c.fillStyle = "#6B7486"; c.fillText(q, X(k - 1) + 22, gy + gh + 22); }
  const k = clamp01((el - 0.5) / 3.3), m = Math.max(2, Math.round(1 + k * (n - 1))), last = Math.min(m, n) - 1;
  const area = c.createLinearGradient(0, gy, 0, gy + gh); area.addColorStop(0, alpha(col[win][0], 0.55)); area.addColorStop(1, alpha(col[win][0], 0.02));
  c.beginPath(); c.moveTo(X(0), Y(0));
  for (let i = 0; i <= last; i++) c.lineTo(X(i), Y(ser[i]));
  c.lineTo(X(last), Y(0)); c.closePath(); c.fillStyle = area; c.fill();
  c.beginPath(); for (let i = 0; i <= last; i++) i ? c.lineTo(X(i), Y(ser[i])) : c.moveTo(X(i), Y(ser[i]));
  c.strokeStyle = accent[win]; c.lineWidth = 3; c.lineJoin = "round"; c.stroke();
  c.save(); c.shadowColor = accent[win]; c.shadowBlur = 22; c.beginPath(); c.arc(X(last), Y(ser[last]), 7, 0, Math.PI * 2);
  c.fillStyle = "#fff"; c.fill(); c.restore();
  c.restore();
}
function finalRows(side){
  const b = P[N - 1].box[side] || {}, rows = (cond, key, fmt, top) => Object.entries(b).filter(([id, v]) => cond(v))
    .sort((x, y) => g(y[1], key) - g(x[1], key)).slice(0, top).map(([id, v]) => [D.names[id] || id, fmt(v)]);
  const td = n => n > 0 ? `, ${n} TD` : "";
  const k = KICK[side] || {fg: 0, fga: 0, long: 0, xp: 0, xpa: 0};
  return [["Passing", rows(v => g(v, "att") > 0, "pass_yds", v => `${g(v, "cmp")}/${g(v, "att")}, ${g(v, "pass_yds")} yds${td(g(v, "pass_td"))}${g(v, "int") ? `, ${g(v, "int")} INT` : ""}`, 2)],
          ["Rushing", rows(carried, "rush_yds", v => `${g(v, "car")} car, ${g(v, "rush_yds")} yds${td(g(v, "rush_td"))}`)],
          ["Receiving", rows(caughtOne, "rec_yds", v => `${g(v, "rec")} rec, ${g(v, "rec_yds")} yds${td(g(v, "rec_td"))}`, REC_TOP)],
          ["Kicking", [["FG", `${k.fg}/${k.fga}${k.fg ? ` · long ${k.long}` : ""}`], ["XP", `${k.xp}/${k.xpa}`]]]];
}
function outroBox(c, el){                        // screen 2: full box score
  const fin = P[N - 1], rel = el - OUTRO_S1;
  ttl(c, "Box score", LW / 2, 62, 34, "#E9EEF5");
  const used = s => finalRows(s).reduce((n, [, rows]) => n + 44 + 31 * Math.max(rows.length, 1), 0), f = Math.min(1, 650 / Math.max(used("away"), used("home")));
  for (const [side, x0] of [["away", 110], ["home", 850]]) {   // f: rows tighten when a team used many players
    const w = 640; let y = 130;
    if (logos[side]) drawLogo(c, side, x0 + 21, y, 42); else badge(c, side, x0 + 21, y, 42);
    c.font = `700 30px ${INTER}`; c.fillStyle = "#E9EEF5"; c.textAlign = "left"; c.textBaseline = "middle"; c.fillText(nick[side], x0 + 54, y);
    c.font = `700 56px ${TEKO}`; c.fillStyle = accent[side]; c.textAlign = "right"; c.fillText(String(fin[`${side}_score`]), x0 + w, y + 4);
    c.fillStyle = alpha(col[side][0], 0.9); c.fillRect(x0, y + 30, w, 3); y += 70;
    let row = 0;
    for (const [title, rows] of finalRows(side)) {
      const a = clamp01((rel - 0.15 - row * 0.06) / 0.35); row += 1;
      c.globalAlpha = a; c.font = `700 14px ${INTER}`; track(c, 3); c.fillStyle = accent[side]; c.textAlign = "left";
      c.fillText(title.toUpperCase(), x0, y); track(c, 0); y += 30 * f;
      for (const [name, stat] of (rows.length ? rows : [["—", ""]])) {
        const ar = clamp01((rel - 0.2 - row * 0.06) / 0.35); row += 1; c.globalAlpha = ar;
        c.font = `600 ${Math.round(21 * Math.max(f, 0.8))}px ${INTER}`; c.fillStyle = "#E9EEF5"; c.textAlign = "left"; c.fillText(name, x0, y);
        c.fillStyle = "#C9D1DC"; c.textAlign = "right"; c.fillText(stat, x0 + w, y); y += 31 * f;
      }
      y += 14 * f; c.globalAlpha = 1;
    }
  }
}
function outroSims(c, el){                       // screen 3: across all N sims, quick count-up
  const rel = el - OUTRO_S2, k = easeOut(rel / 1.2), n = SUM.n_trials || 10000;
  ttl(c, `Across all ${n.toLocaleString("en-US")} sims`, LW / 2, 150, 30, "#C9D1DC", 2);
  const items = [[SUM.away_win_pct, "away", `${nick.away} wins`], [SUM.home_win_pct, "home", `${nick.home} wins`],
                 [SUM.cover_pct, SUM.favorite === D.home ? "home" : "away", `${SUM.favorite === D.home ? nick.home : nick.away} covers ${String(SUM.spread_label || "").split(" ").pop()}`]];
  items.forEach(([v, side, label], i) => {
    const x = 330 + i * 470, num = (k * v).toFixed(1);
    c.font = `700 170px ${TEKO}`; c.textBaseline = "middle"; const nw = c.measureText(num).width;
    c.font = `700 110px ${TEKO}`; const pw = c.measureText("%").width;
    const left = x - (nw + pw) / 2;
    c.font = `700 170px ${TEKO}`; c.fillStyle = "#fff"; c.textAlign = "left"; c.fillText(num, left, 410);
    c.font = `700 110px ${TEKO}`; c.fillStyle = accent[side]; c.fillText("%", left + nw + 4, 392);
    c.font = `600 24px ${INTER}`; c.fillStyle = "#C9D1DC"; c.textAlign = "center"; c.fillText(label, x, 520);
  });
  c.globalAlpha = clamp01((rel - 1.0) / 0.5);
  c.font = `600 26px ${INTER}`; c.fillStyle = "#E9EEF5"; c.textAlign = "center";
  c.fillText(`Average score: ${nick.away} ${SUM.avg_away_score.toFixed(1)}, ${nick.home} ${SUM.avg_home_score.toFixed(1)}`, LW / 2, 680);
  if (SUM.spread_source === "model") { c.font = `500 16px ${INTER}`; c.fillStyle = "#6B7486";
    c.fillText("Spread from the model (no market line)", LW / 2, 720); }
  c.globalAlpha = 1;
}
const BRAND = __BRAND__;                                   // [text, colour] pieces of the signature
function signature(c){                           // foot of the three screens
  c.save(); c.font = `700 40px ${TEKO}`; c.textAlign = "left"; c.textBaseline = "middle"; track(c, 1);
  let x = LW / 2 - BRAND.reduce((w, [s]) => w + c.measureText(s).width, 0) / 2;
  for (const [s, color] of BRAND) { c.fillStyle = color; c.fillText(s, x, 872); x += c.measureText(s).width; }
  track(c, 0); c.restore();
}
function drawOutro(c, el){
  outroBg(c);
  const s1 = screenAlpha(el, 0, OUTRO_S1), s2 = screenAlpha(el, OUTRO_S1, OUTRO_S2), s3 = SUM ? screenAlpha(el, OUTRO_S2, OUTRO_DUR) : 0;
  if (s1 > 0) { c.save(); c.globalAlpha = s1; outroFinal(c, el); c.restore(); }
  if (s2 > 0) { c.save(); c.globalAlpha = s2; outroBox(c, el); c.restore(); }
  if (s3 > 0) { c.save(); c.globalAlpha = s3; outroSims(c, el); c.restore(); }
  signature(c);
}
// live overlay
const OV = $("outro"), ovc = OV.getContext("2d");
let outro = null;
function paintOutro(el){
  const dpr = window.devicePixelRatio || 1, W = window.innerWidth, H = window.innerHeight;
  if (OV.width !== Math.round(W * dpr) || OV.height !== Math.round(H * dpr)) { OV.width = Math.round(W * dpr); OV.height = Math.round(H * dpr); }
  ovc.setTransform(1, 0, 0, 1, 0, 0); ovc.fillStyle = "#000"; ovc.fillRect(0, 0, OV.width, OV.height);
  const sc = Math.min(W / LW, H / LH) * dpr;
  ovc.setTransform(sc, 0, 0, sc, (OV.width - LW * sc) / 2, (OV.height - LH * sc) / 2);
  drawOutro(ovc, el);
}
function startOutro(){
  if (!N || rec) return;
  setPlaying(false); show(N - 1);
  paintOutro(0); $("outrowrap").classList.add("on");
  outro = {t0: null};
  const step = ts => {
    if (!outro) return;
    if (outro.t0 === null) outro.t0 = ts;
    const el = Math.min((ts - outro.t0) / 1000, OUTRO_DUR);
    paintOutro(el);
    if (el < OUTRO_DUR) requestAnimationFrame(step); else outro.done = true;
  };
  requestAnimationFrame(step);
}
function closeOutro(){ outro = null; $("outrowrap").classList.remove("on"); }
$("outroclose").onclick = closeOutro;
$("outroreplay").onclick = () => { closeOutro(); startOutro(); };
$("summary").onclick = startOutro;
window.addEventListener("resize", () => { if (outro && outro.done) paintOutro(OUTRO_DUR); });

// a resize only redraws the current frame (the animation loops redraw on their own while running)
window.addEventListener("resize", () => { resize(); if (!N) drawField(null); else if (!playing && !rec) frame(P[cur], lastT); });
resize();
loadLogos();                                              // preload now, long before the first play or a recording
if (N) show(0, 0); else { $("desc").textContent = "Sin jugadas simuladas."; drawField(null); }
// web fonts arrive after the first paint: redraw the canvas once they are ready
if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { resize(); if (!N) drawField(null); if (N && !playing && !rec) frame(P[cur], lastT); });
</script></body></html>
"""
