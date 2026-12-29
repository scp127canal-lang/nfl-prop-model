"""Broadcast-style replay of one ``snap_sim`` game: a self-contained HTML5 Canvas player in an iframe.

Layout (modern sports-broadcast look, Teko for numbers / clock / down & distance, Inter for text):

* a compact centred scorebug (away block with abbreviation, nickname, gold possession dot and three
  timeout bars, big score boxes in team colours, a dark quarter / clock box, the mirrored home block)
  and right under it a ``WIN PROBABILITY`` line: away % left, a two-colour curve with a glowing dot on
  the current play, home % right;
* a ``LAST PLAY`` bar right above the field with down & distance and the play's full ``description``,
  exactly as in the play-by-play table (never shortened or truncated; long text wraps);
* a 2.5D field on dark night-stadium turf (#0F1815 / #16231F with radial light), faint lines every
  yard and stronger ones every 5, end zones in team colours, yellow goalposts and 22 players. Passes
  animate in two phases (dashed ball flight from the QB, then the tag moves to the receiver and a solid
  YAC line; ``INCOMPLETE`` stops at the target); runs draw a solid path to the ball carrier;
* full-height box-score cards on both sides (#0B0E14, team-coloured category headers, ``17/24 · 229
  yds · 2 TD`` / ``3 car · 36 yds`` lines, the active players lit with a soft team-colour gradient);
* a compact translucent HUD over the bottom of the field with only the controls (prev, play / pause,
  next, 1x / 2x / 4x, scrubber, ``1 / 137`` counter; space and arrow keys too) and ``🎬 Exportar
  Video``: it replays the whole game at 1x (each play's natural length, both pass / run phases) on a
  fixed 1920x1080 compositor canvas that redraws every element above each frame (the layout is designed
  in 1600x900 units and drawn at a 1.2 scale, the field rendered natively at 1080p, so the size of the
  browser window never matters), records ``captureStream(60)`` with ``MediaRecorder`` at 12 Mbps (MP4
  / H.264 first, else WebM VP9 / VP8), shows ``⏺ Grabando 1080p (1x)... Jugada n / N`` and a
  ``⏹ Detener / Guardar`` button that stops early and downloads what was recorded; at the end it
  downloads ``{away}_at_{home}_sim.mp4`` (or ``.webm``). Recording runs in real time (about 3.5 s per
  play, ~8 min for a full game), keeps the video in memory until it is saved, and needs the tab to
  stay visible.

Openings (``SnapGame.openings``): a coin toss at the 50 and the kickoff before the first snap, and the
kickoff of the second half, live and in the export (:data:`COIN_S` + :data:`KICK_S` seconds in the JS).

The game data is embedded as JSON; text values are escaped in JS before being written into the DOM.
Network requests: the Google Fonts stylesheet (system fallbacks if it is blocked) and the two official
team logos from ESPN's CDN (scorebug, both end zones, midfield, FINAL screen). Logos are requested with CORS and checked
on a scratch canvas before use, so they can never taint the recorded canvas; one that fails or takes
longer than ``LOGO_TIMEOUT`` leaves the abbreviation look. The export waits for them before recording.
Embedded with ``st.iframe`` (``streamlit.components.v1.html`` is deprecated in Streamlit 1.67), whose
sandbox allows downloads.
"""

from __future__ import annotations

import json
from typing import Any

import streamlit as st

from src.app.team_logos import team_logo_url
from src.models import snap_sim as ss

HEIGHT = 780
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


def replay_html(game: ss.SnapGame, height: int = HEIGHT) -> str:
    return _TEMPLATE.replace("__HEIGHT__", str(int(height))).replace("__DATA__", _json_for_script(replay_payload(game)))


def render_snap_replay(game: ss.SnapGame, height: int = HEIGHT) -> None:
    st.iframe(replay_html(game, height), height=height,
              alt=f"Repetición jugada por jugada simulada de {game.away} en {game.home}")


_TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Teko:wght@600;700&display=swap">
<style>
:root { --bg:#070A10; --panel:#0B0E14; --pline:rgba(255,255,255,0.07); --line:rgba(255,255,255,0.10); --text:#E9EEF5;
        --muted:#8A94A6; --gold:#F2C14E;
        --teko:"Teko","Bahnschrift SemiBold Condensed","Roboto Condensed","Arial Narrow",sans-serif;
        --inter:"Inter","Segoe UI",system-ui,sans-serif; }
* { box-sizing:border-box; }
html,body { margin:0; height:__HEIGHT__px; color:var(--text); overflow:hidden; font-family:var(--inter);
            background:radial-gradient(ellipse at 50% 30%,#0f1620 0%,#06080c 75%); }
#app { display:grid; grid-template-columns:236px minmax(0,1fr) 236px; gap:8px; height:100%; padding:8px; }
/* side box scores */
.box { background:var(--panel); border:1px solid var(--pline); border-radius:12px; padding:12px 10px; overflow-y:auto;
       font-size:12px; height:100%; scrollbar-width:thin; scrollbar-color:#1c2230 transparent; }
.bh { display:flex; align-items:center; gap:8px; padding-bottom:10px; margin-bottom:4px; border-bottom:1px solid var(--pline); }
.chip { font-family:var(--teko); font-weight:700; font-size:22px; line-height:1; padding:4px 7px 1px; border-radius:6px; color:#fff;
        text-shadow:0 1px 2px rgba(0,0,0,0.5); }
.bn { font-weight:700; font-size:14px; flex:1; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.bt { font-family:var(--teko); font-weight:600; font-size:17px; color:var(--muted); letter-spacing:0.03em; white-space:nowrap; }
.box h4 { margin:12px 0 4px 0; font-size:10.5px; letter-spacing:0.14em; text-transform:uppercase; font-weight:700; }
.row { display:flex; flex-wrap:wrap; justify-content:space-between; column-gap:6px; padding:4px 7px; border-radius:6px;
       font-variant-numeric:tabular-nums; transition:background 0.25s; }
.row .nm { font-weight:600; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; flex:1 1 auto; min-width:64px; }
.row .st { color:#C9D1DC; white-space:nowrap; font-size:11.5px; margin-left:auto; }
.row.hl .st { color:#fff; }
.empty { color:var(--muted); padding:3px 7px; }
/* center column */
#center { display:flex; flex-direction:column; gap:6px; min-height:0; min-width:0; }
#bug { align-self:center; display:flex; align-items:stretch; gap:3px; height:58px; filter:drop-shadow(0 8px 18px rgba(0,0,0,0.45)); }
.tb { display:flex; flex-direction:column; justify-content:center; gap:5px; padding:0 12px; background:var(--panel);
      border:1px solid var(--pline); min-width:150px; }
.tb.away { border-radius:10px 0 0 10px; } .tb.home { border-radius:0 10px 10px 0; align-items:flex-end; }
.tb { position:relative; }
.lg { display:none; position:absolute; top:50%; width:40px; height:40px; transform:translateY(-50%); }
.lg img { width:100%; height:100%; object-fit:contain; display:block; }
.tb.haslogo .lg { display:block; }
.tb.away .lg { left:9px; } .tb.home .lg { right:9px; }
.tb.away.haslogo { padding-left:57px; } .tb.home.haslogo { padding-right:57px; }
.tn { display:flex; align-items:center; gap:7px; }
.tb.home .tn { flex-direction:row-reverse; }
.ab { font-family:var(--teko); font-weight:700; font-size:26px; line-height:0.9; letter-spacing:0.02em; padding-top:3px; }
.nick { font-size:12px; font-weight:600; color:var(--muted); }
.pdot { width:8px; height:8px; border-radius:50%; background:var(--gold); box-shadow:0 0 8px var(--gold); visibility:hidden; }
.pdot.on { visibility:visible; }
.tos { display:flex; gap:4px; }
.to { width:18px; height:4px; border-radius:2px; background:var(--gold); }
.to.used { background:rgba(255,255,255,0.12); }
.sc { min-width:74px; display:flex; align-items:center; justify-content:center; font-family:var(--teko); font-weight:700;
      font-size:50px; line-height:1; padding-top:6px; color:#fff; text-shadow:0 2px 4px rgba(0,0,0,0.45);
      font-variant-numeric:tabular-nums; }
#clock { min-width:118px; background:#04060A; border:1px solid var(--pline); display:flex; flex-direction:column;
         align-items:center; justify-content:center; }
#fin { font-size:10px; font-weight:700; letter-spacing:0.16em; color:var(--gold); line-height:1; display:none; }
#fin.on { display:block; }
#qc { font-family:var(--teko); font-weight:600; font-size:30px; line-height:1; padding-top:5px; letter-spacing:0.03em;
      text-transform:uppercase; font-variant-numeric:tabular-nums; }
#wpline { display:flex; align-items:center; gap:10px; height:38px; padding:0 4px; }
.pct { font-family:var(--teko); font-weight:700; font-size:26px; line-height:1; padding-top:4px; min-width:84px;
       font-variant-numeric:tabular-nums; }
.pct.h { text-align:right; }
#wpwrap { flex:1; display:flex; flex-direction:column; align-items:center; gap:2px; height:38px; min-width:0; }
#wplbl { font-size:9.5px; font-weight:700; letter-spacing:0.22em; color:var(--muted); line-height:1; }
#wp { width:100%; flex:1; min-height:0; display:block; }
#ticker { display:flex; align-items:center; gap:12px; padding:7px 12px; border-radius:12px; background:var(--panel);
          border:1px solid var(--pline); min-width:0; }
#lp { background:var(--gold); color:#0B0F14; font-weight:700; letter-spacing:0.12em; font-size:10px; border-radius:5px;
      padding:4px 8px; white-space:nowrap; flex:none; }
#dd { font-family:var(--teko); font-weight:600; font-size:26px; line-height:1; padding-top:4px; letter-spacing:0.03em;
      text-transform:uppercase; white-space:nowrap; flex:none; }
#desc { font-size:14px; font-weight:600; line-height:1.3; min-width:0; flex:1; overflow-wrap:anywhere; }
#fieldwrap { flex:1; position:relative; border:1px solid var(--pline); border-radius:12px; overflow:hidden; min-height:0;
             background:radial-gradient(ellipse at 50% 45%,#121c19 0%,#06080a 80%); }
#field { width:100%; height:100%; display:block; }
#banner { position:absolute; top:10px; left:50%; transform:translateX(-50%); padding:4px 24px 0; border-radius:999px;
          font-family:var(--teko); font-weight:700; letter-spacing:0.14em; font-size:30px; display:none; color:#fff;
          box-shadow:0 6px 24px rgba(0,0,0,0.45); text-shadow:0 1px 2px rgba(0,0,0,0.5); }
#recbadge { position:absolute; top:10px; left:12px; display:none; align-items:center; gap:8px; padding:6px 12px;
            border-radius:999px; background:rgba(10,14,22,0.85); border:1px solid rgba(255,92,92,0.5); font-size:12.5px;
            font-weight:700; color:#fff; }
#recbadge.on { display:flex; }
#recbadge.msg { border-color:rgba(255,255,255,0.18); } #recbadge.msg i { display:none; }
#recbadge i { display:none; }
#recbadge:not(.msg) #rectxt { animation:pulse 1.6s infinite; }
@keyframes pulse { 50% { opacity:0.55; } }
#hud { position:absolute; left:12px; right:12px; bottom:10px; background:rgba(10,14,22,0.78); backdrop-filter:blur(12px);
       -webkit-backdrop-filter:blur(12px); border:1px solid rgba(255,255,255,0.12); border-radius:12px; padding:6px 8px;
       box-shadow:0 10px 30px rgba(0,0,0,0.35); }
#ctrl { display:flex; align-items:center; gap:6px; }
.btn { background:rgba(255,255,255,0.06); color:var(--text); border:1px solid rgba(255,255,255,0.10); border-radius:8px;
       height:28px; min-width:32px; padding:0 9px; font-size:13px; cursor:pointer; font-family:inherit; line-height:1; }
.btn:hover { border-color:var(--gold); }
.btn:disabled { opacity:0.4; cursor:default; border-color:rgba(255,255,255,0.10); }
.btn:focus-visible, #slider:focus-visible { outline:2px solid var(--gold); outline-offset:1px; }
#play { min-width:40px; font-weight:700; background:var(--gold); color:#0B0F14; border-color:var(--gold); }
#speeds { display:flex; border:1px solid rgba(255,255,255,0.10); border-radius:8px; overflow:hidden; }
#speeds .btn { border:0; border-radius:0; min-width:30px; padding:0 7px; font-size:12px; }
#speeds .btn.on { background:rgba(242,193,78,0.22); color:var(--gold); font-weight:700; }
#slider { flex:1; accent-color:var(--gold); min-width:60px; }
#pos { font-size:12px; color:var(--muted); min-width:58px; text-align:right; font-variant-numeric:tabular-nums; }
#exp { font-weight:700; white-space:nowrap; }
#exp.rec { background:rgba(255,77,77,0.18); border-color:rgba(255,77,77,0.6); }
/* What-If badge (players simulated without) */
#wibadge { position:absolute; top:10px; left:12px; z-index:6; display:none; max-width:60%; padding:5px 11px; border-radius:999px;
  background:rgba(60,40,6,0.82); border:1px solid rgba(255,176,32,0.55); color:#FFD27A; font:600 12px "Inter","Segoe UI",sans-serif;
  backdrop-filter:blur(8px); }
#wibadge.on { display:block; }
/* closing broadcast sequence (full-frame overlay over the whole player) */
#outrowrap { position:fixed; inset:0; z-index:40; background:#000; opacity:0; pointer-events:none; transition:opacity .6s ease; }
#outrowrap.on { opacity:1; pointer-events:auto; }
#outro { width:100%; height:100%; display:block; }
#outrobar { position:absolute; top:12px; right:14px; display:flex; gap:8px; }
#outrobar .btn { background:rgba(10,14,22,0.78); border:1px solid rgba(255,255,255,0.12); }
@media (max-width: 1180px) { .tb.haslogo { min-width:0; } .tb.haslogo .nick { display:none; } }
@media (max-width: 900px) {
  #app { grid-template-columns:minmax(0,1fr); } .box { display:none; }
  .tb { min-width:0; padding:0 8px; } .nick { display:none; } .sc { min-width:54px; font-size:40px; } #clock { min-width:90px; }
  #dd { font-size:21px; } #desc { font-size:12px; } #exp, #summary { font-size:0; } #exp::before, #summary::before { content:"🎬"; font-size:13px; }
}
</style></head>
<body>
<div id="app">
  <div class="box" id="boxA"></div>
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
    <div id="ticker" aria-live="polite"><span id="lp">LAST PLAY</span><span id="dd">1ST &amp; 10</span><span id="desc"></span></div>
    <div id="fieldwrap"><canvas id="field"></canvas><div id="banner"></div><div id="wibadge" role="status"></div>
      <div id="recbadge" role="status"><i></i><span id="rectxt"></span></div>
      <div id="hud">
        <div id="ctrl">
          <button class="btn" id="prev" aria-label="Prev" title="Jugada anterior (←)">&#9198;</button>
          <button class="btn" id="play" aria-label="Play" title="Reproducir / pausar (espacio)">&#9654;</button>
          <button class="btn" id="next" aria-label="Next" title="Siguiente jugada (→)">&#9197;</button>
          <div id="speeds" role="group" aria-label="Velocidad">
            <button class="btn on" data-s="1">1x</button><button class="btn" data-s="2">2x</button><button class="btn" data-s="4">4x</button></div>
          <input type="range" id="slider" min="0" value="0" aria-label="Saltar a jugada">
          <span id="pos"></span>
          <button class="btn" id="summary" title="Salta a la secuencia de cierre: Final con la curva de Win Probability, Box score completo y el resumen de todas las simulaciones.">🎬 Ver Resumen Final</button>
          <button class="btn" id="exp" title="Graba el partido completo (jugada 1 a la última) en video 1080p a velocidad 1x (~3.5 s por jugada) y lo descarga. Puedes detenerlo antes y guardar lo grabado. Mantén esta pestaña visible mientras graba.">🎬 Exportar Video</button>
        </div>
      </div></div>
  </div>
  <div class="box" id="boxH"></div>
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
function boxData(side, q){
  const b = q.box[side] || {}, hl = new Set([q.primary_player, q.secondary_player].filter(Boolean));
  const sec = (title, cond, fmt, key) => ({ title, rows: Object.entries(b).filter(([id,v]) => cond(v))
      .sort((a,c) => g(c[1],key) - g(a[1],key))
      .map(([id,v]) => ({ id, name: D.names[id] || id, stat: fmt(v), hl: hl.has(id) })) });
  const td = n => n > 0 ? ` · ${n} TD` : "";
  return [
    sec("Passing", v => g(v,"att") > 0,
        v => `${g(v,"cmp")}/${g(v,"att")} · ${g(v,"pass_yds")} yds${td(g(v,"pass_td"))}${g(v,"int") > 0 ? ` · ${g(v,"int")} INT` : ""}`, "pass_yds"),
    sec("Rushing", v => g(v,"car") > 0, v => `${g(v,"car")} car · ${g(v,"rush_yds")} yds${td(g(v,"rush_td"))}`, "rush_yds"),
    sec("Receiving", v => g(v,"tgt") > 0, v => `${g(v,"rec")} rec · ${g(v,"rec_yds")} yds${td(g(v,"rec_td"))}`, "rec_yds"),
  ];
}
function boxHtml(side, q){
  const t = q.box.team[side], c = col[side][0];
  const head = `<div class="bh"><span class="chip" style="background:${c}">${esc(abbr[side])}</span>
      <span class="bn">${esc(nick[side])}</span><span class="bt">TD ${t.td + t.def_td} · FG ${t.fg}</span></div>`;
  return head + boxData(side, q).map(s => `<h4 style="color:${accent[side]}">${s.title}</h4>` + (s.rows.map(r =>
      `<div class="row${r.hl ? " hl" : ""}"${r.hl ? ` style="background:linear-gradient(90deg, ${alpha(c, 0.55)} 0%, ${alpha(c, 0.12)} 70%, transparent 100%); box-shadow:inset 2px 0 0 ${accent[side]}"` : ""}>
       <span class="nm">${esc(r.name)}</span><span class="st">${esc(r.stat)}</span></div>`).join("") || `<div class="empty">—</div>`)).join("");
}

// ------------------------------------------------------------------ field (2.5D, night-stadium turf)
const cv = $("field"), hud = $("hud");
let ctx = cv.getContext("2d");
let CW = 0, CH = 0, TOP = 0, BOT = 0;
function resize(){ const r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  CW = r.width; CH = r.height; cv.width = Math.round(CW * dpr); cv.height = Math.round(CH * dpr); ctx.setTransform(dpr,0,0,dpr,0,0);
  TOP = Math.max(48, CH * 0.10); BOT = CH - hud.offsetHeight - 22; }
// x = yards from the away goal line (-10..110 incl. end zones), y = across (0 far .. 53.3 near)
function proj(x, y){ const v = Math.max(0, Math.min(1, y / 53.3)), w = CW * (0.64 + 0.30 * v);
  return [CW / 2 + ((x + 10) / 120 - 0.5) * w, TOP + (BOT - TOP) * v, 0.74 + 0.46 * v, w / 120]; }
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
function drawField(p){
  ctx.clearRect(0, 0, CW, CH);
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
  yline(p.field_x, "#3D8BFF", 3, true);
  if (!["punt","field_goal"].includes(p.play_type) && p.first_down_x != null && Math.abs(p.first_down_x - p.field_x) > 0.1)
    yline(p.first_down_x, "#FFE14D", 3, true);
}

// ------------------------------------------------------------------ formations & play animation
function formation(p){
  const dir = p.possession === "away" ? 1 : -1, L = p.field_x, C = 26.65, o = [], d = [];
  const kick = p.play_type === "punt" || p.play_type === "field_goal";
  for (const dy of [-4,-2,0,2,4]) o.push({x:L-dir*0.8, y:C+dy, role:"OL"});
  if (p.play_type === "punt") { o.push({x:L-dir*14, y:C, role:"K"}); o.push({x:L-dir*1, y:C+7, role:"W"}); o.push({x:L-dir*1, y:C-7, role:"W"});
    o.push({x:L-dir*5, y:C+2, role:"PP"}); o.push({x:L-dir*1, y:3, role:"G"}); o.push({x:L-dir*1, y:50.3, role:"G"}); }
  else if (p.play_type === "field_goal") { o.push({x:L-dir*7, y:C, role:"H"}); o.push({x:L-dir*9.5, y:C-1.5, role:"K"});
    for (const dy of [-6,6,-8,8]) o.push({x:L-dir*1, y:C+dy, role:"W"}); }
  else { o.push({x:L-dir*5, y:C, role:"QB"}); o.push({x:L-dir*6.5, y:C+2.5, role:"RB"}); o.push({x:L-dir*1.3, y:C+6, role:"TE"});
    o.push({x:L-dir*1, y:4, role:"WR"}); o.push({x:L-dir*1, y:49.3, role:"WR"}); o.push({x:L-dir*1.5, y:13, role:"WR"}); }
  for (const dy of [-3,-1,1,3]) d.push({x:L+dir*1.2, y:C+dy, role:"DL"});
  if (kick) { for (const dy of [-5,5,-7]) d.push({x:L+dir*1.5, y:C+dy}); d.push({x:L+dir*12, y:C-8}); d.push({x:L+dir*12, y:C+8});
    d.push({x:L+dir*(p.play_type === "punt" ? Math.min(p.kick_yards || 40, 45) : 6), y:C, role:"RET"}); d.push({x:L+dir*8, y:C}); }
  else { for (const dy of [-5,0,5]) d.push({x:L+dir*5, y:C+dy}); d.push({x:L+dir*7, y:4}); d.push({x:L+dir*7, y:49.3});
    d.push({x:L+dir*13, y:18}); d.push({x:L+dir*13, y:35.3}); }
  return {o, d, dir, L};
}
const lerp = (a,b,t) => a + (b - a) * t;
const ease = t => t < 0.5 ? 2*t*t : 1 - Math.pow(-2*t + 2, 2) / 2;
const seg = (t, a, b) => Math.max(0, Math.min(1, (t - a) / (b - a)));
const clampX = x => Math.max(-9.5, Math.min(109.5, x));
const laneY = (d, dir) => 26.65 + ({left:-1, middle:0, right:1}[d || "middle"]) * dir * 14;
const lp = (a, b, t) => [lerp(a[0], b[0], t), lerp(a[1], b[1], t)];

function dot(x, y, fill, r){ const q = proj(x, y), R = r * q[2];
  ctx.beginPath(); ctx.ellipse(q[0], q[1] + R * 0.85, R * 1.05, R * 0.35, 0, 0, Math.PI * 2); ctx.fillStyle = "rgba(0,0,0,0.5)"; ctx.fill();
  ctx.beginPath(); ctx.arc(q[0], q[1], R, 0, Math.PI * 2); ctx.fillStyle = fill; ctx.fill();
  ctx.lineWidth = 1.7; ctx.strokeStyle = "#fff"; ctx.stroke(); }
function tag(x, y, text, opts){ if (!text) return; const q = proj(x, y), o = opts || {};
  ctx.font = `700 ${o.size || 12}px ${INTER}`; const w = ctx.measureText(text).width + 14, h = 19;
  const lift = o.lift != null ? o.lift : 9 * q[2] + 12, bx = q[0] - w / 2, by = q[1] - lift - h;
  ctx.fillStyle = o.bg || "rgba(10,14,22,0.92)"; ctx.strokeStyle = o.border || "#F2C14E"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.roundRect(bx, by, w, h, 7); ctx.fill(); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(q[0] - 4, by + h); ctx.lineTo(q[0] + 4, by + h); ctx.lineTo(q[0], by + h + 5); ctx.closePath(); ctx.fill();
  ctx.fillStyle = o.color || "#fff"; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(text, q[0], by + h / 2 + 0.5); }
// Vector football centred on (x, y), nose towards angle (screen radians): 15 x 9 px at scale 1. In flight the
// shadow stays on the turf, lift px below the ball (lift follows the flight parabola), smaller the higher it is.
function drawFootball(ctx, x, y, angle, isAirborne, scale = 1, lift = isAirborne ? 12 : 0){
  const up = isAirborne ? Math.max(0, lift) : 0, sh = Math.max(0.6, 1 - up / 160);
  ctx.save(); ctx.translate(x, y); ctx.scale(scale, scale);
  ctx.beginPath(); ctx.ellipse(0, 5 + up / scale, 7 * sh, 2.6 * sh, 0, 0, Math.PI * 2); ctx.fillStyle = "rgba(0, 0, 0, 0.45)"; ctx.fill();
  ctx.rotate(angle); if (Math.cos(angle) < 0) ctx.scale(1, -1);        // laces and light stay on top when it goes left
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
function putBall(ball, aim, air, held){
  const q = ballXY(ball), a = ballXY(aim[0]), b = ballXY(aim[1]), ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
  const side = held ? (Math.cos(ang) < 0 ? -6 : 6) * q[2] : 0;
  drawFootball(ctx, q[0] + side, q[1] + (held ? 5 * q[2] : 0), ang, air, q[2], ball[2] * BALL_UP * q[2]);
}
function stroke(points, color, width, dash){ if (points.length < 2) return; ctx.save(); ctx.setLineDash(dash || []);
  ctx.lineCap = "round"; ctx.lineJoin = "round"; ctx.strokeStyle = color; ctx.lineWidth = width; ctx.shadowColor = "rgba(0,0,0,0.5)"; ctx.shadowBlur = 3;
  ctx.beginPath(); points.forEach((p, i) => { const q = proj(p[0], p[1]); i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); }); ctx.stroke(); ctx.restore(); }

const isPass = p => ["pass_complete","pass_incomplete","interception"].includes(p.play_type) || (p.play_type === "touchdown" && p.play_family === "pass");
const isRush = p => p.play_type === "rush" || (p.play_type === "touchdown" && p.play_family === "rush");
const nearest = (arr, pt) => arr.reduce((a, z) => Math.hypot(z.x - pt[0], z.y - pt[1]) < Math.hypot(a.x - pt[0], a.y - pt[1]) ? z : a);

// one animation frame of play p at progress t in [0, 1]
let lastT = 1;
function frame(p, t){
  lastT = t;
  drawField(p);
  if (!p) return;
  const f = formation(p), dir = f.dir, L = f.L, PRE = 0.14;
  const offC = jersey[p.possession], defC = jersey[other(p.possession)];
  const pos = new Map(); f.o.concat(f.d).forEach(z => pos.set(z, [z.x, z.y]));
  const moved = new Set();
  const put = (z, v) => { pos.set(z, v); moved.add(z); };
  const qb = f.o.find(z => z.role === "QB"), rb = f.o.find(z => z.role === "RB");
  const tdExtra = p.play_type === "touchdown" ? dir * 3 : 0;
  const endX = clampX((p.end_x != null ? p.end_x : L + dir * (p.yards_gained || 0)) + tdExtra);
  let ball = null, aim = null, air = false, held = true, label = null, chip = null, dashed = [], solid = [];
  if (isPass(p)) {
    const airYds = p.air_yards != null ? p.air_yards : 8, cy = laneY(p.pass_direction, dir);
    const catchP = [clampX(L + dir * airYds), cy], endP = [endX, cy + ((p.play_id * 37) % 7 - 3) * 0.4];
    const rz = nearest(f.o.filter(z => z.role === "WR" || z.role === "TE"), [L, cy]);
    const drop = [qb.x - dir * 2, qb.y];
    const caught = p.play_type === "pass_complete" || p.play_type === "touchdown";
    put(qb, lp([qb.x, qb.y], drop, ease(seg(t, PRE, 0.30))));
    put(rz, lp([rz.x, rz.y], catchP, ease(seg(t, PRE, 0.60))));
    if (t < 0.30) { ball = [...pos.get(qb), 0.4]; label = [pos.get(qb), p.passer_name]; }
    else if (t < 0.60) {                                   // phase 1: ball in flight on a dashed line
      const k = seg(t, 0.30, 0.60), b = lp(drop, catchP, ease(k));
      const H = 2 + Math.abs(airYds) * 0.12, at = z => [...lp(drop, catchP, z), arc(z) * H * 0.6];
      ball = [b[0], b[1], arc(k) * H]; air = true; held = false; aim = [at(k - 0.02), at(k + 0.02)];   // nose up, then down
      dashed = [drop, b]; label = [drop, p.passer_name];
    } else if (caught) {                                   // phase 2: catch, tag on the receiver, solid YAC line
      dashed = [drop, catchP]; const r = lp(catchP, endP, ease(seg(t, 0.62, 1))); put(rz, r);
      ball = [r[0], r[1], 0.5]; solid = [catchP, r]; label = [r, p.receiver_name];
    } else if (p.play_type === "interception") {
      dashed = [drop, catchP]; const dfn = nearest(f.d, catchP);
      const r = lp(catchP, [clampX(catchP[0] - dir * 7), catchP[1]], ease(seg(t, 0.62, 1))); put(dfn, r); ball = [r[0], r[1], 0.5]; aim = [endP, drop];
      chip = [catchP, "INTERCEPTED", "#FF5C5C"]; label = [catchP, p.receiver_name];
    } else {                                               // incomplete: the dashed line stops at the target
      dashed = [drop, catchP]; const k2 = seg(t, 0.60, 0.8); ball = [catchP[0] + dir * 1.5 * k2, catchP[1] + 1.5 * k2, (1 - k2) * 0.8]; held = false; aim = [drop, catchP];
      chip = [catchP, "INCOMPLETE", "#FF9F43"];
    }
  } else if (isRush(p)) {
    const qbRun = /scrambles|kneels/.test(p.description || ""), runner = qbRun ? qb : rb, start = [runner.x, runner.y];
    const cy = laneY(p.pass_direction, dir) * 0.45 + 26.65 * 0.55, hand = [qb.x - dir * 1, qb.y + 1.2];
    const endP = [endX, cy], via = [L + dir * 0.5, lerp(runner.y, cy, 0.5)];
    if (qbRun) {
      const r = lp(start, endP, ease(seg(t, PRE, 1))); put(qb, r); ball = [r[0], r[1], 0.5];
      solid = [start, r]; label = [r, p.rusher_name];
    } else if (t < 0.30) {                                 // handoff: solid line QB -> rusher
      const r = lp(start, hand, ease(seg(t, PRE, 0.30))); put(rb, r); ball = [qb.x, qb.y, 0.4];
      solid = [[qb.x, qb.y], r]; label = [r, p.rusher_name];
    } else {
      const k = seg(t, 0.30, 1), r = k < 0.3 ? lp(hand, via, k / 0.3) : lp(via, endP, ease((k - 0.3) / 0.7));
      put(rb, r); ball = [r[0], r[1], 0.5]; solid = k < 0.3 ? [[qb.x, qb.y], hand, r] : [[qb.x, qb.y], hand, via, r];
      label = [r, p.rusher_name];
    }
  } else if (p.play_type === "sack") {
    const r = lp([qb.x, qb.y], [clampX(L + dir * (p.yards_gained || -6)), qb.y], ease(seg(t, PRE, 0.85)));
    put(qb, r); ball = [r[0], r[1], 0.4]; label = [r, p.passer_name]; if (t > 0.75) chip = [r, "SACK", "#FF5C5C"];
  } else {                                                 // punt / field goal
    const kicker = f.o.find(z => z.role === "K"), punt = p.play_type === "punt";
    const to = punt ? [clampX(L + dir * (p.kick_yards || 40)), 26.65 + 5] : [dir > 0 ? 110 : -10, 26.65];
    const k = seg(t, PRE + 0.06, 0.9), b = lp([kicker.x, kicker.y], to, ease(k));
    const high = z => arc(z) * (punt ? 10 : 6) + (punt ? 0 : z * 5), at = z => [...lp([kicker.x, kicker.y], to, z), high(z) * 0.6];
    ball = [b[0], b[1], high(k)]; air = k > 0 && k < 1; held = false; aim = [at(k - 0.02), at(k + 0.02)];
    if (t > PRE + 0.06) dashed = [[kicker.x, kicker.y], b];
    const good = /GOOD/.test(p.description || "") && !/NO GOOD/.test(p.description || "");
    chip = t > 0.9 ? [to, punt ? `PUNT ${p.kick_yards || ""}` : `FG ${p.kick_yards} · ${good ? "GOOD" : "NO GOOD"}`,
                      punt ? "#F2C14E" : (good ? "#00D47E" : "#FF5C5C")] : null;
  }
  const bg = ball ? [ball[0], ball[1]] : [L, 26.65];
  for (const z of f.d) if (!moved.has(z)) pos.set(z, lp([z.x, z.y], bg, ease(seg(t, PRE, 1)) * (z.role === "DL" ? 0.55 : 0.42)));
  for (const z of f.o) if (z.role === "OL") pos.set(z, [z.x + dir * 0.9 * ease(seg(t, PRE, 0.5)), z.y]);
  for (const z of f.o) if ((z.role === "WR" || z.role === "TE") && !moved.has(z)) pos.set(z, [z.x + dir * 7 * ease(seg(t, PRE, 1)), z.y]);
  stroke(dashed, "rgba(255,255,255,0.92)", 2, [6, 6]);
  stroke(solid, "#FFD43B", 3);
  const all = f.d.map(z => [z, defC]).concat(f.o.map(z => [z, offC])).sort((a, b) => pos.get(a[0])[1] - pos.get(b[0])[1]);
  for (const [z, c] of all) { const q = pos.get(z); dot(q[0], q[1], c, 7); }
  if (ball) {                                              // carried: nose along the last stretch of the run
    const n = solid.length, ran = n > 1 && Math.hypot(solid[n-1][0] - solid[n-2][0], solid[n-1][1] - solid[n-2][1]) > 0.3;
    putBall(ball, aim || (ran ? [solid[n-2], solid[n-1]] : [[L, 26.65], [L + dir, 26.65]]), air, held);
  }
  if (label && label[1] && t >= PRE) tag(label[0][0], label[0][1], label[1]);
  if (chip) tag(chip[0][0], chip[0][1], chip[1], {bg: chip[2], border: chip[2], color: "#0B0F14", lift: 36});
}

// ------------------------------------------------------------------ openings: coin toss + kickoff
// introFrame(op, el) paints the opening at el seconds on the current field context (live canvas or the 1080p
// one), introCaption(op, el) words the LAST PLAY bar and introLen(op) is its length in seconds.
const OPEN = new Map((D.openings || []).map(o => [o.before_play, o])), COIN_S = 2.7, KICK_S = 2.4, CATCH = 0.60, KICK_ORANGE = "#FF8A1F";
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
  for (const [s, d] of [["away", -1], ["home", 1]]) for (const y of [21, 26.65, 32.3]) dot(50 + d * 12, y, jersey[s], 7);   // captains
  const k = seg(u, 0.18, 0.55), q = proj(50, 26.65), R = 30 * q[2], up = arc(k) * Math.min(110, (q[1] - TOP) * 0.6);
  const turns = 5 * 2 * Math.PI + (op.winner === "home" ? Math.PI : 0), s = Math.cos(turns * k);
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
  const f = kickFormation(op), dir = f.dir, tee = [op.kick_x, 26.65], KICK = 0.22;
  yline(op.kick_x, "#3D8BFF", 3, true);
  const catchP = [op.catch_x, 24], endP = [op.start_x, 30], fly = seg(u, KICK, CATCH), run = ease(seg(u, CATCH + 0.02, 0.96));
  const carrier = lp(catchP, endP, run), kicked = u >= KICK, caught = u >= CATCH, all = [];
  for (const z of f.k) {
    let q = [z.x, z.y];
    if (z.role === "K") q = kicked ? [tee[0] + dir * 5 * seg(u, KICK, 0.6), tee[1]] : lp(q, [tee[0] - dir * 0.8, tee[1] - 0.6], Math.pow(seg(u, 0.03, KICK), 1.3));
    else q = lp(q, [carrier[0] - dir * 2, carrier[1] + (z.y - carrier[1]) * 0.35], 0.8 * run);                 // cover men wait for the catch
    all.push([q, jersey[op.kicking]]);
  }
  for (const z of f.r) {
    let q = [z.x, z.y];
    if (z.role === "RET") q = caught ? carrier : lp(q, catchP, ease(seg(u, KICK, CATCH - 0.04)));
    else if (z.role === "RET2") q = lp(q, [carrier[0] - dir * 3, carrier[1] + 6], 0.7 * run);
    else q = lp(q, [z.x - dir * 3, z.y + (endP[1] - z.y) * 0.15], run);
    all.push([q, jersey[op.receiving]]);
  }
  if (kicked && !caught) stroke([tee, lp(tee, catchP, fly)], "rgba(255,255,255,0.92)", 2, [6, 6]);
  if (caught) stroke([catchP, carrier], "#FFD43B", 3);
  all.sort((a, b) => a[0][1] - b[0][1]).forEach(([q, c]) => dot(q[0], q[1], c, 7));
  const at = z => [...lp(tee, catchP, z), arc(z) * 12 * 0.6];
  if (!kicked) putBall([tee[0], tee[1], 0], [tee, [tee[0] + dir, tee[1]]], false, false);
  else if (!caught) { const b = lp(tee, catchP, fly); putBall([b[0], b[1], arc(fly) * 12], [at(fly - 0.02), at(fly + 0.02)], true, false); }
  else putBall([carrier[0], carrier[1], 0.5], [catchP, endP], false, true);
}
function introFrame(op, el){
  const c = op.kind === "coin_toss" ? COIN_S : 0;
  if (el < c) coinFrame(op, clamp01(el / c)); else kickFrame(op, clamp01((el - c) / KICK_S));
}
function introCaption(op, el){                             // LAST PLAY bar during the opening
  const c = op.kind === "coin_toss" ? COIN_S : 0, u = el < c ? el / c : (el - c) / KICK_S;
  if (el < c) return {badge: "LAST PLAY", text: op.coin_captions[u < 0.18 ? 0 : u < 0.55 ? 1 : u < 0.8 ? 2 : 3]};
  return {badge: "KICKOFF", color: KICK_ORANGE, text: op.kickoff_captions[u < CATCH ? 0 : 1]};
}
function setCaption(cap){                                  // LAST PLAY bar of the live view (null: back to plays)
  $("lp").textContent = cap ? cap.badge : "LAST PLAY"; $("lp").style.background = cap && cap.color ? cap.color : "";
  if (!cap) return;
  $("dd").textContent = "\u00a0"; $("desc").textContent = cap.text;         // nbsp: the bar keeps its height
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
const scoreLabel = sc => sc === "td" || sc === "def_td" ? "TOUCHDOWN" : sc === "fg" ? "FIELD GOAL" : sc === "safety" ? "SAFETY" : "";
const scoreSide = p => p.scoring === "def_td" || p.scoring === "safety" ? other(p.possession) : p.possession;
function results(i){
  const q = stateAt(i);
  $("aScore").textContent = q.away_score; $("hScore").textContent = q.home_score;
  tos($("aTO"), q.away_timeouts); tos($("hTO"), q.home_timeouts);
  $("boxA").innerHTML = boxHtml("away", q); $("boxH").innerHTML = boxHtml("home", q);
  wpChart(i);
  const ban = $("banner"), sc = i >= 0 ? q.scoring : null;
  ban.style.display = sc ? "block" : "none"; ban.textContent = scoreLabel(sc);
  if (sc) ban.style.background = jersey[scoreSide(q)];
}
const clockText = p => `${p.quarter} ${p.clock}`;
function setClock(p, done){ $("qc").textContent = clockText(p); $("fin").classList.toggle("on", !!(p.final && done)); }
const ddText = p => { const goal = p.yardline + p.distance >= 100 && !["punt","field_goal"].includes(p.play_type);
  return `${ORD[p.down - 1]} & ${goal ? "GOAL" : p.distance} · ${p.yard_label}`; };
function show(i, t){
  cur = Math.max(0, Math.min(N - 1, i)); const p = P[cur], done = t == null || t >= 1;
  slider.value = cur; $("pos").textContent = `${cur + 1} / ${N}`;
  $("aPoss").classList.toggle("on", p.possession === "away"); $("hPoss").classList.toggle("on", p.possession === "home");
  setClock(p, done);
  const dd = $("dd"); dd.textContent = ddText(p); dd.style.color = accent[p.possession];
  setCaption(null); $("desc").textContent = p.description;
  results(done ? cur : cur - 1);
  frame(p, t == null ? 1 : t);
}

// ------------------------------------------------------------------ playback
let cur = 0, playing = false, t0 = 0, speed = 1, settled = false, opened = -1;   // opened: play whose opening was shown
const DUR = 2600, slider = $("slider"); slider.max = Math.max(N - 1, 0);
function loop(ts){
  if (!playing) return;
  if (!t0) t0 = ts;
  const op = OPEN.get(cur);
  if (op && opened !== cur) {                              // coin toss / kickoff before this snap
    const el = (ts - t0) * speed / 1000;
    if (el < introLen(op)) { introFrame(op, el); setCaption(introCaption(op, el)); } else { opened = cur; t0 = 0; show(cur, 0); }
    requestAnimationFrame(loop); return;
  }
  const t = Math.min(1, Math.max(0, (ts - t0) * speed / DUR));
  frame(P[cur], t);
  if (t >= 1) {
    if (!settled) { settled = true; results(cur); setClock(P[cur], true); }
    if (ts - t0 < (DUR + 900) / speed) { requestAnimationFrame(loop); return; }   // hold the result a moment
    if (cur >= N - 1) { setPlaying(false); startOutro(); return; }               // final -> closing sequence
    t0 = 0; settled = false; show(cur + 1, 0); }
  requestAnimationFrame(loop);
}
function setPlaying(v){ const was = playing; playing = v && N > 0 && !rec; settled = false;
  if (was && !playing) show(cur);                    // paused mid-play: jump to the play's result
  $("play").innerHTML = playing ? "&#9208;" : "&#9654;";
  $("play").setAttribute("aria-label", playing ? "Pause" : "Play");
  if (playing) { closeOutro(); opened = -1; show(cur >= N - 1 ? 0 : cur, 0); t0 = 0; requestAnimationFrame(loop); } }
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
const EXPORT_SPEED = 1, EXPORT_HOLD = 900, EXPORT_END_HOLD = 1500, EXPORT_FPS = 60, EXPORT_BPS = 12000000;
const EXPORT_OUTRO_FADE = 600, EXPORT_OUTRO_TAIL = 500;   // ms: crossfade into the closing sequence, last frame held
const EW = 1920, EH = 1080, LW = 1600, LH = 900, ES = EW / LW;
let rec = null, preparing = false;
function rr(c, x, y, w, h, r){ c.beginPath(); c.roundRect(x, y, w, h, r); }
function fit(c, s, maxW){ if (c.measureText(s).width <= maxW) return s;
  while (s.length > 1 && c.measureText(s + "…").width > maxW) s = s.slice(0, -1); return s + "…"; }
function wrap(c, text, maxW){ const out = []; let line = "";
  for (const w of String(text).split(" ")) { const t = line ? line + " " + w : w;
    if (c.measureText(t).width > maxW && line) { out.push(line); line = w; } else line = t; }
  if (line) out.push(line); return out; }
function track(c, px){ if ("letterSpacing" in c) c.letterSpacing = px + "px"; }
function drawBoxC(c, side, q, x, y, w, h){
  rr(c, x, y, w, h, 14); c.fillStyle = "#0B0E14"; c.fill(); c.strokeStyle = "rgba(255,255,255,0.07)"; c.lineWidth = 1; c.stroke();
  c.save(); rr(c, x, y, w, h, 14); c.clip();
  const t = q.box.team[side], tc = col[side][0];
  c.textBaseline = "middle";
  c.font = `700 30px ${TEKO}`; const aw = c.measureText(abbr[side]).width + 16;
  rr(c, x + 14, y + 14, aw, 32, 7); c.fillStyle = tc; c.fill();
  c.fillStyle = "#fff"; c.textAlign = "left"; c.fillText(abbr[side], x + 22, y + 32);
  c.font = `700 17px ${INTER}`; c.fillStyle = "#E9EEF5"; c.fillText(fit(c, nick[side], w - aw - 120), x + aw + 24, y + 30);
  c.font = `600 22px ${TEKO}`; c.fillStyle = "#8A94A6"; c.textAlign = "right";
  c.fillText(`TD ${t.td + t.def_td} · FG ${t.fg}`, x + w - 14, y + 32);
  c.fillStyle = "rgba(255,255,255,0.07)"; c.fillRect(x + 12, y + 58, w - 24, 1);
  let yy = y + 66;
  for (const s of boxData(side, q)) {
    if (yy > y + h - 40) break;
    yy += 14; c.font = `700 12px ${INTER}`; track(c, 2); c.fillStyle = accent[side]; c.textAlign = "left";
    c.fillText(s.title.toUpperCase(), x + 16, yy); track(c, 0); yy += 16;
    const rows = s.rows.length ? s.rows : [null];
    for (const r of rows) {
      if (yy > y + h - 30) break;
      if (r && r.hl) { const gr = c.createLinearGradient(x + 10, 0, x + w - 10, 0);
        gr.addColorStop(0, alpha(tc, 0.55)); gr.addColorStop(0.7, alpha(tc, 0.12)); gr.addColorStop(1, "rgba(0,0,0,0)");
        rr(c, x + 10, yy, w - 20, 28, 7); c.fillStyle = gr; c.fill(); c.fillStyle = accent[side]; c.fillRect(x + 10, yy + 3, 3, 22); }
      c.textAlign = "left"; c.font = `600 14px ${INTER}`; c.fillStyle = r ? "#E9EEF5" : "#8A94A6";
      if (!r) { c.fillText("—", x + 18, yy + 14); yy += 28; continue; }
      c.font = `600 13px ${INTER}`; const sw = c.measureText(r.stat).width;
      c.fillStyle = r.hl ? "#fff" : "#C9D1DC"; c.textAlign = "right"; c.fillText(r.stat, x + w - 18, yy + 14);
      c.font = `600 14px ${INTER}`; c.fillStyle = "#E9EEF5"; c.textAlign = "left";
      c.fillText(fit(c, r.name, w - 44 - sw), x + 18, yy + 14); yy += 30;
    }
  }
  c.restore();
}
function drawBugC(c, p, q, cx, y, done){
  const H = 72, LG = 48, tw = logos.away || logos.home ? 256 : 200, sw = 96, cw = 150, gap = 4, W = tw * 2 + sw * 2 + cw + gap * 4; let x = cx - W / 2;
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
}
function drawWPC(c, i, x, y, w, h){
  const cur = WPTS[i + 1], pw = 120;
  c.textBaseline = "middle"; c.font = `700 32px ${TEKO}`;
  c.textAlign = "left"; c.fillStyle = accent.away; c.fillText(`${abbr.away} ${Math.round(100 * cur)}%`, x, y + h / 2 + 3);
  c.textAlign = "right"; c.fillStyle = accent.home; c.fillText(`${Math.round(100 * (1 - cur))}% ${abbr.home}`, x + w, y + h / 2 + 3);
  const gx = x + pw + 10, gw = w - 2 * pw - 20, X = k => gx + k / Math.max(WPTS.length - 1, 1) * gw, Y = v => y + 3 + (1 - v) * (h - 6);
  c.font = `700 11px ${INTER}`; track(c, 3); c.fillStyle = "#8A94A6"; c.textAlign = "center"; c.fillText("WIN PROBABILITY", gx + gw / 2, y - 2); track(c, 0);
  c.strokeStyle = "rgba(255,255,255,0.16)"; c.setLineDash([3, 4]); c.beginPath(); c.moveTo(gx, Y(0.5)); c.lineTo(gx + gw, Y(0.5)); c.stroke(); c.setLineDash([]);
  const line = (n, color, width) => { c.beginPath(); for (let k = 0; k < n; k++) k ? c.lineTo(X(k), Y(WPTS[k])) : c.moveTo(X(k), Y(WPTS[k]));
    c.strokeStyle = color; c.lineWidth = width; c.lineJoin = "round"; c.stroke(); };
  line(WPTS.length, "rgba(255,255,255,0.10)", 1.4);
  for (const [s, top] of [["away", true], ["home", false]]) { c.save(); c.beginPath();
    c.rect(gx - 2, top ? y - 10 : Y(0.5), gw + 4, top ? Y(0.5) - y + 10 : h); c.clip(); line(i + 2, accent[s], 2.4); c.restore(); }
  c.save(); c.shadowColor = "#fff"; c.shadowBlur = 12; c.beginPath(); c.arc(X(i + 1), Y(cur), 4.5, 0, Math.PI * 2); c.fillStyle = "#fff"; c.fill(); c.restore();
}
function drawTickerC(c, p, x, y, w, cap){                 // cap: opening caption instead of the play
  c.font = `600 19px ${INTER}`; const pillW = 104, ddFont = `600 34px ${TEKO}`;
  c.font = ddFont; const down = cap ? "" : ddText(p), ddw = cap ? -16 : c.measureText(down).width;
  const tx = x + 16 + pillW + 14 + ddw + 16, maxW = x + w - 16 - tx;
  let size = 19, lines; for (; size >= 13; size -= 1) { c.font = `600 ${size}px ${INTER}`; lines = wrap(c, cap ? cap.text : p.description, maxW); if (lines.length <= 2) break; }
  const lh = size * 1.3, h = Math.max(56, lines.length * lh + 22);
  rr(c, x, y, w, h, 12); c.fillStyle = "#0B0E14"; c.fill(); c.strokeStyle = "rgba(255,255,255,0.07)"; c.stroke();
  c.textBaseline = "middle";
  rr(c, x + 16, y + h / 2 - 13, pillW, 26, 6); c.fillStyle = cap && cap.color || "#F2C14E"; c.fill();
  c.font = `700 12px ${INTER}`; track(c, 2); c.fillStyle = "#0B0F14"; c.textAlign = "center"; c.fillText(cap ? cap.badge : "LAST PLAY", x + 16 + pillW / 2, y + h / 2 + 1); track(c, 0);
  c.font = ddFont; c.fillStyle = accent[p.possession] || "#fff"; c.textAlign = "left"; c.fillText(down, x + 16 + pillW + 14, y + h / 2 + 4);
  c.font = `600 ${size}px ${INTER}`; c.fillStyle = "#E9EEF5";
  lines.forEach((l, k) => c.fillText(l, tx, y + h / 2 + (k - (lines.length - 1) / 2) * lh));
  return h;
}
const FCAN = document.createElement("canvas");
// draw the field for a w x h design-unit box onto an offscreen canvas of (w*scale) x (h*scale) pixels
function renderFieldTo(w, h, p, t, scale, op, el){
  const pw = Math.round(w * scale), ph = Math.round(h * scale);
  if (FCAN.width !== pw || FCAN.height !== ph) { FCAN.width = pw; FCAN.height = ph; }
  const keep = [ctx, CW, CH, TOP, BOT, lastT];
  ctx = FCAN.getContext("2d"); ctx.setTransform(scale, 0, 0, scale, 0, 0); CW = w; CH = h; TOP = Math.max(56, h * 0.1); BOT = h - 24;
  try { if (op) introFrame(op, el); else frame(p, t); } finally { [ctx, CW, CH, TOP, BOT, lastT] = keep; }
  return FCAN;
}
function compose(c, i, t, ri, op, el){
  const cap = op ? introCaption(op, el) : null, q = stateAt(ri), done = ri === i;
  const p = cap && cap.badge !== "KICKOFF" ? {...P[i], possession: null} : P[i];   // no possession dot before the toss is decided
  c.setTransform(1, 0, 0, 1, 0, 0); c.fillStyle = "#06080C"; c.fillRect(0, 0, c.canvas.width, c.canvas.height);
  c.setTransform(ES, 0, 0, ES, 0, 0);                     // everything below is in 1600x900 design units
  const EW = LW, EH = LH;
  const bg = c.createRadialGradient(EW / 2, 260, 40, EW / 2, 260, 1000); bg.addColorStop(0, "rgba(22,32,44,0.9)"); bg.addColorStop(1, "rgba(6,8,12,0)");
  c.fillStyle = bg; c.fillRect(0, 0, EW, EH);
  const SW = 300, M = 16, cx0 = M + SW + 14, cw = EW - 2 * (M + SW + 14);
  drawBoxC(c, "away", q, M, M, SW, EH - 2 * M); drawBoxC(c, "home", q, EW - M - SW, M, SW, EH - 2 * M);
  drawBugC(c, p, q, EW / 2, M, done);
  drawWPC(c, ri, cx0, 112, cw, 38);
  const th = drawTickerC(c, p, cx0, 164, cw, cap);
  const fy = 164 + th + 10, fh = EH - M - fy;
  const fc = renderFieldTo(cw, fh, p, t, ES, op, el);
  c.save(); rr(c, cx0, fy, cw, fh, 14); c.clip();
  const fg = c.createRadialGradient(cx0 + cw / 2, fy + fh * 0.45, 20, cx0 + cw / 2, fy + fh * 0.45, cw * 0.7);
  fg.addColorStop(0, "#121c19"); fg.addColorStop(1, "#06080a"); c.fillStyle = fg; c.fillRect(cx0, fy, cw, fh);
  c.drawImage(fc, cx0, fy, cw, fh); c.restore();          // 1:1 with output pixels under the ES transform
  rr(c, cx0, fy, cw, fh, 14); c.strokeStyle = "rgba(255,255,255,0.07)"; c.lineWidth = 1; c.stroke();
  if (done && p.scoring) { const label = scoreLabel(p.scoring);
    c.font = `700 40px ${TEKO}`; track(c, 5); const lw = c.measureText(label).width + 56;
    rr(c, EW / 2 - lw / 2, fy + 12, lw, 46, 23); c.fillStyle = jersey[scoreSide(p)]; c.fill();
    c.fillStyle = "#fff"; c.textAlign = "center"; c.textBaseline = "middle"; c.fillText(label, EW / 2, fy + 39); track(c, 0); }
  drawWIBadgeC(c, cx0 + 12, fy + 12);
  c.font = `600 13px ${INTER}`; c.fillStyle = "rgba(233,238,245,0.45)"; c.textAlign = "right"; c.textBaseline = "alphabetic";
  c.fillText(`${i + 1} / ${N}`, cx0 + cw - 14, EH - M - 12);
  c.setTransform(1, 0, 0, 1, 0, 0);
}
function recUI(on, text){
  $("recbadge").classList.toggle("on", on); $("recbadge").classList.remove("msg"); $("rectxt").textContent = text || "";
  const b = $("exp"); b.classList.toggle("rec", on); b.textContent = on ? "⏹ Detener / Guardar" : "🎬 Exportar Video";
  b.title = on ? "Detiene la grabación y descarga lo grabado hasta ahora" : b.dataset.title;
  for (const id of ["prev", "play", "next", "slider", "summary"]) $(id).disabled = on;
  document.querySelectorAll("#speeds .btn").forEach(x => x.disabled = on);
}
function flash(text){ recUI(false); $("recbadge").classList.add("on", "msg"); $("rectxt").textContent = text;
  setTimeout(() => { if (!rec) $("recbadge").classList.remove("on"); }, 4500); }
function pickMime(){
  for (const m of ["video/mp4;codecs=avc1", "video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"])
    if (MediaRecorder.isTypeSupported(m)) return m;
  return "";
}
async function exportVideo(){
  if (rec) { if (rec.mr.state !== "inactive") { rec.stopping = true; rec.mr.stop(); } return; }   // Detener / Guardar
  if (!N) return;
  if (!window.MediaRecorder || !HTMLCanvasElement.prototype.captureStream) { flash("Este navegador no puede grabar video (MediaRecorder)."); return; }
  if (preparing) return;
  preparing = true; $("exp").disabled = true;              // fonts and logos first (never longer than LOGO_TIMEOUT)
  try { await document.fonts.ready; await loadLogos(); } catch (e) {} finally { preparing = false; $("exp").disabled = false; }
  setPlaying(false);
  const E = document.createElement("canvas"); E.width = EW; E.height = EH;
  const c = E.getContext("2d"), mime = pickMime(), ext = mime.includes("mp4") ? "mp4" : "webm";
  compose(c, 0, 0, -1, OPEN.get(0), 0);
  const stream = E.captureStream(EXPORT_FPS);
  let mr;
  try { mr = new MediaRecorder(stream, mime ? {mimeType: mime, videoBitsPerSecond: EXPORT_BPS} : {videoBitsPerSecond: EXPORT_BPS}); }
  catch (e) { flash("No se pudo iniciar la grabación: " + e.message); return; }
  const chunks = [];
  rec = {mr, stopping: false};
  mr.ondataavailable = e => { if (e.data && e.data.size) chunks.push(e.data); };
  mr.onstop = () => {
    const r = rec; rec = null; stream.getTracks().forEach(tr => tr.stop());
    if (!chunks.length) { flash("No se grabó ningún fotograma."); show(cur); return; }
    const blob = new Blob(chunks, {type: mime || "video/webm"}), url = URL.createObjectURL(blob);
    const a = document.createElement("a"); a.href = url; a.download = `${D.away}_at_${D.home}_sim.${ext}`;
    document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 60000);
    flash(`✅ Video ${r && r.stopping ? "guardado (detenido)" : "listo"}: ${a.download} (${(blob.size / 1048576).toFixed(1)} MB)`); show(cur);
  };
  mr.start(500);
  const dur = DUR / EXPORT_SPEED, t0rec = performance.now(); let i = 0, start = null, settledE = false, shown = -1, sec = -1, openedE = -1;
  let outroAt = null;                                     // timestamp the closing sequence started
  const mmss = ms => { const x = Math.floor(ms / 1000); return `${Math.floor(x / 60)}:${String(x % 60).padStart(2, "0")}`; };
  const step = ts => {
    if (!rec || rec.stopping) return;
    if (start === null) start = ts;
    const now = Math.floor((performance.now() - t0rec) / 1000);
    if (outroAt !== null) {                               // closing sequence: 3 screens, then save
      const oe = ts - outroAt;
      if (sec !== now) { sec = now; recUI(true, `⏺ Grabando 1080p (1x)... Resumen final · ${mmss(performance.now() - t0rec)}`); }
      if (oe < EXPORT_OUTRO_FADE) compose(c, N - 1, 1, N - 1);
      c.setTransform(ES, 0, 0, ES, 0, 0); c.globalAlpha = Math.min(1, oe / EXPORT_OUTRO_FADE);
      drawOutro(c, Math.min(oe / 1000, OUTRO_DUR)); c.globalAlpha = 1; c.setTransform(1, 0, 0, 1, 0, 0);
      if (oe >= OUTRO_DUR * 1000 + EXPORT_OUTRO_TAIL) { mr.stop(); return; }
      requestAnimationFrame(step); return;
    }
    if (shown !== i) { shown = i; show(i, 0); }
    const op = OPEN.get(i);
    if (op && openedE !== i) {                             // coin toss / kickoff, part of the video
      const oe = Math.min((ts - start) * EXPORT_SPEED / 1000, introLen(op));
      if (sec !== now) { sec = now; recUI(true, `⏺ Grabando 1080p (1x)... Kickoff · ${mmss(performance.now() - t0rec)}`); }
      introFrame(op, oe); setCaption(introCaption(op, oe)); compose(c, i, 0, i - 1, op, oe);
      if (oe >= introLen(op)) { openedE = i; start = ts; show(i, 0); }
      requestAnimationFrame(step); return;
    }
    const el = ts - start, t = Math.min(1, el / dur);
    if (shown === i && sec !== now) { sec = now; recUI(true, `⏺ Grabando 1080p (1x)... Jugada ${i + 1} / ${N} · ${mmss(performance.now() - t0rec)}`); }
    if (t >= 1 && !settledE) { settledE = true; results(i); setClock(P[i], true); }
    frame(P[i], t);
    compose(c, i, t, t >= 1 ? i : i - 1);
    if (el >= dur + (i === N - 1 ? EXPORT_END_HOLD : EXPORT_HOLD)) {
      if (i === N - 1) { outroAt = ts; requestAnimationFrame(step); return; }
      i += 1; start = ts; settledE = false; sec = -1;
    }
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
          ["Rushing", rows(v => g(v, "car") > 0, "rush_yds", v => `${g(v, "car")} car, ${g(v, "rush_yds")} yds${td(g(v, "rush_td"))}`, 3)],
          ["Receiving", rows(v => g(v, "rec") > 0, "rec_yds", v => `${g(v, "rec")} rec, ${g(v, "rec_yds")} yds${td(g(v, "rec_td"))}`, 4)],
          ["Kicking", [["FG", `${k.fg}/${k.fga}${k.fg ? ` · long ${k.long}` : ""}`], ["XP", `${k.xp}/${k.xpa}`]]]];
}
function outroBox(c, el){                        // screen 2: full box score
  const fin = P[N - 1], rel = el - OUTRO_S1;
  ttl(c, "Box score", LW / 2, 62, 34, "#E9EEF5");
  for (const [side, x0] of [["away", 110], ["home", 850]]) {
    const w = 640; let y = 130;
    c.font = `700 30px ${INTER}`; c.fillStyle = "#E9EEF5"; c.textAlign = "left"; c.textBaseline = "middle"; c.fillText(nick[side], x0, y);
    c.font = `700 56px ${TEKO}`; c.fillStyle = accent[side]; c.textAlign = "right"; c.fillText(String(fin[`${side}_score`]), x0 + w, y + 4);
    c.fillStyle = alpha(col[side][0], 0.9); c.fillRect(x0, y + 30, w, 3); y += 70;
    let row = 0;
    for (const [title, rows] of finalRows(side)) {
      const a = clamp01((rel - 0.15 - row * 0.06) / 0.35); row += 1;
      c.globalAlpha = a; c.font = `700 14px ${INTER}`; track(c, 3); c.fillStyle = accent[side]; c.textAlign = "left";
      c.fillText(title.toUpperCase(), x0, y); track(c, 0); y += 30;
      for (const [name, stat] of (rows.length ? rows : [["—", ""]])) {
        const ar = clamp01((rel - 0.2 - row * 0.06) / 0.35); row += 1; c.globalAlpha = ar;
        c.font = `600 21px ${INTER}`; c.fillStyle = "#E9EEF5"; c.textAlign = "left"; c.fillText(name, x0, y);
        c.fillStyle = "#C9D1DC"; c.textAlign = "right"; c.fillText(stat, x0 + w, y); y += 31;
      }
      y += 14; c.globalAlpha = 1;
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
function drawOutro(c, el){
  outroBg(c);
  const s1 = screenAlpha(el, 0, OUTRO_S1), s2 = screenAlpha(el, OUTRO_S1, OUTRO_S2), s3 = SUM ? screenAlpha(el, OUTRO_S2, OUTRO_DUR) : 0;
  if (s1 > 0) { c.save(); c.globalAlpha = s1; outroFinal(c, el); c.restore(); }
  if (s2 > 0) { c.save(); c.globalAlpha = s2; outroBox(c, el); c.restore(); }
  if (s3 > 0) { c.save(); c.globalAlpha = s3; outroSims(c, el); c.restore(); }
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
  $("outrowrap").classList.add("on");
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

// What-If badge: players this game is simulated without (live overlay + every exported frame)
const EXCL = D.excluded || [], WI_TEXT = EXCL.length ? `⚠️ Simulación What-If · Sin: ${EXCL.join(", ")}` : "";
if (EXCL.length) { $("wibadge").textContent = WI_TEXT; $("wibadge").classList.add("on"); }
function drawWIBadgeC(c, x, y){
  if (!EXCL.length) return;
  c.font = `600 15px ${INTER}`; const w = c.measureText(WI_TEXT).width + 28;
  rr(c, x, y, w, 30, 15); c.fillStyle = "rgba(60,40,6,0.85)"; c.fill();
  c.strokeStyle = "rgba(255,176,32,0.55)"; c.lineWidth = 1; c.stroke();
  c.fillStyle = "#FFD27A"; c.textAlign = "left"; c.textBaseline = "middle"; c.fillText(WI_TEXT, x + 14, y + 15);
}
// a resize only redraws the current frame (the animation loops redraw on their own while running)
window.addEventListener("resize", () => { resize(); if (!N) drawField(null); else if (!playing && !rec) frame(P[cur], lastT); });
resize();
loadLogos();                                              // preload now, long before the first play or a recording
if (N) show(0, 0); else { $("desc").textContent = "Sin jugadas simuladas."; drawField(null); }
// web fonts arrive after the first paint: redraw the canvas once they are ready
if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { if (N && !playing && !rec) frame(P[cur], lastT); });
</script></body></html>
"""
