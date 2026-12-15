"""Plotly charts, tables and small UI pieces for the dashboard (dark theme).

Colors: the validated categorical dark-mode steps (fixed order, never cycled), with green/red
reserved for profit/loss and best/off-market status, which always carry a text label too.
"""

from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SURFACE = "#161B22"
PAPER = "#0E1117"
TEXT = "#E6EDF3"
TEXT_2 = "#8B949E"
GRID = "#21262D"
CARD_BORDER = "rgba(255,255,255,0.08)"
EMERALD, AMBER = "#00D47E", "#FFB020"
SERIES = ["#58A6FF", "#FF7B72", "#00D47E", "#FFB020", "#F778BA", "#39C5CF", "#D2A8FF", "#E3B341"]
GOOD, BAD, WARN = EMERALD, "#FF5C5C", AMBER
FONT = "Inter, Segoe UI, system-ui, sans-serif"

CSS = f"""
<style>
/* clear Streamlit's fixed header so it never clips the tabs (mobile + desktop) */
.block-container {{ padding-top: 3rem !important; padding-bottom: 2rem;
                    padding-left: clamp(0.75rem, 3vw, 3rem); padding-right: clamp(0.75rem, 3vw, 3rem); }}
/* KPI cards: terminal-style tiles */
[data-testid="stMetric"] {{ background: {SURFACE}; border: 1px solid {CARD_BORDER}; border-radius: 12px;
                            padding: 0.7rem 0.95rem; height: 100%; }}
[data-testid="stMetricLabel"] p {{ color: {TEXT_2}; font-size: 0.74rem; font-weight: 500;
                                   letter-spacing: 0.05em; text-transform: uppercase; }}
[data-testid="stMetricValue"] {{ font-variant-numeric: tabular-nums; letter-spacing: -0.01em; }}
/* bordered containers (screener cards, sections) share the card look */
[data-testid="stVerticalBlockBorderWrapper"] {{ border-color: {CARD_BORDER} !important; border-radius: 14px; }}
.stButton button[kind="primary"], .stButton button[kind="primary"] p {{ color: {PAPER}; font-weight: 600; }}
.stTabs [data-baseweb="tab"] p {{ font-weight: 600; }}
.small-note {{ color: {TEXT_2}; font-size: 0.85rem; }}
.pill {{ display:inline-block; padding: 1px 8px; border-radius: 10px; font-size: 0.78rem;
        border: 1px solid {CARD_BORDER}; color: {TEXT_2}; margin-right: 4px; }}
/* context pills under the Game / Player selectors */
.st-key-match_context [data-testid="stMarkdownContainer"] span {{ padding: 0.28rem 0.75rem; border-radius: 999px;
    border: 1px solid {CARD_BORDER}; font-size: 0.8rem; }}
/* market pills (Stat) */
.st-key-exp_stat_pills button {{ border-radius: 999px; }}
@media (max-width: 640px) {{
  [data-testid="stMetric"] {{ padding: 0.55rem 0.7rem; }}
  [data-testid="stMetricValue"] {{ font-size: 1.25rem; }}
}}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def series_color(i: int) -> str:
    return SERIES[i % len(SERIES)] if i < len(SERIES) else TEXT_2  # > 8 series fold to neutral


def base_layout(fig: go.Figure, title: str | None = None, height: int = 420, **kw) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=PAPER, plot_bgcolor=SURFACE, height=height,
        font=dict(family=FONT, color=TEXT, size=13), title=dict(text=title, x=0, font=dict(size=15)) if title else None,
        margin=dict(l=56, r=24, t=48 if title else 16, b=48), hoverlabel=dict(bgcolor="#21262D", font_color=TEXT),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"), **kw)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return fig


def fmt_american(v) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)) or pd.isna(v):
        return "—"
    v = int(round(float(v)))
    return f"+{v}" if v > 0 else str(v)


def kpi_row(items: Sequence[tuple[str, str, str | None]]) -> None:
    cols = st.columns(len(items))
    for col, (label, value, help_) in zip(cols, items):
        col.metric(label, value, help=help_)


# ======================================================================================
# Weather badge
# ======================================================================================
HIGH_WIND_MPH = 15.0


def weather_label(weather: dict | None) -> tuple[str, str, bool]:
    """(text, badge color, high-wind alert) for a ``weather_client`` dict (None = not fetched)."""
    if weather is None:
        return "🌤️ Outdoor: forecast not loaded — click Re-run Match Simulations", "gray", False
    if weather.get("is_dome"):
        return "🏟️ Dome (Controlled)", "blue", False
    if weather.get("available") is False:
        return f"☁️ {weather.get('summary', 'No forecast')} · no weather adjustment", "gray", False
    wind = float(weather.get("wind_mph") or 0.0)
    temp = weather.get("temp_f")
    text = (f"🌬️ Outdoor: {temp:.0f}°F | Wind: {wind:.0f} mph | Precip: {int(weather.get('precip_prob') or 0)}%"
            if temp is not None else f"🌬️ {weather.get('summary', '')}")
    high = wind > HIGH_WIND_MPH
    return (text + " · high wind" if high else text), ("red" if high else "green"), high


def weather_badge(weather: dict | None, where=None) -> None:
    """Compact forecast badge; wind above 15 mph is flagged red with a warning icon."""
    where = where or st
    text, color, high = weather_label(weather)
    where.badge(text, icon=":material/warning:" if high else None, color=color)


# ======================================================================================
# Match context pills (Clima / Estadio · Total & Spread · Lesiones / QB · Snap / Usage)
# ======================================================================================
SKILL_POSITIONS = ("QB", "RB", "WR", "TE", "FB")
Pill = tuple[str, str, str]          # (text, material icon, badge color)


def _num(v) -> float | None:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def total_spread_pill(sim, game: dict | None = None) -> Pill | None:
    """Market total & spread (schedule lines, home-margin convention) with the model's pace as tooltip
    material; falls back to the model's projected points when the market lines are missing."""
    game = game or {}
    inputs = (getattr(sim, "inputs", {}) or {}) if sim is not None else {}
    total = _num(game.get("total_line"))
    if total is None:
        totals = [_num(p.market_total) for p in inputs.values() if _num(p.market_total) is not None]
        total = totals[0] if totals else None
    spread, home, away = _num(game.get("spread_line")), game.get("home_team"), game.get("away_team")
    parts = []
    if total is not None:
        parts.append(f"Total {total:g}")
    elif inputs:
        parts.append(f"Total modelo {sum(p.pred_points for p in inputs.values()):.1f}")
    if spread is not None and home and away:
        parts.append("Pick'em" if spread == 0 else f"{home if spread > 0 else away} -{abs(spread):g}")
    elif len(inputs) == 2:
        (t1, p1), (t2, p2) = sorted(inputs.items(), key=lambda kv: -kv[1].pred_points)
        parts.append(f"{t1} -{p1.pred_points - p2.pred_points:.1f} (modelo)")
    if not parts:
        return None
    if inputs:
        parts.append("Pace " + "/".join(f"{p.pred_plays:.0f}" for _, p in sorted(inputs.items())))
    return " · ".join(parts), ":material/scoreboard:", "blue"


def injuries_pill(sim) -> Pill | None:
    """Starting QB per team (flagged when a manual QB / efficiency override applies) and players out."""
    if sim is None:
        return None
    players = sim.players
    parts, flagged = [], False
    for team in sorted(players["team"].dropna().unique()):
        p = players[players["team"] == team]
        out = p[p["is_out"].astype(bool) & p["position"].isin(SKILL_POSITIONS)] if "is_out" in p else p.iloc[0:0]
        qb = p[p["is_starting_qb"].astype(bool)]["player_name"] if "is_starting_qb" in p else pd.Series(dtype=str)
        adj = sim.adjustments.get(team, {}) or {}
        qb_txt = f"QB {qb.iloc[0]}" if len(qb) else "QB ?"
        # the simulator always records ``starting_qb``; only a QB change or a backup-QB factor is an adjustment
        qb_changed = adj.get("starting_qb") in (adj.get("changed_players") or [])
        if qb_changed or abs(float(adj.get("qb_efficiency", 1.0)) - 1) > 1e-9:
            qb_txt += " (ajuste)"
            flagged = True
        parts.append(f"{team}: {qb_txt} · {len(out)} baja{'s' if len(out) != 1 else ''}")
        flagged = flagged or len(out) > 0
    return (" | ".join(parts) or "Sin datos de plantel", ":material/personal_injury:",
            "orange" if flagged else "green")


def usage_pill(snap: float, target: float, carry: float, overridden: bool = False) -> Pill:
    """Effective snap / target / carry share fed to the simulator (after any slider override)."""
    text = f"Snap {snap:.0%} · Tgt {target:.0%} · Car {carry:.0%}" + (" (override)" if overridden else "")
    return text, ":material/directions_run:", "orange" if overridden else "green"


def match_context(sim, weather: dict | None, game: dict | None = None) -> list[Pill]:
    """Game-level pills, in order: Clima / Estadio, Total & Spread, Lesiones / QB.

    Read-only view of what the simulator already applied (weather dict, players flagged out,
    starting QB and overrides) plus the schedule's market lines."""
    w_text, w_color, high = weather_label(weather)
    pills: list[Pill] = [(w_text, ":material/warning:" if high else ":material/stadium:", w_color)]
    pills += [p for p in (total_spread_pill(sim, game), injuries_pill(sim)) if p is not None]
    return pills


def context_pills(pills: Sequence[Pill], where=None) -> None:
    where = where or st
    for text, icon, color in pills:
        where.badge(text, icon=icon, color=color)


def match_context_strip(sim, weather: dict | None, game: dict | None = None):
    """Horizontal pill row (wraps on a phone). Returns the row so later pills can be appended."""
    row = st.container(horizontal=True, gap="small", key="match_context")
    context_pills(match_context(sim, weather, game), row)
    return row


# ======================================================================================
# Live injuries
# ======================================================================================
def live_injury_badge(fetched_at: str | None, n_out: int, sources: Sequence[str], errors: Sequence[str],
                      where=None) -> None:
    """Compact badge: last live injury refresh (UTC) and how many slate players it ruled out."""
    where = where or st
    if not fetched_at:
        why = "disabled" if any("disabled" in e for e in errors) else "unavailable"
        where.badge(f"Live injuries {why} — using the nflverse report", icon=":material/healing:", color="gray")
        return
    src = " + ".join(sources) or "—"
    where.badge(f"Injuries {fetched_at[11:16]} UTC · {src} · {n_out} auto-out", icon=":material/healing:",
                color="orange" if n_out else "green")
    if errors:
        where.caption(f"Partial refresh ({', '.join(errors)}).")


def auto_out_summary(by_game: dict[str, list[str]], fetched_at: str | None) -> None:
    """Badge + per-game list of players excluded automatically from the live feeds."""
    n = sum(len(v) for v in by_game.values())
    when = f"{fetched_at[11:16]} UTC" if fetched_at else "sin actualizar"
    st.badge(f"Lesiones en vivo: {when} · {n} bajas automáticas", icon=":material/healing:",
             color="orange" if n else "gray")
    if by_game:
        with st.expander(f"Bajas automáticas por partido ({len(by_game)} partidos)"):
            for game, names in by_game.items():
                st.markdown(f"**{game}:** " + ", ".join(names))


# ======================================================================================
# Auto-Screener
# ======================================================================================
SCREENER_COLUMN_CONFIG = {
    "Línea": st.column_config.NumberColumn(format="%.1f"),
    "Edge %": st.column_config.ProgressColumn(format="%.1f", min_value=0.0, max_value=15.0,
                                              help="Probabilidad del modelo menos probabilidad justa sin vig (pp)"),
    "Momio Mínimo Aceptable en Draftea": st.column_config.TextColumn(
        help="Peor momio americano que aún deja ≥ 3% de edge frente a la probabilidad del modelo"),
    "Alerta": st.column_config.TextColumn(
        help="Mercado líquido (≥ 7 libros) donde el modelo sigue > 12 pp sobre el mercado aun tras el "
             "encogimiento bayesiano: revisa contexto (lesiones, clima, rol) antes de apostar"),
    "Libros": st.column_config.NumberColumn(format="%d"),
}


def screener_cards(top: pd.DataFrame, raw: pd.DataFrame | None = None, on_log=None) -> None:
    """Up to three highlighted plays side by side, each with a taken-price input and "Log Pick"."""
    if top.empty:
        return
    cols = st.columns(len(top))
    for i, (col, (_, r)) in enumerate(zip(cols, top.iterrows())):
        with col.container(border=True, height="stretch"):
            st.caption(r["Partido & Hora"])
            st.markdown(f"**{r['Jugada']}**")
            e, m = st.columns(2)
            e.metric("Edge %", f"{r['Edge %']:+.1f}%", "+EV" if r["Edge %"] > 0 else "-EV")
            m.metric("Mínimo Aceptable en Draftea", str(r["Momio Mínimo Aceptable en Draftea"]))
            st.markdown(f"Modelo: {r['Prob. Modelo (Fair)']}  \nCirca: {r['Línea & Momio Circa']}")
            st.caption(r["Señal Circa"] or "")
            if r.get("Alerta"):
                st.warning(r["Alerta"])
            if raw is None or on_log is None or i >= len(raw):
                continue
            row = raw.iloc[i]
            key = "take_" + hashlib.md5(str(row["selection_key"]).encode("utf-8")).hexdigest()[:12]
            default = row.get("best_american")
            st.number_input("Momio tomado", value=int(default) if pd.notna(default) else -110, step=5, key=key)
            st.button("📝 Log Pick", key=f"log_{key}", width="stretch", on_click=on_log,
                      args=(_json_row(row), key))


def _json_row(row: pd.Series) -> dict:
    out = {}
    for k, v in row.items():
        if isinstance(v, (np.generic,)):
            v = v.item()
        out[k] = v
    return out


def screener_table(df: pd.DataFrame, key: str) -> list[int]:
    """Screener table with multi-row selection (feeds the parlay builder); returns selected positions."""
    event = st.dataframe(df, width="stretch", hide_index=True, column_config=SCREENER_COLUMN_CONFIG, key=key,
                         height=min(38 + 35 * max(len(df), 1), 420), alt="Jugadas aprobadas por el Auto-Screener",
                         on_select="rerun", selection_mode="multi-row")
    rows = list(getattr(getattr(event, "selection", None), "rows", []) or [])
    return [r for r in rows if r < len(df)]


def parlay_summary(res: dict, legs: Sequence[dict], indicators: Sequence) -> None:
    """KPIs of a priced parlay + correlation badge and pair table."""
    c = st.columns(4)
    c[0].metric("Prob. conjunta (sim)", f"{res['joint_prob']:.1%}",
                help=f"Independiente: {res['independent_prob']:.1%} · factor de correlación ×{res['lift']:.2f}")
    c[1].metric("Momio justo", fmt_american(res["fair_american"]))
    if "edge_pct" in res:
        c[2].metric("Edge neto del boleto", f"{res['edge_pct']:+.1f} pp",
                    help=f"Prob. conjunta − prob. implícita del momio ofrecido ({res['offered_implied']:.1%})")
        c[3].metric("EV del boleto", f"{res['ev_pct']:+.1f}%")
    color = {"⚠️": "red", "✅": "green"}.get(res["correlation_label"][:2], "gray")
    st.badge(res["correlation_label"], color=color)
    missing = [leg["label"] for leg, x in zip(legs, indicators) if x is None]
    if missing:
        st.caption("Sin simulación (tratadas como independientes): " + ", ".join(missing))
    if res["pairs"]:
        pairs = pd.DataFrame(res["pairs"]).rename(columns={"leg_a": "Pata A", "leg_b": "Pata B", "corr": "Correlación"})
        pairs["Alerta"] = np.where(pairs["Correlación"] < -0.05, "⚠️ negativa",
                                   np.where(pairs["Correlación"] > 0.05, "✅ positiva", "—"))
        st.dataframe(pairs.drop(columns="game_id"), hide_index=True, width="stretch",
                     alt="Correlación simulada entre patas del mismo partido",
                     column_config={"Correlación": st.column_config.NumberColumn(format="%+.2f")})
        if (pairs["Correlación"] < -0.05).any():
            st.warning("Hay patas del mismo partido que tienden a excluirse (p. ej. favorito cubre + su RB1 Under "
                       "yardas): la probabilidad real del boleto es menor que el producto de las patas.")


JOURNAL_COLUMN_CONFIG = {
    "hit_rate": st.column_config.NumberColumn("Acierto", format="percent"),
    "roi_pct": st.column_config.NumberColumn("ROI %", format="%+.1f"),
    "avg_clv_pct": st.column_config.NumberColumn("CLV prom. %", format="%+.2f"),
    "beat_close_pct": st.column_config.NumberColumn("Le gana al cierre %", format="%.0f"),
    "taken_american": st.column_config.NumberColumn("Momio tomado", format="%+d"),
    "close_american": st.column_config.NumberColumn("Circa (último)", format="%+d"),
    "clv_pct": st.column_config.NumberColumn("CLV %", format="%+.2f"),
    "model_prob": st.column_config.NumberColumn("Prob. modelo", format="percent"),
    "close_fair_prob": st.column_config.NumberColumn("Circa sin vig", format="percent"),
}


def journal_tables(summary: pd.DataFrame, report: pd.DataFrame) -> None:
    st.dataframe(summary, hide_index=True, width="stretch", column_config=JOURNAL_COLUMN_CONFIG,
                 alt="CLV y tasa de acierto por mercado")
    cols = ["logged_at_utc", "game", "selection", "market_key", "outcome_name", "line", "book", "taken_american",
            "model_prob", "close_line", "close_american", "close_fair_prob", "close_status", "clv_pct", "outcome",
            "profit"]
    with st.expander(f"Picks registrados ({len(report)})"):
        st.dataframe(report.sort_values("logged_at_utc", ascending=False)[cols], hide_index=True, width="stretch",
                     column_config=JOURNAL_COLUMN_CONFIG, alt="Detalle de picks registrados")


# ======================================================================================
# Scanner
# ======================================================================================
SCANNER_COLUMN_CONFIG = {
    "Line": st.column_config.NumberColumn(format="%.1f"),
    "Best Odds": st.column_config.NumberColumn(format="%+d"),
    "Sharp No-Vig Fair": st.column_config.NumberColumn(format="%+d", help="Devigged fair odds (sharp book first, else consensus)"),
    "Model Fair": st.column_config.NumberColumn(format="%+d", help="Fair odds implied by the 10k-trial simulation / TD model"),
    "Edge %": st.column_config.ProgressColumn(format="%.1f", min_value=0.0, max_value=15.0,
                                              help="Model probability minus devigged fair probability (pp)"),
    "EV %": st.column_config.NumberColumn(format="%.1f"),
    "Kelly Stake $": st.column_config.NumberColumn(format="$%.0f"),
    "Hist. Games": st.column_config.NumberColumn(format="%d", help="Prior games with >20% snap share (player props). "
                                                 "Below 3, usage is blended with a positional role prior."),
    "Books": st.column_config.NumberColumn(format="%d"),
}


def edge_table(df: pd.DataFrame, key: str) -> None:
    st.dataframe(df, width="stretch", hide_index=True, column_config=SCANNER_COLUMN_CONFIG, key=key,
                 height=min(38 + 35 * max(len(df), 1), 640))


# ======================================================================================
# Player sim histogram
# ======================================================================================
# Horizontal legend centred under the plot + roomy margins, so on a narrow (portrait phone)
# screen the legend never overlaps the title or the "mean" annotation.
PLAYER_SIM_LEGEND = dict(
    legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, bgcolor="rgba(0,0,0,0)"),
    margin=dict(l=56, r=24, t=60, b=90))


BOOK_COLORS = ["#58A6FF", "#FFB020", "#D2A8FF", "#FF7B72", "#39C5CF", "#F778BA", "#E3B341"]  # never emerald
BAND_FILL = "rgba(255,255,255,0.06)"


def sim_histogram(x: np.ndarray, lines: pd.DataFrame, stat_label: str, player: str,
                  highlight_line: float | None = None) -> go.Figure:
    """Monte Carlo distribution: emerald bars on a transparent background, a shaded 10th–90th pct band,
    dotted Median / Mean markers with staggered labels (paper y = 1.08 / 1.02 / 0.95, never overlapping)
    and one vertical line per (book, line)."""
    x = np.asarray(x, float)
    discrete = np.allclose(x, np.round(x)) and (x.max() - x.min()) <= 60
    fig = go.Figure()
    p10, p90 = (float(v) for v in np.percentile(x, [10, 90]))
    fig.add_vrect(x0=p10, x1=p90, fillcolor=BAND_FILL, line_width=0, layer="below")
    if discrete:
        vals, counts = np.unique(x, return_counts=True)
        fig.add_bar(x=vals, y=counts / len(x), marker=dict(color=EMERALD, line=dict(width=0)), opacity=0.9,
                    name="Simulated", hovertemplate=f"{stat_label} = %{{x:.0f}}<br>P = %{{y:.1%}}<extra></extra>")
    else:
        lo, hi = np.percentile(x, [0.2, 99.8])
        fig.add_histogram(x=np.clip(x, lo, hi), histnorm="probability", nbinsx=60, name="Simulated",
                          marker=dict(color=EMERALD, line=dict(width=0)), opacity=0.9,
                          hovertemplate=f"{stat_label} %{{x}}<br>P = %{{y:.1%}}<extra></extra>")
    mean, median = float(x.mean()), float(np.median(x))
    for val, color in ((median, TEXT), (mean, TEXT_2)):
        fig.add_vline(x=val, line=dict(color=color, width=1.5, dash="dot"))
    note = dict(xref="x", yref="paper", showarrow=False, bgcolor="rgba(14,17,23,0.85)", borderpad=2)
    fig.add_annotation(x=median, y=1.08, text=f"Median {median:.1f}", font=dict(size=12, color=TEXT), **note)
    fig.add_annotation(x=mean, y=1.02, text=f"Mean {mean:.1f}", font=dict(size=12, color=TEXT_2), **note)
    fig.add_annotation(x=p90, y=0.95, xanchor="right", text=f"10th–90th pct: {p10:.0f}–{p90:.0f}",
                       font=dict(size=11, color=TEXT_2), **note)
    if lines is not None and not lines.empty:
        books = list(dict.fromkeys(lines["bookmaker_key"]))
        color = lambda b: BOOK_COLORS[books.index(b) % len(BOOK_COLORS)]  # noqa: E731
        for _, r in lines.iterrows():
            dash = "dash" if r["is_alternate"] else "solid"
            width = 3 if highlight_line is not None and float(r["line"]) == float(highlight_line) else 2
            fig.add_vline(x=float(r["line"]), line=dict(color=color(r["bookmaker_key"]), width=width, dash=dash),
                          opacity=0.9)
        # legend entries (one per book) via invisible traces so identity is never color alone
        for b in books:
            fig.add_scatter(x=[None], y=[None], mode="lines", name=b, line=dict(color=color(b), width=2))
        fig.add_scatter(x=[None], y=[None], mode="lines", name="alternate line", line=dict(color=TEXT_2, dash="dash"))
        # hover markers carrying the prices at each line
        agg = lines.groupby("line").apply(lambda g: "<br>".join(
            f"{b}: O {fmt_american(o)} / U {fmt_american(u)}" for b, o, u in zip(g["bookmaker_key"], g["Over"], g["Under"])),
            include_groups=False)
        fig.add_scatter(x=agg.index, y=[0] * len(agg), mode="markers", marker=dict(size=12, color="rgba(0,0,0,0)"),
                        hovertext=agg.values, hovertemplate="line %{x}<br>%{hovertext}<extra></extra>", showlegend=False)
    base_layout(fig, None, height=440, bargap=0.08)
    fig.update_layout(**PLAYER_SIM_LEGEND)
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=48, r=16, t=56, b=90),
                      meta=dict(player=player, stat=stat_label, trials=len(x)))
    fig.update_xaxes(title=stat_label, showgrid=False, zeroline=False, showline=True, linecolor=GRID, ticks="outside")
    fig.update_yaxes(title="Probability", tickformat=".0%", gridcolor="rgba(255,255,255,0.04)", zeroline=False)
    return fig


# ======================================================================================
# Line shopper
# ======================================================================================
def line_shop_styler(price: pd.DataFrame, flags: pd.DataFrame):
    def cell_style(flag: str) -> str:
        if not isinstance(flag, str) or not flag:
            return ""
        if flag == "fair":
            return f"color: {TEXT_2}; font-style: italic;"
        styles = []
        if "best" in flag:
            styles.append(f"background-color: rgba(0,212,126,0.22); font-weight: 600;")
        if "off" in flag:
            styles.append(f"outline: 2px solid {BAD}; outline-offset: -2px;")
        if "stale" in flag:
            styles.append(f"background-color: rgba(255,176,32,0.26);")
        return " ".join(styles)

    styled = price.style.format(fmt_american).apply(lambda _: flags.map(cell_style), axis=None)
    return styled


def flag_legend() -> None:
    st.markdown(
        f"<span class='pill' style='background:rgba(0,212,126,0.22)'>best price</span>"
        f"<span class='pill' style='outline:2px solid {BAD}'>off-market (no-vig ≥ threshold from fair)</span>"
        f"<span class='pill' style='background:rgba(255,176,32,0.26)'>stale (updated ≥ N min before freshest book)</span>",
        unsafe_allow_html=True)


def off_market_fig(detail: pd.DataFrame, threshold: float) -> go.Figure:
    d = detail.dropna(subset=["off_pp"])
    fig = go.Figure()
    books = list(dict.fromkeys(d["bookmaker_key"]))
    for i, b in enumerate(books):
        g = d[d["bookmaker_key"] == b]
        fig.add_scatter(x=g["off_pp"], y=g["label"], mode="markers", name=b,
                        marker=dict(size=10, color=series_color(i), line=dict(color=SURFACE, width=2)),
                        customdata=np.stack([g["price_american"], g["lag_min"]], axis=1),
                        hovertemplate=f"{b}<br>%{{y}}<br>no-vig − fair: %{{x:+.2f}} pp"
                                      "<br>price %{customdata[0]:+.0f}<br>updated %{customdata[1]:.0f} min before freshest"
                                      "<extra></extra>")
    for t in (-threshold, threshold):
        fig.add_vline(x=t, line=dict(color=BAD, width=1, dash="dot"))
    fig.add_vline(x=0, line=dict(color=TEXT_2, width=1))
    base_layout(fig, "Book no-vig probability vs fair (pp)", height=max(260, 34 * d["label"].nunique() + 120))
    fig.update_xaxes(title="percentage points (book − fair)")
    return fig


# ======================================================================================
# Backtest
# ======================================================================================
def equity_curve_fig(curve: pd.DataFrame, bankroll: float) -> go.Figure:
    fig = go.Figure()
    series = ["All markets"] + sorted(s for s in curve["series"].unique() if s != "All markets")
    for i, s in enumerate(series):
        g = curve[curve["series"] == s]
        fig.add_scatter(x=g["game_date"], y=g["bankroll"], mode="lines", name=s,
                        line=dict(color=series_color(i), width=3 if i == 0 else 2),
                        customdata=g["n_bets"], hovertemplate=f"{s}<br>%{{x|%Y-%m-%d}}<br>$%{{y:,.0f}}"
                                                              "<br>%{customdata} bets<extra></extra>")
    fig.add_hline(y=bankroll, line=dict(color=TEXT_2, width=1, dash="dot"),
                  annotation=dict(text=f"start ${bankroll:,.0f}", font_color=TEXT_2))
    base_layout(fig, "Bankroll equity (fractional Kelly on a fixed starting bankroll)", height=440,
                hovermode="x unified")
    fig.update_yaxes(title="Bankroll $", tickprefix="$", tickformat=",.0f")
    return fig


def roi_bar_fig(roi: pd.DataFrame) -> go.Figure:
    d = roi.sort_values("roi_pct")
    colors = [GOOD if v >= 0 else BAD for v in d["roi_pct"]]
    fig = go.Figure(go.Bar(
        x=d["roi_pct"], y=d["market_category"], orientation="h", marker=dict(color=colors, cornerradius=4),
        text=[f"{v:+.1f}%  ({n} bets)" for v, n in zip(d["roi_pct"], d["n_bets"])], textposition="outside",
        textfont=dict(color=TEXT), customdata=np.stack([d["flat_roi_pct"], d["hit_rate"]], axis=1),
        hovertemplate="%{y}<br>Kelly ROI %{x:+.2f}%<br>flat ROI %{customdata[0]:+.2f}%"
                      "<br>hit rate %{customdata[1]:.1%}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=TEXT_2, width=1))
    span = max(5.0, float(d["roi_pct"].abs().max()) * 1.5) if len(d) else 5.0
    base_layout(fig, "ROI by market (Kelly-staked)", height=max(260, 48 * len(d) + 100))
    fig.update_xaxes(title="ROI %", range=[-span, span], ticksuffix="%")
    return fig


def calibration_fig(cal: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect", line=dict(color=TEXT_2, dash="dot", width=1))
    for i, (src, g) in enumerate(cal.groupby("source", sort=False)):
        fig.add_scatter(x=g["mean_pred"], y=g["observed"], mode="lines+markers", name=src,
                        line=dict(color=series_color(i), width=2),
                        marker=dict(size=np.clip(np.sqrt(g["n"]) / 2, 8, 22), color=series_color(i),
                                    line=dict(color=SURFACE, width=2)),
                        customdata=g["n"], hovertemplate=f"{src}<br>predicted %{{x:.1%}}<br>observed %{{y:.1%}}"
                                                         "<br>n = %{customdata:,}<extra></extra>")
    base_layout(fig, "Calibration (reliability) curve", height=440)
    fig.update_xaxes(title="Predicted probability", range=[0, 1], tickformat=".0%")
    fig.update_yaxes(title="Observed win rate", range=[0, 1], tickformat=".0%")
    return fig


def clv_hist_fig(bets: pd.DataFrame) -> go.Figure:
    b = bets[bets["is_bet"].astype(bool) & bets["clv_pct"].notna()]
    fig = go.Figure(go.Histogram(x=b["clv_pct"], nbinsx=40, marker=dict(color=SERIES[0], line=dict(color=SURFACE, width=1)),
                                 hovertemplate="CLV %{x}%<br>%{y} bets<extra></extra>", name="CLV"))
    fig.add_vline(x=0, line=dict(color=TEXT_2, width=1))
    if len(b):
        m = float(b["clv_pct"].mean())
        fig.add_vline(x=m, line=dict(color=GOOD if m > 0 else BAD, width=2, dash="dash"),
                      annotation=dict(text=f"mean {m:+.2f}%", font_color=TEXT))
    base_layout(fig, "Closing line value of placed bets", height=360, showlegend=False)
    fig.update_xaxes(title="CLV % (EV of bet price at devigged close)", ticksuffix="%")
    fig.update_yaxes(title="Bets")
    return fig


def empty_fig(message: str, height: int = 300) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(color=TEXT_2, size=14), x=0.5, y=0.5,
                       xref="paper", yref="paper")
    base_layout(fig, height=height)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig
