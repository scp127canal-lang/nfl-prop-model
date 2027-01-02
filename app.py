"""NFL all-markets & player-prop +EV dashboard.

Run:  streamlit run app.py

Rerun safety (CLAUDE.md rule 2): Streamlit re-executes this file on every interaction. The only
live Odds API path is the ``on_click`` callback of the sidebar "Pull Live Odds" button; every
DuckDB read and simulation goes through ``st.cache_data`` / ``st.cache_resource`` in
``src.app.state``. Importing this module renders nothing (``main()`` runs under Streamlit only).
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import streamlit as st

from src.app import components as ui
from src.app import snap_replay_component as snap_ui
from src.app import social_studio as social
from src.app import state
from src.evaluation import devig as dv
from src.ingestion import odds_client as oc
from src.models import ev_calculator as evc
from src.models import parlay as pl

REGIONS = ["us", "us2", "eu", "uk", "au"]
CATEGORY_ORDER = ["moneyline", "spread", "total", "team_total", "player_passing", "player_rushing",
                  "player_receiving", "player_anytime_td", "player_first_td", "player_other"]


# ======================================================================================
# Sidebar
# ======================================================================================
def sidebar(version: str) -> state.Settings:
    sb = st.sidebar
    sb.title("🏈 NFL +EV Model")
    sb.caption(f"DB: `{state.db_path().name}`")

    sb.subheader("Bankroll & sizing")
    sb.number_input("Bankroll $", min_value=0.0, step=500.0, key="bankroll", format="%.0f")
    sb.slider("Kelly fraction", 0.05, 1.0, step=0.05, key="kelly",
              help="Fraction of full Kelly. 0.25 = quarter Kelly (default). Stakes are capped at 5% of bankroll.")
    sb.slider("Min edge %", 0.0, 15.0, step=0.5, key="min_edge_pct",
              help="Model probability minus devigged fair probability, in percentage points.")

    sb.subheader("Fair-price reference")
    books = state.cached_bookmakers(version)
    options = [state.SHARP_AUTO] + list(dict.fromkeys(list(dv.SHARP_BOOKS) + books))
    if st.session_state["sharp_book"] not in options:
        st.session_state["sharp_book"] = state.SHARP_AUTO
    sb.selectbox("Sharp reference book", options, key="sharp_book",
                 format_func=lambda b: "Auto (Pinnacle → Circa → Bookmaker)" if b == state.SHARP_AUTO else b,
                 help="Book used for no-vig fair odds when it quotes the full market; otherwise the "
                      "remaining sharp books, then a consensus of devigged books.")
    sb.radio("Devig method", ["shin", "multiplicative"], key="devig_method", horizontal=True)

    depth_panel(version)
    live_odds_panel(version)
    return state.settings_from_session()


# ======================================================================================
# Injury & depth chart overrides (global: scanner + player sim)
# ======================================================================================
RERUN_LABEL = "🔄 Re-run Match Simulations"
AUTO_QB = "auto"


def _store_qb_pick(team: str) -> None:
    staged = dict(st.session_state.get("qb_staged", {}))
    pick = st.session_state.get(f"qb_pick_{team}", AUTO_QB)
    if pick == AUTO_QB:
        staged.pop(team, None)
    else:
        staged[team] = pick
    st.session_state["qb_staged"] = staged


def _clear_qb_picks() -> None:
    st.session_state["qb_staged"] = {}
    for k in [k for k in st.session_state if str(k).startswith("qb_pick_")]:
        st.session_state[k] = AUTO_QB


def depth_panel(version: str) -> None:
    """Inactive list + starting-QB replacement. Changes are staged; the Re-run button applies
    them (and clears the simulation caches) for the +EV scanner and the player sim alike."""
    sb = st.sidebar
    sb.subheader("Injury & depth chart overrides")
    if not st.session_state.get("live_injuries_checked"):     # once per session; 15-min shared cache
        state.refresh_live_injuries()
    players = state.slate_players(version)
    ids = players["gsis_id"].tolist()
    default_out = players.loc[players["default_out"], "gsis_id"].tolist()
    if "depth_inactive" not in st.session_state:
        st.session_state["depth_inactive"] = default_out
    else:   # drop ids that left the slate (new DB version) so the widget value stays valid
        st.session_state["depth_inactive"] = [i for i in st.session_state["depth_inactive"] if i in set(ids)]
    labels = dict(zip(players["gsis_id"], players["label"]))
    sb.multiselect("Inactive / Out players", ids, key="depth_inactive", format_func=lambda i: labels.get(i, i),
                   placeholder="Nobody ruled out",
                   help="Preloaded with players listed Out, Doubtful or IR for this week's slate, plus live "
                        "Out / IR / Suspended / Inactive designations from ESPN & Sleeper. Their target, "
                        "carry and snap share go to 0 and their volume is redistributed to active teammates. "
                        "Missing WR1/WR2/TE1 also lowers the QB's yards per attempt (≈13.5% per 0.25 target "
                        "share). Remove a player to re-activate him.")

    qbs = players[players["position"] == "QB"]
    teams = sorted(qbs["team"].unique())
    if teams:
        team = sb.selectbox("Team (starting QB override)", teams, key="qb_team")
        options = [AUTO_QB] + qbs.loc[qbs["team"] == team, "gsis_id"].tolist()
        key = f"qb_pick_{team}"
        current = st.session_state.get("qb_staged", {}).get(team, AUTO_QB)
        if st.session_state.get(key) not in options:
            st.session_state[key] = current if current in options else AUTO_QB
        sb.selectbox("Starting QB / key replacement", options, key=key, on_change=_store_qb_pick, args=(team,),
                     format_func=lambda i: "Auto (depth chart, healthy QB)" if i == AUTO_QB else labels.get(i, i),
                     help="Pick who starts (e.g. a backup when QB1 is out). A QB who isn't the team's "
                          "established QB1 throws with the backup efficiency factor below.")
    sb.slider("Backup QB efficiency (× YPA / CPOE)", 0.75, 1.0, step=0.01, key="qb_eff",
              help="Multiplier on yards per attempt for a non-QB1 starter (catch rate × f^0.4, yards per "
                   "catch × f^0.6). 0.82–0.88 is typical; 1.0 = no penalty.")
    sb.slider("Replacement QB share of pass attempts", 0.5, 1.0, step=0.05, key="qb_att_share",
              help="Fraction of the team's passing credited to an overridden starting QB (e.g. 0.7 if a "
                   "split or an in-game change is expected).")
    staged_qbs = st.session_state.get("qb_staged", {})
    if staged_qbs:
        sb.caption("QB overrides: " + ", ".join(f"{t} → {labels.get(q, q)}" for t, q in sorted(staged_qbs.items())))
        sb.button("Clear QB overrides", key="qb_clear", on_click=_clear_qb_picks, width="stretch")

    staged = state.staged_depth_spec(players)
    if st.session_state.get("depth_applied") is None:      # first render: apply the injury report
        st.session_state["depth_applied"] = staged
    pending = staged != st.session_state["depth_applied"]
    if pending:
        sb.warning("Overrides changed — re-run the simulations to apply them.")
    rerun_button(key="rerun_sidebar", primary=pending)
    applied = st.session_state["depth_applied"]
    sb.caption(f"Applied: {len(applied['inactive'])} out, {len(applied['reactivate'])} re-activated, "
               f"{len(applied['starting_qbs'])} QB override(s).")
    ui.live_injury_badge(st.session_state.get("live_injuries_at"), int(players["auto_out"].sum()),
                         st.session_state.get("live_injury_sources") or [],
                         st.session_state.get("live_injury_errors") or [], where=sb)
    w = st.session_state.get("weather") or {}
    if st.session_state.get("weather_fetched_at"):
        windy = sum(1 for x in w.values() if float(x.get("wind_mph") or 0) > ui.HIGH_WIND_MPH)
        sb.caption(f"Weather (Open-Meteo) for {len(w)} games, {st.session_state['weather_fetched_at'][11:16]} UTC"
                   + (f" · :red[{windy} with wind > 15 mph]" if windy else ""))
    else:
        sb.caption("Weather: domes applied; outdoor forecasts load on Re-run (Open-Meteo, free).")


def rerun_button(key: str = "rerun", primary: bool = True, where=None) -> None:
    where = where or st.sidebar
    where.button(RERUN_LABEL, key=key, type="primary" if primary else "secondary", width="stretch",
                 on_click=state.rerun_simulations_callback,
                 help="Refresh live injuries (ESPN / Sleeper), apply the injury / depth overrides and the "
                      "sliders, clear the cached simulations and re-run every 10,000-trial Monte Carlo "
                      "(scanner probabilities and Edge % update too).")


def live_odds_panel(version: str) -> None:
    sb = st.sidebar
    sb.subheader("Live odds")
    quota = state.last_known_quota()
    remaining = quota.get("remaining")
    as_of = (quota.get("as_of") or "")[:16].replace("T", " ")
    sb.metric("API credits remaining", "unknown" if remaining is None else f"{remaining:,}",
              help="Last value reported by x-requests-remaining in a cached payload"
                   + (f" ({as_of} UTC)" if as_of else " — no live pull yet") + ". Reading it costs 0 credits.")

    groups = sb.multiselect("Markets", list(state.MARKET_GROUP_LABELS), default=["main", "team_totals", "player_props"],
                            format_func=state.MARKET_GROUP_LABELS.get, key="pull_groups")
    regions = sb.multiselect("Regions", REGIONS, default=["us"], key="pull_regions")
    max_events = int(sb.number_input("Max games", 1, 32, 16, key="pull_max_events",
                                     help="Soonest kickoffs first. The events list itself costs 0 credits."))
    cost = state.estimate_pull_cost(groups, regions or ["us"], max_events)
    n_markets = len(state.selected_markets(groups))
    sb.markdown(f"**Estimated cost: up to {cost:,} credits**  \n"
                f"<span class='small-note'>{max_events} games × {n_markets} markets × {len(regions or ['us'])} "
                f"region(s); markets a book doesn't offer aren't charged. Fresh cached snapshots (<15 min) are "
                f"reused at 0 cost.</span>", unsafe_allow_html=True)
    too_expensive = remaining is not None and cost > remaining
    if too_expensive:
        sb.error(f"Estimate exceeds remaining credits ({remaining:,}).")
    has_key = state.api_key_configured()
    if not has_key:
        sb.warning("ODDS_API_KEY is not set in .env or Streamlit secrets — live pulls disabled.")
    confirm = sb.checkbox(f"I approve spending up to {cost:,} credits", key="pull_confirm")
    sb.button("Pull Live Odds", type="primary", width="stretch",
              disabled=not (has_key and confirm and groups and regions and cost > 0 and not too_expensive),
              on_click=state.pull_live_odds_callback, kwargs=dict(groups=tuple(groups), regions=tuple(regions),
                                                                  max_events=max_events))
    n_cached = quota.get("n_files", 0)
    sb.button(f"Load cached odds (0 credits · {n_cached} files)", width="stretch", disabled=n_cached == 0,
              on_click=state.load_cached_odds_callback)

    if st.session_state.get("pull_error"):
        sb.error(f"Pull failed: {st.session_state['pull_error']}")
    if (lp := st.session_state.get("last_pull")):
        sb.success(f"{lp['at'][11:16]} UTC — {lp['events']} games, {lp['fetched']} fetched, "
                   f"{lp['from_cache']} from cache, {lp['rows']:,} rows, {lp['credits_spent']} credits spent"
                   + (f", {lp['remaining']:,} remaining" if lp.get("remaining") is not None else ""))


# ======================================================================================
# Tab 1: +EV scanner
# ======================================================================================
def scanner_tab(version: str, settings: state.Settings) -> None:
    c1, c2 = st.columns([3, 1])
    c1.subheader("+EV Market Scanner")
    include_started = c2.toggle("Include started games", value=False, key="scan_started")
    depth = state.applied_depth_spec()
    ui.auto_out_summary(state.auto_out_by_game(state.slate_players(version), depth),
                        st.session_state.get("live_injuries_at"))
    priced, diag = state.cached_price_markets(version, settings.sharp_priority(), settings.devig_method,
                                              settings.n_trials, settings.seed, include_started,
                                              state.depth_json(depth),
                                              state.weather_json(st.session_state.get("weather")))
    if priced.empty:
        st.info("No priced markets yet. `raw_odds` has no pre-kickoff snapshots for upcoming games — use "
                "**Load cached odds** (0 credits) or **Pull Live Odds** in the sidebar.")
        _scanner_diagnostics(diag)
        return
    ev = state.apply_bankroll(priced, settings)
    auto_screener(ev, version, settings)

    f1, f2, f3, f4 = st.columns([2, 2, 2, 1])
    cats = [c for c in CATEGORY_ORDER if c in set(ev["market_category"])]
    sel_cats = f1.multiselect("Market types", cats, default=cats, key="scan_cats")
    sel_games = f2.multiselect("Games", sorted(ev["game"].unique()), key="scan_games", placeholder="All games")
    sel_books = f3.multiselect("Best book", sorted(ev["best_book"].unique()), key="scan_books", placeholder="All books")
    with f4:
        positive_only = st.toggle("+EV only", value=True, key="scan_pos")
        alts = st.toggle("Alternates", value=True, key="scan_alts")
    g1, g2, g3, _ = st.columns([1, 1, 1, 1])
    max_edge = g1.number_input("Max edge %", min_value=0.5, max_value=100.0, value=state.DEFAULT_MAX_EDGE_PCT,
                               step=0.5, key="scan_max_edge",
                               help="Hide selections whose edge exceeds this cap: edges this large are usually "
                                    "model error (e.g. thin-history players), not a mispriced market.")
    min_games = int(g2.number_input("Min historical games played", min_value=0, max_value=50,
                                    value=state.DEFAULT_MIN_HIST_GAMES, step=1, key="scan_min_games",
                                    help="Player props only: games with >20% snap share before this game. "
                                         "Game markets and players you activated by hand (starting-QB "
                                         "override, re-activated) are unaffected."))
    min_books = int(g3.number_input("Min books", min_value=1, max_value=20, value=state.DEFAULT_MIN_BOOKS, step=1,
                                    key="scan_min_books", help="Hide selections quoted by fewer sportsbooks."))
    filtered = state.filter_evaluated(ev, positive_only, sel_cats, sel_games, sel_books, alts, max_edge, min_games,
                                      min_books)
    table = state.format_scanner(filtered)

    bets = filtered[filtered["is_bet"]]
    capped = int((ev["is_bet"] & (ev["edge_pct"] > max_edge)).sum())
    manual = ev["manual_depth"].fillna(False).astype(bool) if "manual_depth" in ev else False
    thin = int((ev["is_bet"] & ev["market_key"].str.startswith("player_")
                & (ev["hist_games"].fillna(0) < min_games) & ~manual).sum()) if min_games else 0
    few = int((ev["is_bet"] & (ev["n_books"].fillna(0) < min_books)).sum())
    if capped or thin or few:
        st.caption(f"Hidden by filters: {capped} bet(s) above the {max_edge:g}% edge cap, "
                   f"{thin} prop bet(s) on players with < {min_games} qualifying games, "
                   f"{few} bet(s) quoted by < {min_books} books.")
    ui.kpi_row([
        ("+EV bets", f"{len(bets):,}", f"{settings.min_edge_pct:.1f} ≤ edge ≤ {max_edge:g} pp and EV > 0"),
        ("Total Kelly stake", f"${bets['kelly_stake'].sum():,.0f}", f"{settings.kelly:.2f}× Kelly on ${settings.bankroll:,.0f}"),
        ("Avg edge", f"{bets['edge_pct'].mean():.1f} pp" if len(bets) else "—", None),
        ("Sharp-anchored", f"{(ev['fair_source'] != 'consensus').mean():.0%}", "Share of selections whose fair "
                                                                                 "price comes from a sharp book"),
        ("Selections priced", f"{len(ev):,}", None),
    ])
    ui.edge_table(table, key="scanner_table")
    st.download_button("⬇ Export CSV", table.to_csv(index=False).encode("utf-8"), file_name="ev_bets.csv",
                       mime="text/csv", disabled=table.empty)
    st.markdown("<span class='small-note'>Fair odds are always devigged (sharp book first, consensus fallback); "
                "one-sided markets (e.g. anytime TD “Yes” only) use an assumed 8% margin. Game-model points "
                "may move at most ±3 from the market. Props of players with < 3 qualifying games are blended "
                "toward the devigged market line. Inactive players' props are not priced.</span>",
                unsafe_allow_html=True)
    _scanner_diagnostics(diag)


def auto_screener(ev: pd.DataFrame, version: str, settings: state.Settings) -> None:
    """Top of the scanner: plays that pass every quantitative rule, ready to check in Draftea,
    with "Log Pick" on the top cards and the parlay builder on the rows selected in the table."""
    rules = evc.ScreenerRules()
    with st.container(border=True):
        st.markdown("#### 🎯 Auto-Screener: Jugadas aprobadas para revisar en Draftea")
        raw = evc.screen(ev, rules).reset_index(drop=True)
        picks = evc.format_screener(raw, rules)
        st.caption(f"Roster validado (sin suplentes ni inactivos) · Edge {rules.min_edge_pct:g}–{rules.max_edge_pct:g}% "
                   f"· ≥ {rules.min_hist_games} juegos históricos (props) · ≥ {rules.min_books} libros "
                   f"(≥ {rules.min_books_game_lines} en spreads/totales) · cotizado en Circa. Momio mínimo = "
                   f"conserva ≥ {rules.draftea_min_edge_pct:g}% de edge vs la probabilidad del modelo. "
                   f"Hora: {rules.timezone.split('/')[-1].replace('_', ' ')}.")
        if picks.empty:
            st.info("Ninguna jugada pasa todos los filtros con los momios cargados (revisa que `circasports` "
                    "venga en las regiones consultadas).")
            return
        msg = st.session_state.pop("journal_msg", None)
        if msg:
            getattr(st, msg[0])(msg[1])
        st.selectbox("Casa para la bitácora", ["draftea", "novibet", "caliente", "otra"], key="log_book",
                     width=220)
        ui.screener_cards(picks.head(3), raw.head(3), on_log=state.log_pick_callback)
        selected = ui.screener_table(picks, key="screener_table")
        parlay_builder(raw.iloc[selected], picks.iloc[selected], version, settings)


def parlay_builder(rows: pd.DataFrame, shown: pd.DataFrame, version: str, settings: state.Settings) -> None:
    """🧩 joint probability (shared game simulations), fair odds, ticket edge and correlation alerts."""
    st.markdown("##### 🧩 Parlay & Correlation Builder")
    n = len(rows)
    if n < pl.MIN_LEGS:
        st.caption(f"Marca de {pl.MIN_LEGS} a {pl.MAX_LEGS} jugadas en la tabla de arriba (columna de selección) "
                   "para armar el boleto.")
        return
    if n > pl.MAX_LEGS:
        st.warning(f"Seleccionaste {n} jugadas; el boleto admite máximo {pl.MAX_LEGS}.")
        return
    legs = state.parlay_legs(rows, shown["Jugada"].tolist())
    depth = state.depth_json(state.applied_depth_spec())
    weather = {gid: w for gid in {leg["game_id"] for leg in legs}
               if (w := state.game_weather(version, gid)) is not None}
    ind = state.cached_parlay_outcomes(version, json.dumps(legs, sort_keys=True, default=str), settings.n_trials,
                                       settings.seed, depth, state.weather_json(weather))
    base = pl.price_parlay(legs, ind)
    offered = st.number_input("Momio ofrecido por tu casa (americano)", value=int(round(base["fair_american"])),
                              step=5, key="parlay_offered", help="Ej. +450 o -120, tal como lo muestra Draftea / Novibet.")
    res = pl.price_parlay(legs, ind, float(offered))
    ui.parlay_summary(res, legs, ind)


def _scanner_diagnostics(diag: dict) -> None:
    issues = (diag.get("unmatched_players") or diag.get("unsupported_markets") or diag.get("games_without_model")
              or diag.get("roster_rejected"))
    if not issues:
        return
    with st.expander("Pricing diagnostics"):
        if diag.get("unmatched_players"):
            st.write(f"**{len(diag['unmatched_players'])} unmatched player names** (skipped, never guessed — "
                     "review via `python -m src.utils.entity_resolution`):")
            st.write(", ".join(diag["unmatched_players"][:60]))
        if diag.get("unsupported_markets"):
            st.write("**Not priced by the model:**", diag["unsupported_markets"])
        if diag.get("games_without_model"):
            st.write("**Games without model inputs:**", diag["games_without_model"])
        if diag.get("roster_rejected"):
            st.write("**Props rejected by the per-game roster check** (other team / inactive / backup QB):",
                     diag["roster_rejected"])


# ======================================================================================
# Tab 2: player sim explorer
# ======================================================================================
def explorer_tab(version: str, settings: state.Settings) -> None:
    h1, h2 = st.columns([3, 1], vertical_alignment="bottom")
    h1.subheader("Player Sim & Alt-Line Explorer")
    with h2:
        rerun_button(key="rerun_explorer", primary=False, where=st)
    include_past = st.toggle("Include past games", value=False, key="exp_past")
    games = state.cached_explorer_games(version, include_past)
    if games.empty:
        st.info("No simulatable games (need `player_features` rows). Run the feature builders, "
                "or enable *Include past games*.")
        return
    spec = state.applied_depth_spec()
    depth = state.depth_json(spec)
    c1, c2 = st.columns(2)
    gid = c1.selectbox("Game", games["game_id"], key="exp_game", on_change=state.sync_snap_from_explorer,
                       format_func=dict(zip(games["game_id"], games["label"])).get)
    game = games.set_index("game_id").loc[gid].to_dict()
    weather = state.game_weather(version, gid)
    wjson = state.weather_json(weather)
    try:
        base_sim = state.cached_simulation(version, gid, "{}", settings.n_trials, settings.seed, depth, wjson)
    except ValueError as exc:
        ui.match_context_strip(None, weather, game)
        st.warning(str(exc))
        return
    pool = state.gs.selectable_players(base_sim.players, (spec or {}).get("inactive", []))
    pool["opp"] = (pool["target_share"] + pool["carry_share"] + pool["is_starting_qb"].astype(float)
                   + pool["active"].astype(float))
    pool = pool.sort_values(["team", "opp"], ascending=[True, False])

    def label(r) -> str:
        tag = "" if r.gsis_id in base_sim.stats else " · backup QB"
        return f"{r.player_name} ({r.position}, {r.team}){tag}"
    labels = {r.gsis_id: label(r) for r in pool.itertuples()}
    pid = c2.selectbox("Player", pool["gsis_id"], key="exp_player", format_func=labels.get)
    out = state.gs.unavailable_players(base_sim.players, set(pool["gsis_id"]))
    if len(out):
        st.caption("Fuera de este partido: " + ", ".join(f"{r.player_name} ({r.position}, {r.team})" for r in out.itertuples())
                   + ". Para simular a alguno, quítalo de **Inactive / Out** en la barra lateral.")
    # context pills right under the selectors (Snap / Usage is appended once overrides are known)
    strip = ui.match_context_strip(base_sim, weather, game)
    # team points come from the sidebar-adjusted base sim (injuries / starting QB / re-run); usage sliders
    # only reshuffle shares inside a team, so they never move the scoreboard
    away_t, home_t = str(game["away_team"]), str(game["home_team"])
    board = (state.gs.scoreboard_projection(base_sim.teams[away_t]["points"], base_sim.teams[home_t]["points"])
             if {away_t, home_t} <= set(base_sim.teams) else None)
    starters = {t: state.matchup_starters(base_sim, t) for t in (away_t, home_t)}
    if state.selected_game_id() is None:
        state.sync_snap_game(gid)
    st.button("🏈 Ver Simulación Snap-by-Snap de este Juego", key="exp_open_snap", type="primary",
              on_click=state.open_snap_tab, args=(gid,),
              help=f"Abre la pestaña {SNAP_TAB} con {away_t} @ {home_t} ya cargado.")
    ui.matchup_card(board, away_t, home_t, starters, state.matchup_insights(base_sim, away_t, home_t))
    player = pool.set_index("gsis_id").loc[pid].copy()
    player["gsis_id"] = pid
    _team_adjustment_note(base_sim, str(player["team"]), labels)
    if pid not in base_sim.stats:
        st.info(f"{player['player_name']} is a backup QB — pick him under **Starting QB / key replacement** in the "
                f"sidebar, then click **{RERUN_LABEL}**.")
        return

    stats = [s for s in state.STAT_ORDER if s in base_sim.stats[pid]]
    useful = [s for s in stats if float(np.mean(base_sim.stats[pid][s])) > 0.05] or stats
    options = state.stat_pill_options(str(player["position"]), useful)
    with st.container(key="exp_stat_pills"):
        stat = st.pills("Mercado", options, key=f"exp_stat_{pid}", default=options[0], required=True,
                        format_func=state.stat_pill_label, label_visibility="collapsed")
    results = st.container()          # KPIs + chart render here, above the usage sliders that drive them

    base_ts, base_cs = float(player["target_share"]), float(player["carry_share"])
    base_snap = float(player["snap_share_ewm5"]) if pd.notna(player["snap_share_ewm5"]) else 0.0
    k = f"{gid}_{pid}"
    st.markdown("**Usage overrides** — the simulator rescales teammates so team totals are unchanged.")
    s1, s2, s3, s4 = st.columns([1, 1, 1, 0.5], vertical_alignment="bottom")
    ts = s1.slider("Target share", 0.0, 0.6, value=round(base_ts, 3), step=0.005, key=f"ts_{k}",
                   help=f"Projected: {base_ts:.1%}")
    cs = s2.slider("Carry share", 0.0, 0.9, value=round(base_cs, 3), step=0.005, key=f"cs_{k}",
                   help=f"Projected: {base_cs:.1%}")
    ss = s3.slider("Snap share", 0.0, 1.0, value=round(base_snap, 3), step=0.01, key=f"ss_{k}",
                   disabled=base_snap <= 0, help=f"Projected: {base_snap:.1%}. Scales target & carry share by "
                                                 "new / projected snap share.")
    s4.button("Reset", key=f"reset_{k}", on_click=_reset_sliders,
              args=(k, round(base_ts, 3), round(base_cs, 3), round(base_snap, 3)))
    eff_snap = ss if base_snap > 0 else base_snap
    overrides = state.usage_overrides(player, ts, cs, eff_snap)
    ov = overrides.get(pid, {})
    ui.context_pills([ui.usage_pill(eff_snap, ov.get("target_share", base_ts), ov.get("carry_share", base_cs),
                                    overridden=bool(overrides))], strip)

    sim = state.cached_simulation(version, gid, json.dumps(overrides, sort_keys=True), settings.n_trials,
                                  settings.seed, depth, wjson) if overrides else base_sim
    x, x0 = sim.get(pid, stat), base_sim.get(pid, stat)
    lines = state.cached_player_lines(version, gid, pid, stat)
    main_line = (float(lines.loc[~lines["is_alternate"], "line"].median()) if (~lines["is_alternate"]).any()
                 else float(np.floor(np.median(x0))) + 0.5)
    over, push = state.bt.p_over(x, main_line)
    # pricing: model fair odds, edge vs the devigged market, Draftea floor (same rules as the scanner)
    p_model = over / (1 - push) if push < 1 else float("nan")
    p_fair, fair_src = state.main_line_fair_prob(lines, main_line, settings.devig_method, settings.sharp_priority())
    edge = float(dv.edge_pct(p_model, p_fair)) if np.isfinite(p_fair) else float("nan")
    min_edge = evc.ScreenerRules().draftea_min_edge_pct
    floor = float(evc.min_acceptable_american([p_model], min_edge)[0])
    fair_am = float(dv.decimal_to_american(1 / p_model)) if 0 < p_model < 1 else float("nan")
    with results:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Mean", f"{x.mean():.1f}", f"{x.mean() - x0.mean():+.1f} vs proj." if overrides else None)
        m2.metric("Median", f"{np.median(x):.1f}")
        m3.metric("Fair Odds", ui.fmt_american(fair_am), help=f"Momio justo del modelo (sin vig) al over "
                                                              f"{main_line:g}, excluyendo push")
        m4.metric("Edge %", f"{edge:+.1f}%" if np.isfinite(edge) else "—",
                  ("+EV" if edge > 0 else "-EV") if np.isfinite(edge) else None,
                  help=f"Prob. del modelo (over {main_line:g}) menos la prob. sin vig del mercado a la misma "
                       "línea, en pp. " + (f"Referencia: {fair_src}." if fair_src
                                           else "Sin libros con ambos lados a esta línea."))
        m5.metric(f"P(OVER {main_line:g})", f"{over:.1%}",
                  f"{100 * (over - state.bt.p_over(x0, main_line)[0]):+.1f} pp vs proj." if overrides else None,
                  help=f"Porcentaje de las {len(x):,} simulaciones Monte Carlo que superan la línea activa "
                       f"({main_line:g}). Un push (resultado exactamente en la línea) no cuenta como over.")
        st.caption(f"Línea activa **{main_line:g}** · Mínimo aceptable en Draftea (over) **{ui.fmt_american(floor)}** "
                   f"(≥ {min_edge:g} pp de edge) · 10th–90th pct {np.percentile(x, 10):.0f}–"
                   f"{np.percentile(x, 90):.0f}")
        name = str(player["player_name"])
        st.plotly_chart(ui.sim_histogram(x, lines, state.STAT_LABELS.get(stat, stat), name, main_line),
                        width="stretch", key="exp_hist")
        if lines.empty:
            st.caption("No sportsbook lines cached for this player/stat — showing model fair odds at a custom line.")
        if bool(player.get("cold_start", False)):
            st.caption(f"{name} has < {state.gs.COLD_START_GAMES} qualifying games: usage is blended with a positional "
                       "prior, and the +EV scanner also blends his prop probabilities toward the market line.")
        custom = st.number_input("Custom line", value=main_line, step=0.5, key=f"exp_line_{pid}_{stat}")
        probs = state.line_probabilities(x, list(lines["line"]) + [custom])
        if not lines.empty:
            probs = probs.merge(lines, on="line", how="left")
            probs["edge_over_pp"] = 100 * (probs["p_over"] / (1 - probs["p_push"]) - 1 / dv.american_to_decimal(
                probs["Over"].fillna(-1e9).replace(-1e9, np.nan)))
        show = probs.rename(columns={"bookmaker_key": "Book", "market_key": "Market", "line": "Line",
                                     "p_over": "Model P(over)", "p_under": "Model P(under)", "fair_over": "Fair over",
                                     "fair_under": "Fair under", "Over": "Book over", "Under": "Book under",
                                     "edge_over_pp": "Over edge (raw pp)"}).drop(columns=["p_push", "is_alternate"],
                                                                                errors="ignore")
        st.dataframe(show, hide_index=True, width="stretch", column_config={
            "Model P(over)": st.column_config.NumberColumn(format="percent"),
            "Model P(under)": st.column_config.NumberColumn(format="percent"),
            "Fair over": st.column_config.NumberColumn(format="%+d"), "Fair under": st.column_config.NumberColumn(format="%+d"),
            "Book over": st.column_config.NumberColumn(format="%+d"), "Book under": st.column_config.NumberColumn(format="%+d"),
            "Over edge (raw pp)": st.column_config.NumberColumn(format="%.1f", help="vs the book's vigged price; the "
                                                                "Scanner tab compares against devigged fair odds")})
    if overrides:
        st.caption(f"Overrides applied: `{json.dumps(overrides[pid])}`")


def _team_adjustment_note(sim, team: str, labels: dict) -> None:
    """One line on what the applied depth overrides did to this player's team."""
    adj = sim.adjustments.get(team, {})
    if not adj:
        return
    parts = []
    qb = adj.get("starting_qb")
    if qb:
        parts.append(f"starting QB {labels.get(qb, qb).split(' (')[0]}")
    if abs(adj.get("qb_efficiency", 1.0) - 1) > 1e-9:
        parts.append(f"backup-QB efficiency ×{adj['qb_efficiency']:.2f}")
    if adj.get("missing_starters"):
        parts.append(f"missing {', '.join(adj['missing_starters'])} (×{adj['missing_starter_factor']:.2f})")
    if abs(adj.get("qb_attempt_share", 1.0) - 1) > 1e-9:
        parts.append(f"QB attempt share {adj['qb_attempt_share']:.0%}")
    if abs(adj.get("pass_efficiency", 1.0) - 1) > 1e-9:
        parts.append(f"team YPA ×{adj['pass_efficiency']:.2f}")
    wf = adj.get("weather") or {}
    w_eff = float(wf.get("wind_pass_efficiency", 1.0)) * float(wf.get("wet_cold", 1.0))
    if abs(w_eff - 1) > 1e-9 or abs(float(wf.get("pass_rate", 1.0)) - 1) > 1e-9:
        parts.append(f"weather: pass efficiency ×{w_eff:.2f}, pass rate ×{float(wf.get('pass_rate', 1.0)):.2f}")
    dvp = adj.get("dvp") or {}
    moved = {k: v for k, v in dvp.items() if abs(v - 1) > 0.005}
    if moved:
        parts.append("defense vs. position: " + ", ".join(f"{k.replace('_', ' ')} ×{v:.2f}" for k, v in moved.items()))
    sch = (getattr(sim, "scheme", None) or {}).get(team) or {}
    if sch.get("applied") and abs(float(sch.get("qb_pressure_factor", 1.0)) - 1) > 0.005:
        parts.append(f"scheme: pass rush of {sch.get('defense')} ×{float(sch['qb_pressure_factor']):.2f}")
    if parts:
        st.caption(f"**{team} depth adjustments:** " + " · ".join(parts))


SNAP_TAB = state.SNAP_TAB


WHATIF_TAB = state.WHATIF_TAB


def _rotation(sim, team: str):
    """A team's active QB / RB / WR / TE in the base simulation, starting QB first then by usage."""
    pl = sim.players
    r = pl[(pl["team"] == team) & pl["gsis_id"].isin(set(sim.stats)) & pl["position"].isin(state.gs.WHAT_IF_POSITIONS)]
    r = r.assign(_qb=r["is_starting_qb"].astype(bool), _u=r["target_share"] + r["carry_share"])
    return r.sort_values(["_qb", "_u"], ascending=False)


def whatif_tab(version: str, settings: state.Settings) -> None:
    """🧪 Simulate a game 10,000 times without one or more players and compare it with the base."""
    st.subheader("Simulador What-If (Sin Jugadores)")
    st.caption("Marca jugadores como OUT para simular el partido sin ellos. Se aplica la misma lógica que una baja del "
               "sidebar: su snap / target / carry share pasa a 0, su volumen se reparte entre los compañeros activos, "
               "entra el QB suplente si el titular falta y se ajusta la eficiencia de pase. Base y What-If usan la "
               "misma semilla, así que los cambios miden la baja y no el ruido del Monte Carlo.")
    games = state.cached_explorer_games(version, bool(st.session_state.get("exp_past", False)))
    if games.empty:
        st.info("No simulatable games (need `player_features` rows).")
        return
    ids = games["game_id"].tolist()
    active = state.selected_game_id() or st.session_state.get("exp_game")
    gid = st.selectbox("Partido", ids, index=ids.index(active) if active in ids else 0, key="wi_game",
                       format_func=dict(zip(games["game_id"], games["label"])).get)
    game = games.set_index("game_id").loc[gid].to_dict()
    away, home = str(game["away_team"]), str(game["home_team"])
    spec = state.applied_depth_spec()
    wjson = state.weather_json(state.game_weather(version, gid))
    try:
        base = state.cached_simulation(version, gid, "{}", state.WHATIF_TRIALS, settings.seed, state.depth_json(spec), wjson)
    except ValueError as exc:
        st.warning(str(exc))
        return
    names = base.players.set_index("gsis_id")
    label = lambda x: f"{names.at[x, 'player_name']} ({names.at[x, 'position']})"  # noqa: E731
    c1, c2 = st.columns(2)
    out_a = c1.multiselect(f"OUT (Simular sin ellos) · {away} — Visitante", _rotation(base, away)["gsis_id"].tolist(),
                           format_func=label, key=f"wi_out_away_{gid}", placeholder="Elige jugadores de la rotación")
    out_h = c2.multiselect(f"OUT (Simular sin ellos) · {home} — Local", _rotation(base, home)["gsis_id"].tolist(),
                           format_func=label, key=f"wi_out_home_{gid}", placeholder="Elige jugadores de la rotación")
    out = list(out_a) + list(out_h)
    st.button(f"⚡ Correr {state.WHATIF_TRIALS:,} Simulaciones What-If", key="wi_run", type="primary", disabled=not out,
              on_click=state.run_what_if, args=(gid, out))
    res = st.session_state.get("wi_result") or {}
    ran = [x for x in res.get("out", []) if x in names.index] if res.get("game_id") == gid else []
    if not ran:
        st.info("Elige uno o varios jugadores y pulsa **⚡ Correr** para ver el impacto.")
        return
    if sorted(ran) != sorted(out):
        st.caption("La selección cambió desde la última corrida: pulsa **⚡ Correr** para actualizar.")
    wspec = state.what_if_spec(base.players, spec, ran)
    try:
        wi = state.cached_simulation(version, gid, "{}", state.WHATIF_TRIALS, settings.seed, state.depth_json(wspec), wjson)
    except ValueError as exc:
        st.warning(str(exc))
        return
    st.markdown("#### Sin " + ", ".join(f"**{label(x)}**" for x in ran))
    backups = state.gs.what_if_backup_qbs(base.players, ran)
    notes = [f"QB suplente de {t}: **{names.at[q, 'player_name']}** (eficiencia de pase "
             f"×{wi.adjustments.get(t, {}).get('qb_efficiency', state.gs.BACKUP_QB_EFFICIENCY):.2f})"
             for t, q in backups.items() if q in names.index]
    summary = state.gs.what_if_game_summary(base, wi, away, home)
    ui.what_if_kpis(summary, away, home)
    if max(abs(summary["delta"]["p_away"]), abs(summary["delta"]["total"])) < 0.005:
        notes.append("El marcador no cambia: el modelo proyecta los puntos por equipo (ratings y mercado) y las bajas "
                     "solo reparten el volumen dentro del equipo. El ajuste por receptores titulares ausentes "
                     "(`missing_starter_penalty`) está apagado porque el audit no mostró mejora fuera de muestra.")
    for n in notes:
        st.caption(n)
    st.markdown("##### Top beneficiados & perjudicados")
    lines = state.what_if_lines(state.cached_game_main_lines(version, gid, settings.devig_method,
                                                             settings.sharp_priority()), base.players)
    impact = state.gs.what_if_impact(base, wi, ran, lines)
    ui.what_if_impact_table(impact)
    st.caption("Yardas: pase (QB), carrera + recepción (RB), recepción (WR / TE). Línea de mercado: la línea principal "
               "más cotizada en The Odds API para el mercado de la posición; la probabilidad de mercado está sin vig "
               "(sharp primero). Fair odds = momio justo de la P(Over) What-If.")
    st.button("🏈 Ver Simulación Snap-by-Snap con estas Bajas", key="wi_open_snap", on_click=state.open_snap_with_out,
              args=(gid, ran), help=f"Abre {SNAP_TAB} con {away} @ {home} simulado sin estos jugadores.")


# the replay uses the whole window; only sent while its tab is open, so every other tab keeps the sidebar
SNAP_FULL_WIDTH_CSS = """<style>
section[data-testid="stSidebar"] { display: none !important; }
[data-testid="stExpandSidebarButton"] { display: none !important; }
[data-testid="stMain"] .block-container { max-width: 100% !important; padding-left: 1.5rem !important; padding-right: 1.5rem !important; }
</style>"""


def snap_tab(version: str, settings: state.Settings) -> None:
    """Broadcast-style replay of one game simulated snap by snap: pick the game and the mode here
    (synced with Player Sim and the What-If tab) and optionally re-simulate it without some players."""
    st.subheader("Snap-by-Snap Sim Replay")
    games = state.cached_explorer_games(version, bool(st.session_state.get("exp_past", False)))
    if games.empty:
        st.info("No simulatable games (need `player_features` rows).")
        return
    ids = games["game_id"].tolist()
    gid = state.selected_game_id() or st.session_state.get("exp_game")
    if gid not in ids:
        gid = ids[0]
    if state.selected_game_id() != gid:
        state.sync_snap_game(gid)
    if st.session_state.get("snap_game_select") != gid:   # follow selections made elsewhere
        st.session_state["snap_game_select"] = gid
    game = games.set_index("game_id").loc[gid].to_dict()
    away, home = str(game["away_team"]), str(game["home_team"])
    with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
        st.selectbox("Seleccionar Partido", ids, key="snap_game_select", on_change=state.on_snap_game_select,
                     format_func=dict(zip(games["game_id"], games["label"])).get, width=340,
                     help="Cualquier partido de la jornada; sincronizado con Player Sim y el Simulador What-If.")
        label = st.segmented_control("Modo", list(state.SNAP_SCENARIOS), default=next(iter(state.SNAP_SCENARIOS)),
                                     required=True, key="snap_scenario",
                                     help=" · ".join(state.SNAP_SCENARIO_HELP.values()))
        scenario = state.SNAP_SCENARIOS[label]
        if scenario == "random":
            st.button("🎲 Generar Nueva Aleatoria", key="snap_new", on_click=state.new_snap_random)
    spec = state.applied_depth_spec()
    wjson = state.weather_json(state.game_weather(version, gid))
    try:
        base = state.cached_simulation(version, gid, "{}", settings.n_trials, settings.seed, state.depth_json(spec), wjson)
    except ValueError as exc:
        st.warning(str(exc))
        return
    names = base.players.set_index("gsis_id")
    label_of = lambda x: f"{names.at[x, 'player_name']} ({names.at[x, 'position']})"  # noqa: E731
    out = [x for x in state.snap_out(gid) if x in names.index]
    with st.expander("🧪 Simular Bajas (What-If Out)", expanded=True):
        c1, c2 = st.columns(2)
        for col, side, team, title in ((c1, "away", away, "Visitante"), (c2, "home", home, "Local")):
            opts = _rotation(base, team)["gsis_id"].tolist()
            key = f"snap_out_{side}_{gid}"
            kw = {} if key in st.session_state else {"default": [x for x in out if x in opts]}
            col.multiselect(f"{title} · {team}", opts, format_func=label_of, key=key,
                            placeholder="Jugadores OUT (QB / RB / WR / TE activos)", **kw)
        with st.container(horizontal=True, gap="small"):
            st.button("⚡ Aplicar Bajas y Re-simular Partido", key="snap_apply_out", type="primary",
                      on_click=state.apply_snap_out, args=(gid,),
                      help="Re-simula las simulaciones del resumen y el partido jugada por jugada sin estos jugadores: "
                           "su volumen pasa a sus compañeros y entra el QB suplente si el titular falta.")
            st.button("🔄 Restaurar Plantillas Completas", key="snap_restore", on_click=state.restore_snap_rosters,
                      disabled=not out and not any(st.session_state.get(f"snap_out_{s}_{gid}") for s in ("away", "home")))
    if out:
        spec = state.what_if_spec(base.players, spec, out)
        st.caption("Simulación What-If · Sin: " + ", ".join(f"**{names.at[x, 'player_name']}** "
                                                               f"({names.at[x, 'position']}, {names.at[x, 'team']})" for x in out))      # only here: the player and the video stay clean
    try:
        snap = state.cached_snap_game(version, gid, scenario,
                                      state.snap_random_seed() if scenario == "random" else None,
                                      settings.n_trials, settings.seed, state.depth_json(spec), wjson, json.dumps(sorted(out)),
                                      state.official_returners(version, gid))
    except ValueError as exc:
        st.warning(str(exc))
        return
    snap_ui.render_snap_replay(snap)
    plays = snap.frame()
    scrimmage = plays[~plays["play_type"].isin(["punt", "field_goal", "extra_point", "penalty"])]
    t = snap.targets
    st.caption(f"Final **{snap.away} {snap.away_score} – {snap.home_score} {snap.home}** · {len(plays)} snaps "
               f"({len(scrimmage)} de scrimmage) · mediana del Monte Carlo {snap.away} {t.get('away_points', 0):.0f} – "
               f"{t.get('home_points', 0):.0f} {snap.home} · {snap.note} · semilla {snap.seed}")
    with st.expander("Play-by-play completo"):
        cols = ["play_id", "quarter", "clock", "possession", "down", "distance", "yard_label", "play_type",
                "yards_gained", "air_yards", "yac_yards", "description", "is_first_down", "is_going_for_it", "penalty_summary", "away_score", "home_score", "win_prob_away"]
        st.dataframe(plays[cols].astype({"down": "Int64", "distance": "Int64"}), hide_index=True, width="stretch", key="snap_pbp", alt="Jugadas del partido simulado",
                     column_config={"win_prob_away": st.column_config.NumberColumn(f"WP {snap.away}", format="percent")})


THREAD_TAB = state.THREAD_TAB


THREAD_MODES = ["🧵 Hilo del partido", "🖼️ Infografías de props"]


def _generate_prop_cards(version: str, settings: state.Settings, picks: pd.DataFrame, depth: dict | None) -> list[dict]:
    """Simulate, collect and draw the chosen props (only runs from the button)."""
    items = []
    out = list((depth or {}).get("inactive", []))
    weather = st.session_state.get("weather") or {}
    for r in picks.itertuples():
        w = weather.get(r.game_id) or state.game_weather(version, r.game_id)
        sim = state.cached_simulation(version, r.game_id, "{}", state.WHATIF_TRIALS, settings.seed, state.depth_json(depth),
                                      state.weather_json(w))
        try:
            with state.connect() as con:
                card = social.build_prop_card(con, sim, {"gsis_id": r.gsis_id, "stat": r.stat, "side": r.pick_side, "line": r.line,
                                                         "american": r.best_american, "book": r.best_book, "fair_prob": r.fair_prob}, out, w)
        except ValueError as exc:
            st.warning(f"{r.selection}: {exc}")
            continue
        items.append({"card": card, "png": social.render_prop_infographic_png(card, state.logo_bytes)})
    return items


def props_studio(version: str, settings: state.Settings) -> None:
    """🖼️ Up to four 1080x2280 prop infographics and the post that carries them."""
    depth = state.applied_depth_spec()
    priced, _ = state.cached_price_markets(version, settings.sharp_priority(), settings.devig_method, settings.n_trials,
                                           settings.seed, False, state.depth_json(depth),
                                           state.weather_json(st.session_state.get("weather")))
    pool, recommended = state.prop_pool(state.apply_bankroll(priced, settings), social.MAX_PROP_CARDS,
                                        lambda *key: state.cached_prop_lean(version, *key))
    if pool.empty:
        st.info("Sin props con cuotas para los próximos partidos. Usa **Load cached odds** (0 créditos) o **Pull Live Odds** "
                "en la barra lateral.")
        return
    labels = dict(zip(pool["selection_key"], pool["label"]))
    if "prop_picks" not in st.session_state:
        st.session_state["prop_picks"] = st.session_state.get("prop_picks_kept", recommended)
    st.session_state["prop_picks"] = [k for k in st.session_state["prop_picks"] if k in labels]     # new odds can retire a line
    picks = st.multiselect(f"Props (hasta {social.MAX_PROP_CARDS})", list(labels), key="prop_picks", format_func=labels.get,
                           max_selections=social.MAX_PROP_CARDS, placeholder="Busca un jugador…",
                           help=f"Precargados: edge entre +{social.PUBLISH_EDGE_PCT[0]}% y +{social.PUBLISH_EDGE_PCT[1]}% con el matchup "
                                "a favor, uno por jugador. Los demás se pueden elegir a mano.")
    st.session_state["prop_picks_kept"] = picks                # survives switching tabs
    if len(recommended) < social.MAX_PROP_CARDS:
        st.caption(f"Hoy {len(recommended)} prop(s) cumplen edge realista y matchup a favor: el resto, a mano.")
    lang = social.LANGS[st.segmented_control("Idioma del tuit", list(social.LANGS), default="Español", required=True, key="props_lang")]
    made = [version, picks, state.depth_json(depth), settings.seed]
    if st.button("🎨 Generar infografías", key="props_make", type="primary", disabled=not picks):
        rows = pool.set_index("selection_key", drop=False).loc[picks]
        with st.spinner("Generando infografías…"):
            st.session_state["prop_cards"] = {"made": made, "items": _generate_prop_cards(version, settings, rows, depth)}
    got = st.session_state.get("prop_cards")
    if not got or not got["items"]:
        return
    if got["made"] != made:
        st.warning("La selección, las cuotas o las bajas cambiaron: vuelve a generar las infografías.")
        return
    cards, pngs = [x["card"] for x in got["items"]], [x["png"] for x in got["items"]]
    text = social.build_props_carousel_tweet(cards, lang)
    key = f"props_hook_{hashlib.sha256((lang + text).encode()).hexdigest()[:12]}"
    hook = st.text_area("Tuit gancho", text, key=key, height=200)
    n = social.tweet_length(hook)
    (st.caption if n <= social.MAX_CHARS else st.error)(f"{n}/{social.MAX_CHARS} caracteres")
    name = "props_infographics.zip"
    st.download_button(f"📦 Descargar Pack de {len(cards)} Infografía{'s' if len(cards) > 1 else ''} (.zip) + Tuit Gancho",
                       social.props_package_zip(cards, pngs, hook, lang), name, "application/zip", key="props_zip", type="primary",
                       disabled=n > social.MAX_CHARS or not hook.strip())
    st.caption(f"Publicar: `python scripts/publish_x_thread.py {name}` (simulacro; agrega `--publish` para publicarlo de verdad).")
    for i, (col, card, png) in enumerate(zip(st.columns(social.MAX_PROP_CARDS), cards, pngs), 1):
        with col:
            st.image(png, width="stretch", caption=f"{card.player} · {card.side} {card.line:g} {card.label}",
                     alt=f"Infografía de {card.player}: {card.side} {card.line:g} {card.label}")
            st.download_button("⬇️ Descargar PNG", png, social.prop_file(i, card), "image/png", key=f"prop_png_{i}")


def thread_tab(version: str, settings: state.Settings) -> None:
    """📱 The game thread (six posts, box-score card) or the prop infographics, with their packages for
    ``scripts/publish_x_thread.py``."""
    st.subheader("X / Twitter Thread Studio")
    if st.segmented_control("Contenido", THREAD_MODES, default=THREAD_MODES[0], required=True, key="thread_mode") == THREAD_MODES[1]:
        props_studio(version, settings)
        return
    games = state.cached_explorer_games(version, bool(st.session_state.get("exp_past", False)))
    if games.empty:
        st.info("No simulatable games (need `player_features` rows).")
        return
    ids = games["game_id"].tolist()
    gid = state.selected_game_id() or st.session_state.get("exp_game")
    if gid not in ids:
        gid = ids[0]
    if st.session_state.get("thread_game") != gid:            # follow selections made in the other tabs
        st.session_state["thread_game"] = gid
    with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
        st.selectbox("Partido", ids, key="thread_game", width=340, on_change=state.sync_snap_from_thread,
                     format_func=dict(zip(games["game_id"], games["label"])).get)
        lang = social.LANGS[st.segmented_control("Idioma", list(social.LANGS), default="Español", required=True,
                                                 key="thread_lang")]
        mode = st.segmented_control("Simulación", list(state.THREAD_SCENARIOS), default=next(iter(state.THREAD_SCENARIOS)), required=True,
                                    key="thread_scenario", help=" · ".join(state.SNAP_SCENARIO_HELP[v] for v in state.THREAD_SCENARIOS.values()))
    scenario = state.THREAD_SCENARIOS[mode]
    game = games.set_index("game_id").loc[gid].to_dict()
    away, home = str(game["away_team"]), str(game["home_team"])
    spec, wjson = state.applied_depth_spec(), state.weather_json(state.game_weather(version, gid))
    sim = lambda n, s: state.cached_simulation(version, gid, "{}", n, settings.seed, state.depth_json(s), wjson)  # noqa: E731
    try:
        base = sim(state.WHATIF_TRIALS, spec)
        out = [x for x in state.thread_out(gid) if x in set(base.players["gsis_id"])]
        # same call as the replay tab, so the box score is the one in the exported video
        snap_spec = state.what_if_spec(sim(settings.n_trials, spec).players, spec, out) if out else spec
        snap = state.cached_snap_game(version, gid, scenario, None, settings.n_trials, settings.seed,
                                      state.depth_json(snap_spec), wjson, json.dumps(sorted(out)), state.official_returners(version, gid))
        lines = state.cached_game_main_lines(version, gid, settings.devig_method, settings.sharp_priority())
        data = social.ThreadData(
            game_id=gid, away=away, home=home, base=base, sim=sim(state.WHATIF_TRIALS, snap_spec) if out else base,
            snap=snap, out=out, rush_def=state.cached_rush_defense(version, gid),
            market=social.game_market(state.cached_latest_odds(version, True), gid, settings.devig_method,
                                      settings.sharp_priority(), game.get("spread_line"), game.get("total_line")),
            lines=lines, leans={(r.gsis_id, r.stat): state.cached_prop_lean(version, gid, r.gsis_id, r.stat)
                                for r in lines.itertuples() if r.stat in social.PROP_STATS})
        data.history = {(pid, stat): state.cached_recent_values(version, gid, pid, stat)
                        for kind, stat in social.LEADER_STAT.items() for team in (away, home)
                        if (pid := social._leader(data, team, kind))}
        tweets = social.build_thread(data, lang)
    except ValueError as exc:
        st.warning(str(exc))
        return
    if out:
        st.warning("🧪 Hilo What-If · Sin: " + ", ".join(f"**{data.name(x, short=False)}**" for x in out))
    else:
        st.caption(f"Sin bajas What-If: el tuit 2 usa el box score de la {mode.split(' ', 1)[1]}. Marca jugadores OUT en "
                   f"{WHATIF_TAB} o en {SNAP_TAB} para comparar escenarios.")
    if data.market["p_home"] is None:
        st.caption("Sin cuotas de moneyline para este partido: el tuit 1 omite la probabilidad del mercado.")
    left, right = st.columns([3, 2])
    with left:
        final = []
        for t in tweets:
            key = f"thread_{t['n']}_{hashlib.sha256((gid + lang + t['text']).encode()).hexdigest()[:12]}"
            tag = {"video": " · 🎬 adjunta el video 1080p", "box_score": " · 🖼️ tarjeta PNG"}.get(t["media"], "")
            text = st.text_area(f"Tuit {t['n']}/6{tag}", t["text"], key=key, height=200)
            n = social.tweet_length(text)
            (st.caption if n <= social.MAX_CHARS else st.error)(f"{n}/{social.MAX_CHARS} caracteres")
            final.append({**t, "text": text})
    with right:
        png = social.box_score_card(data, state.logo_bytes)
        st.image(png, caption="Tarjeta del tuit 2 (1200×1350)")
        stem = f"{away}_at_{home}"
        st.download_button("🖼️ Descargar tarjeta PNG", png, f"{stem}_box_score.png", "image/png", key="thread_png")
        st.button("🎬 Abrir el replay para exportar el video", key="thread_open_snap", on_click=state.open_thread_replay,
                  args=(gid, out, scenario), help=f"Abre la {mode.split(' ', 1)[1]} con estas mismas bajas: es el partido que describe el hilo.")
        st.download_button("📦 Exportar Paquete de Hilo (.json + PNG)",
                           social.package_zip(social.thread_package(data, final, lang), png), f"{stem}_thread.zip",
                           "application/zip", key="thread_zip", type="primary",
                           disabled=any(social.tweet_length(t["text"]) > social.MAX_CHARS or not t["text"].strip() for t in final))
        st.caption(f"Publicar: `python scripts/publish_x_thread.py {stem}_thread.zip --video {social.video_basename(away, home)}.mp4` "
                   "(simulacro; agrega `--publish` para publicarlo de verdad).")


def _reset_sliders(k: str, ts: float, cs: float, ss: float) -> None:
    st.session_state[f"ts_{k}"], st.session_state[f"cs_{k}"], st.session_state[f"ss_{k}"] = ts, cs, ss


# ======================================================================================
# Tab 3: line shopper
# ======================================================================================
def shopper_tab(version: str, settings: state.Settings) -> None:
    st.subheader("Book Line Shopper")
    odds = state.cached_latest_odds(version, st.session_state.get("shop_started", False))
    if odds.empty:
        st.toggle("Include started games", value=False, key="shop_started")
        st.info("No cached odds. Use **Load cached odds** or **Pull Live Odds** in the sidebar.")
        return
    c1, c2, c3, c4 = st.columns([2, 2, 1, 1])
    events = odds.drop_duplicates("event_id").sort_values("commence_time_utc")
    ev_label = {r.event_id: f"{r.game} · {pd.Timestamp(r.commence_time_utc):%a %b %d %H:%M} UTC"
                for r in events.itertuples()}
    eid = c1.selectbox("Game", events["event_id"], key="shop_event", format_func=ev_label.get)
    shop_gid = events.set_index("event_id")["game_id"].get(eid) if "game_id" in events else None
    if isinstance(shop_gid, str):
        ui.weather_badge(state.game_weather(version, shop_gid))
    markets = sorted(odds.loc[odds["event_id"] == eid, "market_key"].unique(),
                     key=lambda m: (m.startswith("player_"), "alternate" in m, m))
    mk = c2.selectbox("Market", markets, key="shop_market")
    stale = c3.number_input("Stale after (min)", 1, 720, 30, key="shop_stale")
    off = c4.number_input("Off-market (pp)", 0.5, 20.0, 3.0, step=0.5, key="shop_off")
    st.toggle("Include started games", value=False, key="shop_started")

    price, flags, detail = state.line_shop_matrix(odds, eid, mk, settings.devig_method, settings.sharp_priority(),
                                                  stale, off)
    if price.empty:
        st.info("No quotes for this market.")
        return
    if mk.startswith("player_"):
        options = [state.ALL_PLAYERS] + state.shop_players(price.index)
        key = f"shop_player_{eid}_{mk}"          # per game & market: options change with both
        if st.session_state.get(key) not in options:
            st.session_state[key] = state.ALL_PLAYERS
        pick = st.selectbox(f"Jugador ({len(options) - 1} en este mercado)", options, key=key,
                            help="Escribe para buscar dentro del partido y mercado seleccionados.")
        if pick != state.ALL_PLAYERS:
            keep = [lbl for lbl in price.index if state.shop_player_name(str(lbl)) == pick]
            price, flags = price.loc[keep], flags.loc[keep]
    n_off = int(flags.drop(columns="Fair (no-vig)").apply(lambda c: c.str.contains("off")).to_numpy().sum())
    n_stale = int(flags.drop(columns="Fair (no-vig)").apply(lambda c: c.str.contains("stale")).to_numpy().sum())
    ui.kpi_row([("Books", str(price.shape[1] - 1), None), ("Selections", str(len(price)), None),
                ("Off-market quotes", str(n_off), f"no-vig ≥ {off:g} pp from fair"),
                ("Stale quotes", str(n_stale), f"updated ≥ {stale} min before the freshest book")])
    ui.flag_legend()
    st.dataframe(ui.line_shop_styler(price, flags), width="stretch", height=min(40 + 35 * len(price), 700))
    with st.expander("Off-market chart & per-book detail"):
        st.plotly_chart(ui.off_market_fig(detail[detail["label"].isin(price.index)], off), width="stretch",
                        key="shop_off_fig")
        st.dataframe(detail, hide_index=True, width="stretch")


# ======================================================================================
# Tab 4: backtest
# ======================================================================================
def journal_section(version: str, settings: state.Settings) -> None:
    """📒 Real picks logged from the Auto-Screener: CLV vs Circa's last pre-kickoff line, record."""
    with st.container(border=True):
        st.markdown("#### 📒 Bitácora de apuestas & CLV (vs Circa)")
        report = state.cached_journal_report(version, state.journal_version(), settings.devig_method)
        if report.empty:
            st.info("Aún no hay picks. Usa **Log Pick** en las tarjetas del Auto-Screener (pestaña +EV Scanner). "
                    f"Se guardan en `{state.jr.journal_path().name}`.")
            return
        summary = state.jr.summary_by_market(report)
        total = summary[summary["market_category"] == "All"].iloc[0]
        ui.kpi_row([
            ("Picks", f"{int(total['picks'])}", None),
            ("Récord", f"{int(total['wins'])}-{int(total['settled'] - total['wins'])}", "Ganadas-(perdidas+push)"),
            ("Tasa de acierto", f"{total['hit_rate']:.1%}" if pd.notna(total["hit_rate"]) else "—", None),
            ("ROI plano", f"{total['roi_pct']:+.1f}%" if pd.notna(total["roi_pct"]) else "—", "1 unidad por pick"),
            ("CLV promedio", f"{total['avg_clv_pct']:+.2f}%" if pd.notna(total["avg_clv_pct"]) else "—",
             "EV del momio tomado con la probabilidad sin vig del último precio de Circa antes del kickoff "
             "(misma línea)"),
        ])
        ui.journal_tables(summary, report)


def snapshot_section(version: str) -> None:
    """📸 Line moves & CLV between the odds snapshots recorded on every Pull Live Odds."""
    with st.container(border=True):
        st.markdown("#### 📸 Snapshots de cuotas: movimiento de línea & CLV histórico")
        loader = getattr(state, "cached_snapshot_clv", None)
        if loader is None:      # stale src.app.state left in memory by a hot redeploy
            st.warning("El módulo `state` cargado es anterior a los snapshots de cuotas: reinicia la app "
                       "(Reboot / Ctrl+C y `streamlit run app.py`).")
            return
        clv = loader(version)
        if clv.empty:
            st.info("Aún no hay snapshots. Cada **Pull Live Odds** guarda uno en `odds_snapshots` "
                    "(línea y precio sin vig de Circa + consenso del mercado).")
            return
        multi = clv[clv["n_snapshots"] >= 2]
        by_mkt = state.sc.clv_by_market(clv)
        total = by_mkt[by_mkt["base_market"] == "All"]
        t = total.iloc[0] if len(total) else None
        ui.kpi_row([
            ("Selecciones registradas", f"{len(clv):,}", "Cotizadas en al menos un snapshot antes del kickoff"),
            ("Con apertura y cierre", f"{len(multi):,}", "Cotizadas en ≥ 2 snapshots (Pull Live Odds) antes del kickoff"),
            ("CLV mejor precio inicial", f"{t['avg_clv_best_pct']:+.2f}%" if t is not None else "—",
             "EV del mejor momio del primer snapshot con la prob. sin vig del consenso al cierre"),
            ("CLV Circa", f"{t['avg_clv_circa_pct']:+.2f}%" if t is not None and pd.notna(t["avg_clv_circa_pct"]) else "—",
             "Precio de apertura de Circa contra su prob. sin vig al cierre (misma línea)"),
        ])
        if by_mkt.empty:
            st.caption("Con un solo snapshot por selección todavía no hay cierre que comparar.")
            return
        st.dataframe(by_mkt, hide_index=True, width="stretch", column_config={
            "base_market": "Mercado", "selections": "Selecciones",
            "avg_move_pp": st.column_config.NumberColumn("Mov. prom. pp", format="%+.2f"),
            "avg_abs_move_pp": st.column_config.NumberColumn("|Mov.| prom. pp", format="%.2f"),
            "avg_clv_best_pct": st.column_config.NumberColumn("CLV mejor precio %", format="%+.2f"),
            "beat_close_pct": st.column_config.NumberColumn("Le gana al cierre", format="%.1f%%"),
            "circa_n": "Circa (misma línea)",
            "avg_clv_circa_pct": st.column_config.NumberColumn("CLV Circa %", format="%+.2f")})
        with st.expander("Mayores movimientos"):
            top = multi.reindex(multi["consensus_move_pp"].abs().sort_values(ascending=False).index).head(50)
            st.dataframe(top[["away_team", "home_team", "market_key", "outcome_description", "outcome_name",
                              "outcome_point", "n_snapshots", "open_consensus", "close_consensus",
                              "consensus_move_pp", "open_best_american", "open_best_book", "clv_best_pct"]],
                         hide_index=True, width="stretch", column_config={
                             "open_consensus": st.column_config.NumberColumn(format="%.3f"),
                             "close_consensus": st.column_config.NumberColumn(format="%.3f"),
                             "consensus_move_pp": st.column_config.NumberColumn(format="%+.2f"),
                             "clv_best_pct": st.column_config.NumberColumn(format="%+.2f")})


def backtest_tab(version: str, settings: state.Settings) -> None:
    st.subheader("Backtest & CLV Performance")
    journal_section(version, settings)
    snapshot_section(version)
    runs = state.cached_backtest_runs(version)
    if runs.empty:
        st.info("No backtest runs yet. Run `python -m src.evaluation.backtest`.")
        return
    run_labels = {r.run_id: f"{pd.Timestamp(r.created_at_utc):%Y-%m-%d %H:%M} · {r.run_id}" for r in runs.itertuples()}
    run_id = st.selectbox("Run", runs["run_id"], key="bt_run", format_func=run_labels.get)
    results, bets = state.cached_backtest(version, run_id)
    bankroll = state.run_bankroll(results)
    placed = bets[bets["is_bet"].astype(bool)] if not bets.empty else bets
    staked = float(placed["stake"].sum()) if len(placed) else 0.0
    profit = float(placed["profit"].sum()) if len(placed) else 0.0
    clv = placed["clv_pct"].dropna() if len(placed) else pd.Series(dtype=float)
    seasons = sorted(results["season"].dropna().astype(int).unique())
    ui.kpi_row([
        ("Seasons", f"{seasons[0]}–{seasons[-1]}" if seasons else "—", "Walk-forward: each season trained on prior seasons only"),
        ("Bets", f"{len(placed):,}", None), ("Staked", f"${staked:,.0f}", None),
        ("Profit", f"{'-' if profit < 0 else '+'}${abs(profit):,.0f}", None), ("ROI", f"{100 * profit / staked:+.2f}%" if staked else "—", None),
        ("Avg CLV", f"{clv.mean():+.2f}%" if len(clv) else "n/a", "Needs raw_odds snapshots (bet vs close)"),
    ])
    if bets.empty:
        st.info("This run has no bet-level rows.")
        return
    curve = state.equity_curve(bets, bankroll)
    st.plotly_chart(ui.equity_curve_fig(curve, bankroll) if not curve.empty else ui.empty_fig("No bets placed"),
                    width="stretch", key="bt_equity")

    c1, c2 = st.columns(2)
    roi = state.roi_by_market(results)
    with c1:
        st.plotly_chart(ui.roi_bar_fig(roi) if not roi.empty else ui.empty_fig("No bets placed"), width="stretch",
                        key="bt_roi")
    with c2:
        cats = sorted(bets["market_category"].unique())
        pick = st.multiselect("Calibration markets", cats, default=cats, key="bt_cal_cats")
        nb = st.slider("Bins", 5, 20, 10, key="bt_bins")
        cal = state.calibration_table(bets, pick, nb)
        st.plotly_chart(ui.calibration_fig(cal) if not cal.empty else ui.empty_fig("No settled predictions"),
                        width="stretch", key="bt_cal")

    st.markdown("##### Market breakdown")
    metrics = results[results["scope"] == "all"][["market_category", "n_predictions", "brier_model", "brier_market",
                                                   "logloss_model", "logloss_market", "n_bets", "roi_pct",
                                                   "flat_roi_pct", "hit_rate", "avg_edge_pct", "avg_clv_pct"]]
    st.dataframe(metrics, hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.4f") for c in ("brier_model", "brier_market", "logloss_model",
                                                                  "logloss_market")} | {
        "roi_pct": st.column_config.NumberColumn("ROI %", format="%+.2f"),
        "flat_roi_pct": st.column_config.NumberColumn("Flat ROI %", format="%+.2f"),
        "hit_rate": st.column_config.NumberColumn(format="percent"),
        "avg_edge_pct": st.column_config.NumberColumn("Avg edge pp", format="%.2f"),
        "avg_clv_pct": st.column_config.NumberColumn("Avg CLV %", format="%+.2f")})

    st.markdown("##### Closing Line Value")
    clv_tab = state.clv_summary(bets)
    if clv_tab.empty:
        st.info("No CLV in this run: bets were priced at nflverse closing lines, where bet price = close by "
                "definition. CLV appears once `raw_odds` holds pre-close snapshots (bet at first, close at last).")
    else:
        c3, c4 = st.columns([1, 1.4])
        c3.dataframe(clv_tab, hide_index=True, width="stretch", column_config={
            "avg_clv_pct": st.column_config.NumberColumn(format="%+.2f"),
            "median_clv_pct": st.column_config.NumberColumn(format="%+.2f"),
            "beat_close_pct": st.column_config.NumberColumn(format="%.1f%%")})
        c4.plotly_chart(ui.clv_hist_fig(bets), width="stretch", key="bt_clv")


# ======================================================================================
def password_gate() -> bool:
    """Optional access screen: only shown when APP_PASSWORD is set (env/.env or st.secrets).

    Keeps third parties away from the dashboard and, above all, the credit-spending
    "Pull Live Odds" button. The comparison runs server-side and the flag lives in session_state."""
    if state.is_authenticated():
        return True
    st.title("🏈 NFL +EV Model")
    with st.form("login", border=True):
        pwd = st.text_input("Password", type="password", key="login_password")
        submitted = st.form_submit_button("Enter", type="primary")
    if submitted:
        if state.check_password(pwd):
            st.session_state["authenticated"] = True
            st.session_state.pop("login_password", None)
            st.rerun()
        st.error("Incorrect password.")
    return False


def main() -> None:
    st.set_page_config(page_title="NFL +EV Model", page_icon="🏈", layout="wide", initial_sidebar_state="expanded")
    ui.inject_css()
    if not password_gate():
        return
    state.init_session_state()
    if not state.db_path().exists():
        st.error(f"Database not found at `{state.db_path()}`. Run `python -m src.ingestion.nfl_data` first.")
        return
    version = state.db_version()
    settings = sidebar(version)
    # on_change="rerun" only to know which tab is open: the What-If and snap-by-snap tabs simulate only when shown
    t1, t2, t6, t3, t4, t5, t7 = st.tabs(["📈 +EV Scanner", "🎲 Player Sim & Alt Lines", WHATIF_TAB, "🛒 Line Shopper",
                                      "📊 Backtest & CLV", SNAP_TAB, THREAD_TAB], key="main_tabs", on_change="rerun")
    with t1:
        scanner_tab(version, settings)
    with t2:
        explorer_tab(version, settings)
    with t3:
        shopper_tab(version, settings)
    with t4:
        backtest_tab(version, settings)
    if t6.open:                     # two 10,000-trial sims: only when the tab is shown (both cached)
        with t6:
            whatif_tab(version, settings)
    if t5.open:
        with t5:
            st.markdown(SNAP_FULL_WIDTH_CSS, unsafe_allow_html=True)
            snap_tab(version, settings)
    if t7.open:
        with t7:
            thread_tab(version, settings)


if __name__ == "__main__":
    main()
