"""Parlay pricing with simulation-based correlation.

Each leg is turned into a per-trial win indicator from its game's Monte Carlo (players and team
scores come from the *same* trials, so a favourite covering and its RB's rushing yards are
correlated exactly as the simulator produces them). Legs in different games are independent.

The joint probability keeps every leg's own (calibrated / market-blended) model probability and
applies the simulated correlation as a multiplicative *lift* per game::

    lift_g = P_sim(all legs of game g win) / prod_i P_sim(leg i wins)
    P(parlay) = prod_i p_model_i x prod_g lift_g          (capped at min_i p_model_i)

Legs without simulation output (e.g. no player pool) get no lift (treated as independent).
Pushes count as "not a win" in the simulated indicators, which is conservative for the ticket.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from src.evaluation import devig as dv
from src.models import game_sim as gs

MIN_LEGS, MAX_LEGS = 2, 5
NEG_CORR = -0.05
POS_CORR = 0.05
NEG_LABEL = "⚠️ Correlación negativa"
POS_LABEL = "✅ Correlación positiva"
IND_LABEL = "➖ Patas independientes"


def base_market(market_key: str) -> str:
    return market_key.removesuffix("_alternate").removeprefix("alternate_")


def leg_indicator(leg: Mapping[str, Any], sim: gs.SimResult | None,
                  scores: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray | None:
    """Per-trial win indicator (1 / 0; a simulated tie on the moneyline counts 0.5) or None."""
    mk = base_market(str(leg["market_key"]))
    name = str(leg.get("outcome_name") or "")
    line = leg.get("line")
    line = None if line is None or (isinstance(line, float) and np.isnan(line)) else float(line)
    if mk in ("h2h", "spreads", "totals", "team_totals"):
        if scores is None:
            return None
        home, away = (np.asarray(s, float) for s in scores)
        if mk == "h2h":
            mine, theirs = (home, away) if name == leg.get("home_team") else (away, home)
            return (mine > theirs) + 0.5 * (mine == theirs)
        if mk == "spreads":
            if line is None:
                return None
            margin = (home - away) if name == leg.get("home_team") else (away - home)
            return (margin + line > 0).astype(float)
        if line is None:
            return None
        x = home + away if mk == "totals" else (home if leg.get("outcome_description") == leg.get("home_team")
                                                 else away)
        return (x > line).astype(float) if name == "Over" else (x < line).astype(float)
    stat = gs.MARKET_STATS.get(mk)
    pid = leg.get("gsis_id")
    if sim is None or stat is None or not isinstance(pid, str) or pid not in sim.stats or stat not in sim.stats[pid]:
        return None
    x = np.asarray(getattr(sim, "raw", sim.get)(pid, stat), float)     # per trial (a leg's trials must line up with the others')
    if name in ("Yes", "No"):
        k = line if line is not None and line > 0.5 else 0.5
        yes = (x > k).astype(float)
        return yes if name == "Yes" else 1.0 - yes
    if line is None:
        return None
    return (x > line).astype(float) if name == "Over" else (x < line).astype(float)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def price_parlay(legs: Sequence[Mapping[str, Any]], indicators: Sequence[np.ndarray | None],
                 offered_american: float | None = None) -> dict[str, Any]:
    """Joint probability, fair odds, edge / EV vs the offered price and correlation pairs."""
    if not MIN_LEGS <= len(legs) <= MAX_LEGS:
        raise ValueError(f"a parlay needs {MIN_LEGS}-{MAX_LEGS} legs, got {len(legs)}")
    probs = np.array([float(leg["model_prob"]) for leg in legs])
    independent = float(np.prod(probs))
    by_game: dict[str, list[int]] = {}
    for i, leg in enumerate(legs):
        by_game.setdefault(str(leg["game_id"]), []).append(i)
    lift, pairs = 1.0, []
    for gid, idx in by_game.items():
        ok = [i for i in idx if indicators[i] is not None]
        for a in range(len(ok)):
            for b in range(a + 1, len(ok)):
                i, j = ok[a], ok[b]
                pairs.append({"game_id": gid, "leg_a": legs[i].get("label", str(i)), "leg_b": legs[j].get("label", str(j)),
                              "corr": _corr(indicators[i], indicators[j])})
        if len(ok) >= 2:
            ind = np.stack([indicators[i] for i in ok])
            joint_g = float(np.prod(ind, axis=0).mean())
            marg = ind.mean(axis=1)
            if np.all(marg > 0):
                lift *= joint_g / float(np.prod(marg))
    joint = float(np.clip(independent * lift, 0.0, probs.min()))
    corrs = [p["corr"] for p in pairs]
    if any(c < NEG_CORR for c in corrs):
        label = NEG_LABEL
    elif any(c > POS_CORR for c in corrs):
        label = POS_LABEL
    else:
        label = IND_LABEL
    out: dict[str, Any] = {"joint_prob": joint, "independent_prob": independent, "lift": lift,
                           "fair_decimal": 1.0 / joint if joint > 0 else np.inf,
                           "fair_american": float(dv.decimal_to_american(1.0 / joint)) if joint > 0 else np.nan,
                           "pairs": pairs, "correlation_label": label, "n_games": len(by_game)}
    if offered_american is not None and not np.isnan(offered_american) and abs(offered_american) >= 100:
        dec = float(dv.american_to_decimal(offered_american))
        out.update({"offered_decimal": dec, "offered_implied": 1.0 / dec,
                    "edge_pct": 100.0 * (joint - 1.0 / dec), "ev_pct": 100.0 * (joint * dec - 1.0)})
    return out
