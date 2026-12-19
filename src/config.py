"""Model switches shared by the feature builders and the simulator.

``MODEL_ADJUSTMENTS`` turns each contextual block on / off. ``game_sim.simulate_game(adjustments={...})``
overrides individual flags for one call (ablations, what-ifs); everything else uses these defaults.

Defaults come from ``scripts/diagnose_nfl_audit.py ablation`` on 2024-2025 (544 games, walk-forward): a block
stays on only if removing it makes the projections worse. Change of the mean MAE / CRPS over the 7 prop
markets when each block is turned off (> 0: it helps), with 95% intervals; another random seed moves them by
about 0.05:

    qb_long_carry_ewma       +0.17 [+0.08, +0.26] / +0.14 [+0.06, +0.22]
    weather                  +0.08 [+0.03, +0.14] / +0.06 [+0.02, +0.11]
    game_script               0.00 [-0.03, +0.04] / +0.02 [-0.02, +0.05]
    defense_vs_position      -0.01 [-0.13, +0.11] / -0.03 [-0.14, +0.07]
    pace_multiplier          -0.02 [-0.19, +0.15] / -0.10 [-0.27, +0.07]
    missing_starter_penalty  -0.03 [-0.28, +0.23] / -0.20 [-0.43, +0.01]; where it applies (256 team-games)
                             passing yards came out 8.6% too low with it and 4.5% too high without it
"""

from __future__ import annotations

from typing import Mapping

MODEL_ADJUSTMENTS: dict[str, bool] = {
    "defense_vs_position": False,      # opposing defense's DvP efficiency factors
    "game_script": False,              # RB1 carry share reacts to the simulated margin
    "pace_multiplier": False,          # market total tilts the pass / rush mix
    "qb_long_carry_ewma": True,        # QB carry share from span 8 / 12 EWMAs (feature *build* time)
    "weather": True,                   # wind / cold / rain penalties on the passing game
    "missing_starter_penalty": False,  # passing efficiency loss when WR1 / WR2 / TE1 are out (depth mode)
}


def resolve_adjustments(overrides: Mapping[str, bool] | None = None) -> dict[str, bool]:
    """``MODEL_ADJUSTMENTS`` with ``overrides`` applied; unknown flags raise."""
    bad = set(overrides or {}) - set(MODEL_ADJUSTMENTS)
    if bad:
        raise ValueError(f"unknown model adjustments {sorted(bad)}; allowed {sorted(MODEL_ADJUSTMENTS)}")
    return {**MODEL_ADJUSTMENTS, **{k: bool(v) for k, v in (overrides or {}).items()}}
