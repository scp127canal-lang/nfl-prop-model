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

``scheme_matchup`` (added 2026-12-28) was checked the same way, on vs. off with the other defaults:
2024-25 +0.01 [-0.04, +0.05] / 0.00 [-0.04, +0.04] (seed noise +-0.05), 2026 weeks 1-15 -0.05 [-0.13, +0.04] /
-0.02 [-0.10, +0.05], only receiving yards slightly better (-0.17% MAE). No measurable gain, so off; the
Matchup Simulation Card still reports the pass-rush / depth context and the factor it would apply.

``availability`` (added 2026-12-28, ``scripts/evaluate_recent_slate.py``): uncertain RBs sit in some trials and
props are read given that the player plays. Decided on 2026 weeks 1-13 (193 games), checked on weeks 14-16
(47): CRPS -0.14% / -0.11%, rushing-yards bias -2.6% -> +0.9% / -6.3% -> -2.2%, rush attempts -5.4% -> -2.0% /
-8.7% -> -4.6%; MAE +0.2% / +0.4% (the mean MAE rewards a low projection). Extending it to WR / TE hurt
receptions (+0.8% CRPS), so RB / FB only.

``drop_fillers`` (added 2026-12-29): no RB / WR / TE without an offensive snap this season (deep backups who only
have a rookie prior; 9% of them took a snap in the game). They exist only in the pool of games not yet played, so
the stored history cannot test it: each week's pool was rebuilt as of the day before its first game, rosters from
that day's ``depth_charts``. Change of the CRPS, weeks 4-13 (145 games) / weeks 14-16 (46): total -0.10% [-0.24, +0.05] /
-0.17% [-0.33, -0.01], rush attempts -0.49% [-0.94, -0.06] / -0.29%; bias rush attempts -4.7% -> -2.8% / -8.2% ->
-6.8%, receiving yards -6.0% -> -3.5% / -5.2% -> -3.5%. MAE +0.23% / +0.08% (it rewards a low projection).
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
    "scheme_matchup": False,           # opposing pass rush x QB pressure splits, short / deep YPA x target depth
    "availability": True,              # uncertain RBs (Questionable, returning, low snaps) sit in some trials
    "drop_fillers": True,              # no RB / WR / TE without an offensive snap this season
}


def resolve_adjustments(overrides: Mapping[str, bool] | None = None) -> dict[str, bool]:
    """``MODEL_ADJUSTMENTS`` with ``overrides`` applied; unknown flags raise."""
    bad = set(overrides or {}) - set(MODEL_ADJUSTMENTS)
    if bad:
        raise ValueError(f"unknown model adjustments {sorted(bad)}; allowed {sorted(MODEL_ADJUSTMENTS)}")
    return {**MODEL_ADJUSTMENTS, **{k: bool(v) for k, v in (overrides or {}).items()}}
