"""Bench schedules: the still regime and the moving regime (doses, pH and conductivity steps,
temperature levels), as event lists in hours from the start of the run.

Design: standard additions on one fill, operator slots, batch as a block, a period hour by hour,
temperature levels.
"""
from __future__ import annotations

import numpy as np


def slot_times_h(run_days: float, slots_h: list[float]):
    """Operator slot times in hours from t = 0 (t = 0 is the first slot of day 0)."""
    first = slots_h[0]
    out = []
    day = 0
    while True:
        for s in slots_h:
            t = day * 24.0 + (s - first)
            if t >= run_days * 24.0:
                return out
            out.append(t)
        day += 1


def build(p: dict, rng: np.random.Generator, regime: str) -> list[dict]:
    """Return the event list. Each event: {'t_h', 'kind': 'fill' | 'dose', ...}.

    fill: new water at a context (pH, salt offset, T target, background S_b, batch conductivity, DO).
    dose: standard addition of `dose` mg COD/L (0 = sham, still logged as an injection).
    """
    sc, w = p["schedule"], p["water"]
    slots = slot_times_h(p["timing"]["run_days"], sc["slots_h"])
    events: list[dict] = []
    i, period = 0, 0
    batch = None
    ctx_perm = None
    while i < len(slots):
        if period % sc["periods_per_batch"] == 0:
            lo, hi = w["background_mgCOD_L"]
            klo, khi = w["kappa_batch_mS_cm"]
            dlo, dhi = w["DO_mg_L"]
            batch = dict(S_b=rng.uniform(lo, hi), kappa_b=rng.uniform(klo, khi), DO=rng.uniform(dlo, dhi),
                         batch=period // sc["periods_per_batch"])
            # each batch holds one of each pH, salt and temperature level (project notes, sec. 6)
            ctx_perm = (rng.permutation(sc["pH_levels"]), rng.permutation(sc["salt_offset_mS_cm"]),
                        rng.permutation(sc["T_levels_C"]))
        j = period % sc["periods_per_batch"]
        if regime == "moving":
            ctx = dict(pH=float(ctx_perm[0][j]), salt=float(ctx_perm[1][j]), T=float(ctx_perm[2][j]))
        elif regime == "still":
            ctx = dict(sc["still_context"])
            ctx = dict(pH=float(ctx["pH"]), salt=float(ctx["salt"]), T=float(ctx["T"]))
        else:
            raise ValueError(regime)
        events.append(dict(t_h=slots[i], kind="fill", period=period, **ctx, **batch))
        i += 1 + sc["settle_slots"]
        if regime == "moving":
            levels = list(sc["doses_mgCOD_L"])
            doses = levels + list(rng.choice(levels, sc["steps_per_period"] - len(levels)))
            doses = list(rng.permutation(doses))
            cum = 0.0
            for d in doses:
                if i >= len(slots):
                    break
                if cum + d > sc["cap_mgCOD_L"]:
                    d = max(x for x in levels if cum + x <= sc["cap_mgCOD_L"])
                cum += d
                events.append(dict(t_h=slots[i], kind="dose", dose=float(d), period=period))
                i += 1
        else:
            i += sc["steps_per_period"]  # holds: the slots pass with nothing injected
        period += 1
    return events
