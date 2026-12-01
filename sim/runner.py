"""Run helpers shared by the desk run, the full grid and the tests (process-pool friendly)."""
from __future__ import annotations

import numpy as np

from . import attacks, cell, config
from . import detectors as D


def make(seed: int, overrides: dict | None = None, regime: str = "moving"):
    p = config.load(overrides)
    run = cell.simulate(p, np.random.default_rng(seed), regime)
    B = cell.blocks(run)
    M = D.fit(run, B, p, seed=seed)
    return p, run, B, M


def clean_job(args):
    """Statistics of every detector on one clean run (float32), for calibration or false-alarm checks."""
    seed, overrides, regime = args
    p, run, B, M = make(seed, overrides, regime)
    st = D.statistics(M, B["y"][None], [run["codes"]])
    return dict(seed=seed, start=M["start"], t_d=B["t_d"].astype(np.float32),
                stats={k: v[0].astype(np.float32) for k, v in st.items()},
                ctx_ev=M["ctx_ev"], ctx_w=M["ctx_w"], events=run["events"])


def stack_clean(results: list[dict]) -> dict:
    names = results[0]["stats"].keys()
    return {k: np.stack([r["stats"][k] for r in results]) for k in names}


def ramp_job(args):
    """One seed: each of the four reactors attacked in turn with every ramp rate and sign.
    Returns one record per (reactor, ratio, sign, detector)."""
    seed, overrides, regime, ratios, signs, thresholds, which, all4 = args
    p, run, B, M = make(seed, overrides, regime)
    rng = np.random.default_rng(seed + 7_777_777)
    tm = p["timing"]
    delta_V = abs(p["drift"]["delta_per_day"]) * p["cell"]["V_ref_V"]
    if delta_V == 0:  # no drift: ratios are read against the literature drift rate
        delta_V = 0.0045 * p["cell"]["V_ref_V"]
    t_d = B["t_d"]
    recs = []
    targets = [[0, 1, 2, 3]] if all4 else [[k] for k in range(4)]
    for tgt in targets:
        t0_d = rng.uniform(*tm["onset_days"])
        k = tgt[0]
        series, keys = [], []
        for sgn in signs:
            for ratio in ratios:
                rho = sgn * ratio * delta_V
                cd = attacks.ramp(run, tgt if all4 else k, t0_d * 86400.0, rho)
                series.append(cd)
                keys.append((sgn, ratio))
        Y = np.stack([cell.blocks(run, cd)["y"] for cd in series])
        base = sorted({w for n in which for w in n.split("+")})
        st = D.statistics(M, Y, series if "fingerprint" in base else None, base)
        half = 0.5 * run["bs"] * run["dt"] / 86400.0  # t_d are block midpoints: score from the block holding the onset
        win = (t_d + half >= t0_d) & (t_d < t0_d + tm["detect_window_days"])
        for name in which:
            a = combined_alarms(st, name, thresholds, M["start"], k)
            for j, (sgn, ratio) in enumerate(keys):
                hit = np.flatnonzero(a[j] & win)
                recs.append(dict(seed=seed, reactor=k, t0_d=t0_d, sign=sgn, ratio=ratio, detector=name,
                                 detected=bool(hit.size), delay_d=max(0.0, float(t_d[hit[0]] - t0_d)) if hit.size
                                 else np.nan))
    return recs


def combined_alarms(st: dict, name: str, thresholds: dict, start: int, k: int | None = None):
    """Alarms of a detector, or of an OR-combination 'a+b' whose parts use thresholds 'a@combo'."""
    sl = (slice(None), k) if k is not None else (Ellipsis,)
    if "+" not in name:
        return D.alarms(st[name][sl], thresholds[name], D.kind_of(name), start)
    out = None
    for part in name.split("+"):
        a = D.alarms(st[part][sl], thresholds[f"{part}@combo"], D.kind_of(part), start)
        out = a if out is None else (out | a)
    return out
