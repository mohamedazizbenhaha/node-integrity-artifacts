"""Range checks on the real clean series (margin analysis, 2026-11-26; declared in the declared notes before running).

  python -m sim.run_range triplets|pairs        (from the repository root)

Why: every downward ramp above about 16 delta drives the reading to zero inside the 14-day window, and none of the ten
detectors is a plain plausibility check. Three range checks are added, with the same segments, splits, onsets, window,
ramp grid, scoring (triplets: attacked unit; pairs: either unit) and bootstrap as sim/run_real_ext.py:

  floor   alarm when a block reading falls below 5 mV (the dataset's own "usable" floor, real.load_segment). Fixed, not
          calibrated (no false alarm on usable data by construction).
  level   |log(V / V_ref)|, V_ref = the unit's training median; one-sided Shewhart, threshold calibrated on the pooled
          calibration parts to 1/30 alarms per unit-day (ARL0 = 30 d), like every other detector.
  rate    |log V(t) - log V(t - 1 d)| (block nearest to one day earlier, same segment, within 0.02 d; otherwise 0);
          one-sided Shewhart, calibrated as `level`.

Output: sim/out/real_range_<group>.json (thresholds, held-out false-alarm rates, rho per check and sign, records).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from sim import real as R
from sim.run_desk import rho_star
from sim.run_real import SEED, TARGET
from sim.run_real_ext import RATIOS_EXT

OUT = R.ROOT / "sim" / "out"
CHECKS = ["floor", "zero", "level", "rate"]
FLOOR_V = 0.005
FORM = "add"


def lag_index(t, lag=1.0, tol=0.02):
    j = np.searchsorted(t, t - lag)
    j = np.clip(j, 0, t.size - 1)
    jl = np.clip(j - 1, 0, t.size - 1)
    j = np.where(np.abs(t[jl] - (t - lag)) < np.abs(t[j] - (t - lag)), jl, j)
    ok = np.abs(t[j] - (t - lag)) <= tol
    return j, ok


def stats(V, seg, vref):
    """V: (S, n, nb). Returns dict of (S, n, nb) statistics."""
    lv = np.log(np.clip(V, 1e-4, None))
    j, ok = lag_index(seg["t"])
    rate = np.abs(lv - lv[..., j]) * ok
    return {"floor": (V < FLOOR_V).astype(float),       # > 0.5 means alarm
            "zero": (V <= 0.0).astype(float),
            "level": np.abs(lv - np.log(vref)[None, :, None]),
            "rate": rate}


def alarms(stat, h, seg, start):
    return R.alarms_runs(stat, h, "shewhart", seg["block"], start)


def main(argv=None):
    argv = argv or sys.argv[1:]
    group = argv[0]
    global FORM
    FORM = argv[1] if len(argv) > 1 else "add"
    pair = group == "pairs"
    segs = R.load_group(group)
    sps = [R.split(s) for s in segs]
    vrefs = [np.median(s["V"][:, sp["train"]], axis=1) for s, sp in zip(segs, sps)]
    clean = [stats(s["V"][None], s, v) for s, v in zip(segs, vrefs)]
    ud_cal = sum(sp["calib"].sum() * R.BLK_D * s["V"].shape[0] for s, sp in zip(segs, sps))
    ud_test = sum(sp["test"].sum() * R.BLK_D * s["V"].shape[0] for s, sp in zip(segs, sps))

    def count(c, h, which):
        n = 0
        for s, sp, st in zip(segs, sps, clean):
            a = alarms(st[c], h, s, sp[f"{which}_start"])
            n += int((a & sp[which][None, None]).sum())
        return n

    thr, info = {"floor": 0.5, "zero": 0.5}, {}
    for c in ("level", "rate"):
        lo, hi = np.log(1e-4), np.log(10.0)
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if count(c, np.exp(mid), "calib") / ud_cal > TARGET:
                lo = mid
            else:
                hi = mid
        thr[c] = float(np.exp(hi))
    for c in CHECKS:
        info[c] = dict(h=thr[c], calib_rate=count(c, thr[c], "calib") / ud_cal,
                       heldout_rate=count(c, thr[c], "test") / ud_test)
    print(group, "thresholds", {c: round(v, 4) for c, v in thr.items()},
          "held-out FA", {c: round(v["heldout_rate"], 3) for c, v in info.items()}, flush=True)

    recs = []
    for si, (s, sp, vref) in enumerate(zip(segs, sps, vrefs)):
        n = s["V"].shape[0]
        for k in range(n):
            for t0 in R.onsets(s, sp):
                win_end = min(t0 + 14.0, s["t"][-1])
                w = (s["t"] >= t0) & (s["t"] <= win_end)
                tw = s["t"][w]
                labs, Vs = [], []
                for sgn in (-1, 1):
                    for r in RATIOS_EXT:
                        labs.append((sgn, r))
                        if FORM == "add":
                            Vs.append(R.attack(s, k, "ramp", t0, sgn * r * R.DELTA * vref[k]))
                        else:  # multiplicative: V * (1 + sgn r delta (t - t0)), floored at 1e-6 of the reading
                            Vm = s["V"].copy()
                            f = 1 + sgn * r * R.DELTA * np.clip(s["t"] - t0, 0, None)
                            Vm[k] = Vm[k] * np.maximum(f, 1e-6)
                            Vs.append(Vm)
                st = stats(np.stack(Vs), s, vref)
                for c in CHECKS:
                    a = alarms(st[c], thr[c], s, sp["test_start"])[:, :, w]
                    a = a.any(axis=1) if pair else a[:, k]
                    for jj, (sgn, r) in enumerate(labs):
                        first = np.flatnonzero(a[jj])
                        recs.append(dict(seg=si, unit=k, t0=t0, window_d=win_end - t0, a1=sgn, a2=r, detector=c,
                                         detected=bool(first.size),
                                         delay_d=float(tw[first[0]] - t0) if first.size else float("nan")))
    df = pd.DataFrame(recs)
    rng = np.random.default_rng(SEED)
    rho = {}
    nseg = len(segs)
    for c in CHECKS:
        for sgn in (-1, 1):
            sub = df[(df.detector == c) & (df.a1 == sgn)]
            hits = np.zeros((nseg, len(RATIOS_EXT)))
            cnt = np.zeros_like(hits)
            for (si, r), g in sub.groupby(["seg", "a2"]):
                hits[si, RATIOS_EXT.index(r)] += g.detected.sum()
                cnt[si, RATIOS_EXT.index(r)] += len(g)
            P = hits.sum(0) / np.maximum(cnt.sum(0), 1)
            boot = []
            for _ in range(2000):
                b = rng.integers(0, nseg, nseg)
                boot.append(rho_star(RATIOS_EXT, hits[b].sum(0) / np.maximum(cnt[b].sum(0), 1), 0.9))
            lo, hi = np.quantile(boot, [0.025, 0.975], method="inverted_cdf")
            rho[f"{c}|{sgn:+d}"] = dict(P=P.round(3).tolist(), rho_star=rho_star(RATIOS_EXT, P, 0.9),
                                        ci=[float(lo), float(hi)], n_trials=int(cnt.sum(0)[0]))
            print(f"  {c:6s} {sgn:+d} rho*={rho[f'{c}|{sgn:+d}']['rho_star']:.3g} CI={[round(x, 2) for x in (lo, hi)]} "
                  f"P={P.round(2).tolist()}", flush=True)
    json.dump(dict(group=group, form=FORM, ratios=RATIOS_EXT, thresholds=info, rho=rho, records=recs),
              open(OUT / f"real_range_{group}_{FORM}.json", "w"), default=float)
    return 0


if __name__ == "__main__":
    sys.exit(main())
