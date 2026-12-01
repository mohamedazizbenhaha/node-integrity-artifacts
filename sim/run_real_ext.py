"""Extended ramp grid on the real clean series (margin analysis, 2026-11-26; the declared notes).

  python -m sim.run_real_ext triplets|pairs     (from the repository root)

Same segments, splits, models, detectors, arms, false-alarm calibration (ARL0 = 30 d, pooled over the group's
calibration parts), 14-day window, onsets and scoring as sim/run_real.py (the real-data protocol). The only change:
the ramp grid is extended above 10 delta so that rho* is measured instead of censored at the old grid edge. The old
grid points are rerun too, as a reproducibility check against sim/out/real_<group>.json. Ramps only (bias, stuck-at,
replay and the event test are unchanged and not rerun). Nothing else is retuned.

Output: sim/out/real_ext_<group>.json.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

from sim import real as R  # noqa: E402
from sim.run_real import OUT, SEED, calibrate_group, detected, rho_table, seg_job  # noqa: E402
import sim.run_real as RR  # noqa: E402

FORM = "add"
RATIOS_EXT = [0.25, 0.5, 1, 1.5, 2, 3, 5, 7, 10, 14, 20, 30, 40, 50]


def ramp_seg(args):
    si, it, thr, pair, form = args
    seg, sp, M = it["seg"], it["sp"], it["M"]
    n = seg["V"].shape[0]
    recs = []
    for k in range(n):
        vref = float(np.median(seg["V"][k, sp["train"]]))
        for t0 in R.onsets(seg, sp):
            win_end = min(t0 + 14.0, seg["t"][-1])
            labs, Vs = [], []
            for sgn in (-1, 1):
                for r in RATIOS_EXT:
                    labs.append((sgn, r))
                    if form == "add":
                        Vs.append(R.attack(seg, k, "ramp", t0, sgn * r * R.DELTA * vref))
                    else:  # multiplicative: V * (1 + sgn r delta (t - t0)), floored at 1e-6 of the reading
                        Vm = seg["V"].copy()
                        f = 1 + sgn * r * R.DELTA * np.clip(seg["t"] - t0, 0, None)
                        Vm[k] = Vm[k] * np.maximum(f, 1e-6)
                        Vs.append(Vm)
            st = R.statistics(M, np.stack(Vs))
            w = (seg["t"] >= t0) & (seg["t"] <= win_end)
            tw = seg["t"][w]
            for d in R.DETECTORS:
                hit = detected(st, d, thr, it, k, t0, win_end, pair)
                a = R.alarms_runs(st[d], thr[d], R.KIND[d], seg["block"], sp["test_start"])[:, :, w]
                a = a.any(axis=1) if pair else a[:, k]
                for j, (sgn, r) in enumerate(labs):
                    first = np.flatnonzero(a[j])
                    recs.append(dict(seg=si, segname=seg["name"], unit=k, t0=t0, window_d=win_end - t0,
                                     attack="ramp", a1=sgn, a2=r, detector=d, detected=bool(hit[j]),
                                     delay_d=float(tw[first[0]] - t0) if first.size else float("nan")))
    return recs


def main(argv=None):
    argv = argv or sys.argv[1:]
    group = argv[0]
    global FORM
    FORM = argv[1] if len(argv) > 1 else "add"
    pair = group == "pairs"
    keys = R.PAIRS if pair else R.TRIPLETS
    t = time.time()
    with ProcessPoolExecutor(len(keys)) as ex:
        items = list(ex.map(seg_job, [(group, k) for k in keys]))
    items = [it for it in items if it["seg"]["days_usable"] >= 10.0]
    print(f"{group}: {len(items)} segments fitted in {time.time() - t:.0f} s", flush=True)
    thr, info, ud = calibrate_group(items)
    with ProcessPoolExecutor(len(items)) as ex:
        recs = [r for rr in ex.map(ramp_seg, [(si, it, thr, pair, FORM) for si, it in enumerate(items)]) for r in rr]
    RR.RATIOS = RATIOS_EXT  # rho_table reads the module-level grid
    rt = rho_table(recs, len(items))
    windows = sorted({(r["seg"], r["unit"], r["t0"]): r["window_d"] for r in recs}.values())
    res = dict(group=group, ratios=RATIOS_EXT, thresholds=info, unit_days=ud, rho=rt,
               windows_d=windows, segments=[it["seg"]["name"] for it in items], records=recs)
    suffix = "" if FORM == "add" else "_mult"
    res["form"] = FORM
    with open(OUT / f"real_ext_{group}{suffix}.json", "w") as f:
        json.dump(res, f, default=float)
    print(f"{group} done in {time.time() - t:.0f} s", flush=True)
    for key, s in rt.items():
        print(f"  {key:16s} rho*={s['rho_star']:.3g} CI={[round(x, 2) for x in s['ci']]} P={s['P']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
