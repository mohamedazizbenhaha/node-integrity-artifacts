"""Declared re-run (verify/RERUN-PLAN.md): finer grid, nine onsets, all detectors, arms and range checks, real pairs.
Uses sim/ read-only (imports only); writes verify/rerun_fine_records.json.  Run from the repository root:
    python verify/rerun_fine.py
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.getcwd())
from sim import real as R
from sim.run_real import calibrate_group, seg_job, TARGET
from sim import run_range as RG

GRID = [0.25, 0.5, 1, 1.5, 2, 3, 5, 7, 10, 12, 14, 15, 16, 17, 18, 19, 20, 22, 25, 30, 40, 50]
FRACS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
CHECKS = ["floor", "zero", "level", "rate"]


def range_thresholds(items, vrefs):
    ud = sum(it["sp"]["calib"].sum() * R.BLK_D * it["seg"]["V"].shape[0] for it in items)
    clean = [RG.stats(it["seg"]["V"][None], it["seg"], v) for it, v in zip(items, vrefs)]

    def count(c, h, which):
        n = 0
        for it, st in zip(items, clean):
            a = RG.alarms(st[c], h, it["seg"], it["sp"][f"{which}_start"])
            n += int((a & it["sp"][which][None, None]).sum())
        return n
    thr = {"floor": 0.5, "zero": 0.5}
    for c in ("level", "rate"):
        lo, hi = np.log(1e-4), np.log(10.0)
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if count(c, np.exp(mid), "calib") / ud > TARGET:
                lo = mid
            else:
                hi = mid
        thr[c] = float(np.exp(hi))
    udt = sum(it["sp"]["test"].sum() * R.BLK_D * it["seg"]["V"].shape[0] for it in items)
    fa = {c: count(c, thr[c], "test") / udt for c in CHECKS}
    return thr, fa


def job(args):
    si, it, thr, rthr = args
    seg, sp, M = it["seg"], it["sp"], it["M"]
    t = seg["t"]
    n = seg["V"].shape[0]
    vref = np.median(seg["V"][:, sp["train"]], axis=1)
    h = sp["test_start"]
    recs = []
    for k in range(n):
        for fr in FRACS:
            t0 = float(t[h] + fr * (t[-1] - t[h]))
            we = min(t0 + 14.0, t[-1])
            w = (t >= t0) & (t <= we)
            tw = t[w]
            for form in ("add", "mult"):
                Vs = []
                for r in GRID:
                    V = seg["V"].copy()
                    d = np.clip(t - t0, 0, None)
                    if form == "add":
                        V[k] = V[k] - r * R.DELTA * vref[k] * d
                    else:
                        V[k] = V[k] * np.maximum(1 - r * R.DELTA * d, 1e-6)
                    Vs.append(V)
                Vb = np.stack(Vs)
                al = {}
                st = R.statistics(M, Vb)
                for dname in R.DETECTORS:
                    al[dname] = R.alarms_runs(st[dname], thr[dname], R.KIND[dname], seg["block"], h)
                rs = RG.stats(Vb, seg, vref)
                for c in CHECKS:
                    al[c] = RG.alarms(rs[c], rthr[c], seg, h)
                for dname, a in al.items():
                    ap = a[:, :, w].any(axis=1)  # pair-level
                    for j, r in enumerate(GRID):
                        f = np.flatnonzero(ap[j])
                        recs.append([si, k, fr, form, r, dname, bool(f.size),
                                     float(tw[f[0]] - t0) if f.size else float("nan"), float(we - t0)])
    return recs


def main():
    t = time.time()
    with ProcessPoolExecutor(5) as ex:
        items = list(ex.map(seg_job, [("pairs", k) for k in R.PAIRS]))
    items = [it for it in items if it["seg"]["days_usable"] >= 10.0]
    print("fitted", [it["seg"]["name"] for it in items], round(time.time() - t), "s", flush=True)
    thr, info, ud = calibrate_group(items)
    vrefs = [np.median(it["seg"]["V"][:, it["sp"]["train"]], axis=1) for it in items]
    rthr, rfa = range_thresholds(items, vrefs)
    print("common h", thr["common"], "level h", rthr["level"], "range FA", rfa, flush=True)
    with ProcessPoolExecutor(5) as ex:
        recs = [r for rr in ex.map(job, [(si, it, thr, rthr) for si, it in enumerate(items)]) for r in rr]
    out = dict(grid=GRID, fracs=FRACS, segments=[it["seg"]["name"] for it in items],
               thresholds={k: v["h"] for k, v in info.items()} | rthr,
               heldout_fa={k: v["heldout_rate"] for k, v in info.items()} | rfa,
               fields=["seg", "unit", "frac", "form", "r", "det", "detected", "delay_d", "window_d"], records=recs)
    json.dump(out, open("verify/rerun_fine_records.json", "w"), default=float)
    print("done", round(time.time() - t), "s", len(recs), "records", flush=True)


if __name__ == "__main__":
    main()
