"""Descriptive addition L3 of verify/EVENTS-PLAN.md (after Part A results were read; no threshold, check or rule changed):
time after onset at which the attacker's error first reaches each tolerance line, E1-test, per attack form.
    python verify/events_crossing.py > verify/events_crossing.txt"""
import os, sys
import numpy as np
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "verify"))
from sim import real as R
import events_run as E
out = {f: {L: [] for L in E.LINES} for f in E.FS}
n = 0
for name in R.PAIRS:
    seg = R.load_segment(name); sp = R.split(seg)
    for ev in E.find_events(seg, sp):
        if not (ev["keep"] and ev["part"] == "test"):
            continue
        n += 1
        idx = np.array(ev["idx"]); tw = seg["t"][idx]
        for k in range(2):
            V = seg["V"][k, idx]
            for f in E.FS:
                err = np.abs(ev["pre"][k] + (1 - f) * (V - ev["pre"][k]) - V) / V * 100
                for L in E.LINES:
                    j = np.flatnonzero(err >= L)
                    out[f][L].append((tw[j[0]] - ev["t0"]) * 24 if j.size else np.nan)
print(f"E1-test: {n} events, {2 * n} trials; hours from onset to the first block with error >= line (median [IQR]; share reached)")
for f in E.FS:
    print(f"f={f}: " + "; ".join(
        f"{L} %: {np.nanmedian(x):.1f} h [{np.nanpercentile(x, 25):.1f}-{np.nanpercentile(x, 75):.1f}] ({np.mean(np.isfinite(x)):.2f})"
        if np.isfinite(x).any() else f"{L} %: never" for L, x in ((L, np.array(v)) for L, v in out[f].items())))
