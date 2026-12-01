"""Margin tables: measured rho* (extended grid) against decision-relevant tolerance lines (the declared notes).

  python -m sim.margin            (from the repository root; reads sim/out/real_ext_*.json and arms_*_ext_summary.json)

Tolerance line in delta units: L = E_tol / (W * delta), W = 14 d, delta = 0.45 %/day. Margin = rho* / L.
Reading error built at rho* over the window: rho* * delta * W. Writes sim/out/margin.json and prints markdown tables.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"
DELTA = 0.45   # %/day
W = 14.0       # days
TOL = {"10 %": 10.0, "15 %": 15.0, "30 %": 30.0, "50 %": 50.0}
NAMES = {"zscore": "z-score", "cusum_raw": "CUSUM on raw", "common": "common-mode test", "linres": "linear residual",
         "kalman": "Kalman innovation", "pasad": "PASAD", "gpres": "GP residual", "gpvar": "GP variance (neg. control)",
         "arm_peer": "arm 1 learned peer", "arm_greybox": "arm 2 grey-box GP", "arm_physpeer": "arm 3 physics-informed peer"}


def line(e):
    return e / (W * DELTA)


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and math.isinf(x)):
        return "—"
    return f"{x:.{nd}g}" if x < 10 else f"{x:.0f}" if x >= 100 else f"{x:.1f}"


def rho_str(s, top):
    r, (lo, hi) = s["rho_star"], s["ci"]
    if math.isinf(r):
        return f"> {top:g} (censored)"
    hs = f"> {top:g}" if math.isinf(hi) else fmt(hi)
    return f"{fmt(r)} ({fmt(lo)}–{hs})"


def margin_str(s, top, e):
    L = line(e)
    r, (lo, hi) = s["rho_star"], s["ci"]
    if math.isinf(r):
        return f"> {top / L:.1f}"
    hs = f"> {top / L:.1f}" if math.isinf(hi) else f"{hi / L:.1f}"
    return f"{r / L:.1f} ({lo / L:.1f}–{hs})"


def table(rho, top, dets, sign, label):
    rows = [f"**{label}, {'hidden (downward)' if sign == -1 else 'against (upward)'} sign**", "",
            "| Detector | ρ\\* / δ (95 % interval) | reading error at ρ\\* in 14 d | margin vs 10 % | vs 15 % | vs 30 % | vs 50 % |",
            "|---|---|---|---|---|---|---|"]
    for d in dets:
        k = f"{d}|{sign:+d}"
        if k not in rho:
            continue
        s = rho[k]
        err = "—" if math.isinf(s["rho_star"]) else f"{s['rho_star'] * DELTA * W:.0f} %"
        if math.isinf(s["rho_star"]):
            err = f"> {top * DELTA * W:.0f} %"
        rows.append(f"| {NAMES.get(d, d)} | {rho_str(s, top)} | {err} | " +
                    " | ".join(margin_str(s, top, TOL[t]) for t in TOL) + " |")
    return "\n".join(rows)


def passing(recs, dets, ratios, sign=-1):
    """P(the falsified reading passes the tolerance line E before any alarm), per detector and ramp rate.
    A trial passes E if r*delta*t reaches E (t = alarm delay, or the window if no alarm), with the error capped at
    100 % for a downward ramp (the reading cannot go below zero)."""
    import numpy as np
    out = {}
    for d in dets:
        row = {}
        for E in (10.0, 50.0):
            ps = []
            for r in ratios:
                sub = [x for x in recs if x["detector"] == d and x["a1"] == sign and x["a2"] == r]
                ok = 0
                for x in sub:
                    t = x["delay_d"] if x["detected"] and x["delay_d"] == x["delay_d"] else x["window_d"]
                    err = r * DELTA * t
                    if sign == -1:
                        err = min(err, 100.0)
                    ok += err >= E
                ps.append(ok / max(len(sub), 1))
            row[E] = ps
        out[d] = row
    return out


def main():
    res = {"lines_delta": {t: line(e) for t, e in TOL.items()}}
    print("Tolerance lines (delta):", {t: round(line(e), 3) for t, e in TOL.items()})
    for g in ("triplets", "pairs"):
        p = OUT / f"real_ext_{g}.json"
        if not p.exists():
            continue
        d = json.load(open(p))
        top = max(d["ratios"])
        dets = list(NAMES)
        res[g] = d["rho"]
        for sgn in (-1, 1):
            print(table(d["rho"], top, dets, sgn, f"Real {g}"), "\n")
        print("P (hidden) per grid", d["ratios"])
        for k in dets:
            print(f"  {k:13s}", d["rho"][f"{k}|-1"]["P"], "n =", d["rho"][f"{k}|-1"]["n_trials"])
        if "delay_d" in d["records"][0]:
            pp = passing(d["records"], dets, d["ratios"])
            res[g + "_passing"] = pp
            print("P(downward falsification passes E before alarm), grid", d["ratios"])
            for k in dets:
                print(f"  {k:13s} E=10:", [round(x, 2) for x in pp[k][10.0]], " E=50:", [round(x, 2) for x in pp[k][50.0]])
        print("thresholds held-out FA:", {k: round(v["heldout_rate"], 3) for k, v in d["thresholds"].items()})
        w = sorted(d["windows_d"])
        print("windows: median", w[len(w) // 2], "min", w[0], "max", w[-1], "\n")
    for c in ("measured_high", "measured_low", "unshared0.75"):
        p = OUT / f"arms_{c}_ext_summary.json"
        if not p.exists():
            continue
        d = json.load(open(p))
        top = max(d["ratios"])
        res[f"sim_{c}"] = d["summary"]
        print(f"[{c}] held-out ARL0:", {k: round(v, 1) for k, v in d["heldout_arl0"].items()}, "reported", d["reported"])
        for sgn in (-1, 1):
            print(table(d["summary"], top, d["reported"], sgn, f"Simulator {c}"), "\n")
        for k in d["reported"]:
            print(f"  {k:13s}", [round(x, 2) for x in d["summary"][f"{k}|-1"]["P"]])
    json.dump(res, open(OUT / "margin.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
