"""Part C of verify/EVENTS-PLAN.md: what the calibration data can say about other ARL0 operating points.
Common-mode test and level check from verify/own_pipeline.py (imported read-only), cycle-peak check from verify/cyclepeak_check.py.
Run from the repository root:  python verify/events_partC.py > verify/events_partC_tables.txt
"""
import os, sys, json, math
import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "verify"))
import own_pipeline as OP
import cyclepeak_check as CP
from sim import real as R

ARL0S = [30, 40, 60, 90, 365]
MEASURE = [30, 40]
G = CP.GRID
FRACS = CP.FRACS
SEED = 20261125


def rho_star(P, tg=0.9):
    ok = np.flatnonzero(np.asarray(P) >= tg)
    if ok.size == 0:
        return math.inf
    i = ok[0]
    if i == 0:
        return G[0]
    f = (tg - P[i - 1]) / (P[i] - P[i - 1])
    return float(np.exp(np.log(G[i - 1]) + f * (np.log(G[i]) - np.log(G[i - 1]))))


def calib_count(items, h, kind):
    n = 0
    for s, sp, st in items:
        a = OP.alarm_all(st[None], h, kind, s, sp["cs"])[0]
        n += int((a & sp["calib"][None]).sum())
    return n


def main():
    segs = [OP.load(n) for n in R.PAIRS]
    segs = [s for s in segs if s["t"].size * OP.BLK >= 10.0]
    sps = [OP.split(s) for s in segs]
    vrefs = [np.median(s["V"][:, sp["train"]], axis=1) for s, sp in zip(segs, sps)]
    sc = [OP.scale_cm(s, sp) for s, sp in zip(segs, sps)]
    cm_items = [(s, sp, (OP.cm_raw(s["V"][None], s["blk"])[0] - m) / sd) for s, sp, (m, sd) in zip(segs, sps, sc)]
    lv_items = [(s, sp, OP.lvl_raw(s["V"][None], v)[0]) for s, sp, v in zip(segs, sps, vrefs)]
    udc = float(sum(sp["calib"].sum() * OP.BLK * s["V"].shape[0] for s, sp in zip(segs, sps)))
    print(f"pairs: calibration unit-days {udc:.1f}; 3 x ARL0 rule supports ARL0 <= {udc / 3:.1f} d")
    outs = [CP.segment_job(n) for n in R.PAIRS]
    calp = np.sort(np.concatenate([np.abs(np.array(o["s_clean"])[np.array(o["calib"])]) for o in outs]))[::-1]
    tstp = np.concatenate([np.abs(np.array(o["s_clean"])[np.array(o["test"])]) for o in outs])
    ud_test_cp = sum(o["ud_test"] for o in outs)
    thr = {}
    print("\nARL0 | 3xARL0 rule | allowed calib. alarms | check: h, calib. alarms, held-out alarms / unit-days = rate (target)")
    for A in ARL0S:
        OP.TARGET = 1.0 / A
        h_cm = OP.calibrate(cm_items, "cusum", 1e-3, 1e7, 40)
        h_lv = OP.calibrate(lv_items, "shewhart", 1e-4, 10.0, 50)
        allowed = math.floor(udc / A + 1e-9)
        h_cp = float(calp[allowed]) if allowed < len(calp) else 0.0
        fa_cm, fa_lv = OP.heldout(cm_items, h_cm, "cusum"), OP.heldout(lv_items, h_lv, "shewhart")
        n_cp = int((tstp > h_cp).sum())
        thr[A] = dict(common=h_cm, level=h_lv, cp=h_cp)
        est = udc >= 3 * A
        print(f"{A:>4} | {'estimable' if est else 'NOT estimable'} ({udc:.0f} vs {3 * A}) | {allowed} |"
              f" common h={h_cm:.1f} cal {calib_count(cm_items, h_cm, 'cusum')} held-out {fa_cm[0]}/{fa_cm[1]:.0f}={fa_cm[2]:.4f};"
              f" level h={h_lv:.3f} cal {calib_count(lv_items, h_lv, 'shewhart')} held-out {fa_lv[0]}/{fa_lv[1]:.0f}={fa_lv[2]:.4f};"
              f" cycle-peak h={h_cp:.3f} cal {int((calp > h_cp).sum())} held-out {n_cp}/{ud_test_cp:.0f}={n_cp / ud_test_cp:.4f}"
              f" (target {1 / A:.4f})")
        if not est:
            print(f"      ARL0 {A}: {allowed} allowed alarm(s); the threshold rests on the {allowed + 1} largest calibration "
                  f"value(s) and is not an estimate of this operating point; no rho* is measured")
    # rho* at the estimable operating points, scaling form, fine grid, 9 onsets
    print("\nrho* (scaling form, downward, fine grid, 9 onsets, pair-level, 14-day window) at the estimable ARL0 values")
    H = {(A, c): np.zeros((len(segs), len(G))) for A in MEASURE for c in ("common", "level")}
    C = np.zeros((len(segs), len(G)))
    for si, (s, sp, v, (m, sd)) in enumerate(zip(segs, sps, vrefs, sc)):
        for k in range(s["V"].shape[0]):
            for fr in FRACS:
                t0 = float(s["t"][sp["ts"]] + fr * (s["t"][-1] - s["t"][sp["ts"]]))
                we = min(t0 + 14, s["t"][-1])
                w = (s["t"] >= t0) & (s["t"] <= we)
                Vb = np.stack([OP.attacked(s, k, t0, -1, r, "mult", v[k]) for r in G])
                cm = (OP.cm_raw(Vb, s["blk"]) - m[None]) / sd[None]
                lv = OP.lvl_raw(Vb, v)
                for A in MEASURE:
                    for c, st, kind in (("common", cm, "cusum"), ("level", lv, "shewhart")):
                        a = OP.alarm_all(st, thr[A][c], kind, s, sp["ts"])[:, :, w]
                        H[(A, c)][si] += a.any(axis=1).any(axis=1)
                C[si] += 1
    res = {}
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, len(segs), len(segs)) for _ in range(2000)]
    for A in MEASURE:
        Hc = np.zeros((len(outs), len(G)))
        Cc = np.zeros_like(Hc)
        for si, o in enumerate(outs):
            for r in o["recs"]:
                S = np.array(r["S"]["mult"])
                for gi in range(len(G)):
                    Hc[si, gi] += bool((S[:, gi] > thr[A]["cp"]).any()) if S.shape[0] else False
                    Cc[si, gi] += 1
        for c, Hm, Cm in (("common", H[(A, "common")], C), ("level", H[(A, "level")], C), ("cycle-peak", Hc, Cc)):
            P = Hm.sum(0) / Cm.sum(0)
            rs = rho_star(P)
            bo = [rho_star(Hm[b].sum(0) / np.maximum(Cm[b].sum(0), 1)) for b in draws]
            lo, hi = np.quantile(bo, [0.025, 0.975], method="inverted_cdf")
            res[f"{A}|{c}"] = dict(rho=rs, boot=[float(lo), float(hi)], P=P.round(3).tolist())
            print(f"  ARL0 {A:>3} {c:10s} rho* {rs:.1f} delta (bootstrap over segments {lo:.1f}-{hi:.1f}); margin vs 10 % "
                  f"{rs / (10 / 6.3):.2f}, vs 50 % {rs / (50 / 6.3):.2f}")
    json.dump(dict(calib_unit_days=udc, thresholds=thr, rho=res), open("verify/events_partC.json", "w"), default=float, indent=1)


if __name__ == "__main__":
    main()
