"""Part B of verify/EVENTS-PLAN.md: cycle-peak comparison with its threshold set on the calibration half only (declared setting),
next to the post-hoc matched variants. New code; verify/cyclepeak_check.py is imported read-only (segment_job, the trial
generator); nothing earlier is overwritten. Run from the repository root:
    python verify/events_partB.py > verify/events_partB_tables.txt
"""
import os, sys, json, math
import numpy as np
from scipy.stats import beta

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "verify"))
from sim import real as R
import cyclepeak_check as CP

TARGET = 1 / 30
LINES = {10: 10 / (14 * 0.45), 15: 15 / (14 * 0.45), 30: 30 / (14 * 0.45), 50: 50 / (14 * 0.45)}
G = CP.GRID
SEED = 20261125


def cp_int(k, n):
    lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def rho_star(P, tg=0.9):
    ok = np.flatnonzero(np.asarray(P) >= tg)
    if ok.size == 0:
        return math.inf
    i = ok[0]
    if i == 0:
        return G[0]
    f = (tg - P[i - 1]) / (P[i] - P[i - 1])
    return float(np.exp(np.log(G[i - 1]) + f * (np.log(G[i]) - np.log(G[i - 1]))))


def thresholds(outs):
    cal = np.concatenate([np.abs(np.array(o["s_clean"])[np.array(o["calib"])]) for o in outs])
    ud_cal = sum(o["ud_cal"] for o in outs)
    ud_test = sum(o["ud_test"] for o in outs)
    thr = {}
    for cnt in (1, 2):
        allowed = math.floor(TARGET * ud_cal / cnt + 1e-9)
        srt = np.sort(cal)[::-1]
        thr[cnt] = float(srt[allowed]) if allowed < len(srt) else 0.0
    tst = np.concatenate([np.abs(np.array(o["s_clean"])[np.array(o["test"])]) for o in outs])
    thr[3] = float(np.sort(tst)[::-1][math.floor(TARGET * ud_test + 1e-9)])
    cl = [np.array(r["clean"]) for o in outs for r in o["recs"]]
    cand = np.sort(np.unique(np.concatenate([c for c in cl if c.size])))
    for h in cand:
        if np.mean([bool((c > h).any()) if c.size else False for c in cl]) <= 0.20:
            thr[4] = float(h)
            break
    return thr, cal, tst, ud_cal, ud_test


def main():
    outs = [CP.segment_job(n) for n in R.PAIRS]
    thr, cal, tst, ud_cal, ud_test = thresholds(outs)
    ref = json.load(open("verify/cyclepeak_records.json"))["info"]["thresholds_h"]
    print("thresholds recomputed:", {k: round(v, 4) for k, v in thr.items()})
    print("equal to verify/cyclepeak_records.json:", all(abs(thr[k] - ref[str(k)]) < 1e-12 for k in thr))
    print(f"calibration cycles pooled {len(cal)}, calibration unit-days {ud_cal:.1f}; held-out cycles {len(tst)}, unit-days {ud_test:.1f}")
    LAB = {1: "AS DECLARED: calibration half only, counted once", 2: "declared sensitivity: calibration half, counted twice",
           3: "post-hoc: set on held-out clean cycles (rate 1/30)", 4: "post-hoc MATCHED: clean 14-day window alarms with prob. 0.20"}
    summary = {}
    for cnt in (1, 2, 3, 4):
        h = thr[cnt]
        n_fa = int((tst > h).sum()) * (2 if cnt == 2 else 1)
        nc = int((cal > h).sum()) * (2 if cnt == 2 else 1)
        # exact interval on the per-cycle exceedance share, expressed per unit-day
        k_c = int((tst > h).sum())
        lo, hi = cp_int(k_c, len(tst))
        f = (2 if cnt == 2 else 1) * len(tst) / ud_test
        print(f"\n=== {LAB[cnt]}  h = {h:.4f}")
        print(f"calibration half: {nc} counted exceedances in {ud_cal:.1f} unit-days = {nc / ud_cal:.4f}/unit-day (target {TARGET:.4f})")
        print(f"held-out half: {n_fa} counted false alarms in {ud_test:.1f} unit-days = {n_fa / ud_test:.4f}/unit-day "
              f"(95 % exact {lo * f:.4f}-{hi * f:.4f}); ratio to target {n_fa / ud_test / TARGET:.2f}")
        for sname, fr in (("3 onsets", [0.10, 0.30, 0.50]), ("9 onsets", CP.FRACS)):
            H = np.zeros((5, len(G)))
            C = np.zeros_like(H)
            floor, rows = [], []
            for si, o in enumerate(outs):
                for r in o["recs"]:
                    if round(r["frac"], 2) not in [round(x, 2) for x in fr]:
                        continue
                    S = np.array(r["S"]["mult"])
                    ev = np.array(r["ev"])
                    c = np.array(r["clean"])
                    floor.append(bool((c > h).any()) if c.size else False)
                    for gi, g in enumerate(G):
                        ex = np.flatnonzero(S[:, gi] > h) if S.shape[0] else np.array([], int)
                        det = ex.size > 0
                        H[si, gi] += det
                        C[si, gi] += 1
                        tt = float(ev[ex[0]]) if det else r["window"]
                        rows.append((g, det, min(g * 0.45 * tt, 100.0)))
            P = H.sum(0) / C.sum(0)
            rs = rho_star(P)
            rng = np.random.default_rng(SEED)
            bo = [rho_star(H[b].sum(0) / np.maximum(C[b].sum(0), 1)) for b in (rng.integers(0, 5, 5) for _ in range(2000))]
            blo, bhi = np.quantile(bo, [0.025, 0.975], method="inverted_cdf")
            loso = [rho_star(np.delete(H, s, 0).sum(0) / np.delete(C, s, 0).sum(0)) for s in range(5)]
            ab, cd = rho_star(H[:4].sum(0) / C[:4].sum(0)), rho_star(H[4] / C[4])
            arr = np.array(rows, float)
            print(f"  [{sname}, {int(C.sum(0)[0])} trials/grid point] floor (clean window alarms) {np.mean(floor):.2f}; "
                  f"rho* {rs:.1f} delta (bootstrap over segments {blo:.1f}-{bhi:.1f}; LOSO {min(loso):.1f}-{max(loso):.1f}; "
                  f"A/B {ab:.1f}, C/D {cd:.1f})")
            print("    margins rho*/line: " + ", ".join(f"{L} %: {rs / v:.2f}" for L, v in LINES.items()))
            for g in (10, 14, 20, 30, 50):
                x = arr[arr[:, 0] == g]
                ea = x[x[:, 1] == 1][:, 2]
                print(f"    {g:>2} delta: P(detect) {x[:, 1].mean():.2f}; attacker passes before the alarm "
                      + " ".join(f"{L}%:{(x[:, 2] >= L).mean():.2f}" for L in LINES)
                      + f"; median error at alarm {np.median(ea) if ea.size else float('nan'):.0f} %")
            summary[f"{cnt}|{sname}"] = dict(h=h, heldout_rate=n_fa / ud_test, floor=float(np.mean(floor)), rho=rs,
                                             boot=[float(blo), float(bhi)], loso=[min(loso), max(loso)], ab=ab, cd=cd)
    json.dump(dict(thresholds=thr, summary=summary, ud_cal=ud_cal, ud_test=ud_test), open("verify/events_partB.json", "w"),
              default=float, indent=1)


if __name__ == "__main__":
    main()
