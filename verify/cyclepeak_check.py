"""Check A of verify/RERUN-PLAN-2.md: cycle-peak comparison with the replicate, batch pairs.
Declared before running; sim/ is imported read-only (loader and split only); writes verify/cyclepeak_*.
    python verify/cyclepeak_check.py
"""
import os, sys, json, math
import numpy as np, pandas as pd

sys.path.insert(0, os.getcwd())
from sim import real as R

GRID = [0.25, 0.5, 1, 1.5, 2, 3, 5, 7, 10, 12, 14, 15, 16, 17, 18, 19, 20, 22, 25, 30, 40, 50]
FRACS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
PEAK_BLOCKS = 216          # 1.5 d of 10-minute blocks
TARGET = 1 / 30


def load_raw(name):
    df = pd.read_csv(R.PROC / f"series_{name}_10min.csv")
    if name == "ABRext":
        df = df[pd.to_datetime(df["datetime"]) >= pd.Timestamp("2014-04-10")].reset_index(drop=True)
    units = [c for c in df.columns if c.startswith("V_")]
    assert len(units) == 2
    return df, units


def cycles_of(df, units):
    """cycle list from the clean series, definition of analysis/measure_drift.py cycle_table"""
    ev = np.flatnonzero(df.medium_replacement.values == 1)
    V = np.stack([df[u].values.astype(float) for u in units])
    out = []
    for a, b in zip(ev[:-1], ev[1:]):
        n = b - a
        if n < 72:
            continue
        if df.masked.values[a:b].mean() > 0.2:
            continue
        m = min(n, PEAK_BLOCKS)
        lo = max(a - 3, 0)
        pk = []
        for u in range(2):
            x = pd.Series(V[u, lo:a + m + 3]).rolling(6, center=True, min_periods=3).median().values[a - lo:a - lo + m]
            pk.append(np.nanmax(x))
        if min(pk) < 5.0:
            continue
        out.append(dict(a=a, m=m, day=float(df.sheet_day.values[a]), eval_day=float(df.sheet_day.values[a + m - 1]), pk=pk))
    return out, V


def peak_of(vseries_2d_cols, m):
    """peak of rolling-median over the first m rows; input (rows, ngrid)"""
    x = pd.DataFrame(vseries_2d_cols).rolling(6, center=True, min_periods=3).median().values[3:3 + m]
    return np.nanmax(x, axis=0)


def segment_job(name):
    seg = R.load_segment(name)
    sp = R.split(seg)
    df, units = load_raw(name)
    cyc, V = cycles_of(df, units)
    t = seg["t"]
    h = sp["test_start"]
    tr_day, cal_day0, test_day0 = t[int(sp["calib_start"]) - 1], t[sp["calib_start"]], t[h]
    cal_end = t[h - 1]
    r_clean = np.array([math.log(c["pk"][0]) - math.log(c["pk"][1]) for c in cyc])
    days = np.array([c["day"] for c in cyc])
    train = days <= tr_day
    med = float(np.median(r_clean[train])) if train.any() else float(np.median(r_clean))
    s_clean = r_clean - med
    calib = (days > tr_day) & (days <= cal_end)
    test = days >= test_day0
    vref = np.median(seg["V"][:, sp["train"]], axis=1) * 1000.0  # mV
    td = df.sheet_day.values
    ud_cal = sp["calib"].sum() * R.BLK_D * 2
    ud_test = sp["test"].sum() * R.BLK_D * 2
    # attacked peaks, per trial
    recs = []
    t_end = t[-1]
    ev = np.array([c["eval_day"] for c in cyc])
    for k in range(2):
        for fr in FRACS:
            t0 = float(t[h] + fr * (t_end - t[h]))
            we = min(t0 + 14.0, t_end)
            inwin = np.flatnonzero((ev > t0) & (ev <= we) & (days >= test_day0 - 1e-9))
            # |s| per grid point and form for each cycle in window
            S = {}
            for form in ("add", "mult"):
                S[form] = np.zeros((len(inwin), len(GRID)))
                for ci, j in enumerate(inwin):
                    c = cyc[j]
                    lo = max(c["a"] - 3, 0)
                    sl = slice(lo, c["a"] + c["m"] + 3)
                    d = np.clip(td[sl] - t0, 0, None)[:, None]
                    base = V[:, sl]
                    g = np.array(GRID)[None, :]
                    if form == "add":
                        att = base[k][:, None] - g * R.DELTA * vref[k] * d
                    else:
                        att = base[k][:, None] * np.maximum(1 - g * R.DELTA * d, 1e-6)
                    # peak window starts at a - lo within the slice
                    xs = pd.DataFrame(att).rolling(6, center=True, min_periods=3).median().values
                    pk_att = np.nanmax(xs[c["a"] - lo:c["a"] - lo + c["m"]], axis=0)
                    pk_att = np.maximum(pk_att, 1e-3)
                    # r = log(peak_A) - log(peak_B); unit k carries the attacked peak
                    if k == 0:
                        r = np.log(pk_att) - math.log(c["pk"][1])
                    else:
                        r = math.log(c["pk"][0]) - np.log(pk_att)
                    S[form][ci] = np.abs(r - med)
            # clean window (no attack): same cycles
            sc = np.abs(s_clean[inwin])
            recs.append(dict(seg=name, unit=k, frac=fr, window=we - t0, ncyc=len(inwin), t0=t0,
                             ev=[float(ev[j] - t0) for j in inwin], clean=sc.tolist(),
                             S={f: S[f].tolist() for f in S}))
    return dict(seg=name, med=med, s_clean=s_clean.tolist(), days=days.tolist(), calib=calib.tolist(), test=test.tolist(),
                ud_cal=float(ud_cal), ud_test=float(ud_test), n_cycles=len(cyc), n_train=int(train.sum()),
                n_calib=int(calib.sum()), n_test=int(test.sum()), recs=recs)


def main():
    outs = [segment_job(n) for n in R.PAIRS]
    outs = [o for o in outs if True]
    # calibration: pooled |s| of calibration cycles
    cal = np.concatenate([np.abs(np.array(o["s_clean"])[np.array(o["calib"])]) for o in outs])
    ud_cal = sum(o["ud_cal"] for o in outs)
    ud_test = sum(o["ud_test"] for o in outs)
    thr = {}
    for cnt in (1, 2):
        allowed = math.floor(TARGET * ud_cal / cnt + 1e-9)
        srt = np.sort(cal)[::-1]
        # smallest h with exceedances (> h) <= allowed
        h = srt[allowed] if allowed < len(srt) else 0.0
        thr[cnt] = float(h)
    # diagnostic only (looks at held-out clean cycles, labelled as such): h giving held-out rate = 1/30 per unit-day, counted once
    tst = np.concatenate([np.abs(np.array(o["s_clean"])[np.array(o["test"])]) for o in outs])
    al3 = math.floor(TARGET * sum(o["ud_test"] for o in outs) + 1e-9)
    thr[3] = float(np.sort(tst)[::-1][al3])
    # diagnostic 4 (added after seeing the 0.8 floor of the primary threshold; labelled): h so that the probability of a false
    # alarm inside a clean 14-day trial window (nine onsets, both units) is 0.20, the floor of the common-mode test
    cl = [np.array(r["clean"]) for o in outs for r in o["recs"]]
    for tgt, key in ((0.20, 4),):
        cand = np.sort(np.unique(np.concatenate([c for c in cl if c.size])))
        for h in cand:
            if np.mean([bool((c > h).any()) if c.size else False for c in cl]) <= tgt:
                thr[key] = float(h)
                break
    fa = {}
    for cnt in (1, 2, 3, 4):
        n = sum(int((np.abs(np.array(o["s_clean"])[np.array(o["test"])]) > thr[cnt]).sum()) for o in outs)
        fa[cnt] = (2 if cnt == 2 else 1) * n / ud_test
    info = dict(n_cycles={o["seg"]: o["n_cycles"] for o in outs}, n_train={o["seg"]: o["n_train"] for o in outs},
                n_calib={o["seg"]: o["n_calib"] for o in outs}, n_test={o["seg"]: o["n_test"] for o in outs},
                calib_cycles_pooled=int(len(cal)), ud_cal=ud_cal, ud_test=ud_test, thresholds_h=thr,
                heldout_fa_per_unit_day=fa, medians={o["seg"]: o["med"] for o in outs})
    print(json.dumps(info, indent=1))
    recs = []
    for si, o in enumerate(outs):
        for r in o["recs"]:
            ev = np.array(r["ev"])
            for form in ("mult", "add"):
                S = np.array(r["S"][form])
                for cnt in (1, 2, 3, 4):
                    for gi, g in enumerate(GRID):
                        if S.shape[0]:
                            ex = np.flatnonzero(S[:, gi] > thr[cnt])
                        else:
                            ex = np.array([], int)
                        det = ex.size > 0
                        recs.append([si, r["unit"], r["frac"], form, cnt, g, bool(det),
                                     float(ev[ex[0]]) if det else float("nan"), r["window"], r["ncyc"]])
            # clean window floor
            for cnt in (1, 2, 3, 4):
                c = np.array(r["clean"])
                recs.append([si, r["unit"], r["frac"], "clean", cnt, 0.0, bool((c > thr[cnt]).any()) if c.size else False,
                             float("nan"), r["window"], r["ncyc"]])
    out = dict(grid=GRID, fracs=FRACS, segments=[o["seg"] for o in outs], info=info,
               fields=["seg", "unit", "frac", "form", "count", "r", "detected", "delay_d", "window_d", "ncyc"], records=recs)
    json.dump(out, open("verify/cyclepeak_records.json", "w"), default=float)
    print("records", len(recs))


if __name__ == "__main__":
    main()
