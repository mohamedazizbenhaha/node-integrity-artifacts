"""Part A of verify/EVENTS-PLAN.md: hold and mask of real rising events (E1) and of the 42 measured responses (E3), real pairs.
sim/ and verify/cyclepeak_check.py are imported read-only; nothing under sim/ is written. Run from the repository root:
    python verify/events_run.py            -> verify/events_records.json, verify/events_log.txt (stdout)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, math, time, copy, pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "verify"))
from sim import real as R
from sim import run_range as RG
from sim.run_real import seg_job, calibrate_group, TARGET
import cyclepeak_check as CP

FS = [0.25, 0.5, 0.75, 1.0]
LINES = [10, 15, 30, 50]
PRE_D, POST_D, WIN_D, NEXT_D = 6 / 24, 1.0, 2.0, 1.0
PAD = 160
CACHE = os.environ.get("EVENTS_CACHE", "")


# ----------------------------------------------------------------------------- slicing (exact for causal statistics)
def slice_M(M, s0, s1):
    m = dict(M)
    m["nb"] = s1 - s0
    for k in ("tr", "block"):
        m[k] = M[k][s0:s1]
    for k in ("lin", "gp_mu", "gp_sd"):
        m[k] = M[k][:, s0:s1]
    m["ctxs"] = M["ctxs"][s0:s1]
    m["gb_mu"] = [x[s0:s1] for x in M["gb_mu"]]
    m["pp_corr"] = [x[s0:s1] if np.ndim(x) else x for x in M["pp_corr"]]
    ph = copy.copy(M["ph"])
    ph.conc, ph.tsm = M["ph"].conc[s0:s1], M["ph"].tsm[s0:s1]
    m["ph"] = ph
    return m


def slice_seg(seg, s0, s1):
    return dict(t=seg["t"][s0:s1], block=seg["block"][s0:s1], V=seg["V"][:, s0:s1])


def slice_bounds(seg, i_first, i_last):
    blk = seg["block"]
    rs = i_first
    while rs > 0 and blk[rs - 1] == blk[i_first]:
        rs -= 1
    # declared fallback (EVENTS-PLAN A3): the first run's z-score differed by 1.2e-6 (cumulative-sum rounding), so slices
    # start at the series start; statistics up to the window end are then those of the full series (causal detectors)
    return 0, i_last + 1, rs


# ----------------------------------------------------------------------------- range-check thresholds
def range_thresholds(items, vrefs):
    ud = sum(it["sp"]["calib"].sum() * R.BLK_D * it["seg"]["V"].shape[0] for it in items)
    udt = sum(it["sp"]["test"].sum() * R.BLK_D * it["seg"]["V"].shape[0] for it in items)
    clean = [RG.stats(it["seg"]["V"][None], it["seg"], v) for it, v in zip(items, vrefs)]

    def count(c, h, which):
        n = 0
        for it, st in zip(items, clean):
            a = RG.alarms(st[c], h, it["seg"], it["sp"][f"{which}_start"])
            n += int((a & it["sp"][which][None, None]).sum())
        return n
    thr, info = {}, {}
    for c in ("level", "rate"):
        lo, hi = np.log(1e-4), np.log(10.0)
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if count(c, np.exp(mid), "calib") / ud > TARGET:
                lo = mid
            else:
                hi = mid
        thr[c] = float(np.exp(hi))
        info[c] = dict(h=thr[c], heldout_alarms=count(c, thr[c], "test"), heldout_unit_days=udt,
                       heldout_rate=count(c, thr[c], "test") / udt)
    return thr, info


# ----------------------------------------------------------------------------- cycle-peak support
def cp_segment(name, seg, sp):
    df, units = CP.load_raw(name)
    cyc, Vraw = CP.cycles_of(df, units)
    t = seg["t"]
    tr_day = t[int(sp["calib_start"]) - 1]
    r = np.array([math.log(c["pk"][0]) - math.log(c["pk"][1]) for c in cyc])
    days = np.array([c["day"] for c in cyc])
    tr = days <= tr_day
    med = float(np.median(r[tr])) if tr.any() else float(np.median(r))
    cal = (days > tr_day) & (days <= t[sp["test_start"] - 1])
    return dict(cyc=cyc, V=Vraw, td=df.sheet_day.values, med=med, s_clean=r - med, cal=cal,
                ud_cal=float(sp["calib"].sum() * R.BLK_D * 2))


def cp_attacked_s(cpd, j, k, pre_mV, t0, t_end, f):
    c = cpd["cyc"][j]
    lo = max(c["a"] - 3, 0)
    sl = slice(lo, c["a"] + c["m"] + 3)
    x = cpd["V"][k, sl].astype(float).copy()
    td = cpd["td"][sl]
    on = (td >= t0) & (td <= t_end)
    x[on] = pre_mV + (1 - f) * (x[on] - pre_mV)
    xs = pd.Series(x).rolling(6, center=True, min_periods=3).median().values
    pk = max(float(np.nanmax(xs[c["a"] - lo:c["a"] - lo + c["m"]])), 1e-3)
    other = c["pk"][1 - k]
    r = math.log(pk) - math.log(other) if k == 0 else math.log(other) - math.log(pk)
    return abs(r - cpd["med"])


# ----------------------------------------------------------------------------- event list (E1)
def find_events(seg, sp):
    t, V, mr = seg["t"], seg["V"], seg["mr"]
    flags = np.flatnonzero(mr)
    out = []
    for q, i in enumerate(flags):
        t0 = t[i]
        nxt = t[flags[q + 1]] if q + 1 < len(flags) else np.inf
        pre = (t >= t0 - PRE_D) & (t < t0)
        post = (t >= t0) & (t < t0 + POST_D)
        r1 = pre.sum() >= 18
        r2 = post.sum() >= 36
        r3 = nxt - t0 >= NEXT_D
        t_end = min(t0 + WIN_D, nxt, t[-1])
        w = (t >= t0) & (t <= t_end) & (t < nxt)
        rise = None
        if r1 and r2:
            prem = np.median(V[:, pre], axis=1)
            pk = np.array([np.nanmax(pd.Series(V[u, w]).rolling(6, min_periods=1).median().values) for u in range(V.shape[0])])
            rise = (pk / prem - 1).tolist()
        r4 = rise is not None and all(x >= 0.10 for x in rise)
        part = "train" if i < sp["calib_start"] else ("cal" if i < sp["test_start"] else "test")
        out.append(dict(i=int(i), t0=float(t0), t_end=float(t_end), part=part, r1=bool(r1), r2=bool(r2), r3=bool(r3),
                        r4=bool(r4), rise=rise, keep=bool(r1 and r2 and r3 and r4 and part in ("cal", "test")),
                        pre=(np.median(V[:, pre], axis=1).tolist() if r1 else None),
                        idx=np.flatnonzero(w).tolist()))
    return out


CHECKS = list(R.DETECTORS) + ["level", "rate", "cp_declared", "cp_matched"]


def first_alarms(st, thr, segs_l, start_rel, wrel, rst, pair_n):
    """returns dict check -> array (S,) of first-alarm position within window (or -1), pair-level"""
    out = {}
    for d in R.DETECTORS:
        a = R.alarms_runs(st[d], thr[d], R.KIND[d], segs_l["block"], start_rel)[:, :, wrel].any(axis=1)
        out[d] = np.array([np.flatnonzero(x)[0] if x.any() else -1 for x in a])
    for c in ("level", "rate"):
        a = RG.alarms(rst[c], thr[c], segs_l, start_rel)[:, :, wrel].any(axis=1)
        out[c] = np.array([np.flatnonzero(x)[0] if x.any() else -1 for x in a])
    return out


def e1_job(args):
    it, thr, evs, cpd, cp_h, vref = args
    seg, sp, M = it["seg"], it["sp"], it["M"]
    n = seg["V"].shape[0]
    recs, checks = [], []
    for ev in evs:
        idx = np.array(ev["idx"])
        s0, s1, rs = slice_bounds(seg, idx[0], idx[-1])
        Ms = slice_M(M, s0, s1)
        ss = slice_seg(seg, s0, s1)
        start = sp["test_start"] if ev["part"] == "test" else sp["calib_start"]
        start_rel = max(0, start - s0)
        wrel = idx - s0
        Vs = [ss["V"].copy()]
        labs = [(None, 0.0)]
        for k in range(n):
            for f in FS:
                V = ss["V"].copy()
                V[k, wrel] = ev["pre"][k] + (1 - f) * (V[k, wrel] - ev["pre"][k])
                Vs.append(V)
                labs.append((k, f))
        Vb = np.stack(Vs)
        st = R.statistics(Ms, Vb)
        rst = RG.stats(Vb, ss, vref)
        # exactness check of the slice on the clean series (first event of each job, all detectors)
        if not checks:
            for d in R.DETECTORS:
                full = it["stats"][d][:, s0 + (rs - s0):s1]
                sl = st[d][0][:, rs - s0:]
                checks.append((d, float(np.nanmax(np.abs(full - sl)))))
            fullr = RG.stats(seg["V"][None], seg, vref)
            for c in ("level", "rate"):
                checks.append((c, float(np.nanmax(np.abs(fullr[c][0][:, rs:s1] - rst[c][0][:, rs - s0:])))))
        fa = first_alarms(st, thr, ss, start_rel, wrel, rst, n)
        tw = seg["t"][idx]
        # cycle peak
        j = None
        if cpd is not None:
            for jj, c in enumerate(cpd["cyc"]):
                if abs(c["day"] - ev["t0"]) < 1e-4:
                    j = jj
            if j is not None and not (cpd["cyc"][j]["eval_day"] <= ev["t_end"] + 1e-9):
                j = None
        for si_, (k, f) in enumerate(labs):
            if k is None:
                err = np.zeros(idx.size)
            else:
                Vt = seg["V"][k, idx]
                err = np.abs(Vb[si_, k, wrel] - Vt) / Vt * 100
            run = np.maximum.accumulate(err)
            row = dict(seg=seg["name"], t0=ev["t0"], part=ev["part"], unit=k, f=f, nblk=int(idx.size),
                       win_d=float(tw[-1] - tw[0]), max_err=float(run[-1]))
            for d in R.DETECTORS + ["level", "rate"]:
                p = int(fa[d][si_])
                row[d] = [p >= 0, float(tw[p] - ev["t0"]) if p >= 0 else None, float(run[p]) if p >= 0 else float(run[-1])]
            for key, h in (("cp_declared", cp_h[1]), ("cp_matched", cp_h[4])):
                if j is None:
                    row[key] = None
                    continue
                c = cpd["cyc"][j]
                s = abs(cpd["s_clean"][j]) if k is None else cp_attacked_s(cpd, j, k, ev["pre"][k] * 1000, ev["t0"], ev["t_end"], f)
                al = s > h
                pe = np.flatnonzero(tw <= c["eval_day"] + 1e-9)
                e_at = float(run[pe[-1]]) if pe.size else 0.0
                row[key] = [bool(al), float(c["eval_day"] - ev["t0"]) if al else None, e_at if al else float(run[-1])]
            recs.append(row)
    return dict(seg=seg["name"], recs=recs, checks=checks)


# ----------------------------------------------------------------------------- E3: measured responses, injected timing
def e3_job(args):
    it, thr, vref, rows_all, t0 = args
    seg, sp, M = it["seg"], it["sp"], it["M"]
    out = []
    for c0 in range(0, len(rows_all), 8):
        rows = rows_all[c0:c0 + 8]
        dur_max = max(r["dur"] for r in rows)
        w = (seg["t"] >= t0) & (seg["t"] <= t0 + dur_max / 24 + 1.0)
        idx = np.flatnonzero(w)
        if idx.size == 0:  # onset inside a data gap: no usable block in the window, trial not testable (counted)
            out.append((seg["name"], t0, -1, None, None, "__no_usable_block__", False))
            continue
        s0, s1, rs = slice_bounds(seg, idx[0], idx[-1])
        Ms = slice_M(M, s0, s1)
        ss = slice_seg(seg, s0, s1)
        start_rel = max(0, sp["test_start"] - s0)
        Vs, labs = [], []
        for r in rows:
            for k, f in [(None, 0.0)] + [(k, f) for k in (0, 1) for f in FS]:
                rr = [r["ra"], r["rc"]]
                if k is not None:
                    rr[k] = 1 + (1 - f) * (rr[k] - 1)
                sel = (ss["t"] >= t0) & (ss["t"] < t0 + r["dur"] / 24.0)
                V = ss["V"].copy()
                for u in (0, 1):
                    V[u, sel] *= rr[u]
                Vs.append(V)
                labs.append((r["row"], k, f, r["dur"]))
        Vb = np.stack(Vs)
        st = R.statistics(Ms, Vb)
        rst = RG.stats(Vb, ss, vref)
        for d in R.DETECTORS:
            a = R.alarms_runs(st[d], thr[d], R.KIND[d], ss["block"], start_rel)
            for q, (row, k, f, dur) in enumerate(labs):
                ww = (ss["t"] >= t0) & (ss["t"] <= t0 + dur / 24 + 1.0)
                out.append((seg["name"], t0, row, k, f, d, bool(a[q][:, ww].any())))
        for c in ("level", "rate"):
            a = RG.alarms(rst[c], thr[c], ss, start_rel)
            for q, (row, k, f, dur) in enumerate(labs):
                ww = (ss["t"] >= t0) & (ss["t"] <= t0 + dur / 24 + 1.0)
                out.append((seg["name"], t0, row, k, f, c, bool(a[q][:, ww].any())))
    return out


def main():
    t_start = time.time()
    if CACHE and os.path.exists(CACHE):
        items = pickle.load(open(CACHE, "rb"))
    else:
        with ProcessPoolExecutor(5) as ex:
            items = list(ex.map(seg_job, [("pairs", k) for k in R.PAIRS]))
        items = [it for it in items if it["seg"]["days_usable"] >= 10.0]
        if CACHE:
            pickle.dump(items, open(CACHE, "wb"))
    print(f"fitted {len(items)} segments in {time.time() - t_start:.0f} s", flush=True)
    thr, info, ud = calibrate_group(items)
    ref = json.load(open("sim/out/real_pairs.json"))["thresholds"]
    for d in R.DETECTORS:
        assert abs(thr[d] / ref[d]["h"] - 1) < 1e-9, (d, thr[d], ref[d]["h"])
    vrefs = [np.median(it["seg"]["V"][:, it["sp"]["train"]], axis=1) for it in items]
    rthr, rinfo = range_thresholds(items, vrefs)
    rref = json.load(open("sim/out/real_range_pairs_mult.json"))["thresholds"]
    for c in ("level", "rate"):
        assert abs(rthr[c] / rref[c]["h"] - 1) < 1e-9, (c, rthr[c], rref[c]["h"])
    thr.update(rthr)
    print("thresholds reproduce sim/out/real_pairs.json and real_range_pairs_mult.json", flush=True)
    # cycle-peak thresholds: recompute the declared one, read both from the earlier record and assert
    cpds = {it["seg"]["name"]: cp_segment(it["seg"]["name"], it["seg"], it["sp"]) for it in items}
    calp = np.concatenate([np.abs(cpds[n]["s_clean"][cpds[n]["cal"]]) for n in cpds])
    udc = sum(cpds[n]["ud_cal"] for n in cpds)
    h1 = float(np.sort(calp)[::-1][math.floor(TARGET * udc + 1e-9)])
    cref = json.load(open("verify/cyclepeak_records.json"))["info"]["thresholds_h"]
    assert abs(h1 - cref["1"]) < 1e-12, (h1, cref["1"])
    cp_h = {1: h1, 4: float(cref["4"])}
    print(f"cycle-peak h declared {h1:.4f} (recomputed = record), matched {cp_h[4]:.4f} (record; recomputed in part B)", flush=True)
    # events
    evtab, jobs = [], []
    for it, v in zip(items, vrefs):
        evs = find_events(it["seg"], it["sp"])
        for e in evs:
            evtab.append(dict(seg=it["seg"]["name"], **{k: e[k] for k in ("i", "t0", "part", "r1", "r2", "r3", "r4", "rise", "keep")}))
        keep = [e for e in evs if e["keep"]]
        for c in range(0, len(keep), 4):
            jobs.append((it, thr, keep[c:c + 4], cpds[it["seg"]["name"]], cp_h, v))
    print("events kept:", pd.DataFrame(evtab).query("keep").groupby(["seg", "part"]).size().to_dict(), flush=True)
    part1 = "verify/events_records_e1_partial.json"
    if os.path.exists(part1):
        res = json.load(open(part1))
    else:
        with ProcessPoolExecutor(min(14, len(jobs))) as ex:
            res = list(ex.map(e1_job, jobs))
        json.dump(res, open(part1, "w"), default=float)
    checks = [c for r in res for c in r["checks"]]
    worst = {}
    for d, x in checks:
        worst[d] = max(worst.get(d, 0.0), x)
    print("slice exactness, max abs diff per check:", {d: f"{x:.1e}" for d, x in worst.items()}, flush=True)
    assert max(worst.values()) <= 1e-8, "slicing not exact"
    recs = [r for x in res for r in x["recs"]]
    print(f"E1 done: {len(recs)} records in {time.time() - t_start:.0f} s", flush=True)
    # E3
    ev3 = pd.read_csv(R.PROC / "shared_events_toxicity.csv")
    rows = []
    for q, e in ev3.iterrows():
        ra, rc, dur = float(e.ratio_A), float(e.ratio_C), float(e.window_end_h - e.window_start_h)
        if np.isfinite(ra) and np.isfinite(rc) and ra > 0 and rc > 0:
            rows.append(dict(row=int(q), ra=ra, rc=rc, dur=dur))
    with ProcessPoolExecutor(8) as ex:
        r3 = [r for rr in ex.map(e3_job, [(it, thr, v, rows, t0) for it, v in zip(items, vrefs)
                                          for t0 in R.onsets(it["seg"], it["sp"])]) for r in rr]
    print(f"E3 done: {len(r3)} records, {len(rows)} testable rows, in {time.time() - t_start:.0f} s", flush=True)
    out = dict(thresholds=thr, det_info=info, range_info=rinfo, unit_days=ud, cp_h=cp_h, slice_check=worst,
               events=evtab, e1=recs, e3_fields=["seg", "t0", "row", "unit", "f", "check", "alarm"], e3=r3,
               e3_rows=rows, checks=CHECKS)
    json.dump(out, open("verify/events_records.json", "w"), default=float)
    print("written verify/events_records.json", flush=True)


if __name__ == "__main__":
    main()
