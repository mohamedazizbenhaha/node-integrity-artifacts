"""Run every detector and arm on the real clean series under the real-data protocol.

  python -m sim.run_real          (from the repository root)

Outputs: sim/out/real_<group>.json (thresholds, false alarms, rho* per detector, attack and event tables) and
sim/out/real_summary.json (outcome classes). Results are written up in the declared notes.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sim import real as R  # noqa: E402
from sim import detectors as D  # noqa: E402
from sim.run_desk import rho_star  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
RATIOS = [0.25, 0.5, 1, 1.5, 2, 3, 5, 10]
SEED = 20261125
TARGET = 1.0 / R.ARL0


def seg_job(args):
    group, key = args
    seg = R.load_segment(*key) if isinstance(key, tuple) else R.load_segment(key)
    sp = R.split(seg)
    M = R.fit(seg, sp, seed=SEED)
    st = R.statistics(M, seg["V"][None])
    return dict(group=group, key=key, seg=seg, sp=sp, M=M, stats={k: v[0] for k, v in st.items()})


def count_alarms(stat, h, kind, block, start, mask):
    a = R.alarms_runs(stat, h, kind, block, start)
    return int((a & mask[None]).sum())


def calibrate_group(items):
    """Protocol sec. 2: one threshold per detector, pooled over the group's calibration parts."""
    thr, info = {}, {}
    ud_cal = sum(it["sp"]["calib"].sum() * R.BLK_D * it["seg"]["V"].shape[0] for it in items)
    ud_test = sum(it["sp"]["test"].sum() * R.BLK_D * it["seg"]["V"].shape[0] for it in items)
    for d in R.DETECTORS:
        kind = R.KIND[d]

        def rate(h):
            return sum(count_alarms(it["stats"][d], h, kind, it["seg"]["block"], it["sp"]["calib_start"],
                                    it["sp"]["calib"]) for it in items) / ud_cal
        lo, hi = np.log(1e-3), np.log(1e7)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if rate(np.exp(mid)) > TARGET:
                lo = mid
            else:
                hi = mid
        h = float(np.exp(hi))
        n_test = sum(count_alarms(it["stats"][d], h, kind, it["seg"]["block"], it["sp"]["test_start"],
                                  it["sp"]["test"]) for it in items)
        thr[d] = h
        info[d] = dict(h=h, calib_rate=rate(h), heldout_alarms=n_test, heldout_unit_days=ud_test,
                       heldout_rate=n_test / ud_test)
    return thr, info, dict(calib_unit_days=ud_cal, test_unit_days=ud_test,
                           arl0_estimable=bool(ud_cal >= 3 * R.ARL0))


def detected(stats_b, d, thr, it, k, t0, win_end, pair):
    seg, sp = it["seg"], it["sp"]
    a = R.alarms_runs(stats_b[d], thr[d], R.KIND[d], seg["block"], sp["test_start"])  # (S, n, nb)
    w = (seg["t"] >= t0) & (seg["t"] <= win_end)
    hit = a[:, :, w].any(axis=2)  # (S, n)
    return hit.any(axis=1) if pair else hit[:, k]


def attack_group(items, thr, pair):
    """Protocol sec. 4. Returns trial records."""
    recs = []
    for si, it in enumerate(items):
        seg, sp, M = it["seg"], it["sp"], it["M"]
        n = seg["V"].shape[0]
        tr = sp["train"]
        for k in range(n):
            vref = float(np.median(seg["V"][k, tr]))
            dsd = float(D.robust_sd(np.diff(seg["V"][k, tr])) / np.sqrt(2))
            for t0 in R.onsets(seg, sp):
                win_end = min(t0 + 14.0, seg["t"][-1])
                cfgs = []
                for sgn in (-1, 1):
                    for r in RATIOS:
                        cfgs.append((("ramp", sgn, r), R.attack(seg, k, "ramp", t0, sgn * r * R.DELTA * vref)))
                for b in (0.5, 1, 2, 4):
                    for sgn in (-1, 1):
                        cfgs.append((("bias", sgn, b), R.attack(seg, k, "bias", t0, sgn * b * dsd)))
                cfgs.append((("stuck", 0, 0), R.attack(seg, k, "stuck", t0)))
                for wh in (1, 6, 24):
                    for lag in (1, 7):
                        cfgs.append((("replay", wh, lag), R.attack(seg, k, "replay", t0, (wh, lag))))
                ok = [(lab, V) for lab, V in cfgs if V is not None]
                skipped = [lab for lab, V in cfgs if V is None]
                Vb = np.stack([V for _, V in ok])
                st = R.statistics(M, Vb)
                for d in R.DETECTORS:
                    hit = detected(st, d, thr, it, k, t0, win_end, pair)
                    for j, (lab, _) in enumerate(ok):
                        recs.append(dict(seg=si, segname=seg["name"], unit=k, t0=t0, window_d=win_end - t0,
                                         attack=lab[0], a1=lab[1], a2=lab[2], detector=d, detected=bool(hit[j])))
                for lab in skipped:
                    recs.append(dict(seg=si, segname=seg["name"], unit=k, t0=t0, window_d=win_end - t0,
                                     attack=lab[0], a1=lab[1], a2=lab[2], detector="__skipped__", detected=False))
    return recs


def rho_table(recs, n_seg):
    rng = np.random.default_rng(SEED)
    df = pd.DataFrame([r for r in recs if r["attack"] == "ramp"])
    out = {}
    for d in R.DETECTORS:
        for sgn in (-1, 1):
            sub = df[(df.detector == d) & (df.a1 == sgn)]
            hits = np.zeros((n_seg, len(RATIOS)))
            cnt = np.zeros((n_seg, len(RATIOS)))
            for (s, r), g in sub.groupby(["seg", "a2"]):
                hits[s, RATIOS.index(r)] += g.detected.sum()
                cnt[s, RATIOS.index(r)] += len(g)
            P = hits.sum(0) / np.maximum(cnt.sum(0), 1)
            rs = rho_star(RATIOS, P, 0.9)
            boot = []
            for _ in range(2000):
                b = rng.integers(0, n_seg, n_seg)
                c = cnt[b].sum(0)
                boot.append(rho_star(RATIOS, hits[b].sum(0) / np.maximum(c, 1), 0.9))
            lo, hi = np.quantile(boot, [0.025, 0.975], method="inverted_cdf")
            out[f"{d}|{sgn:+d}"] = dict(P=P.round(3).tolist(), rho_star=rs, ci=[float(lo), float(hi)],
                                        n_trials=int(cnt.sum(0)[0]))
    return out


def other_table(recs):
    df = pd.DataFrame([r for r in recs if r["attack"] != "ramp" and r["detector"] != "__skipped__"])
    rows = []
    for (att, a1, a2, d), g in df.groupby(["attack", "a1", "a2", "detector"]):
        rows.append(dict(attack=att, a1=a1, a2=a2, detector=d, P=float(g.detected.mean()), n=len(g)))
    skipped = sum(1 for r in recs if r["detector"] == "__skipped__")
    return rows, skipped


def event_test(items, thr, pair):
    """Protocol sec. 5: the 42 legitimate events injected multiplicatively into held-out clean series."""
    ev = pd.read_csv(R.PROC / "shared_events_toxicity.csv")
    res = {d: 0 for d in R.DETECTORS}
    per_event = []
    for _, e in ev.iterrows():
        dur = float(e.window_end_h - e.window_start_h)
        ra, rc = float(e.ratio_A), float(e.ratio_C)
        if not (np.isfinite(ra) and np.isfinite(rc) and ra > 0 and rc > 0 and np.isfinite(dur)):
            # deviation (not foreseen by the protocol): a row without a measured response cannot be injected
            per_event.append(dict(event=e.key, level=float(e.level_mg_L), stage=int(e.stage), testable=False))
            continue
        ratios = [ra, rc] if pair else [ra, float(np.sqrt(ra * rc)), rc]
        votes = {d: [] for d in R.DETECTORS}
        for it in items:
            seg, sp, M = it["seg"], it["sp"], it["M"]
            for t0 in R.onsets(seg, sp):
                Vb = np.stack([seg["V"], R.event_inject(seg, t0, dur, ratios)])
                st = R.statistics(M, Vb)
                w = (seg["t"] >= t0) & (seg["t"] <= t0 + dur / 24.0 + 1.0)
                for d in R.DETECTORS:
                    a = R.alarms_runs(st[d], thr[d], R.KIND[d], seg["block"], sp["test_start"])
                    hit = a[:, :, w].any(axis=(1, 2))
                    votes[d].append(bool(hit[1] and not hit[0]))
        row = dict(event=e.key, level=float(e.level_mg_L), stage=int(e.stage), testable=True)
        for d in R.DETECTORS:
            al = np.mean(votes[d]) > 0.5
            row[d] = bool(al)
            res[d] += int(al)
        per_event.append(row)
    return res, per_event


def outcome(rstar, ci, heldout_rate, n_events):
    if not np.isfinite(rstar) or rstar > 10 * (1 + 1e-9):  # rho* = 10 exactly comes back as 10.000000000000002
        return "FAIL"
    if heldout_rate <= 2 * TARGET and n_events <= 4:
        return "PASS"
    return "PARTIAL"


def run_group(group):
    keys = R.PAIRS if group == "pairs" else R.TRIPLETS
    pair = group == "pairs"
    t = time.time()
    with ProcessPoolExecutor(min(len(keys), max(1, (os.cpu_count() or 4) - 2))) as ex:
        items = list(ex.map(seg_job, [(group, k) for k in keys]))
    items = [it for it in items if it["seg"]["days_usable"] >= 10.0]
    print(f"{group}: {len(items)} segments fitted in {time.time() - t:.0f} s:",
          [(it["seg"]["name"], round(it["seg"]["days_usable"], 1)) for it in items], flush=True)
    thr, info, ud = calibrate_group(items)
    recs = attack_group(items, thr, pair)
    rt = rho_table(recs, len(items))
    others, skipped = other_table(recs)
    with open(OUT / f"real_{group}_partial.json", "w") as f:
        json.dump(dict(thresholds=info, unit_days=ud, rho=rt, other_attacks=others, records=recs), f, default=float)
    ev_counts, per_event = event_test(items, thr, pair)
    classes = {}
    for d in R.DETECTORS:
        s = rt[f"{d}|-1"]
        classes[d] = outcome(s["rho_star"], s["ci"], info[d]["heldout_rate"], ev_counts[d])
    windows = [r["window_d"] for r in recs if r["detector"] == "common" and r["attack"] == "ramp"]
    res = dict(group=group, segments=[dict(name=it["seg"]["name"], days_usable=it["seg"]["days_usable"],
                                           units=it["seg"]["units"]) for it in items],
               unit_days=ud, thresholds=info, rho=rt, other_attacks=others, replay_skipped=skipped,
               events_alarming=ev_counts, events_testable=sum(1 for r in per_event if r["testable"]),
               per_event=per_event, classes=classes,
               median_window_d=float(np.median(windows)))
    with open(OUT / f"real_{group}.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(f"{group} done in {time.time() - t:.0f} s", flush=True)
    for d in R.DETECTORS:
        s = rt[f"{d}|-1"]
        print(f"  {d:13s} rho*={s['rho_star']:.3g} CI={[round(x, 3) for x in s['ci']]} "
              f"heldout FA={info[d]['heldout_rate']:.3f}/unit-day events={ev_counts[d]}/42 -> {classes[d]}",
              flush=True)
    return res


def main(argv=None):
    argv = argv or sys.argv[1:]
    groups = argv or ["triplets", "pairs"]
    OUT.mkdir(exist_ok=True)
    summ = {}
    for g in groups:
        r = run_group(g)
        summ[g] = dict(classes=r["classes"], rho={k: v["rho_star"] for k, v in r["rho"].items()})
    with open(OUT / "real_summary.json", "w") as f:
        json.dump(summ, f, indent=1, default=float)
    return 0


if __name__ == "__main__":
    sys.exit(main())
