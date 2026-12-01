"""Kill-criterion desk run (the declared design, last paragraph; the declared design step 7).

A-ramp only, moving regime, drift 1x, unshared spread 0.25, noise 1x, 20 seeds. Each seed attacks each
of its four reactors in turn (onset uniform in days 21-45), at every rho/delta of the grid, both signs.

  python -m sim.run_desk            (from the repository root)

Phases: (1) clean runs -> thresholds on the calibration half, ARL0 on the held-out half, cached;
(2) the checks of sim/tests (abort on failure); (3) attacked runs; (4) rho* with bootstrap intervals.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import pickle  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from sim import config, runner  # noqa: E402
from sim import detectors as D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "out"
WORKERS = max(1, (os.cpu_count() or 4) - 2)
DESK_DETECTORS = ["zscore", "cusum_raw", "gpres", "common", "gpres+common"]
EXTRA_DETECTORS = ["linres", "kalman", "pasad", "gpvar", "context", "fingerprint"]
COMBO = {"gpres+common": ["gpres", "common"]}


def clean_phase(p, tag, overrides, regime):
    ex_ = p["experiment"]
    base = ex_["seed_base"]
    cal_seeds = [base + 10_000 + j for j in range(ex_["clean_calib_runs"])]
    held_seeds = [base + 20_000 + j for j in range(ex_["clean_heldout_runs"])]
    with ProcessPoolExecutor(WORKERS) as ex:
        cal = list(ex.map(runner.clean_job, [(s, overrides, regime) for s in cal_seeds]))
        held = list(ex.map(runner.clean_job, [(s, overrides, regime) for s in held_seeds]))
    Sc, Sh = runner.stack_clean(cal), runner.stack_clean(held)
    start = cal[0]["start"]
    days = float(cal[0]["t_d"][-1] - cal[0]["t_d"][start])
    arl0 = p["detectors"]["arl0_days"]
    thr, held_arl = {}, {}
    for name in D.ALL_DETECTORS:
        kind = D.kind_of(name)
        thr[name] = D.calibrate(Sc[name], kind, start, days, arl0)
        r = D.false_alarm_rate(Sh[name], thr[name], kind, start, days)
        held_arl[name] = 1 / r if r > 0 else float("inf")
    for combo, parts in COMBO.items():
        # each part at twice the ARL0, so that the OR-combination is near ARL0; checked on held-out runs
        for part in parts:
            thr[f"{part}@combo"] = D.calibrate(Sc[part], D.kind_of(part), start, days, 2 * arl0)

        def comb_rate(S):
            a = runner.combined_alarms(S, combo, thr, start)
            return a.sum() / (np.prod(a.shape[:-1]) * days)
        rc, rh = comb_rate(Sc), comb_rate(Sh)
        held_arl[combo] = 1 / rh if rh > 0 else float("inf")
        held_arl[combo + " (calibration half)"] = 1 / rc if rc > 0 else float("inf")
    lo, hi = p["experiment"]["arl0_tolerance"]
    reported = [n for n in held_arl if "calibration half" not in n and lo <= held_arl[n] <= hi]
    cache = dict(tag=tag, overrides=overrides, regime=regime, start=start, days=days, thresholds=thr,
                 heldout_arl0=held_arl, reported=reported, cal=cal, held=held)
    OUT.mkdir(exist_ok=True)
    with open(OUT / f"{tag}_clean.pkl", "wb") as f:
        pickle.dump(cache, f)
    with open(OUT / f"{tag}_thresholds.json", "w") as f:
        json.dump(dict(thresholds=thr, heldout_arl0=held_arl, reported=reported, start=start, days=days),
                  f, indent=1)
    return cache


def rho_star(ratios, P, target):
    ratios = np.asarray(ratios, float)
    P = np.asarray(P, float)
    ok = np.flatnonzero(P >= target)
    if ok.size == 0:
        return float("inf")
    i = ok[0]
    if i == 0:
        return float(ratios[0])  # at or below the smallest rate tried
    lr0, lr1 = np.log(ratios[i - 1]), np.log(ratios[i])
    f = (target - P[i - 1]) / (P[i] - P[i - 1])
    return float(np.exp(lr0 + f * (lr1 - lr0)))


def summarise(recs, ratios, signs, detectors, target, n_boot, seed):
    rng = np.random.default_rng(seed)
    seeds = sorted({r["seed"] for r in recs})
    sidx = {s: i for i, s in enumerate(seeds)}
    out = {}
    for det in detectors:
        for sgn in signs:
            # hits[seed, ratio] = number detected over the 4 reactors; n = 4
            hits = np.zeros((len(seeds), len(ratios)))
            cnt = np.zeros((len(seeds), len(ratios)))
            delays = {r: [] for r in ratios}
            for r in recs:
                if r["detector"] != det or r["sign"] != sgn:
                    continue
                j = ratios.index(r["ratio"])
                hits[sidx[r["seed"]], j] += r["detected"]
                cnt[sidx[r["seed"]], j] += 1
                if r["detected"]:
                    delays[r["ratio"]].append(r["delay_d"])
            P = hits.sum(0) / cnt.sum(0)
            rs = rho_star(ratios, P, target)
            boot = []
            for _ in range(n_boot):
                b = rng.integers(0, len(seeds), len(seeds))
                boot.append(rho_star(ratios, hits[b].sum(0) / cnt[b].sum(0), target))
            boot = np.array(boot)
            # no interpolation, so that an infinite rho* (never reaching the target) stays infinite
            lo, hi = np.quantile(boot, [0.025, 0.975], method="inverted_cdf")
            out[f"{det}|{sgn:+d}"] = dict(
                detector=det, sign=sgn, P=P.round(4).tolist(), rho_star=rs, ci=[float(lo), float(hi)],
                median_delay_d=[float(np.median(delays[r])) if delays[r] else None for r in ratios],
                n_trials=int(cnt.sum(0)[0]))
    return out


def verdict(summ, sign):
    g = summ[f"gpres|{sign:+d}"]
    zb = min((summ[f"zscore|{sign:+d}"], summ[f"cusum_raw|{sign:+d}"]), key=lambda d: d["rho_star"])
    c1 = g["ci"][1] < zb["ci"][0]
    cm = min((summ[f"common|{sign:+d}"], summ[f"gpres+common|{sign:+d}"]), key=lambda d: d["rho_star"])
    c2 = cm["ci"][1] < g["ci"][0]
    return dict(gp_beats_best_baseline=bool(c1), best_baseline=zb["detector"], common_lowers=bool(c2),
                common_variant=cm["detector"], go=bool(c1 or c2))


def main(argv=None):
    argv = argv or sys.argv[1:]
    tag = "desk1"
    p = config.load()
    ex_ = p["experiment"]
    regime, overrides = "moving", {}
    if "--summary-only" in argv:
        with open(OUT / f"{tag}_records.json") as f:
            recs = json.load(f)
        with open(OUT / f"{tag}_clean.pkl", "rb") as f:
            c = pickle.load(f)
        return report(p, tag, recs, c["heldout_arl0"], c["thresholds"], c["reported"])
    t = time.time()
    if "--reuse-clean" in argv and (OUT / f"{tag}_clean.pkl").exists():
        with open(OUT / f"{tag}_clean.pkl", "rb") as f:
            cache = pickle.load(f)
    else:
        cache = clean_phase(p, tag, overrides, regime)
    print(f"clean phase {time.time() - t:.0f} s; held-out ARL0 (d):",
          {k: round(v, 1) for k, v in cache["heldout_arl0"].items()}, flush=True)

    rc = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "sim/tests", "-t", "."],
                        cwd=ROOT)
    if rc.returncode != 0:
        print("checks failed: no result is computed", flush=True)
        return 1

    ratios = list(p["attacks"]["ramp_ratio"])
    signs = [-1, +1]
    # only detectors whose clean-run thresholds held on the held-out runs are run and reported
    which = [d for d in DESK_DETECTORS + EXTRA_DETECTORS if d in cache["reported"]]
    dropped = [d for d in DESK_DETECTORS + EXTRA_DETECTORS if d not in which]
    print("dropped (held-out ARL0 outside tolerance):", dropped, flush=True)
    seeds = [ex_["seed_base"] + j for j in range(ex_["desk_seeds"])]
    t = time.time()
    jobs = [(s, overrides, regime, ratios, signs, cache["thresholds"], which, False) for s in seeds]
    with ProcessPoolExecutor(WORKERS) as ex:
        recs = [r for rr in ex.map(runner.ramp_job, jobs) for r in rr]
    print(f"attack phase {time.time() - t:.0f} s, {len(recs)} records", flush=True)
    with open(OUT / f"{tag}_records.json", "w") as f:
        json.dump(recs, f)
    return report(p, tag, recs, cache["heldout_arl0"], cache["thresholds"], cache["reported"])


def report(p, tag, recs, heldout, thresholds, reported):
    ex_ = p["experiment"]
    ratios = list(p["attacks"]["ramp_ratio"])
    signs = [-1, +1]
    which = [d for d in DESK_DETECTORS + EXTRA_DETECTORS if d in reported]
    dropped = [d for d in DESK_DETECTORS + EXTRA_DETECTORS if d not in which]
    summ = summarise(recs, ratios, signs, which, ex_["power_target"], ex_["bootstrap"], ex_["seed_base"])
    res = dict(dropped=dropped, summary=summ, verdict_hidden=verdict(summ, -1),
               verdict_against=verdict(summ, +1), heldout_arl0=heldout, thresholds=thresholds,
               ratios=ratios, delta_V_per_day=abs(p["drift"]["delta_per_day"]) * p["cell"]["V_ref_V"],
               false_alarm_floor=1 - np.exp(-p["timing"]["detect_window_days"] / p["detectors"]["arl0_days"]))
    with open(OUT / f"{tag}_summary.json", "w") as f:
        json.dump(res, f, indent=1)
    for k, v in summ.items():
        print(f"{k:22s} rho*={v['rho_star']:.3g} CI=[{v['ci'][0]:.3g}, {v['ci'][1]:.3g}] P={v['P']} "
              f"delay={v['median_delay_d']}")
    print("verdict (hidden sign):", res["verdict_hidden"])
    print("verdict (against):", res["verdict_against"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
