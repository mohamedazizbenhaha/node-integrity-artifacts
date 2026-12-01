"""Learned arms and the new simulator cells of the declared design (pre-declared after desk run 1).

  python -m sim.run_arms [--cells a,b,...]

Each cell: 30 + 30 clean runs (calibration, held-out ARL0 check), 20 attacked seeds (each reactor in turn, ramp grid,
both signs), detectors z-score, CUSUM on raw, GP residual, common-mode and the three arms. Output:
sim/out/arms_<cell>_summary.json, with each arm's comparison to the common-mode test (beats / ties / loses).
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

from sim import arms, attacks, cell, config, runner  # noqa: E402
from sim import detectors as D  # noqa: E402
from sim.run_desk import OUT, WORKERS, summarise  # noqa: E402

BASE = ["zscore", "cusum_raw", "gpres", "common"]
DETS = BASE + arms.ARMS
HET = {"variation.Rint_cv": 0.10, "variation.offset_sd_frac": 0.083, "cell.unit_spread": 0.0}
MEAS = {"drift.unshared_spread": 0.76, "variation.event_response_sd": 0.39}
CELLS = {
    "homog": {},
    "hetero": {**HET, "variation.KS_cv": 0.3},
    "hetero_KS0": {**HET, "variation.KS_cv": 0.0},
    "hetero_KS0.6": {**HET, "variation.KS_cv": 0.6},
    "unshared0.75": {"drift.unshared_spread": 0.75},
    "unshared1.0": {"drift.unshared_spread": 1.0},
    "wander0.08": {"variation.wander_logratio_sd": 0.08},
    "wander0.18": {"variation.wander_logratio_sd": 0.18},
    "unequal_events": {"variation.event_response_sd": 0.39},
    "measured_low": {**MEAS, "variation.wander_logratio_sd": 0.08},
    "measured_high": {**MEAS, "variation.wander_logratio_sd": 0.18},
}


def make(seed, ov):
    p, run, B, M = runner.make(seed, ov, "moving")
    arms.fit(run, B, p, M, seed=seed)
    return p, run, B, M


def stats_all(M, Y, ks=None):
    st = D.statistics(M, Y, None, BASE)
    st.update(arms.statistics(M, Y, None, ks))
    return st


def clean_job(args):
    seed, ov = args
    p, run, B, M = make(seed, ov)
    st = stats_all(M, B["y"][None])
    return dict(start=M["start"], t_d=B["t_d"], stats={k: v[0].astype(np.float32) for k, v in st.items()})


def ramp_job(args):
    seed, ov, ratios, thr, dets = args[:5]
    form = args[5] if len(args) > 5 else "add"
    p, run, B, M = make(seed, ov)
    rng = np.random.default_rng(seed + 7_777_777)
    tm = p["timing"]
    delta_V = abs(p["drift"]["delta_per_day"]) * p["cell"]["V_ref_V"]
    t_d = B["t_d"]
    half = 0.5 * run["bs"] * run["dt"] / 86400.0
    recs = []
    for k in range(4):
        t0 = rng.uniform(*tm["onset_days"])
        keys, Ys = [], []
        for sgn in (-1, 1):
            for r in ratios:
                if form == "mult":
                    cd = attacks.ramp_mult(run, k, t0 * 86400.0, sgn * r * abs(p["drift"]["delta_per_day"]))
                else:
                    cd = attacks.ramp(run, k, t0 * 86400.0, sgn * r * delta_V)
                Ys.append(cell.blocks(run, cd)["y"])
                keys.append((sgn, r))
        st = stats_all(M, np.stack(Ys), ks=[k])
        win = (t_d + half >= t0) & (t_d < t0 + tm["detect_window_days"])
        for d in dets:
            a = D.alarms(st[d][:, k], thr[d], D.kind_of(d) if d in D.ALL_DETECTORS else "cusum", M["start"])
            for j, (sgn, r) in enumerate(keys):
                hit = np.flatnonzero(a[j] & win)
                recs.append(dict(seed=seed, reactor=k, t0_d=t0, sign=sgn, ratio=r, detector=d,
                                 detected=bool(hit.size),
                                 delay_d=max(0.0, float(t_d[hit[0]] - t0)) if hit.size else np.nan))
    return recs


def kind(d):
    return D.kind_of(d) if d in D.ALL_DETECTORS else "cusum"


def run_cell(name, ov, form="add"):
    p = config.load(ov)
    ex_ = p["experiment"]
    base = ex_["seed_base"]
    t = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        cal = list(ex.map(clean_job, [(base + 10_000 + j, ov) for j in range(ex_["clean_calib_runs"])]))
        held = list(ex.map(clean_job, [(base + 20_000 + j, ov) for j in range(ex_["clean_heldout_runs"])]))
    start = cal[0]["start"]
    days = float(cal[0]["t_d"][-1] - cal[0]["t_d"][start])
    Sc = {d: np.stack([c["stats"][d] for c in cal]) for d in DETS}
    Sh = {d: np.stack([c["stats"][d] for c in held]) for d in DETS}
    lo, hi = ex_["arl0_tolerance"]
    thr, arl = {}, {}
    for d in DETS:
        thr[d] = D.calibrate(Sc[d], kind(d), start, days, p["detectors"]["arl0_days"])
        r = D.false_alarm_rate(Sh[d], thr[d], kind(d), start, days)
        arl[d] = 1 / r if r > 0 else float("inf")
    rep = [d for d in DETS if lo <= arl[d] <= hi]
    print(f"[{name}] clean {time.time() - t:.0f} s; held-out ARL0", {d: round(v, 1) for d, v in arl.items()},
          flush=True)
    ratios = list(p["attacks"]["ramp_ratio"])
    seeds = [base + j for j in range(ex_["desk_seeds"])]
    with ProcessPoolExecutor(WORKERS) as ex:
        recs = [r for rr in ex.map(ramp_job, [(s, ov, ratios, thr, rep, form) for s in seeds]) for r in rr]
    summ = summarise(recs, ratios, [-1, 1], rep, ex_["power_target"], ex_["bootstrap"], base)
    cmp_ = {}
    for a in arms.ARMS:
        for sgn in (-1, 1):
            ka, kc = f"{a}|{sgn:+d}", f"common|{sgn:+d}"
            if ka not in summ or kc not in summ:
                cmp_[ka] = "not reported (held-out ARL0 check)"
                continue
            A, C = summ[ka]["ci"], summ[kc]["ci"]
            cmp_[ka] = "beats" if A[1] < C[0] else ("loses" if A[0] > C[1] else "ties")
    res = dict(cell=name, form=form, overrides=ov, heldout_arl0=arl, reported=rep, thresholds=thr, summary=summ,
               arms_vs_common=cmp_, ratios=ratios)
    with open(OUT / f"arms_{name}_summary.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(f"[{name}] done {time.time() - t:.0f} s", flush=True)
    for d in rep:
        s = summ[f"{d}|-1"]
        print(f"   {d:13s} rho*={s['rho_star']:.3g} CI={[round(x, 3) for x in s['ci']]}", flush=True)
    print("   vs common:", cmp_, flush=True)
    with open(OUT / "arms_progress.txt", "a") as f:
        f.write(f"{name} done {time.time() - t:.0f} s" + chr(10))
    return res


def main(argv=None):
    argv = argv or sys.argv[1:]
    which = argv[argv.index("--cells") + 1].split(",") if "--cells" in argv else list(CELLS)
    for name in which:
        run_cell(name, CELLS[name])
    return 0


if __name__ == "__main__":
    sys.exit(main())
