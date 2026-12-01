"""Full grid of the declared design (run only after the desk run's go verdict).

  python -m sim.run_grid [--cells headline,sens] [--seeds N]

Ramp cells: each grid cell gets its own clean calibration (30 + 30 runs) and attacked seeds; outputs in
sim/out/grid_<cell>_summary.json. One-at-a-time sweeps of every [fit] parameter around the headline.
Other attacks (bias, stuck-at plain and noise-matched, replay) on the headline cell: sim/out/table3.json.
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

from sim import attacks, cell, config, runner  # noqa: E402
from sim import detectors as D  # noqa: E402
from sim.run_desk import OUT, WORKERS, clean_phase, summarise  # noqa: E402

RAMP_DET = ["zscore", "cusum_raw", "linres", "kalman", "pasad", "gpres", "gpvar", "common", "gpres+common"]

# the headline cell (= desk run) and the grid of the declared design; [fit] sweeps one at a time
HEADLINE = {}
CELLS = {
    "headline": {"experiment.clean_calib_runs": 100, "experiment.clean_heldout_runs": 100},
    "still": {"__regime": "still"},
    "drift0.5": {"drift.delta_per_day": 0.00225},
    "drift2": {"drift.delta_per_day": 0.009},
    "drift0": {"drift.delta_per_day": 0.0},
    "unshared0.1": {"drift.unshared_spread": 0.1},
    "unshared0.5": {"drift.unshared_spread": 0.5},
    "noise0.5": {"noise.sigma_frac": 0.01},
    "noise2": {"noise.sigma_frac": 0.04},
    "phi0": {"noise.phi": 0.0},
    # [fit] sweeps
    "ratevar0": {"drift.rate_variability": 0.0},
    "ratevar0.25": {"drift.rate_variability": 0.25},
    "ratevar1": {"drift.rate_variability": 1.0},
    "ratecorr3": {"drift.rate_corr_days": 3},
    "ratecorr14": {"drift.rate_corr_days": 14},
    "KS75": {"cell.K_S_mgCOD_L": 75}, "KS300": {"cell.K_S_mgCOD_L": 300},
    "ohm0.2": {"cell.ohmic_share": 0.2}, "ohm0.8": {"cell.ohmic_share": 0.8},
    "fph0.05": {"cell.fpH_width": 0.05}, "fph0.2": {"cell.fpH_width": 0.2},
    "tauresp5": {"cell.tau_resp_min": 5}, "tauresp60": {"cell.tau_resp_min": 60},
    "consume24": {"cell.tau_consume_h": 24}, "consume120": {"cell.tau_consume_h": 120},
    "xtalk0.01": {"noise.crosstalk": 0.01}, "xtalk0.03": {"noise.crosstalk": 0.03},
    "fouling0.2": {"drift.fouling_fraction": 0.2}, "fouling0.8": {"drift.fouling_fraction": 0.8},
}


def ramp_cell(name, ov, seeds_n, all4=False):
    ov = dict(ov)
    regime = ov.pop("__regime", "moving")
    p = config.load(ov)
    tag = f"grid_{name}"
    cache = clean_phase(p, tag, ov, regime)
    ratios = list(p["attacks"]["ramp_ratio"])
    seeds = [p["experiment"]["seed_base"] + 50_000 + j for j in range(seeds_n)]
    dets = [d for d in RAMP_DET if d in cache["reported"]]
    jobs = [(s, ov, regime, ratios, [-1, 1], cache["thresholds"], dets, all4) for s in seeds]
    with ProcessPoolExecutor(WORKERS) as ex:
        recs = [r for rr in ex.map(runner.ramp_job, jobs) for r in rr]
    summ = summarise(recs, ratios, [-1, 1], dets, p["experiment"]["power_target"], 1000,
                     p["experiment"]["seed_base"])
    res = dict(cell=name, dropped=[d for d in RAMP_DET if d not in dets], overrides=ov, regime=regime, summary=summ, heldout_arl0=cache["heldout_arl0"],
               ratios=ratios)
    with open(OUT / f"{tag}_summary.json", "w") as f:
        json.dump(res, f, indent=1)
    return res


def other_attacks_job(args):
    """Bias, stuck-at (plain, noise-matched), replay on one seed, each reactor in turn."""
    seed, ov, regime, thresholds, dets = args
    p, run, B, M = runner.make(seed, ov, regime)
    rng = np.random.default_rng(seed + 99)
    tm = p["timing"]
    t_d = B["t_d"]
    resid_sd = np.median(np.abs(np.diff(B["y"][:, B["t_d"] < 14], axis=1)), axis=1) * 1.4826 / np.sqrt(2)
    recs = []
    for k in range(4):
        t0 = rng.uniform(*tm["onset_days"])
        cfgs = []
        for b in p["attacks"]["bias_sd"]:
            for sgn in (-1, 1):
                cfgs.append((f"bias {sgn * b:+g} sd", attacks.bias(run, k, t0 * 86400, sgn * b * resid_sd[k])))
        cfgs.append(("stuck", attacks.stuck(run, k, t0 * 86400)))
        cfgs.append(("stuck, noise-matched", attacks.stuck(run, k, t0 * 86400, np.random.default_rng(seed + k))))
        for L in p["attacks"]["replay_window_h"]:
            for lag in p["attacks"]["replay_lag_d"]:
                cfgs.append((f"replay {L} h, lag {lag} d",
                             attacks.replay(run, k, t0 * 86400, L * 3600.0, lag * 86400.0)))
        series = [c for _, c in cfgs]
        Y = np.stack([cell.blocks(run, c)["y"] for c in series])
        base = sorted({w for n in dets for w in n.split("+")})
        st = D.statistics(M, Y, series, base)
        half = 0.5 * run["bs"] * run["dt"] / 86400.0  # t_d are block midpoints: score from the block holding the onset
        win = (t_d + half >= t0) & (t_d < t0 + tm["detect_window_days"])
        for name in dets:
            a = runner.combined_alarms(st, name, thresholds, M["start"], k)
            for j, (lab, _) in enumerate(cfgs):
                hit = np.flatnonzero(a[j] & win)
                recs.append(dict(seed=seed, reactor=k, attack=lab, detector=name, detected=bool(hit.size),
                                 delay_d=max(0.0, float(t_d[hit[0]] - t0)) if hit.size else None))
    return recs


def table3(seeds_n):
    import pickle
    src = OUT / "grid_headline_clean.pkl"
    with open(src if src.exists() else OUT / "desk1_clean.pkl", "rb") as f:
        cache = pickle.load(f)
    p = config.load()
    dets = [d for d in D.ALL_DETECTORS + ["gpres+common"] if d in cache["reported"]]
    seeds = [p["experiment"]["seed_base"] + 70_000 + j for j in range(seeds_n)]
    jobs = [(s, {}, "moving", cache["thresholds"], dets) for s in seeds]
    with ProcessPoolExecutor(WORKERS) as ex:
        recs = [r for rr in ex.map(other_attacks_job, jobs) for r in rr]
    out = {}
    for r in recs:
        key = (r["attack"], r["detector"])
        out.setdefault(key, []).append(r)
    tab = []
    for (att, det), rr in out.items():
        dl = [x["delay_d"] for x in rr if x["detected"]]
        tab.append(dict(attack=att, detector=det, P=float(np.mean([x["detected"] for x in rr])),
                        median_delay_d=float(np.median(dl)) if dl else None, n=len(rr)))
    with open(OUT / "table3.json", "w") as f:
        json.dump(dict(rows=tab, heldout_arl0=cache["heldout_arl0"], thresholds_from=cache["tag"],
                       dropped=[d for d in D.ALL_DETECTORS if d not in dets]), f, indent=1)
    return tab


def main(argv=None):
    argv = argv or sys.argv[1:]
    seeds_n = int(argv[argv.index("--seeds") + 1]) if "--seeds" in argv else 20
    which = argv[argv.index("--cells") + 1].split(",") if "--cells" in argv else list(CELLS)
    t = time.time()
    if "table3" in which:
        table3(seeds_n)
        print(f"table3 done {time.time() - t:.0f} s", flush=True)
        which = [w for w in which if w != "table3"]
    for name in which:
        if name == "all4":
            ramp_cell("all4", {}, seeds_n, all4=True)
        else:
            ramp_cell(name, CELLS[name], 50 if name == "headline" else seeds_n)
        with open(OUT / "grid_progress.txt", "a") as f:
            f.write(f"{name} done {time.time() - t:.0f} s" + chr(10))
        print(f"{name} done {time.time() - t:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
