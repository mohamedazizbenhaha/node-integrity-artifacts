"""Protocol sec. 5, last sentence: the one real shared event of the dataset-2 workbook (medium replacement at day 3.07),
reported descriptively. Model-free detectors (z-score, CUSUM on raw, common-mode) run from the workbook's start with
their triplet-group thresholds (sim/out/real_triplets.json). Declared choice: the statistic scales (median, robust sd)
come from the workbook's usable blocks before day 3.07 minus a 1-day warm-up, since the workbook has no separate
training part. Alarm or not within +-1 day of day 3.07, per unit and stage.

  python -m sim.real_workbook   -> sim/out/real_workbook.json
"""
import json

import numpy as np
import pandas as pd

from sim import real as R
from sim import detectors as D

EV = 3.07
DETS = ["zscore", "cusum_raw", "common"]


def main():
    thr = json.load(open(R.ROOT / "sim" / "out" / "real_triplets.json"))["thresholds"]
    df = pd.read_csv(R.PROC / "series_Toxicity_BODincrease_10min.csv")
    out = {}
    for stage in (1, 2, 3):
        units = [f"V_{u}{stage}" for u in "ABC"]
        V = df[units].to_numpy(float).T
        t = df["day"].to_numpy(float)
        ok = (df["masked"].to_numpy(int) == 0) & np.all(V > 5.0, axis=0) & np.all(np.isfinite(V), axis=0)
        V, t = V[:, ok] / 1000.0, t[ok]
        if t.size == 0 or not ((t > EV - 1) & (t < EV + 1)).any():
            out[f"s{stage}"] = "no usable blocks around the event"
            continue
        M = dict(n=3, nb=t.size, block=np.zeros(t.size, int))
        Vb = V[None]
        ly = np.log(Vb)
        raw = {}
        Wn = 144
        cs = np.cumsum(np.concatenate([np.zeros((1, 3, 1)), Vb], 2), 2)
        cs2 = np.cumsum(np.concatenate([np.zeros((1, 3, 1)), Vb ** 2], 2), 2)
        z = np.zeros_like(Vb)
        ii = np.arange(Wn, t.size)
        m = (cs[..., ii] - cs[..., ii - Wn]) / Wn
        v = (cs2[..., ii] - cs2[..., ii - Wn]) / Wn - m ** 2
        z[..., ii] = np.abs(Vb[..., ii] - m) / np.sqrt(np.clip(v, 1e-14, None))
        raw["zscore"] = z
        raw["cusum_raw"] = np.concatenate([np.zeros((1, 3, 1)), np.diff(Vb, axis=2)], 2)
        cm = np.stack([ly[:, i] - np.median(ly[:, [j for j in range(3) if j != i]], axis=1) for i in range(3)], 1)
        raw["common"] = R.holt_runs(cm, M["block"])
        sc = (t < EV) & (t >= t[0] + 1.0)
        res = {}
        for d in DETS:
            s = raw[d][0]
            if d == "zscore":
                st = s
            else:
                st = (s - np.median(s[:, sc], 1)[:, None]) / (D.robust_sd(s[:, sc], axis=1)[:, None] + 1e-12)
            a = R.alarms_runs(st, thr[d]["h"], R.KIND[d], M["block"], 0)
            win = (t >= EV - 1) & (t <= EV + 1)
            pre = (t < EV - 1)
            res[d] = {units[i]: dict(alarm_in_window=bool((a[i] & win).any()),
                                     alarms_before_window=int((a[i] & pre).sum()))
                      for i in range(3)}
        out[f"s{stage}"] = dict(usable_days=round(t.size * R.BLK_D, 2), scale_days=round(sc.sum() * R.BLK_D, 2),
                                results=res)
    with open(R.ROOT / "sim" / "out" / "real_workbook.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
