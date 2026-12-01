"""Tables for Part A of verify/EVENTS-PLAN.md from verify/events_records.json.
    python verify/events_analyse.py > verify/events_tables.txt"""
import json, math
import numpy as np, pandas as pd
from scipy.stats import beta

d = json.load(open("verify/events_records.json"))
CHECKS = d["checks"]
FS = [0.25, 0.5, 0.75, 1.0]
LINES = [10, 15, 30, 50]
SEED = 20261125
NAME = {"zscore": "z-score", "cusum_raw": "CUSUM on raw", "common": "common-mode test", "linres": "linear residual",
        "kalman": "Kalman", "pasad": "PASAD", "gpres": "GP residual", "gpvar": "GP variance", "arm_peer": "arm 1 learned peer",
        "arm_greybox": "arm 2 grey-box", "arm_physpeer": "arm 3 physics-informed peer", "level": "level check",
        "rate": "rate check", "cp_declared": "cycle-peak, as declared", "cp_matched": "cycle-peak, as matched"}


def cpi(k, n):
    lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return lo, hi


ev = pd.DataFrame(d["events"])
print("thresholds:", {k: round(v, 4) for k, v in d["thresholds"].items()})
print("slice exactness (max abs difference, sliced vs full clean statistics):", d["slice_check"])
print("\n# Event selection (E1), per segment and part: rules r1 pre-window, r2 post-window, r3 next flag >= 24 h, r4 rising >= 10 % in both units")
print(ev.groupby(["seg", "part"])[["r1", "r2", "r3", "r4", "keep"]].sum().to_string())
rows = []
for r in d["e1"]:
    base = {k: r[k] for k in ("seg", "t0", "part", "unit", "f", "win_d", "max_err")}
    for c in CHECKS:
        x = r.get(c)
        rows.append(dict(base, check=c, ok=x is not None, alarm=bool(x[0]) if x else False,
                         t_al=(x[1] if x and x[1] is not None else np.nan), err=(x[2] if x else np.nan)))
df = pd.DataFrame(rows)
df["ev"] = df.seg + "@" + df.t0.round(4).astype(str)
clean = df[df.unit.isna()].set_index(["ev", "check"])
att = df[df.unit.notna()].copy()
att["clean_alarm"] = [clean.loc[(e, c), "alarm"] for e, c in zip(att.ev, att.check)]

for part in ("test", "cal"):
    A = att[(att.part == part)]
    C = clean.reset_index()
    C = C[C.part == part]
    evs = sorted(A.ev.unique())
    print(f"\n\n######## E1-{part}: {len(evs)} events, {2 * len(evs)} event-by-unit trials; events per segment "
          f"{A[(A.check == 'common') & (A.f == 1.0)].groupby('seg').ev.nunique().to_dict()}")
    w = C[C.check == "common"].win_d
    print(f"window length (days): median {w.median():.2f}, range {w.min():.2f}-{w.max():.2f}")
    me = A[(A.check == "common")].groupby("f").max_err
    print("attainable error (max over window, % of true reading), median [IQR] by f: " +
          "; ".join(f"f={f}: {g.median():.0f} [{g.quantile(.25):.0f}-{g.quantile(.75):.0f}]" for f, g in me))
    print("attainable share of trials per line (no check): " + "; ".join(
        f"f={f}: " + " ".join(f"{L}%:{(g >= L).mean():.2f}" for L in LINES) for f, g in me))
    print("\n## False alarms on the unattacked event windows (pair-level), against the calibrated 1/30 per unit-day")
    print("check | windows alarming k/n (95 % exact) | expected share at 1/30 per unit-day | held-out rate of the check")
    for c in CHECKS:
        x = C[(C.check == c) & C.ok]
        k, n = int(x.alarm.sum()), len(x)
        if n == 0:
            continue
        lo, hi = cpi(k, n)
        exp = float(np.mean(1 - np.exp(-2 * x.win_d / 30)))
        hr = d["det_info"].get(c, d["range_info"].get(c, {})).get("heldout_rate", float("nan"))
        print(f"{NAME[c]:30s} | {k}/{n} = {k / n:.2f} ({lo:.2f}-{hi:.2f}) | {exp:.2f} | {hr:.3f}")
    for f in FS:
        print(f"\n## attack f = {f} ({'HOLD' if f == 1 else 'MASK'}): per check")
        print("check | n trials | P(alarm) | floor (unattacked) | P(alarm, unattacked silent) | attacker reaches line before alarm 10/15/30/50 % "
              "(share of attainable) | error reached before alarm median [IQR] max | median time to alarm (h) | 95 % bootstrap over events: P(alarm), pass30, pass50 | without ABRext: n, P(alarm), pass30 | reading")
        rng = np.random.default_rng(SEED)
        draws = [rng.integers(0, len(evs), len(evs)) for _ in range(2000)]
        for c in CHECKS:
            x = A[(A.check == c) & (A.f == f) & A.ok]
            if len(x) == 0:
                continue
            Pa, fl = x.alarm.mean(), C[(C.check == c) & C.ok].alarm.mean()
            sil = x[~x.clean_alarm.astype(bool)]
            pas = {L: (x.err >= L).mean() for L in LINES}
            att_s = {L: (x.max_err >= L).mean() for L in LINES}
            shr = {L: (pas[L] / att_s[L] if att_s[L] > 0 else float("nan")) for L in LINES}
            ta = x[x.alarm].t_al * 24
            g = {e: gg for e, gg in x.groupby("ev")}
            bo = []
            for b in draws:
                parts = [g[evs[i]] for i in b if evs[i] in g]
                if not parts:
                    continue
                y = pd.concat(parts)
                bo.append((y.alarm.mean(), (y.err >= 30).mean(), (y.err >= 50).mean()))
            bo = np.array(bo)
            q = np.quantile(bo, [0.025, 0.975], axis=0)
            nx = x[x.seg != "ABRext"]
            # reading rule (declared): among trials where 30 % is attainable
            a30 = x[x.max_err >= 30]
            p30 = (a30.err >= 30).mean() if len(a30) else float("nan")
            rule = "n/a (30 % not attainable)" if not len(a30) else (
                "EXPOSED" if p30 <= 0.2 and Pa - fl >= 0.5 else ("NOT exposed" if p30 >= 0.5 else "partly"))
            print(f"{NAME[c]:30s} | {len(x)} | {Pa:.2f} | {fl:.2f} | {sil.alarm.mean() if len(sil) else float('nan'):.2f} (n {len(sil)}) | "
                  + " ".join(f"{pas[L]:.2f}({shr[L]:.2f})" for L in LINES)
                  + f" | {x.err.median():.0f} [{x.err.quantile(.25):.0f}-{x.err.quantile(.75):.0f}] {x.err.max():.0f}"
                  + f" | {ta.median() if len(ta) else float('nan'):.1f}"
                  + f" | {q[0, 0]:.2f}-{q[1, 0]:.2f}, {q[0, 1]:.2f}-{q[1, 1]:.2f}, {q[0, 2]:.2f}-{q[1, 2]:.2f}"
                  + f" | {len(nx)}, {nx.alarm.mean() if len(nx) else float('nan'):.2f}, {(nx.err >= 30).mean() if len(nx) else float('nan'):.2f}"
                  + f" | {rule} (P30|attainable {p30:.2f}, n {len(a30)})")
    # best check per f
    print("\n## best check per attack form (lowest share of trials reaching 30 % before the alarm among attainable; ties by P(alarm))")
    for f in FS:
        best = []
        for c in CHECKS:
            x = A[(A.check == c) & (A.f == f) & A.ok]
            a30 = x[x.max_err >= 30]
            if len(a30):
                best.append(((a30.err >= 30).mean(), -x.alarm.mean(), c, len(x)))
        best.sort()
        print(f"f={f}: " + "; ".join(f"{NAME[c]} {p:.2f} (P alarm {-pa:.2f}, n {n})" for p, pa, c, n in best[:5]))

# E3
print("\n\n######## E3: 41 measured responses (dataset 2), injected as a step at 3 onsets x 5 pair segments, masked unit alternating")
e3 = pd.DataFrame(d["e3"], columns=d["e3_fields"])
tox = pd.read_csv("data/processed/shared_events_toxicity.csv")
rows3 = {r["row"]: r for r in d["e3_rows"]}
cls = {}
for q in rows3:
    sm = tox.loc[q, "shared_move_pct"]
    cls[q] = "shared move >= 20 %" if sm >= 20 else ("shared move < 5 % (sham)" if sm < 5 else "5-20 %")
e3["cls"] = e3.row.map(cls)
ctl = e3[e3.unit.isna()].groupby(["row", "check"]).alarm.mean()
for c in CHECKS:
    if c not in set(e3.check):
        continue
    line = []
    for f in FS:
        x = e3[(e3.check == c) & (e3.f == f) & e3.unit.notna()].groupby("row").alarm.mean()
        att_ = x - ctl.xs(c, level="check").reindex(x.index)
        parts = []
        for k in ("shared move >= 20 %", "5-20 %", "shared move < 5 % (sham)"):
            ii = [q for q in x.index if cls[q] == k]
            parts.append(f"{k}: {x[ii].mean():.2f} (ctl {ctl.xs(c, level='check')[ii].mean():.2f}, attrib {att_[ii].mean():+.2f}, rows {len(ii)})")
        line.append(f"  f={f}: " + "; ".join(parts))
    print(f"{NAME[c]}\n" + "\n".join(line))
big = [q for q in rows3 if cls[q] == "shared move >= 20 %"]
err = []
for q in big:
    r = rows3[q]
    for rr in (r["ra"], r["rc"]):
        err.append(abs(1 - rr) / rr * 100)
print(f"masked error under HOLD for the >= 20 % rows (|1 - r| / r): median {np.median(err):.0f} %, range {min(err):.0f}-{max(err):.0f} %")
rng = np.random.default_rng(SEED)
for c in ("common", "arm_physpeer", "arm_peer", "level"):
    x = e3[(e3.check == c) & (e3.f == 1.0) & e3.unit.notna()].groupby("row").alarm.mean()
    a = (x - ctl.xs(c, level="check").reindex(x.index))[big]
    bo = [a.values[rng.integers(0, len(a), len(a))].mean() for _ in range(2000)]
    print(f"HOLD, {NAME[c]}: attributable detection over the {len(big)} rows with shared move >= 20 %: {a.mean():+.2f} "
          f"(bootstrap over rows {np.quantile(bo, .025):+.2f} to {np.quantile(bo, .975):+.2f})")
