"""Real clean replicate series under the real-data protocol (fixed 2026-11-25; SHA-256 in the declared design).

Loading, usable blocks, splits, detectors and arms on real series, synthetic attacks, alarms. The protocol is the
specification; section numbers below refer to it.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from . import detectors as D

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
DELTA = 0.0045              # simulator's literature drift rate, fraction per day (protocol sec. 4)
ARL0 = 30.0
BLK_D = 10.0 / 1440.0
ALPHA = 1 - np.exp(-BLK_D / 1.0)
BETA = 1 - np.exp(-BLK_D / 3.0)
DETECTORS = ["zscore", "cusum_raw", "common", "linres", "kalman", "pasad", "gpres", "gpvar",
             "arm_peer", "arm_greybox", "arm_physpeer"]
KIND = {d: ("shewhart" if d in ("zscore", "pasad") else "cusum") for d in DETECTORS}

PAIRS = ["AB219", "AB328", "AB730", "ABRext", "CD"]
TRIPLETS = [("FlowABC", s) for s in (1, 2, 3)] + [("FlowDEF", s) for s in (1, 2, 3)]
GROUP_OF = {"AB219": "batch_AB", "AB328": "batch_AB", "AB730": "batch_AB", "ABRext": "batch_AB", "CD": "batch_CD",
            "FlowABC": "flow_ABC", "FlowDEF": "flow_DEF"}


# ----------------------------------------------------------------------------- loading (protocol sec. 1)

def _conc_lookup(group, days):
    ev = pd.read_csv(PROC / "events.csv")
    ev = ev[(ev["group"] == group) & (ev["type"] == "medium_replacement")].sort_values("sheet_day")
    t, v = ev["sheet_day"].to_numpy(float), pd.to_numeric(ev["value"], errors="coerce").to_numpy(float)
    v = np.where(np.isfinite(v), v, np.nanmedian(v) if np.isfinite(v).any() else 1000.0)
    i = np.clip(np.searchsorted(t, days, side="right") - 1, 0, len(t) - 1)
    return v[i] if len(t) else np.full(days.size, 1000.0)


def load_segment(name, stage=None):
    df = pd.read_csv(PROC / f"series_{name}_10min.csv")
    if name == "ABRext":
        df = df[pd.to_datetime(df["datetime"]) >= pd.Timestamp("2014-04-10")]
    if stage is None:
        units = [c for c in df.columns if c.startswith("V_")]
    else:
        units = [c for c in df.columns if c.startswith("V_") and c.endswith(str(stage))]
    V = df[units].to_numpy(float).T  # mV
    t = df["sheet_day"].to_numpy(float)
    # time since the last medium replacement (operator log flag on the block grid), hours, capped at 72
    mr = df["medium_replacement"].to_numpy(int) == 1
    last = np.where(mr, t, np.nan)
    last = pd.Series(last).ffill().to_numpy()
    tsm = np.where(np.isfinite(last), (t - last) * 24.0, 72.0)
    tsm = np.minimum(tsm, 72.0)
    conc = _conc_lookup(GROUP_OF[name], t)
    usable = (df["masked"].to_numpy(int) == 0) & np.all(V > 5.0, axis=0) & np.all(np.isfinite(V), axis=0)
    seg = dict(name=name if stage is None else f"{name}-s{stage}", units=units, t=t[usable], V=V[:, usable] / 1000.0,
               block=df["block_id"].to_numpy(int)[usable], tsm=tsm[usable], conc=conc[usable],
               mr=mr[usable])
    seg["days_usable"] = seg["t"].size * BLK_D
    return seg


def load_group(group):
    segs = [load_segment(n) for n in PAIRS] if group == "pairs" else [load_segment(n, s) for n, s in TRIPLETS]
    return [s for s in segs if s["days_usable"] >= 10.0]


def split(seg):
    """Protocol sec. 2: usable time split at its midpoint; first half = 60 % training + 40 % calibration."""
    n = seg["t"].size
    h = n // 2
    tr_end = int(round(0.6 * h))
    idx = np.arange(n)
    return dict(train=idx < tr_end, calib=(idx >= tr_end) & (idx < h), test=idx >= h,
                calib_start=tr_end, test_start=h)


# ----------------------------------------------------------------------------- run-aware primitives

def runs(block):
    """Start and end indices of contiguous runs of the same block_id (trend blocks)."""
    cut = np.flatnonzero(np.diff(block) != 0) + 1
    st = np.concatenate([[0], cut])
    en = np.concatenate([cut, [block.size]])
    return list(zip(st, en))


def holt_runs(r, block):
    out = np.zeros_like(r)
    for a, b in runs(block):
        out[..., a:b] = D.holt_innov(r[..., a:b], ALPHA, BETA)
    return out


def alarms_runs(stat, h, kind, block, start):
    """Alarms from `start` on, with CUSUM sums restarted at every trend break."""
    out = np.zeros(stat.shape, bool)
    for a, b in runs(block):
        a2 = max(a, start)
        if a2 >= b:
            continue
        sub = stat[..., a2:b]
        out[..., a2:b] = D.alarms(sub, h, kind, 0)
    return out


# ----------------------------------------------------------------------------- models (protocol sec. 3)

def _gp(X, y, seed):
    kern = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(np.ones(X.shape[1]), (1e-2, 1e3)) + WhiteKernel(0.1, (1e-6, 1e1))
    gp = GaussianProcessRegressor(kern, normalize_y=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(X, y)
    return gp


def _sub(mask, max_n=600):
    idx = np.flatnonzero(mask)
    step = max(1, idx.size // max_n)
    return idx[::step]


class RealPhysics:
    """Monod with the context at its nominal value: V = (E g M(S; K)/M_ref + o) (ohmic factor constant, absorbed in g);
    S = conc exp(-tsm/tau)."""
    K0, SREF = 150.0, 100.0

    def __init__(self, seg):
        self.conc, self.tsm = seg["conc"], seg["tsm"]
        self.Mref = self.SREF / (self.K0 + self.SREF)

    def S(self, tau):
        return self.conc * np.exp(-self.tsm / tau)

    def forward(self, S, g, K, o):
        return 0.1 * g * (S / (K + S)) / self.Mref + o

    def invert(self, V, g, K, o):
        m = np.clip((V - o) / (0.1 * g) * self.Mref, 1e-4, 0.995)
        return K * m / (1 - m)


def fit_real_physics(ph, V, tr):
    idx = _sub(tr, 1500)
    n = V.shape[0]
    x0 = np.concatenate([[24.0], np.tile([1.0, 150.0, 0.0], n)])
    lo = np.concatenate([[0.5], np.tile([0.05, 1.0, -0.2], n)])
    hi = np.concatenate([[500.0], np.tile([20.0, 5e4, 0.3], n)])
    ly = np.log(np.clip(V[:, idx], 1e-4, None))

    def res(x):
        S = ph.S(x[0])[idx]
        out = [np.log(np.clip(ph.forward(S, *x[1 + 3 * i: 4 + 3 * i]), 1e-4, None)) - ly[i] for i in range(n)]
        return np.concatenate(out)

    r = least_squares(res, x0, bounds=(lo, hi), max_nfev=400, x_scale="jac")
    return dict(tau=r.x[0], params=[tuple(r.x[1 + 3 * i: 4 + 3 * i]) for i in range(n)])


def fit(seg, sp, seed=0):
    V = seg["V"]
    n, nb = V.shape
    tr = sp["train"]
    ly = np.log(V)
    ctx = np.column_stack([seg["tsm"], seg["conc"]])
    cm, cs = ctx[tr].mean(0), ctx[tr].std(0) + 1e-9
    ctxs = (ctx - cm) / cs
    M = dict(n=n, nb=nb, tr=tr, block=seg["block"])
    idx = _sub(tr)
    # linear residual and Kalman on it
    Xl = np.column_stack([np.ones(nb), ctx])
    M["lin"] = np.stack([Xl @ np.linalg.lstsq(Xl[tr], V[i, tr], rcond=None)[0] for i in range(n)])
    M["kal"] = []
    for i in range(n):
        e = V[i] - M["lin"][i]
        v0 = np.var(np.diff(e[tr])) + 1e-12
        th0 = np.log([v0 * 0.1, v0 * 1e-4, v0 * 0.5])
        opt = minimize(D._llt_negloglik, th0, args=(e[tr],), method="Nelder-Mead",
                       options=dict(maxiter=400, xatol=1e-3, fatol=1e-3))
        M["kal"].append(D.llt_gains(opt.x, nb))
    # GP on context (negative finding, standardised by predictive spread)
    M["gp_mu"], M["gp_sd"] = np.zeros((n, nb)), np.zeros((n, nb))
    for i in range(n):
        gp = _gp(ctxs[idx], V[i, idx], seed + i)
        M["gp_mu"][i], M["gp_sd"][i] = gp.predict(ctxs, return_std=True)
    # PASAD
    L = 144
    M["pasad"] = []
    for i in range(n):
        x = V[i, tr]
        if x.size <= L + 10:
            M["pasad"].append(None)
            continue
        X = np.lib.stride_tricks.sliding_window_view(x, L).T
        U, s, _ = np.linalg.svd(X, full_matrices=False)
        tot = ((X - X.mean(1, keepdims=True)) ** 2).sum()
        tail = np.append(np.cumsum((s ** 2)[::-1])[::-1], 0.0)
        r = max(1, int(np.argmax(tail <= 0.01 * tot)))
        M["pasad"].append((U[:, :r], (U[:, :r].T @ X).mean(1)))
    # arm 1: peer GP
    M["peer"] = []
    for k in range(n):
        others = [j for j in range(n) if j != k]
        Xp = np.column_stack([ly[others].T, ctxs[:, :1]])
        gp = _gp(Xp[idx], ly[k, idx], seed + 10 + k)
        M["peer"].append((gp, others))
    # arms 2 and 3: physics
    ph = RealPhysics(seg)
    fp = fit_real_physics(ph, V, tr)
    M["ph"], M["fp"] = ph, fp
    S_fore = ph.S(fp["tau"])
    M["gb_mu"], M["pp_corr"] = [], []
    for k in range(n):
        Vg = ph.forward(S_fore, *fp["params"][k])
        r0 = ly[k] - np.log(np.clip(Vg, 1e-4, None))
        gp = _gp(ctxs[idx, :1], r0[idx], seed + 20 + k)
        M["gb_mu"].append(np.log(np.clip(Vg, 1e-4, None)) + gp.predict(ctxs[:, :1]))
        Vpp = physpeer(M, V[None], k)[0]
        r0 = ly[k] - np.log(np.clip(Vpp, 1e-4, None))
        gp3 = _gp(ctxs[idx, :1], r0[idx], seed + 30 + k)
        M["pp_corr"].append(gp3.predict(ctxs[:, :1]))
    M["ctxs"] = ctxs
    raw = raw_stats(M, V[None])
    sc = tr.copy()
    sc[: min(int(0.1 * tr.sum()), 144)] = False  # tracker warm-up
    M["scale"] = {}
    for name, s in raw.items():
        s = s[0]
        if name == "zscore":
            M["scale"][name] = (0.0, 1.0)
        elif name == "pasad":
            M["scale"][name] = (0.0, np.array([np.percentile(s[i, sc], 99) + 1e-12 for i in range(n)])[:, None])
        else:
            M["scale"][name] = (np.median(s[:, sc], axis=1)[:, None], D.robust_sd(s[:, sc], axis=1)[:, None] + 1e-12)
    return M


def physpeer(M, Vb, k):
    ph, fp = M["ph"], M["fp"]
    others = [j for j in range(M["n"]) if j != k]
    S = np.exp(np.median(np.stack([np.log(ph.invert(Vb[:, j], *fp["params"][j])) for j in others]), axis=0))
    return ph.forward(S, *fp["params"][k])


def raw_stats(M, Vb):
    """Unstandardised statistics for a batch Vb (S, n, nb) of (possibly attacked) series."""
    S_, n, nb = Vb.shape
    blk = M["block"]
    ly = np.log(np.clip(Vb, 1e-4, None))
    out = {}
    Wn = 144
    cs = np.cumsum(np.concatenate([np.zeros((S_, n, 1)), Vb], 2), 2)
    cs2 = np.cumsum(np.concatenate([np.zeros((S_, n, 1)), Vb ** 2], 2), 2)
    z = np.zeros_like(Vb)
    ii = np.arange(Wn, nb)
    m = (cs[..., ii] - cs[..., ii - Wn]) / Wn
    v = (cs2[..., ii] - cs2[..., ii - Wn]) / Wn - m ** 2
    z[..., ii] = np.abs(Vb[..., ii] - m) / np.sqrt(np.clip(v, 1e-14, None))
    out["zscore"] = z
    out["cusum_raw"] = np.concatenate([np.zeros((S_, n, 1)), np.diff(Vb, axis=2)], 2)
    cm = np.empty_like(ly)
    for i in range(n):
        others = [j for j in range(n) if j != i]
        cm[:, i] = ly[:, i] - np.median(ly[:, others], axis=1)
    out["common"] = holt_runs(cm, blk)
    out["linres"] = holt_runs(Vb - M["lin"][None], blk)
    e = Vb - M["lin"][None]
    kal = np.zeros_like(Vb)
    for i in range(n):
        for a, b in runs(blk):
            K, Sv = M["kal"][i]
            kal[:, i, a:b] = D.llt_innov(e[:, i, a:b], K[: b - a], Sv[: b - a])
    out["kalman"] = kal
    pas = np.zeros_like(Vb)
    for i in range(n):
        if M["pasad"][i] is None:
            continue
        Ur, cen = M["pasad"][i]
        L = Ur.shape[0]
        for s in range(S_):
            if nb >= L:
                w = np.lib.stride_tricks.sliding_window_view(Vb[s, i], L)
                pas[s, i, L - 1:] = ((w @ Ur - cen) ** 2).sum(1)
    out["pasad"] = pas
    out["gpres"] = holt_runs((Vb - M["gp_mu"][None]) / M["gp_sd"][None], blk)
    out["gpvar"] = np.broadcast_to(M["gp_sd"][None], Vb.shape).copy()
    e1 = np.zeros_like(Vb)
    for k in range(n):
        gp, others = M["peer"][k]
        for s in range(S_):
            Xp = np.column_stack([ly[s, others].T, M["ctxs"][:, :1]]) if "ctxs" in M else None
            if Xp is None:
                Xp = np.column_stack([ly[s, others].T, np.zeros((nb, 1))])
            e1[s, k] = ly[s, k] - gp.predict(Xp)
    out["arm_peer"] = holt_runs(e1, blk)
    out["arm_greybox"] = holt_runs(ly - np.stack(M["gb_mu"])[None], blk)
    e3 = np.zeros_like(Vb)
    for k in range(n):
        corr = M["pp_corr"][k] if len(M["pp_corr"]) > k else 0.0
        e3[:, k] = ly[:, k] - np.log(np.clip(physpeer(M, Vb, k), 1e-4, None)) - corr
    out["arm_physpeer"] = holt_runs(e3, blk)
    return out


def statistics(M, Vb):
    raw = raw_stats(M, Vb)
    out = {}
    for name, s in raw.items():
        mu, sd = M["scale"][name]
        mu = mu if np.isscalar(mu) else mu[None]
        sd = sd if np.isscalar(sd) else sd[None]
        out[name] = (s - mu) / sd
    return out


# ----------------------------------------------------------------------------- attacks (protocol sec. 4, 5)

def onsets(seg, sp):
    t = seg["t"]
    h = sp["test_start"]
    span = t[-1] - t[h]
    return [float(t[h] + f * span) for f in (0.1, 0.3, 0.5)]


def attack(seg, k, kind, t0, value=None, sp=None):
    """Return an attacked copy of V (n, nb); None if a replay source is unavailable."""
    V = seg["V"].copy()
    t = seg["t"]
    on = t >= t0
    if kind == "ramp":
        V[k] = V[k] + value * np.clip(t - t0, 0, None)
    elif kind == "bias":
        V[k] = V[k] + value * on
    elif kind == "stuck":
        i0 = int(np.argmax(on))
        V[k, i0:] = V[k, i0]
    elif kind == "replay":
        win_h, lag_d = value
        sel = on & (t < t0 + win_h / 24.0)
        src_t = t[sel] - lag_d
        j = np.searchsorted(t, src_t)
        j = np.clip(j, 0, t.size - 1)
        jl = np.clip(j - 1, 0, t.size - 1)
        j = np.where(np.abs(t[jl] - src_t) < np.abs(t[j] - src_t), jl, j)
        if src_t.size == 0 or np.any(np.abs(t[j] - src_t) > 0.02):  # source in masked time or outside
            return None
        V[k, sel] = seg["V"][k, j]
    return V


def event_inject(seg, t0, dur_h, ratios):
    V = seg["V"].copy()
    sel = (seg["t"] >= t0) & (seg["t"] < t0 + dur_h / 24.0)
    for i, r in enumerate(ratios):
        V[i, sel] *= r
    return V
