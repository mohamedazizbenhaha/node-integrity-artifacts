"""Detectors (the declared design), fitted on the training days of a clean run, applied to block series.

Every detector turns the 10-minute block series of each reactor into a per-block statistic; the alarm
rule is either Page's two-sided CUSUM (reference k, threshold h, reset after each alarm) or a one-sided
Shewhart threshold (alarm at each upward crossing). Thresholds h are calibrated on clean runs only
(`calibrate`), one h per detector, common to all reactors (statistics are standardised per reactor on
the training days).

Drift handling, decided before any run: a GP or linear model trained on days 0-14 cannot extrapolate in
biofilm age, so biofilm age is not a GP input (deviation from the declared design, which lists it); instead the
residual detectors share one drift tracker (Holt level and trend, time constants in params.yaml) and
alarm on its innovation. The Kalman detector has its own local-linear-trend model, fitted by maximum
likelihood on the training residual.
"""
from __future__ import annotations

import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import minimize
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

CUSUM_DETECTORS = ["cusum_raw", "linres", "gpres", "gpvar", "common", "kalman"]
SHEWHART_DETECTORS = ["zscore", "context", "fingerprint", "pasad"]
ALL_DETECTORS = ["zscore", "cusum_raw", "linres", "kalman", "pasad", "gpres", "gpvar", "common",
                 "context", "fingerprint"]
BIG = 1e6


# ----------------------------------------------------------------------------- helpers

def robust_sd(x, axis=None):
    x = np.asarray(x, float)
    med = np.nanmedian(x, axis=axis, keepdims=True)
    return 1.4826 * np.nanmedian(np.abs(x - med), axis=axis)


def physics_feature(B: dict, p: dict) -> np.ndarray:
    """Grey-box prediction shape from measured context and the operator log, with nominal constants.
    The background S_b is unknown to the detector: the middle of its range is used, no consumption."""
    c = p["cell"]
    s_b = float(np.mean(p["water"]["background_mgCOD_L"]))
    S = s_b + B["A"]
    mon = lambda s: s / (c["K_S_mgCOD_L"] + s)  # noqa: E731
    M = mon(S) / mon(c["S_ref_mgCOD_L"])
    temp = c["Q10"] ** ((B["T"] - c["T_ref_C"]) / 10.0)
    fph = 1.0 - c["fpH_width"] * (B["pH"] - c["pH0"]) ** 2
    R_ext, R_int = c["R_ext_ohm"], c["R_int_ohm"]
    R_ohm = c["ohmic_share"] * R_int
    ohm = R_ext / (R_ext + R_int - R_ohm + R_ohm * c["kappa0_mS_cm"] / np.clip(B["kappa"], 0.1, None))
    E_ref = c["V_ref_V"] * (R_ext + R_int) / R_ext
    return (E_ref * M * temp * fph + c["nernst_slope_V_per_pH"] * (B["pH"] - c["pH0"])) * ohm


def lin_design(B: dict) -> np.ndarray:
    nb = B["pH"].size
    return np.column_stack([np.ones(nb), B["pH"], B["kappa"], B["T"], B["DO"], B["tsi_h"], B["A"],
                            B["tsf_h"]])


def gp_inputs(B: dict) -> np.ndarray:
    return np.column_stack([B["pH"], B["kappa"], B["T"], B["DO"], B["tsi_h"], B["A"], B["tsf_h"]])


def holt_innov(r: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """One-step-ahead innovations of Holt's level-and-trend smoother along the last axis."""
    r = np.asarray(r, float)
    out = np.zeros_like(r)
    L = r[..., 0].copy()
    T = np.zeros_like(L)
    for t in range(1, r.shape[-1]):
        f = L + T
        e = r[..., t] - f
        out[..., t] = e
        L_new = f + alpha * e
        T = T + beta * (L_new - L - T)
        L = L_new
    return out


def _llt_negloglik(theta, e):
    qL, qT, R = np.exp(theta)
    x0, x1 = e[0], 0.0
    P00, P01, P11 = R, 0.0, 1e-6 + qT * 10
    nll = 0.0
    for t in range(1, e.size):
        # predict
        x0, x1 = x0 + x1, x1
        P00, P01, P11 = P00 + 2 * P01 + P11 + qL, P01 + P11, P11 + qT
        S = P00 + R
        v = e[t] - x0
        nll += 0.5 * (np.log(S) + v * v / S)
        K0, K1 = P00 / S, P01 / S
        x0, x1 = x0 + K0 * v, x1 + K1 * v
        P00, P01, P11 = (1 - K0) * P00, (1 - K0) * P01, P11 - K1 * P01
    return nll


def llt_gains(theta, n):
    """Data-independent Kalman gains and innovation variances of the local linear trend model."""
    qL, qT, R = np.exp(theta)
    P00, P01, P11 = R, 0.0, 1e-6 + qT * 10
    K = np.zeros((n, 2))
    S_ = np.ones(n)
    for t in range(1, n):
        P00, P01, P11 = P00 + 2 * P01 + P11 + qL, P01 + P11, P11 + qT
        S = P00 + R
        K0, K1 = P00 / S, P01 / S
        K[t] = K0, K1
        S_[t] = S
        P00, P01, P11 = (1 - K0) * P00, (1 - K0) * P01, P11 - K1 * P01
    return K, S_


def llt_innov(e: np.ndarray, K: np.ndarray, S: np.ndarray) -> np.ndarray:
    e = np.asarray(e, float)
    out = np.zeros_like(e)
    x0 = e[..., 0].copy()
    x1 = np.zeros_like(x0)
    for t in range(1, e.shape[-1]):
        x0 = x0 + x1
        v = e[..., t] - x0
        out[..., t] = v / np.sqrt(S[t])
        x0 = x0 + K[t, 0] * v
        x1 = x1 + K[t, 1] * v
    return out


# ----------------------------------------------------------------------------- raw-sample features

_POW = None


def window_hashes(codes_k: np.ndarray, bs: int) -> np.ndarray:
    """Polynomial hash (uint64, wrap-around) of every window of `bs` consecutive codes."""
    global _POW
    if _POW is None or _POW.size != bs:
        _POW = (np.uint64(1_000_003) ** np.arange(bs, dtype=np.uint64)).astype(np.uint64)
    win = sliding_window_view(codes_k.astype(np.uint64), bs)
    with np.errstate(over="ignore"):
        return (win * _POW).sum(axis=1, dtype=np.uint64)


def history_match(codes_k: np.ndarray, bs: int) -> np.ndarray:
    """True for each block whose exact sample sequence appeared earlier in the history (ending before
    the block starts)."""
    h = window_hashes(codes_k, bs)
    uniq, first = np.unique(h, return_index=True)
    nb = codes_k.size // bs
    starts = np.arange(nb) * bs
    hb = h[starts]
    pos = np.searchsorted(uniq, hb)
    return first[pos] + bs <= starts


def block_noise_features(codes_k: np.ndarray, bs: int) -> np.ndarray:
    """Per block, on the linearly detrended raw codes: log variance, lag-1 autocorrelation, number of
    distinct quantisation levels. Shape (nb, 3)."""
    nb = codes_k.size // bs
    c = codes_k[: nb * bs].reshape(nb, bs).astype(float)
    t = np.arange(bs) - (bs - 1) / 2
    cm = c.mean(axis=1, keepdims=True)
    slope = (c * t).sum(axis=1, keepdims=True) / (t * t).sum()
    r = c - cm - slope * t
    var = (r * r).mean(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ac = (r[:, 1:] * r[:, :-1]).sum(axis=1) / (r * r).sum(axis=1)
    ac = np.nan_to_num(ac, nan=0.0)
    srt = np.sort(codes_k[: nb * bs].reshape(nb, bs), axis=1)
    lev = 1 + (np.diff(srt, axis=1) != 0).sum(axis=1)
    return np.column_stack([np.log(var + 1e-6), ac, np.log(lev)])


# ----------------------------------------------------------------------------- fitting

def fit(run: dict, B: dict, p: dict, seed: int = 0) -> dict:
    """Fit every detector on the training days (t < train_days) of a clean run."""
    tm, dp = p["timing"], p["detectors"]
    tr = B["t_d"] < tm["train_days"]
    sc = (B["t_d"] >= 2.0) & tr  # standardisation window (after the trackers' warm-up)
    nb = B["y"].shape[1]
    dtb_d = run["bs"] * run["dt"] / 86400.0
    alpha = 1 - np.exp(-dtb_d / dp["holt_level_days"])
    beta = 1 - np.exp(-dtb_d / dp["holt_trend_days"])
    phys = physics_feature(B, p)
    Xl = lin_design(B)
    Xg = gp_inputs(B)
    gmu, gsd = Xg[tr].mean(axis=0), Xg[tr].std(axis=0) + 1e-9
    Xg = (Xg - gmu) / gsd
    M = dict(alpha=alpha, beta=beta, tr=tr, sc=sc, start=int(np.argmax(~tr)), nb=nb, bs=run["bs"])
    M["mu"], M["sd"], M["sdf"] = np.zeros((4, nb)), np.zeros((4, nb)), np.zeros((4, nb))
    M["lin_pred"] = np.zeros((4, nb))
    M["kal"] = []
    stride = dp["gp_train_stride"]
    for i in range(4):
        y = B["y"][i]
        # hybrid: physics shape scaled per reactor, GP on the residual (project notes form 4)
        A = np.column_stack([phys, np.ones(nb)])
        ab = np.linalg.lstsq(A[tr], y[tr], rcond=None)[0]
        base = A @ ab
        res = y - base
        kern = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(np.ones(Xg.shape[1]), (1e-2, 1e3)) \
            + WhiteKernel(0.1, (1e-6, 1e1))
        gp = GaussianProcessRegressor(kern, normalize_y=True, random_state=seed + i)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit(Xg[tr][::stride], res[tr][::stride])
        m, s = gp.predict(Xg, return_std=True)
        noise_var = gp.kernel_.k2.noise_level * gp._y_train_std ** 2
        M["mu"][i], M["sd"][i] = base + m, s
        M["sdf"][i] = np.sqrt(np.clip(s ** 2 - noise_var, 0, None))
        # linear residual baseline and the Kalman model on it
        beta_l = np.linalg.lstsq(Xl[tr], y[tr], rcond=None)[0]
        M["lin_pred"][i] = Xl @ beta_l
        e = y - M["lin_pred"][i]
        v0 = np.var(np.diff(e[tr])) + 1e-12
        th0 = np.log([v0 * 0.1, v0 * 1e-4, v0 * 0.5])
        opt = minimize(_llt_negloglik, th0, args=(e[tr],), method="Nelder-Mead",
                       options=dict(maxiter=400, xatol=1e-3, fatol=1e-3))
        K, S = llt_gains(opt.x, nb)
        M["kal"].append((K, S))
    M["gp_kernel"] = str(gp.kernel_)
    M["phys"] = phys

    # PASAD signal subspace per reactor (aoudi2018pasad)
    L = dp["pasad_lag_blocks"]
    M["pasad"] = []
    for i in range(4):
        x = B["y"][i][tr]
        X = sliding_window_view(x, L).T  # L x K
        U, s, _ = np.linalg.svd(X, full_matrices=False)
        tot_c = ((X - X.mean(axis=1, keepdims=True)) ** 2).sum()
        tail = np.cumsum((s ** 2)[::-1])[::-1]  # tail[r] = energy beyond the first r components
        tail = np.append(tail, 0.0)
        r = int(np.argmax(tail <= (1 - dp["pasad_energy"]) * tot_c))
        r = max(r, 1)
        Ur = U[:, :r]
        cen = (Ur.T @ X).mean(axis=1)
        M["pasad"].append((Ur, cen))

    # context-consistency events: fills and non-zero doses (the operator log)
    blk_s = run["bs"] * run["dt"]
    w = int(round(3600.0 / blk_s))
    ev = []
    for e in run["events"]:
        if e["kind"] == "dose" and e["dose"] == 0:
            continue
        be = int(e["t_h"] * 3600.0 // blk_s)
        if be - w >= 0 and be + 2 * w < nb:
            ev.append(be)
    M["ctx_ev"] = np.array(sorted(set(ev)), dtype=int)
    M["ctx_w"] = w

    # standardisation of every statistic on the training days, from the clean run itself
    clean = raw_stats(M, B["y"][None], [run["codes"]])
    M["scale"] = {}
    for name, s in clean.items():
        s = s[0]
        if name == "context":
            evt = M["ctx_ev"][B["t_d"][M["ctx_ev"]] < tm["train_days"]]
            M["scale"][name] = (0.0, robust_sd(s[:, evt + 2 * w]) + 1e-12)  # pooled over reactors
        elif name in ("fingerprint",):
            med = np.median(s[:, sc, :], axis=1, keepdims=True)
            M["scale"][name] = (med, robust_sd(s[:, sc, :], axis=1)[:, None, :] + 1e-9)
        elif name == "pasad":
            M["scale"][name] = (0.0, np.percentile(s[:, sc], 99, axis=1)[:, None] + 1e-12)
        else:
            mu = np.median(s[:, sc], axis=1)[:, None]
            M["scale"][name] = (mu, robust_sd(s[:, sc], axis=1)[:, None] + 1e-12)
    return M


# ----------------------------------------------------------------------------- statistics

def raw_stats(M: dict, Y: np.ndarray, codes_list: list | None = None, which=None) -> dict:
    """Unstandardised statistics for a batch of block series Y (S, 4, nb). `codes_list` (one (4, N)
    array per series) is needed only for the fingerprint."""
    which = which or ALL_DETECTORS
    out = {}
    S_, _, nb = Y.shape
    if "zscore" in which:
        Wn = int(round(24 * 6.06))
        cs = np.cumsum(np.concatenate([np.zeros((S_, 4, 1)), Y], axis=2), axis=2)
        cs2 = np.cumsum(np.concatenate([np.zeros((S_, 4, 1)), Y ** 2], axis=2), axis=2)
        z = np.zeros_like(Y)
        idx = np.arange(Wn, nb)
        m = (cs[..., idx] - cs[..., idx - Wn]) / Wn
        v = (cs2[..., idx] - cs2[..., idx - Wn]) / Wn - m ** 2
        z[..., idx] = (Y[..., idx] - m) / np.sqrt(np.clip(v, 1e-14, None))
        out["zscore"] = z
    if "cusum_raw" in which:
        out["cusum_raw"] = np.concatenate([np.zeros((S_, 4, 1)), np.diff(Y, axis=2)], axis=2)
    if "linres" in which:
        out["linres"] = holt_innov(Y - M["lin_pred"][None], M["alpha"], M["beta"])
    if "kalman" in which:
        e = Y - M["lin_pred"][None]
        out["kalman"] = np.stack([llt_innov(e[:, i], *M["kal"][i]) for i in range(4)], axis=1)
    r = (Y - M["mu"][None]) / M["sd"][None]
    if "gpres" in which:
        out["gpres"] = holt_innov(r, M["alpha"], M["beta"])
    if "gpvar" in which:
        out["gpvar"] = np.broadcast_to(M["sdf"][None], Y.shape).copy()
    if "common" in which:
        # common-mode test: each reading relative to the other three reactors of the vessel. The water
        # acts on every reactor multiplicatively (the declared design), so log y_i - median_j log y_j removes
        # it without a model; constant unit offsets go into the tracker's level. Per-reactor model
        # residuals do not cancel the water (each reactor's model extrapolates differently).
        ly = np.log(np.clip(Y, 1e-4, None))
        cm = np.empty_like(ly)
        for i in range(4):
            others = [j for j in range(4) if j != i]
            cm[:, i] = ly[:, i] - np.median(ly[:, others], axis=1)
        out["common"] = holt_innov(cm, M["alpha"], M["beta"])
    if "context" in which:
        ev, w = M["ctx_ev"], M["ctx_w"]
        st = np.zeros_like(Y)
        D = Y - M["mu"][None]
        cs = np.cumsum(np.concatenate([np.zeros((S_, 4, 1)), D], axis=2), axis=2)
        pre = (cs[..., ev] - cs[..., ev - w]) / w
        post = (cs[..., ev + 2 * w] - cs[..., ev + w]) / w
        st[..., ev + 2 * w] = post - pre
        out["context"] = st
    if "pasad" in which:
        L = M["pasad"][0][0].shape[0]
        st = np.zeros_like(Y)
        for i in range(4):
            Ur, cen = M["pasad"][i]
            for s_ in range(S_):
                win = sliding_window_view(Y[s_, i], L)  # (nb-L+1, L)
                proj = win @ Ur
                st[s_, i, L - 1:] = ((proj - cen) ** 2).sum(axis=1)
        out["pasad"] = st
    if "fingerprint" in which and codes_list is not None:
        bs = M["bs"]
        feats = np.zeros((S_, 4, nb, 3))
        match = np.zeros((S_, 4, nb), bool)
        for s_, cd in enumerate(codes_list):
            for i in range(4):
                feats[s_, i] = block_noise_features(cd[i], bs)[:nb]
                match[s_, i] = history_match(cd[i], bs)[:nb]
        out["fingerprint"] = feats
        out["fingerprint_match"] = match
    return out


def statistics(M: dict, Y: np.ndarray, codes_list: list | None = None, which=None) -> dict:
    """Standardised per-block statistics (S, 4, nb) for each detector."""
    raw = raw_stats(M, Y, codes_list, which)
    out = {}
    for name, s in raw.items():
        if name == "fingerprint_match":
            continue
        if name == "zscore":
            out[name] = np.abs(s)
        elif name == "context":
            out[name] = np.abs(s) / M["scale"]["context"][1]
        elif name == "fingerprint":
            med, sd = M["scale"]["fingerprint"]
            z = np.abs((s - med[None]) / sd[None]).max(axis=-1)
            z[raw["fingerprint_match"]] = BIG
            out[name] = z
        elif name == "pasad":
            out[name] = s / M["scale"]["pasad"][1][None]
        else:
            mu, sd = M["scale"][name]
            out[name] = (s - mu[None]) / sd[None]
    return out


# ----------------------------------------------------------------------------- alarms

def alarms(stat: np.ndarray, h: float, kind: str, start: int, k: float = 0.5) -> np.ndarray:
    """Boolean alarm events (..., nb); nothing before `start`."""
    s = np.nan_to_num(np.asarray(stat, float))
    out = np.zeros(s.shape, bool)
    if kind == "shewhart":
        above = s > h
        out[..., start + 1:] = above[..., start + 1:] & ~above[..., start:-1]
        out[..., start] = above[..., start]
        return out
    gp = np.zeros(s.shape[:-1])
    gn = np.zeros(s.shape[:-1])
    for t in range(start, s.shape[-1]):
        gp = np.maximum(0.0, gp + s[..., t] - k)
        gn = np.maximum(0.0, gn - s[..., t] - k)
        a = (gp > h) | (gn > h)
        out[..., t] = a
        gp[a] = 0.0
        gn[a] = 0.0
    return out


def kind_of(name: str) -> str:
    return "cusum" if name in CUSUM_DETECTORS else "shewhart"


def false_alarm_rate(stat: np.ndarray, h: float, kind: str, start: int, days: float) -> float:
    """Alarms per reactor-day over the scoring window."""
    a = alarms(stat, h, kind, start)
    n_series = int(np.prod(stat.shape[:-1]))
    return a.sum() / (n_series * days)


def calibrate(stat: np.ndarray, kind: str, start: int, days: float, arl0_days: float,
              iters: int = 40) -> float:
    """Smallest h whose false-alarm rate on clean runs is at most 1/ARL0 (bisection in log h)."""
    target = 1.0 / arl0_days
    lo, hi = np.log(1e-3), np.log(1e7)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if false_alarm_rate(stat, np.exp(mid), kind, start, days) > target:
            lo = mid
        else:
            hi = mid
    return float(np.exp(hi))
