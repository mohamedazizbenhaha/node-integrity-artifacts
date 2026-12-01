"""Learned arms pre-declared after desk run 1 (the declared design). Fitted on the training days of a clean run.

arm_peer      learned peer model: GP predicts log y_k from the other three readings and the context.
arm_greybox   grey-box GP: per-reactor physics (Nernst, Monod, ohmic) fitted on training, substrate forecast
              from the operator log; GP on the physics residual only.
arm_physpeer  physics-informed peer model: the three peers' physics inverted to the shared substrate
              (inverse Monod), reactor k predicted from it through its own physics; GP learns only k's
              specific deviation.

Every arm: residual = target - prediction (log volts), not divided by the GP predictive spread (desk run 1
showed that spread grows out of sample and dilutes the residual), then the shared drift tracker (Holt) and
Page's CUSUM, threshold calibrated on clean runs at ARL0 = 30 d like every detector.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import least_squares
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from . import detectors as D

ARMS = ["arm_peer", "arm_greybox", "arm_physpeer"]


def _gp(X, y, seed):
    kern = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(np.ones(X.shape[1]), (1e-2, 1e3)) + WhiteKernel(0.1, (1e-6, 1e1))
    gp = GaussianProcessRegressor(kern, normalize_y=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(X, y)
    return gp


def _ctx(B):
    return np.column_stack([B["pH"], B["kappa"], B["T"], B["tsf_h"], B["tsi_h"], B["A"]])


# ----------------------------------------------------------------------------- physics of the detector

class Physics:
    """Detector-side physics with nominal constants (Q10, f_pH width, Nernst slope, ohmic share, R_ext);
    per reactor: gain g, half-saturation K, internal resistance R, additive EMF offset o, training drift a."""

    def __init__(self, p, run, B):
        c = p["cell"]
        self.c = c
        self.E_ref = c["V_ref_V"] * (c["R_ext_ohm"] + c["R_int_ohm"]) / c["R_ext_ohm"]
        self.Mref = c["S_ref_mgCOD_L"] / (c["K_S_mgCOD_L"] + c["S_ref_mgCOD_L"])
        self.temp = c["Q10"] ** ((B["T"] - c["T_ref_C"]) / 10.0)
        self.fph = 1.0 - c["fpH_width"] * (B["pH"] - c["pH0"]) ** 2
        self.nernst = c["nernst_slope_V_per_pH"] * (B["pH"] - c["pH0"])
        self.kap = np.clip(B["kappa"], 0.1, None)
        self.age = B["age_d"]
        blk_d = run["bs"] * run["dt"] / 86400.0
        t = B["t_d"]
        nb = t.size
        # operator log on the block grid: fill index per block, dose impulses per block
        self.fill_idx = np.zeros(nb, int)
        self.dose = np.zeros(nb)
        self.dose_dt = np.zeros(nb)  # time from the dose to the block midpoint (h)
        fi = -1
        fills = []
        for e in run["events"]:
            b = int(np.floor(e["t_h"] / 24.0 / blk_d))
            if b >= nb:
                break
            if e["kind"] == "fill":
                fi += 1
                fills.append(b)
            elif e["dose"] > 0:
                self.dose[b] += e["dose"]
                self.dose_dt[b] = (t[b] - e["t_h"] / 24.0) * 24.0
        self.fills = np.array(fills)
        self.fill_idx = np.searchsorted(self.fills, np.arange(nb), side="right") - 1
        self.tsf = B["tsf_h"]
        self.blk_h = blk_d * 24.0

    def substrate(self, Sb_per_fill, tau_h, sl=slice(None)):
        """S per block = background of the fill decaying + doses decaying (first-order consumption)."""
        # doses decay first-order and are cleared at each fill: within a fill segment,
        # add[b] = sum_{b' <= b} imp[b'] a^(b - b'), computed with segment-relative exponents
        nb = self.fill_idx.size
        lam = self.blk_h / tau_h
        imp = self.dose * np.exp(-self.dose_dt / tau_h)
        seg_start = np.where(self.fill_idx >= 0, self.fills[np.clip(self.fill_idx, 0, None)], 0)
        rel = np.arange(nb) - seg_start
        w = imp * np.exp(lam * rel)
        cs = np.cumsum(w)
        base = np.where(seg_start > 0, cs[np.clip(seg_start - 1, 0, None)], 0.0)
        add = (cs - base) * np.exp(-lam * rel)
        Sb = np.asarray(Sb_per_fill)[np.clip(self.fill_idx, 0, len(Sb_per_fill) - 1)]
        return (Sb * np.exp(-self.tsf / tau_h) + add)[sl]

    def ohm(self, R):
        c = self.c
        Rohm = c["ohmic_share"] * R
        return c["R_ext_ohm"] / (c["R_ext_ohm"] + R - Rohm + Rohm * c["kappa0_mS_cm"] / self.kap)

    def forward(self, S, g, K, R, o, a, age=None):
        age = self.age if age is None else age
        M = (S / (K + S)) / self.Mref
        E = self.E_ref * g * (1 - a * age) * M * self.temp * self.fph + o + self.nernst
        return E * self.ohm(R)

    def invert(self, V, g, K, R, o, a, age):
        """Substrate that makes the reactor read V (inverse Monod), clipped to the invertible range."""
        E = V / self.ohm(R)
        m = (E - o - self.nernst) / (self.E_ref * g * (1 - a * age) * self.temp * self.fph) * self.Mref
        m = np.clip(m, 1e-4, 0.995)
        return K * m / (1 - m)


def fit_physics(ph: Physics, Y, tr, stride=2):
    """Joint least squares on the training blocks: per-fill backgrounds and consumption shared by the
    four reactors, per-reactor (g, K, R, o, a). Residuals in log volts."""
    idx = np.flatnonzero(tr)[::stride]
    nf = int(ph.fill_idx[idx].max()) + 1
    c = ph.c
    x0 = np.concatenate([np.full(nf, 50.0), [48.0],
                         np.tile([1.0, c["K_S_mgCOD_L"], c["R_int_ohm"], 0.0, 0.0], 4)])
    lo = np.concatenate([np.full(nf, 1.0), [6.0], np.tile([0.3, 10.0, 200.0, -0.1, -0.02], 4)])
    hi = np.concatenate([np.full(nf, 400.0), [400.0], np.tile([3.0, 2000.0, 3000.0, 0.1, 0.05], 4)])
    ly = np.log(np.clip(Y[:, idx], 1e-4, None))
    sub = {k: (getattr(ph, k)[idx] if isinstance(getattr(ph, k), np.ndarray) else None)
           for k in ("temp", "fph", "nernst", "kap", "age")}

    def model(x):
        Sb, tau = x[:nf], x[nf]
        S = ph.substrate(Sb, tau)[idx]
        out = []
        for i in range(4):
            g, K, R, o, a = x[nf + 1 + 5 * i: nf + 6 + 5 * i]
            M = (S / (K + S)) / ph.Mref
            E = ph.E_ref * g * (1 - a * sub["age"]) * M * sub["temp"] * sub["fph"] + o + sub["nernst"]
            Rohm = c["ohmic_share"] * R
            V = E * c["R_ext_ohm"] / (c["R_ext_ohm"] + R - Rohm + Rohm * c["kappa0_mS_cm"] / sub["kap"])
            out.append(np.log(np.clip(V, 1e-4, None)))
        return np.stack(out)

    res = least_squares(lambda x: (model(x) - ly).ravel(), x0, bounds=(lo, hi), max_nfev=300,
                        x_scale="jac")
    x = res.x
    params = [tuple(x[nf + 1 + 5 * i: nf + 6 + 5 * i]) for i in range(4)]
    return dict(Sb=x[:nf], tau=x[nf], params=params, cost=res.cost)


# ----------------------------------------------------------------------------- fit and statistics

def fit(run, B, p, M, seed=0):
    """Add the arms to the fitted detector bundle M (in place) and their training-day scales."""
    tr = M["tr"]
    Y = B["y"]
    ly = np.log(np.clip(Y, 1e-4, None))
    stride = p["detectors"]["gp_train_stride"]
    X = _ctx(B)
    xm, xs = X[tr].mean(0), X[tr].std(0) + 1e-9
    Xc = (X - xm) / xs
    A = dict(xm=xm, xs=xs)
    M["arms_ctx"] = X

    # arm 1: peer GP on (log peers, context)
    A["peer"] = []
    for k in range(4):
        others = [j for j in range(4) if j != k]
        Xp = np.column_stack([ly[others].T, Xc])
        pm, ps = Xp[tr].mean(0), Xp[tr].std(0) + 1e-9
        gp = _gp(((Xp - pm) / ps)[tr][::stride], ly[k][tr][::stride], seed + 10 + k)
        A["peer"].append((gp, pm, ps, others))

    # arms 2 and 3: physics fitted jointly on training
    ph = Physics(p, run, B)
    fp = fit_physics(ph, Y, tr)
    A["phys"], A["physfit"] = ph, fp
    age_end = float(B["age_d"][tr].max())
    A["age_end"] = age_end
    Sb_test = np.concatenate([fp["Sb"], np.full(max(0, ph.fills.size - fp["Sb"].size), fp["Sb"].mean())])
    S_fore = ph.substrate(Sb_test, fp["tau"])
    A["gb_mu"], A["pp_gp"] = [], []
    for k in range(4):
        g, K, R, o, a = fp["params"][k]
        age_k = np.minimum(B["age_d"], age_end)
        Vg = ph.forward(S_fore, g, K, R, o, a, age_k)
        r0 = ly[k] - np.log(np.clip(Vg, 1e-4, None))
        gp = _gp(Xc[tr][::stride], r0[tr][::stride], seed + 20 + k)
        A["gb_mu"].append(np.log(np.clip(Vg, 1e-4, None)) + gp.predict(Xc))
        # arm 3: GP of k's own deviation from the peer-informed physics prediction, fitted on clean training
        Vpp = physpeer_pred(A, Y[None], k)[0]
        r0 = ly[k] - np.log(np.clip(Vpp, 1e-4, None))
        gp3 = _gp(Xc[tr][::stride], r0[tr][::stride], seed + 30 + k)
        A["pp_gp"].append(gp3.predict(Xc))
    M["arms"] = A
    raw = raw_stats(M, Y[None])
    for name, s in raw.items():
        s = s[0]
        mu = np.median(s[:, M["sc"]], axis=1)[:, None]
        M["scale"][name] = (mu, D.robust_sd(s[:, M["sc"]], axis=1)[:, None] + 1e-12)
    return M


def physpeer_pred(A, Y, k):
    """Predicted reading of reactor k from the shared substrate inverted from its three peers."""
    ph, fp = A["phys"], A["physfit"]
    age = np.minimum(ph.age, A["age_end"])
    others = [j for j in range(4) if j != k]
    S_hat = []
    for j in others:
        g, K, R, o, a = fp["params"][j]
        S_hat.append(np.log(ph.invert(Y[:, j], g, K, R, o, a, age)))
    S = np.exp(np.median(np.stack(S_hat), axis=0))
    g, K, R, o, a = fp["params"][k]
    return ph.forward(S, g, K, R, o, a, age)


def raw_stats(M, Y, which=None, ks=None):
    which = which or ARMS
    ks = range(4) if ks is None else ks
    A = M["arms"]
    ly = np.log(np.clip(Y, 1e-4, None))
    S_, _, nb = Y.shape
    out = {}
    if "arm_peer" in which:
        e = np.zeros_like(Y)
        for k in ks:
            gp, pm, ps, others = A["peer"][k]
            ctx = (M["arms_ctx"] - A["xm"]) / A["xs"]
            for s in range(S_):
                Xp = np.column_stack([ly[s, others].T, ctx])
                e[s, k] = ly[s, k] - gp.predict((Xp - pm) / ps)
        out["arm_peer"] = D.holt_innov(e, M["alpha"], M["beta"])
    if "arm_greybox" in which:
        mu = np.stack(A["gb_mu"])
        out["arm_greybox"] = D.holt_innov(ly - mu[None], M["alpha"], M["beta"])
    if "arm_physpeer" in which:
        e = np.zeros_like(Y)
        for k in ks:
            Vpp = physpeer_pred(A, Y, k)
            e[:, k] = ly[:, k] - np.log(np.clip(Vpp, 1e-4, None)) - A["pp_gp"][k][None] \
                if len(A["pp_gp"]) > k else ly[:, k] - np.log(np.clip(Vpp, 1e-4, None))
        out["arm_physpeer"] = D.holt_innov(e, M["alpha"], M["beta"])
    return out


def statistics(M, Y, which=None, ks=None):
    raw = raw_stats(M, Y, which, ks)
    out = {}
    for name, s in raw.items():
        mu, sd = M["scale"][name]
        out[name] = (s - mu[None]) / sd[None]
    return out
