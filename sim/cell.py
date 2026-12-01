"""Forward model: four MFC reactors in one vessel sharing the water state (the declared design).

Grey-box per reactor (see the parameter sources in sim/params.yaml):

  E_i = E_ref u_i d_i(t) M(S)/M(S_ref) Q10^((T - 22)/10) f_pH(pH) + s_N (pH - pH0)
  V_i = E_i R_ext / (R_ext + R_ct + R_ohm (kappa0 / kappa) g_i(t))
  y_i = quant(V_i + c mean_{j != i} V_j + eps_i),  eps_i AR(1)

with M the Monod factor through a first-order response lag, d_i the response ageing and g_i the ohmic
fouling growth. The model follows a Monod anode with a batch background and a unit spread.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter, lfilter_zi

from . import schedule as sched


def _first_order(x: np.ndarray, dt: float, tau: float) -> np.ndarray:
    if tau <= 0:
        return x.copy()
    a = 1.0 - np.exp(-dt / tau)
    b, den = [a], [1.0, -(1.0 - a)]
    y, _ = lfilter(b, den, x, zi=lfilter_zi(b, den) * x[0])
    return y


def _ou(n: int, dt: float, tau: float, rng: np.random.Generator) -> np.ndarray:
    """Stationary Ornstein-Uhlenbeck path with unit variance."""
    if not np.isfinite(tau):
        return np.full(n, rng.normal())
    a = np.exp(-dt / tau)
    e = rng.normal(size=n) * np.sqrt(1 - a * a)
    e[0] = rng.normal()
    x, _ = lfilter([1.0], [1.0, -a], e, zi=[0.0])
    return x


def water_state(p: dict, events: list[dict], t_s: np.ndarray):
    """True shared water state per sample, and what the operator log knows (A, time since injection)."""
    tau_c = p["cell"]["tau_consume_h"] * 3600.0
    n = t_s.size
    ev_t = np.array([e["t_h"] * 3600.0 for e in events])
    idx = np.searchsorted(ev_t, t_s, side="right") - 1  # last event at or before each sample
    if (idx < 0).any():
        raise ValueError("first event must be at t = 0")
    S_ev = np.empty(len(events))
    A_ev = np.empty(len(events))
    inj_ev = np.empty(len(events))  # time of last fill or non-zero dose
    fill_ev = np.empty(len(events))  # time of last fill
    S, A, last_inj, last_fill, t_prev = 0.0, 0.0, 0.0, 0.0, 0.0
    ctx = {}
    pH_ev, salt_ev, Tt_ev, kb_ev, do_ev, batch_ev = (np.empty(len(events)) for _ in range(6))
    for k, e in enumerate(events):
        t = ev_t[k]
        S *= np.exp(-(t - t_prev) / tau_c)
        if e["kind"] == "fill":
            S, A, last_inj, last_fill = e["S_b"], 0.0, t, t
            ctx = e
        else:
            S += e["dose"]
            A += e["dose"]
            if e["dose"] > 0:
                last_inj = t
        S_ev[k], A_ev[k], inj_ev[k], fill_ev[k] = S, A, last_inj, last_fill
        pH_ev[k], salt_ev[k], Tt_ev[k] = ctx["pH"], ctx["salt"], ctx["T"]
        kb_ev[k], do_ev[k], batch_ev[k] = ctx["kappa_b"], ctx["DO"], ctx["batch"]
        t_prev = t
    S_t = S_ev[idx] * np.exp(-(t_s - ev_t[idx]) / tau_c)
    A_t = A_ev[idx]
    tsi_h = (t_s - inj_ev[idx]) / 3600.0
    tsf_h = (t_s - fill_ev[idx]) / 3600.0
    T_target = Tt_ev[idx]
    T_t = _first_order(T_target, t_s[1] - t_s[0], p["water"]["tau_T_h"] * 3600.0)
    kappa_t = kb_ev[idx] + salt_ev[idx] + p["water"]["kappa_per_mgCOD"] * A_t
    return dict(S=S_t, A=A_t, tsi_h=tsi_h, tsf_h=tsf_h, pH=pH_ev[idx], T=T_t, kappa=kappa_t, DO=do_ev[idx],
                batch=batch_ev[idx], event_idx=idx)


def simulate(p: dict, rng: np.random.Generator, regime: str = "moving") -> dict:
    tm, c, d, nz = p["timing"], p["cell"], p["drift"], p["noise"]
    dt = float(tm["dt_s"])
    bs = int(tm["block_samples"])
    N = int(tm["run_days"] * 86400 / dt)
    N -= N % bs
    t_s = np.arange(N) * dt
    events = sched.build(p, rng, regime)
    ws = water_state(p, events, t_s)

    # response factor through the anodic response lag
    mon = lambda s: s / (c["K_S_mgCOD_L"] + s)  # noqa: E731
    M = mon(ws["S"]) / mon(c["S_ref_mgCOD_L"])
    M = _first_order(M, dt, c["tau_resp_min"] * 60.0)
    temp = c["Q10"] ** ((ws["T"] - c["T_ref_C"]) / 10.0)
    fph = 1.0 - c["fpH_width"] * (ws["pH"] - c["pH0"]) ** 2
    nernst = c["nernst_slope_V_per_pH"] * (ws["pH"] - c["pH0"])

    R_ext, R_int = c["R_ext_ohm"], c["R_int_ohm"]
    R_ohm = c["ohmic_share"] * R_int
    R_ct = R_int - R_ohm
    E_ref = c["V_ref_V"] * (R_ext + R_int) / R_ext

    # drift: rate (fraction of voltage per day) = shared mean x (1 + nu u0) + unshared spread w_i
    nb = N // bs
    dtb_d = bs * dt / 86400.0
    delta = abs(d["delta_per_day"])
    u0 = _ou(nb, dtb_d, d["rate_corr_days"], rng)
    rate_shared = delta * (1.0 + d["rate_variability"] * u0)
    w = np.stack([_ou(nb, dtb_d, d["rate_corr_days"], rng) for _ in range(4)])
    rates = rate_shared[None, :] + d["unshared_spread"] * delta * w  # (4, nb)
    D_blk = np.cumsum(rates, axis=1) * dtb_d - rates * dtb_d  # loss at the start of each block
    D = np.repeat(D_blk, bs, axis=1)  # (4, N)
    fg = d["fouling_fraction"]
    d_fac = 1.0 - (1.0 - fg) * D
    g_fac = 1.0 + fg * D * (R_ext + R_int) / R_ohm

    u = np.clip(rng.normal(1.0, c["unit_spread"], size=4), 0.6, 1.4)
    E = E_ref * u[:, None] * d_fac * M[None, :] * temp[None, :] * fph[None, :] + nernst[None, :]
    V = E * R_ext / (R_ext + R_ct + R_ohm * (c["kappa0_mS_cm"] / ws["kappa"])[None, :] * g_fac)

    # cross-talk through the shared ground, AR(1) noise, quantisation
    Vsum = V.sum(axis=0, keepdims=True)
    z = V + nz["crosstalk"] * (Vsum - V) / 3.0
    sig = nz["sigma_frac"] * c["V_ref_V"] * u
    phi = nz["phi"]
    eps = rng.normal(size=(4, N)) * (sig * np.sqrt(1 - phi ** 2))[:, None]
    eps[:, 0] = rng.normal(size=4) * sig
    eps = lfilter([1.0], [1.0, -phi], eps, axis=1)
    z = z + eps
    q = nz["quant_V"]
    codes = np.round(z / q).astype(np.int32)

    # measured context (probe noise on every cycle)
    pn = p["water"]["probe_noise"]
    ctx_true = np.stack([ws["pH"], ws["kappa"], ws["T"], ws["DO"]])
    ctx_meas = ctx_true + rng.normal(size=ctx_true.shape) * np.array(
        [pn["pH"], pn["kappa"], pn["T"], pn["DO"]])[:, None]

    # reactor heterogeneity, slow wander, unequal event response (the declared design). Drawn after every draw
    # above, and only when switched on, so that runs with all of them off are unchanged.
    var = p.get("variation", {})
    if any(var.get(k, 0) for k in ("Rint_cv", "offset_sd_frac", "KS_cv", "wander_logratio_sd",
                                    "event_response_sd")):
        Rint_i = R_int * np.clip(1 + var.get("Rint_cv", 0) * rng.normal(size=4), 0.5, 1.5)
        off_i = var.get("offset_sd_frac", 0) * E_ref * rng.normal(size=4)
        cv = var.get("KS_cv", 0)
        K_i = c["K_S_mgCOD_L"] * np.exp(np.sqrt(np.log(1 + cv ** 2)) * rng.normal(size=4)
                                        - 0.5 * np.log(1 + cv ** 2))
        fill_no = np.cumsum([e["kind"] == "fill" for e in events]) - 1
        f_s = fill_no[ws["event_idx"]]
        eps_f = var.get("event_response_sd", 0) * rng.normal(size=(4, int(fill_no.max()) + 1))
        Mi = np.empty((4, N))
        for i in range(4):
            m_i = (ws["S"] / (K_i[i] + ws["S"])) / mon(c["S_ref_mgCOD_L"])
            m_i = m_i ** (1.0 + eps_f[i, f_s])
            Mi[i] = _first_order(m_i, dt, c["tau_resp_min"] * 60.0)
        Rohm_i = c["ohmic_share"] * Rint_i
        Rct_i = Rint_i - Rohm_i
        g_i = 1.0 + fg * D * (R_ext + Rint_i[:, None]) / Rohm_i[:, None]
        E = (E_ref * u[:, None] * d_fac * Mi * temp[None, :] * fph[None, :] + off_i[:, None]
             + nernst[None, :])
        V = E * R_ext / (R_ext + Rct_i[:, None]
                         + Rohm_i[:, None] * (c["kappa0_mS_cm"] / ws["kappa"])[None, :] * g_i)
        s_lr = var.get("wander_logratio_sd", 0)
        if s_lr:
            # OU on log V; amplitude so that the sd of the hourly log-ratio to the peers' median inside
            # 2-day windows equals s_lr: within-window variance factor of a unit OU over W = 2 d,
            # 1 - 2/(lW) + 2/(lW)^2 (1 - e^(-lW)), times 1.449 for the ratio to the median of three peers
            lw = 2.0 / var.get("wander_corr_days", 1.0)
            f2 = 1 - 2 / lw + 2 / lw ** 2 * (1 - np.exp(-lw))
            amp = s_lr / np.sqrt(1.449 * f2)
            wd = np.stack([_ou(nb, dtb_d, var.get("wander_corr_days", 1.0), rng) for _ in range(4)])
            V = V * np.exp(amp * np.repeat(wd, bs, axis=1))
        Vsum = V.sum(axis=0, keepdims=True)
        z = V + nz["crosstalk"] * (Vsum - V) / 3.0 + eps
        codes = np.round(z / q).astype(np.int32)

    return dict(p=p, regime=regime, events=events, t_s=t_s, z=z, codes=codes, V=V, D=D_blk, rates=rates,
                unit=u, sigma=sig, ws=ws, ctx_meas=ctx_meas, nb=nb, bs=bs, dt=dt)


def blocks(run: dict, codes: np.ndarray | None = None) -> dict:
    """10-minute block features. `codes` (4, N) may be an attacked copy of run['codes']."""
    bs, nb = run["bs"], run["nb"]
    q = run["p"]["noise"]["quant_V"]
    cd = run["codes"] if codes is None else codes
    y = cd.reshape(cd.shape[0], nb, bs).mean(axis=2) * q
    ctx = run["ctx_meas"].reshape(4, nb, bs).mean(axis=2)
    mid = np.arange(nb) * bs + bs // 2
    ws = run["ws"]
    return dict(y=y, pH=ctx[0], kappa=ctx[1], T=ctx[2], DO=ctx[3], A=ws["A"][mid],
                tsi_h=np.minimum(ws["tsi_h"][mid], 24.0), tsf_h=ws["tsf_h"][mid], age_d=run["t_s"][mid] / 86400.0,
                t_d=run["t_s"][mid] / 86400.0)
