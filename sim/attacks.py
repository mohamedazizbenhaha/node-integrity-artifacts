"""Source-side attacks on one reactor channel (the declared design). All return an attacked copy of the
ADC codes (4, N); analog attacks (bias, ramp) act before quantisation, digital ones (stuck-at, replay)
act on the codes, as a firmware rewriting the value before signing would."""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter


def _requant(run, zk):
    return np.round(zk / run["p"]["noise"]["quant_V"]).astype(np.int32)


def ramp(run: dict, k: int | list[int], t0_s: float, rho_V_per_day: float) -> np.ndarray:
    """y~ = y + rho (t - t0) for t >= t0. rho is signed (negative = with the drift, the hidden sign)."""
    out = run["codes"].copy()
    ks = [k] if np.isscalar(k) else list(k)
    add = rho_V_per_day * np.clip(run["t_s"] - t0_s, 0.0, None) / 86400.0
    for kk in ks:
        out[kk] = _requant(run, run["z"][kk] + add)
    return out


def ramp_mult(run: dict, k: int | list[int], t0_s: float, frac_per_day: float) -> np.ndarray:
    """y~ = y (1 + f (t - t0)) for t >= t0, floored at 1e-6 of y (never below zero). f is signed (negative =
    the reading scaled down, the hidden sign). Added 2026-11-26 for the multiplicative ramp form (margin analysis)."""
    out = run["codes"].copy()
    ks = [k] if np.isscalar(k) else list(k)
    g = np.maximum(1.0 + frac_per_day * np.clip(run["t_s"] - t0_s, 0.0, None) / 86400.0, 1e-6)
    for kk in ks:
        out[kk] = _requant(run, run["z"][kk] * g)
    return out


def bias(run: dict, k: int, t0_s: float, b_V: float) -> np.ndarray:
    out = run["codes"].copy()
    out[k] = _requant(run, run["z"][k] + b_V * (run["t_s"] >= t0_s))
    return out


def stuck(run: dict, k: int, t0_s: float, noise_rng: np.random.Generator | None = None) -> np.ndarray:
    """Frozen at the value of the first attacked sample; with `noise_rng`, the noise-matching variant
    adds AR(1) noise of the channel's sigma and colour (the grey-box attacker knows both)."""
    out = run["codes"].copy()
    i0 = int(np.searchsorted(run["t_s"], t0_s))
    if noise_rng is None:
        out[k, i0:] = out[k, i0]
        return out
    phi = run["p"]["noise"]["phi"]
    sig = run["sigma"][k]
    n = out.shape[1] - i0
    e = noise_rng.normal(size=n) * sig * np.sqrt(1 - phi ** 2)
    e[0] = noise_rng.normal() * sig
    e = lfilter([1.0], [1.0, -phi], e)
    out[k, i0:] = _requant(run, run["z"][k, i0] + e)
    return out


def replay(run: dict, k: int, t0_s: float, window_s: float, lag_s: float) -> np.ndarray:
    """y~(t) = y(t - lag) for t in [t0, t0 + window]: an earlier recorded stretch re-sent as current."""
    out = run["codes"].copy()
    dt = run["dt"]
    i0 = int(np.searchsorted(run["t_s"], t0_s))
    L = int(round(window_s / dt))
    lag = int(round(lag_s / dt))
    i1 = min(i0 + L, out.shape[1])
    out[k, i0:i1] = run["codes"][k, i0 - lag:i1 - lag]
    return out
