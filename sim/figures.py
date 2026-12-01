"""Fig. 2, Fig. 3 and Table 3 from the grid outputs (the declared design).

  python -m sim.figures      (from the repository root, after sim.run_grid)

Writes figures/fig2-traces.pdf/.png, figures/fig3-ramp-threshold.pdf/.png, the declared notes.
Categorical colours: fixed order of the reference palette (validated: CVD and normal-vision checks pass in light
mode; contrast below 3:1 for three slots, so every series also carries a marker and a direct label).
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sim import attacks, cell, runner  # noqa: E402
from sim import detectors as D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "out"
FIG = ROOT / "figures"
INK, INK2, GRID = "#1f1f1e", "#5f5e5a", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
LABEL = {"zscore": "z-score", "cusum_raw": "CUSUM (raw)", "gpres": "GP residual", "common": "common-mode",
         "gpres+common": "GP residual or common-mode", "kalman": "Kalman innovation", "pasad": "PASAD",
         "linres": "linear residual"}
ORDER = ["zscore", "cusum_raw", "gpres", "common", "gpres+common", "kalman", "pasad"]
MARK = ["o", "s", "^", "D", "v", "P", "X"]

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.5,
                     "legend.frameon": False, "pdf.fonttype": 42})


def load(tag):
    with open(OUT / f"grid_{tag}_summary.json") as f:
        return json.load(f)


def fig3():
    panels = [("unshared0.1", 0.1), ("headline", 0.25), ("unshared0.5", 0.5)]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
    for ax, (tag, sd) in zip(axes, panels):
        res = load(tag)
        ratios = np.array(res["ratios"])
        dets = [d for d in ORDER if f"{d}|-1" in res["summary"]]
        for d in dets:
            s = res["summary"][f"{d}|-1"]
            c = SERIES[ORDER.index(d)]
            ax.plot(ratios, s["P"], color=c, marker=MARK[ORDER.index(d)], ms=4, label=LABEL[d])
            if np.isfinite(s["rho_star"]):
                ax.plot([s["rho_star"]], [0.9], marker="|", ms=10, color=c, mew=1.5)
        ax.axhline(0.9, color=INK2, lw=0.8, ls="--")
        ax.axhline(1 - np.exp(-14 / 30), color=INK2, lw=0.8, ls=":")
        ax.axvline(sd, color=INK2, lw=0.8)
        ax.axvline(1.0, color=INK2, lw=0.8)
        ax.text(sd, 0.02, " unshared\n drift", color=INK2, fontsize=6.5, va="bottom")
        ax.text(1.0, 0.13, " shared\n drift", color=INK2, fontsize=6.5, va="bottom")
        ax.set_xscale("log")
        ax.set_xlim(0.1, 12)
        ax.set_ylim(0, 1.03)
        ax.set_title(f"unshared drift {sd:g} δ", color=INK, fontsize=8)
        ax.set_xlabel("ramp rate ρ / δ (hidden sign)")
    axes[0].set_ylabel("detection probability, 14 d")
    axes[0].text(0.11, 0.92, "target 0.9", color=INK2, fontsize=6.5, va="bottom")
    axes[0].text(0.11, 0.39, "false-alarm floor", color=INK2, fontsize=6.5, va="bottom")
    h, l_ = axes[1].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper center", ncol=len(l_), fontsize=7, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig3-ramp-threshold.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig2(seed=20261125 + 50_000):
    with open(OUT / "grid_headline_clean.pkl", "rb") as f:
        thr = pickle.load(f)["thresholds"]
    p, run, B, M = runner.make(seed)
    k, t0 = 1, 23.5
    delta_V = abs(p["drift"]["delta_per_day"]) * p["cell"]["V_ref_V"]
    cd = attacks.ramp(run, k, t0 * 86400.0, -2 * delta_V)
    Ya = cell.blocks(run, cd)["y"]
    Y = np.stack([B["y"], Ya])
    st = D.statistics(M, Y, None, ["gpres", "common", "gpvar"])
    t = B["t_d"]
    w = (t >= 20) & (t < 30)
    fig, axes = plt.subplots(4, 1, figsize=(7.0, 5.8), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.6, 1, 1, 0.8]))
    ax = axes[0]
    for i in range(4):
        ax.plot(t[w], Ya[i, w] * 1e3, color=SERIES[i], lw=0.9, label=f"reactor {i + 1}")
    ax.plot(t[w], B["y"][k, w] * 1e3, color=SERIES[k], lw=0.8, ls=":", label="reactor 2 without ramp")
    for e in run["events"]:
        if e["kind"] == "fill" and 20 <= e["t_h"] / 24 < 30:
            ax.axvline(e["t_h"] / 24, color=INK2, lw=0.6, ls="--")
    ax.axvline(t0, color=INK, lw=1.0)
    ax.text(t0, ax.get_ylim()[1], " ramp onset (reactor 2, ρ = 2δ, with the drift)", fontsize=6.5, va="top")
    ax.set_ylabel("cell voltage (mV)")
    ax.legend(ncol=5, fontsize=6.5, loc="upper left", bbox_to_anchor=(0, 1.25))

    def cusum_trace(s, h):
        gp = gn = 0.0
        out = np.zeros_like(s)
        for j in range(M["start"], s.size):
            gp = max(0.0, gp + s[j] - 0.5)
            gn = max(0.0, gn - s[j] - 0.5)
            out[j] = max(gp, gn)
            if out[j] > h:
                gp = gn = 0.0
        return out / h

    for ax, name, title in ((axes[1], "gpres", "GP residual\nCUSUM / h"),
                            (axes[2], "common", "common-mode\nCUSUM / h")):
        ax.plot(t[w], cusum_trace(st[name][0, k], thr[name])[w], color=INK2, lw=0.8, label="no attack")
        ax.plot(t[w], cusum_trace(st[name][1, k], thr[name])[w], color=SERIES[k], lw=1.1, label="ramp")
        ax.axhline(1.0, color=INK, lw=0.8, ls="--")
        ax.axvline(t0, color=INK, lw=1.0)
        ax.set_ylabel(title, fontsize=7)
        ax.set_ylim(-0.05, 1.15)
        ax.legend(fontsize=6.5, loc="center left")
    ax = axes[3]
    ax.plot(t[w], st["gpvar"][0, k, w], color=INK2, lw=1.6, label="no attack")
    ax.plot(t[w], st["gpvar"][1, k, w], color=SERIES[k], lw=0.8, ls="--", label="ramp (identical)")
    ax.axvline(t0, color=INK, lw=1.0)
    ax.set_ylabel("GP predictive sd\n(standardised)", fontsize=7)
    ax.set_xlabel("day")
    ax.legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig2-traces.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def table3():
    with open(OUT / "table3.json") as f:
        t3 = json.load(f)
    ramp = load("headline")["summary"]
    dets = [d for d in ["zscore", "cusum_raw", "linres", "kalman", "pasad", "gpres", "gpvar", "common",
                        "gpres+common", "context", "fingerprint"]
            if any(r["detector"] == d for r in t3["rows"])]
    attacks_ = []
    for r in t3["rows"]:
        if r["attack"] not in attacks_:
            attacks_.append(r["attack"])
    cellv = {(r["attack"], r["detector"]): r for r in t3["rows"]}
    lines = ["# Table 3: attack x detector (headline cell, moving regime, drift 1x, unshared 0.25, noise 1x)", "",
             f"Thresholds from `{t3['thresholds_from']}` clean runs; each cell: detection probability within 14 d "
             "/ median delay in days. False-alarm floor at ARL0 = 30 d: 0.37. "
             f"Detectors dropped by the held-out ARL0 check: {t3.get('dropped') or 'none'}.", "",
             "| Attack | " + " | ".join(LABEL.get(d, d) for d in dets) + " |",
             "|---" * (len(dets) + 1) + "|"]
    for a in attacks_:
        row = []
        for d in dets:
            r = cellv.get((a, d))
            if r is None:
                row.append("—")
            else:
                dl = f"{r['median_delay_d']:.1f}" if r["median_delay_d"] is not None else "—"
                row.append(f"{r['P']:.2f} / {dl}")
        lines.append(f"| {a} | " + " | ".join(row) + " |")
    j = load("headline")["ratios"].index(2)
    row = []
    for d in dets:
        s = ramp.get(f"{d}|-1")
        if s is None:
            row.append("—")
        else:
            row.append(f"{s['P'][j]:.2f} / " + (f"{s['median_delay_d'][j]:.1f}" if s["median_delay_d"][j] else "—"))
    lines.append("| ramp 2δ, hidden (from the grid's headline cell) | " + " | ".join(row) + " |")
    lines.append("| held-out ARL0 (d) | " + " | ".join(
        f"{t3['heldout_arl0'].get(d, float('nan')):.1f}" for d in dets) + " |")
    (ROOT / "notes" / "table3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    fig3()
    fig2()
    table3()
