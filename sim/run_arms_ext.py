"""Extended ramp grid for the simulator cells at the measured real level (margin analysis, 2026-11-26).

  python -m sim.run_arms_ext [add|mult]

Reruns run_arms.run_cell unchanged (same clean seeds, calibration, held-out check, attacked seeds, detectors, arms)
for the cells set to the measured real unshared drift (unshared0.75, measured_low, measured_high), with the ramp grid
extended above 10 delta. Output: sim/out/arms_<cell>_ext_summary.json (mult: arms_<cell>_ext_mult_summary.json) (the original summaries are not touched).
"""
from __future__ import annotations

import sys

from sim import run_arms as A
from sim.run_real_ext import RATIOS_EXT

CELLS = ["measured_high", "measured_low", "unshared0.75"]


def main():
    form = sys.argv[1] if len(sys.argv) > 1 else "add"
    suffix = "_ext" if form == "add" else "_ext_mult"
    for name in CELLS:
        A.run_cell(name + suffix, {**A.CELLS[name], "attacks.ramp_ratio": RATIOS_EXT}, form)
    return 0


if __name__ == "__main__":
    sys.exit(main())
