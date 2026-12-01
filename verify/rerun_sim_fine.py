"""Declared re-run B (verify/RERUN-PLAN-2.md): simulator cells, multiplicative form, fine ramp grid.
sim/ is imported read-only; OUT and WORKERS of sim.run_arms are rebound here so nothing is written to sim/out/.
    python verify/rerun_sim_fine.py measured_high|measured_low|unshared0.75 [workers]
"""
import os, sys
from pathlib import Path
sys.path.insert(0, os.getcwd())
from sim import run_arms as A

GRIDS = {
    "measured_high": [7, 10, 14, 15, 16, 17, 18, 19, 20, 22, 25, 30],
    "measured_low": [7, 10, 14, 15, 16, 17, 18, 19, 20, 22, 25, 30],
    "unshared0.75": [3, 4, 5, 6, 7, 10],
}

if __name__ == "__main__":
    cell = sys.argv[1]
    A.OUT = Path("verify/out_sim")
    A.OUT.mkdir(exist_ok=True)
    A.WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    A.run_cell(cell + "_fine_mult", {**A.CELLS[cell], "attacks.ramp_ratio": GRIDS[cell]}, "mult")
