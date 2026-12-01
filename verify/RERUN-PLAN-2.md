# Plan for the two checks the verification left open (declared 2026-11-27, before either ran)

Purpose: close the two items listed as "Not done" at the end of `the declared notes`:
(A) a check designed against scaling attacks (cycle-peak comparison with the replicate) was not tried;
(B) the simulator cells were not re-run on the fine grid.
Written before any result of A or B exists. Nothing below is changed after results are seen; deviations are appended at the end.
Code is new, under `verify/`; `sim/` is imported read-only; nothing is written to `sim/out/`.

## A. Cycle-peak comparison check (`verify/cyclepeak_check.py`)

**Why this check.** Every check tried so far (eight detectors, three arms, level, rate, zero) alarms only when the scaled reading
is almost gone, because they look at the reading's level, its drift or its log-ratio to the peer over blocks that include the
near-zero troughs of a batch cycle. A scaling attack leaves the shape of each cycle and multiplies its height. The peak of each
substrate cycle is the part of the signal that is far from zero, so a peak ratio to the replicate moves in proportion to the
scaling at any time. This is the check a defender who knew about scaling would build, for batch cells (pairs) only.

**Statistic.** For each substrate cycle (interval between two medium replacements of the cleaned 10-minute series, at least 12 h,
at most 20 % masked), peak of each unit = maximum of the 6-block centred rolling median over the first min(cycle length, 1.5 d)
(the definition of `analysis/measure_drift.py`, which produced `data/processed/cycle_peaks_*.csv`). Cycles are listed from the
clean series (clean peaks of both units at least 5 mV). Per pair: r = log(peak_A) − log(peak_B); s = r − median of r over the
training cycles (training part of the protocol split, in days). Alarm when |s| > h (two-sided; the pair-level alarm of all other
pair checks). A cycle is evaluated at the end of its peak window; it takes part in a trial if that time lies in the trial window.
The attack is injected into the full 10-minute series of the unit (masked blocks included) before the cycles are re-extracted;
an attacked peak below 5 mV is kept (it is an alarm, not a drop). No fitting beyond the training median.

**Calibration.** h = smallest value such that exceedances in the calibration part (protocol split: second 40 % of the first half),
pooled over the five pair segments, number at most (unit-days of the calibration parts) / 30, counted once per pair-cycle
(like-for-like with the other pair checks, which fuse two unit statistics into a pair alarm; the per-unit rate target 1/30
is kept). **Sensitivity (declared):** counted twice per exceedance (stricter, as if each unit raised its own alarm). Held-out
false-alarm rate on the second halves is reported for both.

**Trials, grid, scoring.** Identical to the fine re-run (`verify/RERUN-PLAN.md`): five pair segments, each unit attacked in turn,
nine onsets (10…50 % of the second half; the protocol's three reported separately), window min(14 d, to segment end), grid
0.25 … 50 δ with 12, 15-19, 22, 25, downward sign, both forms (multiplicative = primary; additive reported too), ρ* by
log-linear interpolation at 0.9, bootstrap of 2000 segment resamples (seed 20261125), leave-one-segment-out and per-pair values,
attacker's passing probability for 10 % and 50 % (error built before the alarm, window if none), median error at the alarm, and
the false-alarm probability inside the window on clean series at the same onsets (the floor).

**Triplets.** Not run: flow-fed cells have no substrate cycles and so no cycle peaks; the check does not exist for them. The
paper must say the check is defined for batch cells only.

**What each outcome means (declared now).**
1. ρ* of this check (multiplicative, primary count) at most 5 δ, or P(passes 50 % before alarm) at 20 δ at most 0.5: the
   "blind until the reading collapses" statement is limited to level-based checks; the scaling attack's headroom against batch
   pairs must be restated at the new value, and the paper's lead result changes from "most of the reading before any alarm"
   to "a peak comparison with the replicate alarms at X δ; the other checks do not".
2. ρ* between 5 and 15 δ: headroom exists but smaller than the level check's; both are reported, the best check is the new one,
   the zero-floor sentence applies only to the others.
3. ρ* at or above the zero-floor bound (15.4 δ) or no 0.9 reached: the claim is unchanged for the checks tried, now including
   one designed for scaling; the sentence "a check designed for scaling was not tried" is replaced by this result.
Whatever comes out is reported. If too few cycles make the threshold unstable (fewer than 20 calibration cycles pooled) that is
stated and the result is labelled inconclusive.

## B. Simulator cells on the fine grid (`verify/rerun_sim_fine.py`)

Re-run `sim.run_arms.run_cell` unchanged (same clean seeds, calibration, held-out check, attacked seeds, detectors, arms,
bootstrap) for the multiplicative form, with only the ramp grid changed, output redirected to `verify/out_sim/` (the module
variables OUT and WORKERS are rebound in the new script; no `sim/` file is edited):
- `measured_high` and `measured_low` (the cells that carry the 18–19 δ statement): grid 7, 10, 14, 15, 16, 17, 18, 19, 20, 22, 25, 30 δ;
- `unshared0.75` (the cell where the scaling attack is caught at 4.5–5.2 δ): grid 3, 4, 5, 6, 7, 10 δ; run after the other two.
Not re-run: the additive-form cells (their ρ* of 6.4–7.4 δ lie between grid points 5, 7, 10 where P rises slowly; the old runs
already added a 7 δ point), and the other simulator cells.
Reported: ρ* and interval per detector and arm against the old value, and whether the old interval contains the new value.
The simulator has no range checks; the simulator results stay "model-conditional, fed separate-vessel variation".
