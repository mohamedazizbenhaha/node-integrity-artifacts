# Re-run declared before running (2026-11-27)

Purpose: close points 1-3 and 7 of the earlier review (coarse grid at 14 → 20 δ, three onsets, zero floor,
segment-level uncertainty). Written before the run; nothing below is changed after results are seen. Code: `verify/rerun_fine.py`
(uses `sim/` read-only: loaders, fits, statistics, alarm rules, calibration; writes only to `verify/`).

Unchanged from the margin run: real pairs, the five segments, splits, model fits, all eleven detectors and arms, the four range
checks (floor, zero, level, rate), calibration (ARL₀ = 30 d on the pooled calibration parts), 14-day window, pair-level
detection, both ramp forms (additive, multiplicative), downward sign, bootstrap (2000 resamples of segments, seed 20261125).

Changed, and only this:
1. **Grid**: 0.25, 0.5, 1, 1.5, 2, 3, 5, 7, 10, 12, 14, 15, 16, 17, 18, 19, 20, 22, 25, 30, 40, 50 δ (old grid plus 12, 15-19, 22, 25).
2. **Onsets**: nine, at 10, 15, 20, 25, 30, 35, 40, 45, 50 % of the second half's span (same range as the protocol, finer
   spacing; window truncation no worse than the protocol's latest onset). The protocol's three onsets (10, 30, 50 %) are a
   subset and are reported separately from the same run.
3. **Uncertainty reported in addition**: leave-one-segment-out range of ρ\*, and ρ\* per cell pair (A/B: four segments; C/D: one).
4. **Floor bound**: for each check, the slowest ramp that empties the reading (multiplicative: 1/(ρ δ) ≤ window) is reported
   beside ρ\*, so that a ρ\* on that bound is read as blindness, not sensitivity.

Primary quantity for the paper (declared): the attacker's passing probability P(error ≥ E before any alarm of the best check),
E = 10 % and 50 %, at the tolerance-line rates and above. ρ\* and margins are secondary and are quoted as ranges over the two
onset sets and the leave-one-segment-out values.

Triplets are not re-run: no detector reaches 0.9 below 37 δ there, so grid resolution below 50 δ does not change a triplet ρ\*.
