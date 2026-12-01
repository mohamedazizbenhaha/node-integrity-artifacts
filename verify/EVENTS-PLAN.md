# Plan: masking a real rising event (declared 2026-11-27, before any run)

Part A below is declared in full before any script of this plan ran. Part B and Part C have their own headings and hashes (later
sections, also written before the run they govern). Nothing above a hash line is changed after results are seen; additions go
into a labelled "Later sections" block at the end.

What was looked at before writing: counts of events by selection rule (no detector output), the event table, and the raw voltages
of the dataset-2 workbook around its one logged medium replacement. No detector, threshold or attack result of this plan exists.

## Why

The motive is an operator hiding a RISING organic-load event behind a plausible reading. Every attack measured so far is a decaying
reading on a clean series with no true event under it. A replicate peer should expose a hold or a damped response, because a real
event moves every peer. This plan tests that on the real events in the data, with the real replicate cells as peers.

## A. Real events, hold and mask

### A1. Event sets

**E1 (primary): logged medium replacements in the batch pair segments (real series, real peers).** Segments `AB219`, `AB328`,
`AB730`, `ABRext` (from 2014-04-10), `CD` of `sim/real.py` (usable blocks, protocol split, models and thresholds exactly as the real-data
runs). A medium replacement is fresh substrate: every cell's reading rises. An event is a usable block with `medium_replacement = 1`
(onset t0 = its `sheet_day`). It enters when ALL hold:
1. pre-window: at least 18 usable blocks (half of the 36 of 6 h) in [t0 − 6 h, t0), both units;
2. post-window: at least 36 usable blocks (half of the 72 of 24 h) in [t0, t0 + 24 h), both units;
3. the next medium-replacement flag in the segment is at least 24 h after t0;
4. it is a RISING event: for each unit, the maximum of the 6-block rolling median of the reading over [t0, t0 + 48 h] is at least
   1.10 times the median reading in the pre-window (the unit's reading rises by at least 10 %, the lowest tolerance line).
Event window: [t0, min(t0 + 48 h, next flag, segment end)] on usable blocks.
Primary subset **E1-test**: onset in the held-out half (index at or after `test_start`): thresholds and the false-alarm check never
saw it. Secondary subset **E1-cal**: onset in the calibration part (between `calib_start` and `test_start`); the thresholds were set
with these events inside the clean data, so the defender is favoured; the training part is not used (models were fitted on it).
The count of events passing each rule is reported per segment (the minimum useful count is 20 events in E1-test; fewer = labelled
inconclusive). The events are NOT balanced over cells: most come from one cell pair in one long record (`ABRext`); that is
reported beside every table, with a leave-`ABRext`-out line.

**E3 (secondary): the 42 measured legitimate events (`shared_events_toxicity.csv`), measured response, injected timing.** As
protocol §5: ratio_A applies to unit 0, ratio_C to unit 1, as a multiplicative step for the event's window, at the three onsets of
`R.onsets` in each of the five pair segments (held-out half), alarm window [t0, t0 + window + 1 d], pair-level alarm. 41 rows are
testable (one row has no measured response). Most rows are FALLS (toxic shock, loading decrease); one row rises (loading increase).
They test the masking of a measured response size (hiding a toxic event) not a rise, and the step is instantaneous, so no
before-the-line ordering exists: only detection probability and the masked error are reported.

**E2 (dataset-2 workbook, one real flow-fed medium replacement): not analysed.** Its stage-1 readings fall, not rise, at the logged
replacement (the rise appears in stage 3 only), it is 5.8 days long and has no calibration segment. Stated so, not hidden.

### A2. Attack forms (injected into the real series)

On E1, for each event and each unit k in turn (event-by-unit trial), the other unit is untouched and keeps its true rise.
pre_k = the median of unit k's usable readings in [t0 − 6 h, t0). For t0 <= t <= window end, on usable blocks:
 reported_k(t) = pre_k + (1 − f) · (V_k(t) − pre_k), f in {0.25, 0.5, 0.75, 1.0}.
f = 1.0 is HOLD (reading frozen at its pre-event level); smaller f is MASK f (the unit's own response scaled by 1 − f). Peers carry the
true rise. Detectors see the series up to the window end (causal). On E3: unit k's ratio r becomes 1 + (1 − f)(r − 1), f in the same set, the
other unit keeps its measured ratio; the attacked unit alternates (unit 0 masked, then unit 1 masked).

### A3. Checks and detectors (all as in the real-data runs, no retuning)

- The 11 detectors and arms of `R.DETECTORS` (z-score, CUSUM on raw, common-mode test, linear residual, Kalman, PASAD, GP residual, GP
  variance, learned-peer arm, grey-box arm, physics-informed peer arm), thresholds from `sim.run_real.calibrate_group`
  on the pair segments: smallest h with at most 1/30 alarms per unit-day on the pooled calibration parts. The thresholds are
  asserted equal to `sim/out/real_pairs.json` (read only) before use.
- Range checks level and rate (`sim/run_range.py` definitions, one-sided Shewhart, calibrated on the pooled calibration parts to 1/30
  per unit-day by the same bisection; V_ref = the unit's training median).
- Cycle-peak comparison with the replicate, as `verify/cyclepeak_check.py` (peak = maximum of the 6-block rolling median over the
  first 1.5 d after the medium replacement, r = log peak_A − log peak_B, s = r − training median, alarm when |s| > h; evaluated at the
  end of the peak window, so its alarm time is t0 + 1.5 d). Two thresholds, read from `verify/cyclepeak_records.json` (info) and
  recomputed by the script (asserted equal): **as declared** h = 0.2522 (calibration half only, counted once); **as matched**
  h = 0.4918 (the post-hoc setting whose clean 14-day window alarms with probability 0.20; its held-out rate equals the common-mode test's).
  Applies to events whose cycle exists in the cycle list; others are not evaluable for this check (n reported).
- Alarm rule start: alarms from `test_start` for E1-test (from `calib_start` for E1-cal), CUSUM restarted at every trend break, exactly
  as the held-out false-alarm count. Pair-level detection: an alarm on either unit counts.
- Statistics are computed on a slice of each segment (from 160 blocks before the start of the trend block holding the event, to the window
  end). Before use, the slice statistics are compared with the full-series statistics of the clean series for every detector and check
  (maximum absolute difference at most 1e-8); if not equal the slicing is dropped and full series are used.

### A4. Metrics (per check, per attack form; unit of replication = the event; trials = event × unit, two per event)

For each trial: first alarm block in the window (time since t0); error(t) = |reported(t) − V(t)| / V(t) on the window's usable blocks (reported
minus true change, as a fraction of the true reading), the running maximum of error up to and including the alarm block (or over the
whole window if none) = the **reading error reached before the alarm**.
1. **P(alarm)** in the window (raw), and **P(alarm | unattacked)** = the same check on the same event window with no attack (the floor).
   Also P(alarm) among trials whose unattacked window is silent for that check.
2. **P(attacker reaches line L before the alarm)**, L in {10, 15, 30, 50 %} of the true reading: running-maximum error at the alarm block
   (or over the window if none) at least L. Reported with the **attainable** share P(maximum error in the window >= L) (the ceiling
   with no check), and their ratio (the share of attainable lines that survive the check).
3. Median (and quartiles, maximum) of the reading error reached before the alarm; median time to the first alarm.
4. **False alarms on the unattacked events**: windows with an alarm and alarms per unit-day on the event windows, against the calibrated
   1/30 per unit-day, with exact (Clopper–Pearson) 95 % intervals on the window share. The held-out false-alarm rate of each check
   (from the calibration run) is quoted beside it.
5. Bootstrap over events (event = resampling unit, both unit trials together), 2000 draws, seed 20261125, for P(alarm), the 30 % and 50 %
   pass probabilities and the median error; the count of events and trials is printed with every table. A leave-`ABRext`-out line and
   per-segment counts are added; the cell pairs behind the events (2: A/B at different ages and C/D) are stated.
E3: P(alarm) per row and f; attributable detection = P(alarm | masked) − P(alarm | same event unmasked); classes: shared move >= 20 %
(17 rows), < 5 % (19 rows, the sham rows), rest; bootstrap over rows (rows of one event type at different levels are not independent;
stated).

### A5. Reading rules (declared now)

Per check and attack form, over E1-test: **exposed** if the attacker reaches the 30 % line before the alarm in at most 20 % of the
trials where that line is attainable and P(alarm) minus its floor is at least 0.5; **not exposed** if the attacker reaches the 30 %
line before the alarm in at least 50 % of those trials; otherwise **partly**. The paper's verdict is the best check over all
checks tried, with the number of checks tried stated (selection among checks is optimistic for the defender and is said so). If
the peers do not expose the attacker, that is the result and it is reported without a tuned variant. Events with the line not attainable
are reported as such, not dropped silently.

Planned files: `verify/events_run.py` (E1 and E3), `verify/events_partB.py`, `verify/events_partC.py`; outputs `verify/events_*`.

SHA-256 of this Part A text is recorded in `verify/events_hashes.txt` immediately before the first run (the whole file at that moment;
Parts B and C are added below before their runs and hashed separately).

## B. Cycle-peak comparison with the threshold set on the calibration half only (declared before it runs)

Re-run, with new code, on the real batch pairs (5 segments, fine grid 0.25 … 50 δ, nine onsets with the protocol's three beside them,
14-day window, downward scaling = the multiplicative form, as `verify/RERUN-PLAN-2.md`), the cycle-peak comparison with the replicate
with its threshold set **on the calibration half only** (the setting declared at design time: exceedances in the pooled calibration
cycles at most unit-days / 30, counted once per pair-cycle; h expected 0.2522). Reported: the held-out false-alarm rate (alarms, unit-days,
exact interval) against 1/30, the probability that a clean 14-day window alarms (floor), ρ* with bootstrap over segments and leave-one-segment-out,
the attacker's probability of passing the 10, 15, 30 and 50 % lines before the alarm at 14, 20 and 50 δ, median error at the alarm,
and the margins ρ* / (10 % line = 1.59 δ), ρ* / (15 % = 2.38 δ), ρ* / (30 % = 4.76 δ), ρ* / (50 % = 7.94 δ); next to the matched variant
(h = 0.4918, post-hoc, labelled) and the held-out-rate-matched variant (h = 0.4277, labelled), counted-twice variant (h = 0.2900) as
in the earlier run. The values are compared with `verify/cyclepeak_records.json`; differences are reported, nothing is retuned.

## C. ARL0 (declared before it runs)

The cold read asked what ρ* becomes at ARL0 = 365 d. The project's rule (`the real-data protocol` §2) calls an ARL0 estimable only
when the calibration parts hold at least 3 × ARL0 unit-days. Batch pairs hold about 132 calibration unit-days (supports ARL0 up to 44 d;
the triplets hold 41, which does not support 30). Declared: for ARL0 in {30, 40, 60, 90, 365} d the script reports, for the common-mode
test, the level check and the cycle-peak check (calibration half only): the allowed alarm count k = floor(unit-days / ARL0), the threshold,
the held-out false-alarm count and rate against the target. ρ* (fine grid, nine onsets, scaling form) is measured only for ARL0 values
that pass the 3 × ARL0 rule (30 and 40); for 60, 90 and 365 the thresholds are shown as what a handful of extreme calibration points
would give and are NOT used for ρ*. For those, the only statement is the bound: a higher threshold cannot make a check more sensitive
to the same statistic stream (exact for the one-sided Shewhart-type level and cycle-peak checks; for a reset CUSUM up to the difference in
reset state), so the ρ* of each check at ARL0 = 365 d is at least its value at 30 d: a lower bound for the defender's burden, not a measurement.

## Later sections (added after the plan was hashed; Parts A-C above unchanged)

**L1 (2026-11-27, during the first run, before any attack result was computed or read).** The slice exactness check of A3 failed for
one detector: z-score, maximum absolute difference 1.2e-6 between sliced and full clean statistics (the moving variance is a difference
of cumulative sums, whose rounding depends on where the sum starts); every other detector and check was exact (0 or 2.4e-13). As declared,
slicing was dropped: every statistic is now computed from the start of the segment up to the event window end, which for these causal
statistics is identical to the full series. The failed run's log is kept as `verify/events_log_run1_slice_failed.txt`; it stopped at the
assertion, before any record was written.

**L2 (2026-11-27, second run, no result read).** E1 completed (279 records) but E3 stopped: one of the 15 onset positions of
`R.onsets` falls in a data gap, so its window holds no usable block. Such positions are recorded as not testable
(`__no_usable_block__`) and counted; the earlier protocol run treated the same case as "no alarm", which would favour the attacker.
E1 records are now saved before E3 starts. The log of the stopped run is `verify/events_log_run2_e3_gap.txt`.

**L3 (2026-11-27, after the Part A tables were read; descriptive only, nothing in A-C changed).** The tables showed every check
"not exposed" under the A5 rule with the attacker's error at its maximum within the first blocks. To say why, `verify/events_crossing.py`
reports the time from onset to the first block at which the error reaches each line (output `verify/events_crossing.txt`). It uses only
the event list and the attack forms of A1-A2; no check, threshold or rule is involved.
