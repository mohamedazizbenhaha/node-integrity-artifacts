# Processed series: schema (written 2026-11-25)

All files derive from `data/raw/` (CC BY 4.0, Newcastle University; attribution in `data/README.md` §3).
Built by `analysis/build_events.py` → `analysis/process_series.py` → `analysis/measure_drift.py`, `analysis/shared_events.py`;
run from the repository root as `python analysis/<script>.py`. Everything is **clean data without attacks**; injection is the
the simulator's job.

## `series_<segment>_10min.csv`: one file per continuous export (10-minute blocks)

| Column | Meaning |
|---|---|
| `sheet_day` | days on the event-sheet clock (batch: since inoculation of that cell pair; flow: `Flow.Days`). Block start-aligned mean time |
| `datetime` | wall-clock estimate (exact where the export has `DateTime`; otherwise sheet-day 0 + `sheet_day`; segment `ABRext` checked against the logged calibration start 2014-03-26 14:46, found 2014-03-26 14:39) |
| `V_<unit>` | cell voltage in mV on the external resistor, mean of the 5-minute samples in the block. Batch units `BA BB` (pair A,B), `BC BD` (pair C,D). Flow: `V_<unit><stage>`, units `A B C` (series `FlowABC`) or `D E F` (`FlowDEF`), stages 1-3 (stage 1 is the first MFC of each tubular reactor; stages 2 and 3 see depleted medium) |
| `An_<unit>` | anode potential in mV vs Ag/AgCl, same layout, where recorded |
| `masked` | 1 = inside a maintenance or fault window (do not use as clean) or the sample after a data gap > 20 min |
| `mask_reason` | first reason: `resistor_change`, `open_circuit`, `polarisation_curve`, `polarisation_step`, `cathode_gde_replacement`, `reference_electrode_replacement`, `reinoculation`, `setup_change`, `sludge_removal`, `pump_event`, `leak`, `power_cut`, `logger_crash`, `cells_offline`, `cells_moved_or_rewired`, `evaporation_dry`, `waste_bottle_emptied`, `data_gap` |
| `block_id` | trend block: increases after a cathode (gas-diffusion electrode) replacement, a re-inoculation, or a gap > 1 day. Use as the unit of a drift tracker; never carry a trend across a change |
| `medium_replacement` | 1 on the block holding a logged medium replacement: a **legitimate event shared by all units** (the real counterpart of a dose); the common-mode test must not alarm on it |
| `active` | 1 when every unit (stage 1 in flow files) is above 5 mV. Batch cells fall to ~0 mV when the substrate is used up, so use `active` for log-ratios |
| `n_samples_5min` | 5-minute samples in the block (2 normally) |

Mask windows (days after the logged event unless stated): resistor change 0.25 (0.5 near a polarisation curve), open circuit until
reconnection (≤ 6), polarisation curve 1 and each polarisation step 0.5, cathode replacement 3, reference electrode replacement 1,
re-inoculation 1, setup change 0.1, sludge flush 0.3, pump stop 0.1, leak fix 0.1 (flow) or 0.5, power cut 1, logger crash 0.5,
cells offline until back online (≤ 3), cells moved or rewired 1, evaporation or dry cell 0.5, waste bottle 0.1. Events in
`events.csv` carry `mask_before_d`/`mask_after_d` as defaults; the rules above override them in `process_series.py` (read that
file for the exact rules). Which unit a logged event concerns is not recorded in the sheets, so every window masks all units of the pair.

Files (blocks; clean = unmasked and active, in days): `AB136` (856; 4.7), `AB219` (8146; 30.8), `AB328` (10243; 36.1),
`AB730` (5033; 21.8), `AB792` (2445; 13.0, three substrate types, so cycle ratios are not like for like), `ABRext` (37457; 186.3,
resistance study 2014-03-26 to 2014-12-14, overlaps `AB328` for its last 14 days: the same cells, not independent),
`CD` (14697; 61.3), `FlowABC` (3890; 17.6 of 27.0), `FlowDEF` (2024; 10.8 of 14.1).

**Which series for what.** Flow stage 1 (`V_A1 V_B1 V_C1`) is the only continuously fed, always-active signal, so it is
the closest to the simulator's regime, but it is short (27 and 14 days, masked 35 and 23 %) and has three units per stage.
Batch pairs run in cycles (medium replacement → rise → decay to ~0 mV over 1-3 days): inject only on `active` blocks, and expect
cycle-to-cycle peak ratios of the pair to scatter by 16-32 %. `CD` (102 days, 52 cycles, almost no maintenance) and `ABRext`
blocks 6-9 are the longest clean batch records. Two units: the peer median is one unit.

## `events.csv`: unified event table (4509 rows)
`event_id, group (batch_AB, batch_CD, flow_ABC, flow_DEF), sheet_day, type, value, comment, mask_before_d, mask_after_d, trend_break,
scope (always "both": the sheets do not name the unit), datetime_est`. Types: medium_replacement (value = medium mg/L), substrate_change,
reinoculation, resistor_change (value = ohm), open_circuit, polarisation_curve, polarisation_step, cathode_gde_replacement,
reference_electrode_replacement, setup_change, operation_mode_change, pump_event, pump_problem, leak, waste_bottle_emptied,
sludge_removal, electrochemical_analysis, n2_sparge, sampling, cells_online_on/off, logger_crash, power_cut, evaporation_dry,
cells_moved_or_rewired. Event-sheet flags mean "event occurred" when 0 (the deposit's convention). Keyword types come from the
free-text `Comments`, so are best effort. `clock_offsets.json`: file-to-sheet clock offsets per segment.

## Measurement outputs
`drift_slopes.csv` (one row per trend block or unit-stage; slopes in %/day of the log-ratio to peers), `drift_pooled.json`,
`measure_drift_log.txt`, `cycle_peaks_<segment>.csv` (peak voltage per medium cycle per unit), `characterisation_dataset1.csv`
(per unit and segment: samples, span, gaps, voltage range, which potentials exist).

## Dataset 2 outputs
- `shared_events_toxicity.csv`: one row per event type × level × stage (42 rows): window, baseline and end level of the
  normalised current of replicates A and C, their ratios, the A-C log-ratio jump and the shared move. **Replicate B of the
  `*Summary.txt` files is flat (≈1.0, and 0 in the first 4-nitrophenol level) in every event and is not used**; in the raw
  workbook B responds like A and C.
- `series_Toxicity_BODincrease_10min.csv`: the raw workbook's 5.8-day series (voltage and anode potential, units A B C, stages 1-3),
  10-minute blocks; columns `day`, `V_<unit><stage>`, `An_<unit><stage>`, `medium_replacement` (0.03 d: 600 mg/L; 3.07 d: 2000 mg/L), `masked`
  (pump off, sludge flush at 0.81-0.90 d and the end). One real legitimate shared event seen by three units in three stages.
