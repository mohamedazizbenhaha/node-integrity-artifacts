# Artefacts for a study of falsified readings from a microbial-fuel-cell sensing node

This repository holds the code, the generated results and the derived data tables behind the accompanying submission: how far a
falsified reading from a microbial fuel cell (MFC) sensing node can be pushed before simple checks raise an alarm. It has four
parts that can be used independently.

| Folder | What it is |
|---|---|
| `fw/` | Firmware-in-the-loop harness: the node's firmware compiled on a PC with models below it (serial bus, I2C converter, MQTT client, clock), fed forged inputs, recording what the firmware publishes. Outputs in `fw/out/`. |
| `sim/` | Simulator of four MFC reactors in one vessel, the attacks, the detectors and the learned arms; `sim/out/` holds the small result files (JSON). |
| `verify/` | Declared re-runs, second implementation of the main checks, written from the same protocol, and the tables built from their records. |
| `analysis/` | Scripts that turn the raw public MFC data into the processed 10-minute series in `data/processed/`. |
| `data/` | Processed series and event tables (derived from public CC BY 4.0 data, see `data/README.md`), a checksum list and checker for the raw files. |

All commands below are run from the repository root. Python 3.12 with numpy, scipy, pandas and PyYAML (matplotlib only for
`sim/figures.py`); the harness also needs a C11 compiler (Microsoft Visual C++ `cl`, tested with the 2019 build tools).
Scripts write next to themselves (`fw/out/`, `sim/out/`, `verify/`); work on a copy if you want to keep the shipped outputs.
Use plain `python` (not `python -I`): isolated mode hides user-installed packages.

## Firmware harness (`fw/`)

The firmware sources are **not included** in this anonymous copy: their file headers carry third-party copyright notices and their
release is decided separately. What is included: the harness (`harness.c`, `hostrt.c`), the host stubs (`stubs/`), the vendored JSON
library (`vendor/`, own licence), the run script, the generated outputs, and `MANIFEST.txt`, the git blob id and file name of each of
the 16 firmware source files that produced them. The build configuration lines the paper relies on are in
`fw/build_config_excerpt.txt`.

    python fw/run.py                    # without the sources: says so and how to obtain them, exit status 2
    python fw/run.py --src DIR          # with a supplied copy: checks every file against MANIFEST.txt, builds, runs twice, writes fw/out/
    python fw/run.py --verify-only      # only the manifest check

`fw/out/results.jsonl` is one JSON line per case and cycle (368 lines); its SHA-256 is in `fw/out/SHA256.txt` and
`fw/out/summary.md`; the run is deterministic (no clock, no random numbers), so a rebuild must give the same hash. See `fw/README.md`.

## Simulator (`sim/`)

Parameters and their sources: `sim/params.yaml`. Sanity checks: `python -m unittest discover -s sim/tests -t .`. The runs
(each writes `sim/out/<name>_summary.json`; they are CPU-heavy, minutes to hours on a multi-core machine; the cached clean-run
pickles of the original runs are not shipped and are recomputed):

    python -m sim.run_desk          # first ("desk") run
    python -m sim.run_grid          # full grid of ramp cells and the other attacks
    python -m sim.run_arms          # learned arms and heterogeneity cells
    python -m sim.run_arms_ext [add|mult]    # extended ramp grid
    python -m sim.margin            # margin tables from the extended grids -> sim/out/margin.json
    python -m sim.figures           # figures; needs the grid cache written by run_grid

## Real-data runs (`sim/` on `data/processed/`)

These use only `data/processed/`:

    python -m sim.run_real [triplets|pairs]          # every detector and arm on the real clean series -> sim/out/real_<group>.json
    python -m sim.run_real_ext triplets|pairs        # extended ramp grid
    python -m sim.run_range triplets|pairs           # three range checks
    python -m sim.real_workbook                      # the one shared real event of the toxicity workbook

## Verification scripts (`verify/`)

Tables from saved records (seconds): `analyse_cyclepeak.py`, `analyse_fine.py`, `analyse_sim_fine.py`, `events_analyse.py`,
`events_crossing.py`, `events_partB.py`, `events_partC.py`, `passing.py`, `per_segment.py`, `check_drift.py`; for example

    python verify/analyse_fine.py > verify/rerun_fine_tables.txt

Record-producing runs (long): `cyclepeak_check.py`, `rerun_fine.py`, `rerun_sim_fine.py <cell>`, `events_run.py`, and the independent
re-implementation `own_pipeline.py [pairs|triplets] [add|mult|both]`. `check_inputs.py` compares the processed series with the raw
exports and therefore needs `data/raw/`. The `*.md` files in `verify/` are the plans written before each re-run; where they refer to
background notes, those notes are not part of this repository.

## Data

Third-party raw data: two public MFC data sets, cited by DOI in `data/README.md` with the SHA-256 of every file
(`python data/check_raw.py` verifies a download). `data/raw/` is not shipped. The processed tables are derived from them (10-minute
block means, maintenance masks, cycle peaks) and carry the same attribution.

## Licences

* Code (`fw/harness.c`, `fw/hostrt.c`, `fw/run.py`, `fw/stubs/`, `sim/`, `verify/`, `analysis/`, `data/check_raw.py`): MIT, see `LICENSE`.
* Generated results and tables (`fw/out/`, `sim/out/`, `verify/*.txt`, `verify/*.json`): CC BY 4.0.
* Processed data (`data/processed/`): CC BY 4.0, derived from the third-party data sets in `data/README.md`, which are CC BY 4.0
  (<https://creativecommons.org/licenses/by/4.0/>); changes are stated there. No endorsement by the original creators is implied.
* `fw/vendor/`: the vendored JSON library under its own MIT licence (`fw/vendor/LICENSE`).
* The firmware sources, when obtained separately, keep the notices in their own headers.
