# Data

The third-party raw data are **not** copied here (58.3 MB and 2.15 MB, CC BY 4.0). Everything derived from them that the scripts
need is in `data/processed/` (schema: `data/processed/SCHEMA.md`), so the simulator, the real-data runs and the verification
scripts that read `data/processed/` and `sim/out/` run without the raw files. Only the scripts that rebuild `data/processed/`
from the raw exports (`analysis/build_events.py`, `analysis/process_series.py`, `analysis/measure_drift.py`,
`analysis/shared_events.py`) and `verify/check_inputs.py` read `data/raw/`.

To fetch the raw data: download each dataset by its DOI (below) and unpack it into
`data/raw/ncl_mfc_recalibration_11674137/` and `data/raw/ncl_mfc_toxicity_154300-94/`. Then check every file:

    python -I data/check_raw.py

(it compares the SHA-256 of each file with the tables below and exits with status 1 on any difference or missing file).
Scripts are run from the repository root as `python -I analysis/<script>.py`; nothing under `data/` is executed or imported.

## 1. Dataset 1: batch and flow MFC recalibration, resistance and substrate (`raw/ncl_mfc_recalibration_11674137/`)

- **Source:** Newcastle University research data repository (Figshare instance), item 11674137, version 1,
  published 2021-05-21. <https://doi.org/10.25405/data.ncl.11674137> (landing page
  <https://outputs.ncl.ac.uk/articles/dataset/Microbial_Fuel_Cell_Data_Recalibration_Effect_of_Resistance_Substrate/11674137>).
- **Title:** Microbial Fuel Cell Data: Recalibration & Effect of Resistance & Substrate.
- **Creators:** Spurr, M. W. A.; Yu, E. H.; Scott, K.; Head, I. M. (Newcastle University).
- **Companion paper:** Spurr, Yu, Scott, Head (2021), *No re-calibration required? Stability of a bioelectrochemical
  sensor for biodegradable organic matter over 800 days*, Biosensors and Bioelectronics, DOI 10.1016/j.bios.2021.113392.
- **Licence:** CC BY 4.0 (<https://creativecommons.org/licenses/by/4.0/>), as stated by the repository record.
- **Size:** 58,324,361 bytes (58.3 MB), 18 files. Collected 2012-2015 in Newcastle upon Tyne (README of the deposit).

| File | Bytes | SHA-256 |
|---|---:|---|
| `Batch_AB_136d_GGA_data_export.csv` | 441,324 | `c6a04db5d6f94c83dec5afa2f1e1eb776cd4978fc3ad126e353db487c2f80002` |
| `Batch_AB_219d_GGA_data_export.csv` | 4,566,343 | `b580ee09acb73eabc616a735b672868fccd5bdf8439ff5ff67b408282c3af08a` |
| `Batch_AB_328d_GGA_data_export.csv` | 6,508,456 | `87d612ed9dba9f8180ba594e1246cffaa37f6e8ef344c71e996da7392c731cd7` |
| `Batch_AB_730d_GGA_data_export.csv` | 3,360,894 | `0de2506b89038f5056b4a4b2ba431632f17a01d9156e52ad1fc78c4ffb75997f` |
| `Batch_AB_792d_G+GA+GGA_data_export.csv` | 1,660,447 | `2fb7500ab7fa59cfdf140c6d1a8e8cfd33f8b0b6e8e46a88e342f6f9a0a0d258` |
| `Batch_CD_56d_G+GA+GGA_data_export.csv` | 9,932,421 | `37e90a80a6db5f2738e8e8f3a7c3c099f6513447b5b90c1fa7efb9748f54a383` |
| `Flow_ABC_728d_GGA_data_export.csv` | 11,341,288 | `f3d4b47eb46bf595ea807bb7613297698e65228e7ab2732d6a37ab32a8537bb3` |
| `Flow_DEF_67d_GGA_data_export.csv` | 4,108,502 | `5ad62d12e33880dcf38d8a2d5c26aa1089a52dc998e6657f77d43c2bb21f46e7` |
| `I_pk_vals_305.txt` | 4,876 | `c32dd15fea65be24dfed593d21480ae83c3c511a9dead665e684bbf25347e156` |
| `I_pk_vals_432.txt` | 19,802 | `f68401617c87b4579963f1ea0a2d729eed08ab7e5f570f9367ee779d4af5ca22` |
| `I_pk_vals_5100.txt` | 2,777 | `bd213a5d962c9148141e54a99a96b02dfe243288534df95f82883c3ac319797e` |
| `I_pk_vals_953.txt` | 4,517 | `23f0b63cab770380fdd7d72547f1f8e520efa711a14f1bbfac5af905a765b37b` |
| `README.txt` | 8,007 | `8c96c39de42e26a7517650791919cd766a516264592b968627e2b4d5e2fad745` |
| `Rext_BatchCalib.txt` | 240 | `54c9ffab1751c3432e91eae0251832b3ab021ff0373d6deff41a85cbfef8dd5d` |
| `Rext_CE_RESPTIME.xlsx` | 46,047 | `c6550f6c458c0437694281dcd8f7e5c8123b9c79fd4d5aa282d3a2d9f613b91b` |
| `Rext_data_export.csv` | 15,962,219 | `1fffa5831a61f7fefeb52c017e5398df59bb91b3f0f0d35e9be9dcf6ae48ecad` |
| `_Batch_Events_data.xlsx` | 97,715 | `d8dcd27db6abc7d7508dbb8af64a340379124605f907c0b103b2134061a23bcf` |
| `_Flow_Events_data.xlsx` | 258,486 | `59249f4a8bc68725d7e118a93a1ac7eb69bd073c0c51a929da255be6e961fb9d` |

## 2. Dataset 2: multi-stage MFC toxicity sensing (`raw/ncl_mfc_toxicity_154300-94/`)

- **Source:** Newcastle University research data repository, item 10281809, version 2. The DOI
  <https://doi.org/10.17634/154300-94> redirects to
  <https://data.ncl.ac.uk/articles/Multi-stage_Microbial_Fuel_Cell_Toxcity_Sensing_Data/10281809> (title spelled "Toxcity" there).
- **Title:** Multi-stage Microbial Fuel Cell Toxcity Sensing Data (the paper-side spelling is "Toxicity").
- **Creators:** Spurr, M. W. A.; Yu, E. H.; Scott, K.; Head, I. M.
- **Companion paper:** Spurr et al. (2020), *A microbial fuel cell sensor for unambiguous measurement of organic loading and
  definitive identification of toxic influents*, Environmental Science: Water Research & Technology 6, 612-621,
  DOI 10.1039/C9EW00849G.
- **Licence:** CC BY 4.0, as stated by the repository record.
- **Size:** 2,150,006 bytes (2.15 MB), 12 files.

| File | Bytes | SHA-256 |
|---|---:|---|
| `4NPEventStatus.txt` | 127 | `ef026309a711b1c0d3d244ec345af5ef8faff96522809d8f94df53dcb4d37b43` |
| `4NPSamples.txt` | 586 | `6c4998cb697d2f8d02b86ea0f605308f80fb302bba9958a0100e76f8fee0fa97` |
| `4NPSummary.txt` | 82,401 | `ae47ea24a245a870280368687068753daa4562f627fd12aac50765cce0d06940` |
| `BODIncEventStatus.txt` | 127 | `ef026309a711b1c0d3d244ec345af5ef8faff96522809d8f94df53dcb4d37b43` |
| `BODIncSummary.txt` | 14,108 | `7cd0b5846a452fb047bdbc34d848c432698bd339c0e7789d5eb23067b36f8392` |
| `BOD_increase_data.xlsx` | 1,950,118 | `2eb787194fa6d5acb2c476fd8a8dacf228817a981fb59913cabbaadc38a45436` |
| `LoBODEventStatus.txt` | 127 | `ef026309a711b1c0d3d244ec345af5ef8faff96522809d8f94df53dcb4d37b43` |
| `LoBODSamples.txt` | 607 | `dd12ba7e6e6349cbcc8c64e084cd5e51d71c7dc933b38f1cd7be9e72f57a49be` |
| `LoBODSummary.txt` | 82,656 | `da253aa3d98138f440f0e2430af7ac0ec12cf7b2504e104eaa6e4e7ca4974c5f` |
| `README.txt` | 5,332 | `04ad4f38a6d44c8ec6131e286f87c9a1a468911c11562f0081c4d9bff43f5222` |
| `SubInhEventStatus.txt` | 127 | `ef026309a711b1c0d3d244ec345af5ef8faff96522809d8f94df53dcb4d37b43` |
| `SubInhSummary.txt` | 13,690 | `379582aecda62d20e1bf7587d776f91b771a967acff949486fc2b25ca1b56981` |

Observation: the four `*EventStatus.txt` files have the same checksum (identical content, three event rows, one per stage).

## 3. Attribution text required by CC BY 4.0 (use in the paper's data statement and the repository)

> Data: Spurr, M. W. A., Yu, E. H., Scott, K. and Head, I. M. (2021). *Microbial Fuel Cell Data: Recalibration & Effect of
> Resistance & Substrate*. Newcastle University. https://doi.org/10.25405/data.ncl.11674137 (CC BY 4.0), and Spurr, M. W. A., Yu, E. H.,
> Scott, K. and Head, I. M. (2018, files 2021). *Multi-stage Microbial Fuel Cell Toxicity Sensing Data*. Newcastle University.
> https://doi.org/10.17634/154300-94 (CC BY 4.0). The series were resampled to 10-minute blocks, masked around logged maintenance
> events, and transformed (log-ratios, cycle peaks); no endorsement by the creators is implied.

The licence also asks for a statement of changes (above) and a link to the licence; both are in the text.

## 4. Processed outputs

All written by the scripts in `analysis/` (see `data/processed/SCHEMA.md`); they are derived from the files above and
carry the same CC BY 4.0 attribution.
