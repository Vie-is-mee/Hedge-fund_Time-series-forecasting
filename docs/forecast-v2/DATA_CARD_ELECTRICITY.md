# Data Card — UCI ElectricityLoadDiagrams20112014 (`uci_electricity_2011_2014`, `T09` Executed)

- **Namespace:** `PUBLIC_FORECAST` (strictly isolated from `KAGGLE_TRAIN_ONLY` and `SYNTHETIC_LAB`)
- **Status:** `PASS` — Executed on Kaggle CPU (`khiemvn/forecast-v2-k1b-public-electricity-t09`, `684.05 s`)
- **Official Source:** [UCI Machine Learning Repository — Dataset 321](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014)
- **DOI:** `https://doi.org/10.24432/C58C86`
- **Attribution:** Artur Trindade (2015), *ElectricityLoadDiagrams20112014*.
- **License:** CC BY 4.0 (verified at download; archive SHA-256 recorded inside artifact; raw 678 MB text file NOT committed to git).
- **Artifact Digest:** `k1b_t09_electricity_results.json` (`sha256[:16] = adb07e62afa18123`).

## Time Semantics, Aggregation & Eligibility Policy (Spec §9.2)

- **Unit & Clock:** Fixed 96 15-min slots/day Portuguese local clock aggregated by 4-slot mean to **hourly mean kW** (no invented UTC DST interpolation).
- **Train-Only Client Selection:** Deterministic selection of the first **50** clients (out of 315 eligible / 370 total) with $\ge 90\%$ non-zero active hours strictly inside dev (`2012-01-01..2013-12-31`), with zero 2014 inspection.
- **Chronological Split & Purge:** Dev `2012–2013` (`2,627,950` fit rows after `3,650` late-target rows purged relative to 2014 start), Locked Final full contiguous year **`2014`** (**`1,310,350` rows** across leads `{1, 24, 48}` hours).

## Verified Lockbox Results (`1,310,350` Rows, Full Year 2014)

| Model | Lockbox MAE (mean kW) | Lockbox RMSE | Seasonal MASE (`m=24`) | Weekly MASE (`m=168`) | `h1` MAE | `h24` MAE | `h48` MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`xgboost_hist`** | **`10.36`** | **`23.79`** | **`0.7925`** | **`0.8846`** | **`9.34`** | **`10.24`** | `11.49` |
| **`lgbm_mae`** | `10.39` | `27.99` | `0.7950` | `0.8874` | `9.45` | `10.30` | **`11.42`** |
| `catboost_mae` | `11.18` | `29.19` | `0.8552` | `0.9546` | `9.73` | `11.15` | `12.66` |
| `naive_seasonal_168` | `11.29` | `28.60` | `0.8642` | `0.9646` | `11.30` | `11.29` | `11.29` |
| `ridge` | `13.51` | `32.67` | `1.0341` | `1.1542` | `12.89` | `13.02` | `14.64` |
| `naive_last_known` | `13.57` | `35.96` | `1.0381` | `1.1588` | `12.33` | `12.90` | `15.48` |
| `naive_seasonal_24` | `13.77` | `36.87` | `1.0537` | `1.1761` | `12.94` | `12.90` | `15.48` |

![T09 Public Benchmarks: Beijing PM2.5 and UCI Electricity](figures/p1_t09_public_benchmarks.png)

- **Non-Claim:** Public electricity load forecasting results do NOT validate financial return prediction or Kaggle `ts-forecasting` performance.
