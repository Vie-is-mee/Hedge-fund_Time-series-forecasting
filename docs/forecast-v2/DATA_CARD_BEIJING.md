# Data Card — UCI Beijing Multi-Site Air Quality (`beijing_pm25`, `T09` Executed)

- **Namespace:** `PUBLIC_FORECAST` (strictly isolated from `KAGGLE_TRAIN_ONLY` and `SYNTHETIC_LAB`)
- **Status:** `PASS` — Full 12-station benchmark executed on Kaggle CPU (`namle90/forecast-v2-k3-public-beijing-pm25-t09`, `196.7 s`)
- **Official Source:** [UCI Machine Learning Repository — Dataset 501](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)
- **DOI:** `https://doi.org/10.24432/C5RK5G`
- **Attribution:** Song Chen (2017), *Beijing Multi-Site Air-Quality Data*.
- **License:** CC BY 4.0 (explicit opt-in `--accept-license` verified at download).
- **Artifact Digest:** `k3_t09_beijing_results.json` (`sha256[:16] = 25dfc5b87642afcd`; UCI archive `sha256[:16] = b04da438b2f331ac`). Raw CSV/ZIP archives are NOT committed to git.

## Dataset Counts & Causal Verification

- **Stations:** All 12 official Beijing monitoring sites (`Aotizhongxin`, `Changping`, `Dingling`, `Dongsi`, `Guanyuan`, `Gucheng`, `Huairou`, `Nongzhanguan`, `Shunyi`, `Tiantan`, `Wanliu`, `Wanshouxigong`).
- **Horizon Leads:** `{1, 3, 6, 24}` hours (`Asia/Shanghai` civil clock, no DST).
- **Row Counts:** `1,682,664` raw horizon instances → `34,956` missing-target rows excluded identically across all models → `1,647,708` valid instances (`1,236,696` dev train rows after `408` late-target rows strictly purged before lockbox; **`410,604` locked final rows** covering `2016-03-01` through `2017-02-28`).
- **Oracle As-Of Verification:** `40/40` sampled ticks cross-verified to `1e-6` against independent pure-Python scalar `oracle_asof_features_for_row` (zero future weather, zero lookahead fill).

## Verified Lockbox Results (`410,604` Rows, Full Year 2016–2017)

| Model | Lockbox MAE ($\mu\text{g/m}^3$) | Lockbox RMSE | Pooled Seasonal MASE (`m=24`) | Macro Station MASE | `h1` MAE | `h3` MAE | `h6` MAE | `h24` MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`catboost_mae`** | **`27.087`** | `48.496` | **`0.4620`** | **`0.4613`** | **`10.16`** | **`19.94`** | **`29.30`** | **`49.00`** |
| **`lgbm_mae`** | `27.283` | `49.046` | `0.4653` | `0.4645` | `10.26` | `20.07` | `29.45` | `49.41` |
| `xgboost_hist` | `28.271` | **`48.218`** | `0.4822` | `0.4818` | `11.56` | `20.91` | `30.38` | `50.29` |
| `naive_last_known` | `30.562` | `56.315` | `0.5213` | `0.5205` | `10.56` | `21.50` | `32.18` | `58.08` |
| `ridge` | `32.158` | `52.299` | `0.5485` | `0.5479` | `18.57` | `24.82` | `32.36` | `52.93` |
| `naive_seasonal_24` | `57.605` | `87.663` | `0.9825` | `0.9818` | `57.24` | `57.45` | `57.64` | `58.08` |
| `train_mean` | `60.103` | `82.797` | `1.0252` | `1.0267` | `60.08` | `60.09` | `60.10` | `60.14` |

- **Non-Claim:** Public air-quality forecasting results do NOT validate financial return prediction or Kaggle `ts-forecasting` performance.
