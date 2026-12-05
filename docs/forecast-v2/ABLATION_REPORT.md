# Ablation & Robustness Report — ChronoShiftBench P1 (`T08`: `E03–E07, E09`)

- **Executed UTC:** 2026-12-05 (Kaggle Linux CPU, 4 threads, 30 GB RAM; `nguyenky2k6/forecast-v2-k2-chronoshift-t08-ablations`)
- **Namespace:** `SYNTHETIC_LAB` (`enable_internet: false`, zero Kaggle/external data)
- **Artifact Digest:** `k2_t08_ablations_results.json` (`sha256[:16] = b8bad1910fcc5464`, wallclock `963.69 s`)
- **Experimental Matrix:** **8 ChronoShiftBench scenario families × 3 independent seeds (`301, 302, 303`) × 14 model/ablation variants = 336 matched locked-final evaluations** (`G=12`, `T=480`, `H={1,3,6,12}`, inner-dev early stopping, fold-local preprocessing, causal label purging).

## 1. 3-Seed Mean Lockbox `raw_skill` Across All 8 Scenarios (`E03–E07, E09`)

| Scenario (3-Seed Mean) | `ridge` | `lgbm_median` (Base) | `lgbm_native_missing` (`E03`) | `lgbm_no_clip` (`E04`) | `lgbm_no_meta` (`E05`) | `lgbm_rolling_50` (`E06`) | `lgbm_recency_hl25` (`E06`) | `lgbm_h_specialist` (`E07`) | `catboost` (`E09`) | `xgboost` (`E09`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `STATIONARY` | `+0.011` | `+0.032` | `+0.037` | `+0.032` | `+0.012` | `-0.059` | `-0.017` | `+0.022` | `+0.014` | **`+0.045`** |
| `GRADUAL_DRIFT` | `+0.063` | `+0.116` | `+0.119` | `+0.116` | `+0.101` | `+0.121` | **`+0.139`** | `+0.104` | `+0.102` | `+0.117` |
| `ABRUPT_DRIFT` | **`+0.194`** | `+0.153` | `+0.141` | `+0.153` | `+0.158` | `+0.114` | `+0.136` | `+0.170` | `+0.119` | `+0.173` |
| `RECURRING` | `+0.022` | `+0.024` | `+0.009` | `+0.024` | `-0.013` | `-0.107` | `-0.020` | **`+0.036`** | `-0.036` | `+0.002` |
| `LOW_SNR` | `-0.003` | **`+0.010`** | `+0.007` | `+0.010` | `-0.007` | `+0.007` | `+0.006` | `+0.002` | `+0.005` | `+0.004` |
| `MISSING_OUTAGE` | `-0.001` | **`+0.057`** | `+0.055` | `+0.057` | `+0.019` | `-0.033` | `-0.008` | `+0.040` | `-0.020` | `+0.048` |
| `COLD_START` | `+0.002` | `+0.023` | **`+0.029`** | `+0.023` | `-0.007` | `-0.090` | `-0.031` | `+0.003` | `-0.041` | `+0.025` |
| `DELAYED_LABEL` | `+0.016` | **`+0.048`** | `+0.044` | `+0.048` | `+0.015` | `-0.054` | `-0.013` | `+0.038` | `-0.014` | `+0.044` |

## 2. Scientific Interpretation (RQ2 & RQ3)

1. **RQ3 Confirmed Empirically (`E06` Recency Decay & Rolling Windows):**
   - Under **`GRADUAL_DRIFT`**, exponential recency weighting (`lgbm_recency_hl25`, `+0.139`) and rolling window (`lgbm_rolling_50`, `+0.121`) clearly outperform expanding `lgbm_median` (`+0.116`), confirming recency adaptation reduces lag under smooth concept drift.
   - Conversely, under **`STATIONARY`** (`+0.032 -> -0.059`), **`RECURRING`** (`+0.024 -> -0.107`, forgetting the prior matching regime!), **`COLD_START`** (`-0.090`), and **`DELAYED_LABEL`** (`-0.054`), aggressive rolling/recency severely degrades generalization due to variance inflation and regime forgetting.
2. **Entity/Category Metadata (`E05`):** Removing `series_id`/`category` (`lgbm_no_meta`) hurts performance on **7 of 8** scenarios (most sharply on `MISSING_OUTAGE`, `RECURRING`, `COLD_START`, and `DELAYED_LABEL`).
3. **Native Missing vs Fold-Median (`E03`) & Clipping (`E04`):** Native LightGBM missingness slightly beats fold-median on `STATIONARY` (`+0.037 vs +0.032`), `GRADUAL_DRIFT` (`+0.119 vs +0.116`), and `COLD_START` (`+0.029 vs +0.023`), while fold-median slightly edges out on `ABRUPT_DRIFT` and `RECURRING`. Under bounded tree depth (`max_depth=5`), P0.1/P99.9 + 10% clipping (`E04`) rarely triggered (`no_clip` matches `lgbm_median` to 3 decimals).
4. **Horizon Specialists (`E07`) & Multi-GBDT (`E09`):** Per-horizon specialist models improve `ABRUPT_DRIFT` (`+0.170 vs +0.153`) and `RECURRING` (`+0.036 vs +0.024`), at 4× model count cost, while slightly trailing pooled models in low-SNR/stationary regimes. `XGBoost hist` edges `LightGBM` on `STATIONARY` (`+0.045`) and `ABRUPT_DRIFT` (`+0.173`), while `LightGBM` leads on `MISSING_OUTAGE`, `DELAYED_LABEL`, and `RECURRING`.

![T08 Recency and Model Ablations](figures/p1_t08_recency_and_models.png)
