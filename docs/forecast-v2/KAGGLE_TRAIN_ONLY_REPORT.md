# KAGGLE_TRAIN_ONLY Retrospective Research Report (`K1` & `K1C`)

- **Date:** 2026-12-06
- **Namespace:** `KAGGLE_TRAIN_ONLY` (strictly offline: `enable_internet: false`, `is_private: true`, zero external data)
- **Exposure Classification:** **`RETROSPECTIVE_HISTORICALLY_EXPOSED`** (owner-authorized competition `train.parquet` previously used during Team TIU's historical Kaggle competition; **not** a blind unseen holdout)
- **Kernels Executed on Owner-Authorized Competition Account (`barakuga`):**
  1. `K1` (`barakuga/forecast-v2-k1-kaggle-train-only-retrospective`): `2,656.05 s` (44.3 min), peak RAM `7,935 MB`, `status: PASS`, output `k1_kaggle_train_only_results.json` (`sha256[:16] = 99357b1d2cade6f0`).
  2. `K1C` (`barakuga/forecast-v2-k1c-ridge-scale-and-cat-audit`): `674.20 s` (11.2 min), `status: PASS`, output `k1c_ridge_fix_and_audit_results.json` (`sha256[:16] = 72d6b4328b692b94`).
- **Environment:** Kaggle Linux CPU (`4` threads, `32,098.9 MB` RAM, Python `3.13.18`, `lightgbm 4.6.0`, `pyarrow 23.0.1`), deterministic `SEED=42`, `force_col_wise=True`.

> **Strict Official Compliance & Explicit Non-Claims:**
> - **Zero `test.parquet` access (`read_test_parquet: false`), zero submission files (`generated_submission: false`), zero external data (`external_data_used: false`), and zero raw private rows logged.**
> - `horizon` values (`1, 3, 10, 25`) are treated strictly as **categorical group codes**, never as `ts_index` lead steps (`horizon_interpreted_as_steps: false`).
> - `label_availability: unknown` and `features.policy: row_local` — **zero target lags, zero rolling targets, zero horizon-based purging**.
> - This retrospective study on `train.parquet` is **incomparable** to Team TIU's historical private leaderboard score (`0.1748`, rank `7 / 982`), does **not** claim leaderboard improvement, and is **not** financial or trading advice.

---

## 1. Authorized `train.parquet` Schema, Split & Structural Audit

| Audit Property | Measured Value (`train.parquet`, `sha256[:16] = ed0b22d32ea9d2ac`) |
|---|---|
| Total Rows / Unique IDs | `5,337,414` rows / `5,337,414` unique IDs (`0` duplicates, `775,928,296` bytes) |
| Numeric Feature Allowlist | `86` dynamically discovered `feature_*` columns (`feature_a..feature_ch`), all passing `assert_predictor_allowlist_safe` |
| Unique `ts_index` Groups | `3,601` contiguous integer groups (`[1, 3601]`, `0` gaps) |
| Horizon Group Distribution | `1`: `1,394,653` · `3`: `1,385,816` · `10`: `1,337,236` · `25`: `1,219,709` |
| Categorical Cardinalities (Nulls) | `code`: `23` (`0` nulls) · `sub_code`: `180` (`0` nulls) · `sub_category`: `5` (`0` nulls) |
| Feature Missingness / `±Inf` | Mean missing rate `0.865%` (max col `12.47%`); `1,546,661` rows (`28.98%`) have $\ge 1$ missing feature; `0` `±Inf` cells |
| Sample Weight (`weight`) Scale | `p50 = 1.70 × 10³`, `mean = 1.64 × 10⁷`, `p95 = 4.32 × 10⁷`, `p99 = 3.04 × 10⁸`, `max = 1.39 × 10¹³`, `zero_count = 4,981` |
| Chronological Dev / Lockbox Split | Dev (earliest 85% `ts_index`): `ts [1, 3060]`, **`4,420,754` rows** · Retrospective Lockbox (last 15%): `ts [3061, 3601]`, **`916,660` rows** |
| Expanding Outer Dev Folds (`2,305,763` pooled val rows) | Fold 1: train `[1..1683]` (`2.11M`) → val `[1684..2142]` (`732,076`) · Fold 2: train `[1..2142]` (`2.85M`) → val `[2143..2601]` (`791,903`) · Fold 3: train `[1..2601]` (`3.64M`) → val `[2602..3060]` (`781,784`) |

---

## 2. `E02_KAGGLE`: Single-Variable Legacy CV Optimism Decomposition (DEV ONLY)

All `E02` legacy variants are strictly quarantined to the 3 dev folds (`LEGACY_DEVELOPMENT_ONLY_NO_LOCKBOX_NO_EXPORT`) and **never** evaluated on the lockbox or exported. All models share identical folds, seed (`42`), threads (`4`), and legacy LightGBM regularization (`num_leaves=63, max_depth=6, min_data_in_leaf=500, lr=0.05, max_bin=127`).

| Protocol Variant (DEV ONLY, `2,305,763` val rows) | Best Iters (F1, F2, F3) | Fold 1 `raw_skill` | Fold 2 `raw_skill` | Fold 3 `raw_skill` | Dev Pooled `raw_skill` | Dev Clipped Score | $\Delta$ `raw_skill` vs Strict `F0` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`F0` Strict V2 (Fold-Local Prep/Clip + Inner Early Stop)** | `[30, 31, 63]` | `-0.00665` | `+0.02729` | `+0.00148` | **`+0.007294`** | `0.085405` | `0.000000` (ref) |
| `E02a` Legacy Full-Dev Prep & Clip Only (Strict Inner ES) | `[30, 35, 77]` | `-0.00804` | `+0.02977` | `+0.00141` | `+0.007634` | `0.087373` | **`+0.000340`** (+5.8% of total bias) |
| `E02b` Legacy Outer-Val Early Stop Only (Strict Fold-Local Prep) | `[4, 33, 22]` | `+0.00086` | `+0.03041` | `+0.00521` | `+0.012049` | `0.109768` | **`+0.004755`** (+81.1% of total bias) |
| `E02c` Legacy Combined (Full-Dev Prep/Clip + Outer-Val ES) | `[4, 58, 22]` | `+0.00118` | `+0.03439` | `+0.00436` | `+0.013156` | `0.114702` | **`+0.005862`** (**+80.4% relative inflation**) |

**Key Methodological Finding:** Original V1 `docs/technical_notes.md` §7 assumed full-train median/vocab fitting was the primary mild validation caveat. Controlled single-variable isolation on all 5.34M rows proves **outer-validation early stopping (`E02b`, `+0.004755` / `+0.0244` clipped score) accounts for 81% of total legacy CV optimism — 14× larger than full-dev preprocessing/clipping contamination (`E02a`, `+0.000340`)**. Specifically on Fold 1, peeking at outer validation halted training at iteration `4` (`+0.00086`), masking the negative skill (`-0.00665`) observed under strict inner-dev early stopping (`30` rounds).

---

## 3. Strict V2 Baselines & Ablations on Dev Folds (`M0–M2`, `F0`, `E03–E07`)

| Model / Ablation Variant (Strictly Fold-Local, DEV `2,305,763` rows) | Best Iters (F1, F2, F3) | Dev Pooled `raw_skill` | Dev Clipped Score | Weighted RMSE | $\Delta$ `raw_skill` vs `F0` | Key Takeaway |
|---|---:|---:|---:|---:|---:|---|
| **`F0_lgbm_strict_median_clip` (DEV WINNER)** | `[30, 31, 63]` | **`+0.007294`** | **`0.085405`** | `0.002196` | `0.000000` | Selected strictly on dev (`rounds=31` median) |
| `E04_lgbm_no_clip` (exact unclipped `F0` trees) | `[30, 31, 63]` | `+0.007294` | `0.085405` | `0.002196` | `0.000000` | `0.0%` rows clipped (`0` high, `0` low) — guard inactive |
| `E05_lgbm_horizon_cat` (`horizon` as categorical) | `[30, 31, 63]` | `+0.007286` | `0.085357` | `0.002196` | `-0.000008` | Virtually identical to numeric `horizon` |
| `E05_lgbm_no_time` (drop `ts_index`) | `[32, 47, 104]` | `+0.007180` | `0.084737` | `0.002196` | `-0.000114` | Dropping `ts_index` barely hurts (`-0.00011`) |
| `E03_lgbm_native_missing` (no median impute) | `[30, 24, 63]` | `+0.004327` | `0.065778` | `0.002199` | `-0.002967` | Fold-local median beats native NaN routing (`-0.0196` clipped) |
| `E06_lgbm_recency_hl50` (exp decay HL=50%) | `[27, 37, 59]` | `+0.003843` | `0.061991` | `0.002200` | `-0.003451` | Recency decay reduces effective sample size in low-SNR data |
| `E03_lgbm_median_plus_isna` (+ binary `isna` cols) | `[23, 45, 64]` | `+0.003358` | `0.057949` | `0.002200` | `-0.003936` | Extra missingness indicators overfit (`h1` drops to `-0.066`) |
| `M0_zero` | — | `+0.000000` | `0.000000` | `0.002204` | `-0.007294` | Zero-centered competition reference |
| `M1_weighted_mean` | — | `-0.000130` | `0.000000` | `0.002204` | `-0.007424` | Slight negative skill vs zero |
| `M2_ridge_fixed_rt07` (`w/mean(w)`, `lam=100.0`) | — | `-0.000131` | `0.000000` | `0.002204` | `-0.007425` | Fixed `RT-07`; shrinks linear terms near zero on noisy dev |
| `M2_ridge_unnorm_k1` (`RT-07` bug: raw `10^7` weights) | — | `-0.000746` | `0.000000` | `0.002205` | `-0.008040` | Unnormalized weights wiped out `alpha ∈ {1,10,100}` (near-OLS) |
| `E05_lgbm_no_meta` (drop `code/sub_code/sub_category`) | `[11, 28, 33]` | `-0.000950` | `0.000000` | `0.002205` | `-0.008244` | **Entity metadata is critical** — skill collapses below zero |
| `E07_lgbm_horizon_specialists` (4 separate models) | `{'1':52,'3':20,'10':23,'25':33}` | `-0.007122` | `0.000000` | `0.002212` | `-0.014416` | **Pooling across horizons dominates** (`h3` specialist `-0.052`) |

![K1 E02 Leakage Decomposition & Dev Ablations](figures/k1_kaggle_e02_leakage_and_ablations.png)

---

## 4. One-Time Retrospective Lockbox Evaluation (`916,660` rows, `ts [3061, 3601]`)

> **Exposure Caveat:** Marked `RETROSPECTIVE_HISTORICALLY_EXPOSED`. Pre-registered baselines (`zero`, `mean`, `ridge`) and the single dev-selected candidate (`F0_lgbm_strict_median_clip`, frozen at dev median `rounds=31`) were refit on full dev (`4,420,754` rows) and evaluated once on `ts [3061, 3601]`. `K1C` independently reproduced `F0` lockbox `raw_skill = +0.01533227803644055` bit-for-bit across separate Kaggle runs.

| Model (Retrospective Lockbox, `n = 916,660`, $D = 69,075,898.9$) | Lockbox `raw_skill` | Lockbox Clipped Score | Weighted RMSE | Weighted MAE | Clipped Frac | Moving-Block Bootstrap 95% CI ($\Delta$ `raw_skill`, $B=1000$, block=20) |
|---|---:|---:|---:|---:|---:|---|
| **`F0_lgbm_strict_median_clip` (`rounds=31`)** | **`+0.015332`** | **`0.123824`** | **`0.002927`** | **`0.000479`** | `0.0000` | vs `zero`: `[+0.00501, +0.02583]` (`P=1.000`) · vs `fixed_ridge`: `[+0.00500, +0.02563]` (`P=1.000`) |
| `M2_ridge_fixed_rt07` (`w/mean(w)`, `lam=100.0`) | `+0.000131` | `0.011455` | `0.002950` | `0.000490` | `0.0000` | vs `zero`: `[+0.000001, +0.000309]` (`P=0.976`) |
| `M2_ridge_unnorm_k1` (unnormalized `RT-07` ref) | `+0.001349` | `0.036730` | `0.002948` | `0.000488` | `0.0000` | `F0` vs unnorm Ridge: `[+0.00453, +0.02356]` (`P=1.000`) |
| `M1_weighted_mean` | `+0.000125` | `0.011181` | `0.002950` | `0.000490` | — | — |
| `M0_zero` | `+0.000000` | `0.000000` | `0.002950` | `0.000490` | — | Reference |

### 4.1 Lockbox Slices for Dev Winner `F0_lgbm_strict_median_clip`

| Slice Family | Subgroup | Support ($n$) | `raw_skill` | Clipped Score |
|---|---|---:|---:|---:|
| **Horizon Group (Category)** | `horizon = 1` | `240,292` | `-0.00098` | `0.00000` |
| | `horizon = 3` | `238,474` | `+0.00453` | `0.06732` |
| | `horizon = 10` | `229,045` | `+0.01164` | `0.10790` |
| | `horizon = 25` | `208,849` | **`+0.02171`** | **`0.14735`** |
| **Feature Missingness** | `no_missing_features` | `658,023` | `+0.01789` | `0.13375` |
| | `has_missing_features` ($\ge 1$ NaN) | `258,637` | `+0.00770` | `0.08775` |
| **Target Tail (Dev `|y|` P99)** | `body (< dev |y| P99)` | `907,370` | `+0.01638` | `0.12798` |
| | `tail (>= dev |y| P99)` | `9,290` | `-0.00187` | `0.00000` |
| **Category Novelty** | `all_known_cats` | `211,749` | `-0.00062` | `0.00000` |
| | `unseen_or_missing_cat` (`sub_code` -> `UNK`) | `704,911` | **`+0.02240`** | **`0.14967`** |

---

## 5. Cold-Eyed Red-Team Audit Findings (`RT-07` & Structural Data Discoveries)

1. **`RT-07` (HIGH — Caught, Fixed & Verified via `K1C`):** Auditing `K1` revealed `mean(weight) = 1.64 × 10⁷` (with `max = 1.39 × 10¹³`, 9 orders of magnitude above `p50 = 1.70 × 10³`). Passing unnormalized weights into `sklearn.linear_model.Ridge(alpha ∈ {1, 10, 100})` wiped out the L2 penalty completely (all three alphas gave identical `-0.00589358` on Fold 1 inner-dev). We patched `WeightedRidgeAdapter` in `forecast_lab/models/adapters.py` to normalize training weights to mean `1.0` by default, added `test_rt07_ridge_sample_weight_scale_invariance` (49/49 pytest pass), and re-verified scale-invariant Ridge (`alpha = n_tr × lam`) on `K1C` (`dev: -0.000746 -> -0.000131`, lockbox `+0.000131`, `F0` beats fixed Ridge in `1,000 / 1,000` bootstrap blocks).
2. **LightGBM Weight-Scale Coupling (`E08_lgbm_norm_weights_dev_sensitivity`):** Normalizing training weights to mean `1.0` inside LightGBM **without** co-scaling `min_gain_to_split=0.01`, `lambda_l1=1.0`, `lambda_l2=1.0`, and `min_sum_hessian_in_leaf=10.0` caused LightGBM to halt at `best_iterations = [1, 1, 1]` (`raw_skill = -0.000130`). Because `y_target` has RMSE `~0.0022` ($y^2 \sim 5 \times 10^{-6}$), unit-weight split gains fail to clear `min_gain_to_split=0.01` and `lambda_l1=1.0`; legacy V1's hyperparameters only functioned because raw `weight ~ 10⁷` scaled Hessians into the $10^{12}$–$10^{13}$ range.
3. **Per-Column Temporal Category Churn Audit (`K1C`):** Decomposing the `76.9%` lockbox unseen-category rate proved `sub_category` (`5/5`) has **0.00%** churn across all splits and `code` (`23/23`) has **0.00%** churn after Fold 1 (`5.6%` in Fold 1), whereas **`sub_code` (`180` total) exhibits 71.8%–76.9% unseen rows on every forward evaluation window** (`21–26` brand-new `sub_code` cohorts per ~460–540 ticks). Routing unseen `sub_code`s cleanly to `UNK_CODE` preserved `code` + `sub_category` + numeric signal (`+0.02240` `raw_skill` on those `704,911` lockbox rows).

![K1 Lockbox Horizons & Category Churn](figures/k1_kaggle_lockbox_horizons_and_churn.png)
