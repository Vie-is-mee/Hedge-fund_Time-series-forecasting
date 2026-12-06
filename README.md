# Hedge Fund Time-Series Forecasting — Kaggle Top 7 (Top 1%) & Leakage-Safe Temporal ML Research Lab

[![Forecast V2 CPU CI](https://github.com/Vie-is-mee/Hedge-fund_Time-series-forecasting/actions/workflows/forecast-v2.yml/badge.svg)](https://github.com/Vie-is-mee/Hedge-fund_Time-series-forecasting/actions/workflows/forecast-v2.yml)
[![Kaggle Private LB](https://img.shields.io/badge/Kaggle%20Private%20LB-Rank%207%20%2F%20982%20(Top%201%25)%20%C2%B7%200.1748-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/ts-forecasting/leaderboard)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Tests](https://img.shields.io/badge/Pytest-49%20%2F%2049%20Passing-2EA44F)](tests/forecast_v2)
[![Streaming Peak RSS](https://img.shields.io/badge/1.45M%20Streaming%20RSS--77.8%25%20(1755%E2%86%92390%20MB)-0A66C2)](docs/forecast-v2/DRIFT_REPORT.md)

**Two-tier repository uniting a verified historical Kaggle Top-1% solution (V1) with a production-grade, leakage-safe temporal ML research lab and bounded-memory inference engine (Forecast V2).**

- **V1 (Immutable Historical Baseline):** Team `TIU`'s **7th / 982 (Top 1%)** solution to Kaggle's *Hedge fund - Time series forecasting* (`Private Score: 0.1748`, `▲ 100` climb from Public LB). All original notebook, training script, technical notes, and dependency files remain **byte-identical and SHA-256 verified in CI**.
- **Forecast V2 (`forecast_lab/`):** An isolated temporal ML & infrastructure research lab featuring strict 3-namespace data governance, chronological group-time splits with causal label-availability purging, fold-local preprocessing, a deterministic regime-shift testbed (`ChronoShiftBench`), two real-world public benchmarks (`~1.72M` locked final rows), an offline `5.34M`-row retrospective audit of Kaggle `train.parquet`, delayed-feedback adaptive conformal uncertainty, Tesla T4 GPU sequence baselines, and true bounded-memory Parquet streaming inference (`-77.8%` Peak RSS at `1.45M × 86` features with `0.0` parity error).

[V1 Top-7 Leaderboard](#-verified-historical-competition-result-v1) · [V2 Architecture](#-forecast-v2--architecture--namespace-isolation) · [Benchmarks](#-empirical-benchmarks-6-isolated-tracks) · [Red-Team Audit](#-cold-eyed-red-team-audit-a01a12--rt-01rt-07) · [Quickstart](#-quickstart) · [Documentation Index](#-documentation--evidence-index) · [Non-Claims](#-explicit-non-claims--governance)

---

## 🏆 Verified Historical Competition Result (V1)

| Attribute | Verified Competition Record |
|---|---|
| **Competition** | [Hedge fund - Time series forecasting (`ts-forecasting`)](https://www.kaggle.com/competitions/ts-forecasting) |
| **Team** | `TIU` (`5` members) |
| **Final Private Standing** | **7th / 982 teams (Top 1%)** — **`▲ 100`** climb from Public LB ([Official Leaderboard](https://www.kaggle.com/competitions/ts-forecasting/leaderboard)) |
| **Private Leaderboard Score** | **`0.1748`** (`20` entries, evaluated on ~76% hidden test data) |
| **Core Model** | Strongly regularized walk-forward **LightGBM GBDT** over 86 anonymized features (`feature_a..feature_ch`), entity metadata (`code`, `sub_code`, `sub_category`), `horizon`, and `ts_index` |
| **Immutable V1 Preservation** | [`notebooks/hedge_fund_top7_walk_forward.ipynb`](notebooks/hedge_fund_top7_walk_forward.ipynb), [`src/train_predict.py`](src/train_predict.py), [`docs/technical_notes.md`](docs/technical_notes.md), [`requirements.txt`](requirements.txt) — **untouched, verified against [`BASELINE_MANIFEST.json`](docs/forecast-v2/BASELINE_MANIFEST.json) in CI** |

<p align="center">
  <img src="docs/assets/kaggle_private_leaderboard_top7_tiu.png" alt="Official Kaggle Private Leaderboard showing Team TIU ranked #7 (+100) with Private Score 0.1748" width="92%" />
  <br />
  <em>Official Kaggle Private Leaderboard screenshot for <code>ts-forecasting</code>: Team <strong>TIU</strong> ranked <strong>#7</strong> (<code>▲ 100</code> from Public LB) with final Private Score <strong>0.1748</strong>.</em>
</p>

### What Mattered in the V1 Solution

1. **Chronological walk-forward validation (`[70→80%, 80→90%, 90→100%]`)** instead of random K-fold to avoid temporal mixing under forward distribution shift.
2. **Median best-iteration selection** across the 3 walk-forward folds rather than trusting a single validation window.
3. **Conservative tree regularization** (`num_leaves=63`, `max_depth=6`, `min_data_in_leaf=500`, `lambda_l1=1.0`, `lambda_l2=1.0`, `feature_fraction=0.70`, `bagging_fraction=0.80`, `learning_rate=0.05`) tailored to noisy anonymized tabular signals.
4. **Tail clipping safety guard** derived from training target `P0.1 / P99.9` expanded by a 10% range buffer.
5. **Memory-conscious batched prediction** (`Float32` arrays, `200,000`-row prediction batches, explicit `gc.collect()`).

<details>
<summary><strong>V1 Competition Script Quickstart (Historical Reference)</strong></summary>

The competition dataset is **not included** in this repository. Download `train.parquet` and `test.parquet` from Kaggle after accepting competition rules. `src/train_predict.py` resolves data from `HF_DATA_DIR`, `/kaggle/input/ts-forecasting`, `/kaggle/input/competitions/ts-forecasting`, or `./data`:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export HF_DATA_DIR=/path/to/competition-data
python src/train_predict.py
```

*Methodological note preserved from V1:* V1 computed imputation medians, categorical vocabularies, and clip bounds once on full `train.parquet` before walk-forward folds and early-stopped on outer validation slices. Forecast V2 quantifies the exact internal CV optimism of each component in [`E02_KAGGLE`](#-1-kaggle_train_only--534m-row-retrospective-audit-k1--k1c).

</details>

---

## 🏗 Forecast V2 — Architecture & Namespace Isolation

Forecast V2 (`forecast_lab/`) upgrades the repository into a reproducible temporal ML research & systems benchmark while enforcing hard boundaries between competition data, public forecasting benchmarks, and synthetic regime-shift experiments.

```mermaid
flowchart LR
    subgraph NS["1. Strictly Isolated Namespaces (Zero Cross-Use)"]
        K["KAGGLE_TRAIN_ONLY<br/>train.parquet only (5.34M rows)<br/>row_local · unknown avail · offline"]
        P["PUBLIC_FORECAST<br/>UCI Beijing PM2.5 + Electricity<br/>1.72M lockbox · CC BY 4.0 · as-of"]
        S["SYNTHETIC_LAB<br/>ChronoShiftBench (10 scenarios)<br/>known avail · stdlib scalar oracle"]
    end

    subgraph SPLIT["2. Leakage-Safe Validation Engine"]
        GT["Group-Time Splits<br/>Sorted Unique origin_time<br/>+ Causal Label Purging"]
        FP["Fold-Local Fit Only<br/>Medians · Scalers · Vocab<br/>Distinct MISSING=0 / UNK=1<br/>Normalized Ridge Weights (RT-07)"]
        ES["Inner-Dev Early Stopping<br/>(85/15 chronological)<br/>+ Candidate Freeze Seal"]
    end

    subgraph EVAL["3. One-Time Lockbox & Systems"]
        LB["Single-Use Lockbox Scorer<br/>EXPOSURE_REGISTRY.jsonl<br/>Float64 Metrics + Block Bootstrap"]
        INF["Zero-Pickle SHA-256 Bundle<br/>ParquetFile.iter_batches Streaming<br/>On-Disk SQLite Unique-ID Guard"]
    end

    K --> GT
    P --> GT
    S --> GT
    GT --> FP --> ES --> LB
    ES --> INF
```

### Core V2 Engineering Guarantees

- **Zero-Leakage Temporal Splits (`forecast_lab/splits/planner.py`):** Operates strictly on sorted unique integer `origin_time` groups, reads only `availability.parquet` during splitting, purges training labels violating `label_available_at <= fit_cutoff < val_start`, separates inner-dev early stopping from outer folds, and seals candidates (`candidate_seal.json`) before one-time lockbox evaluation (`EXPOSURE_REGISTRY.jsonl`).
- **Fold-Local Preprocessing & Allowlist Guards (`forecast_lab/features/`):** Fits numeric medians, scalers, sorted categorical vocabularies (explicit `MISSING=0`, `UNK=1`, `KNOWN>=2`), and `ClipPolicy` bounds strictly inside each fold's eligible training rows; fails closed on forbidden/target-like columns (`y_target`, `feature_target`, `label_available_at`, etc.).
- **Automated Leakage Regression Suite (`tests/forecast_v2/` — 49/49 Passing):** Proves bitwise invariance to future feature, observation, category, and outer-validation target perturbations, while verifying intentional leaky negative controls (global median/vocab/clip, centered rolling, future label injection, unnormalized `10^7` Ridge weights) are rejected.
- **Zero-Pickle Artifacts & Bounded Streaming Inference (`forecast_lab/inference/`):** Cryptographically hashed (SHA-256) native bundles (`model.txt`, `preprocessor.json`, `clip_policy.json`, `ridge_weights.npz`) with path-traversal guards and true bounded-memory `ParquetFile.iter_batches` + incremental `ParquetWriter` + on-disk SQLite `PRIMARY KEY` ID uniqueness checks.

---

## 📊 Empirical Benchmarks (6 Isolated Tracks)

All metrics below are computed in `float64` directly from SHA-256 verified JSON artifacts. Competition skill is reported as both unclipped **`raw_skill = 1 - SSE / D`** (where $D = \sum w_i y_i^2$ is zero-centered — **not** $R^2$) and clipped official formula **`clipped_score = sqrt(1 - clip(SSE / D, 0, 1))`**.

### 1. `KAGGLE_TRAIN_ONLY` — 5.34M-Row Retrospective Audit (`K1` & `K1C`)

> [!NOTE]
> **Compliance & Exposure Boundary:** Executed offline (`enable_internet: false`, `is_private: true`) on owner-authorized `train.parquet` (`5,337,414` rows × `86` features `feature_a..feature_ch`, `3,601` contiguous `ts_index` groups, `sha256[:16] = ed0b22d32ea9d2ac`). **Zero `test.parquet` access, zero submission generation, zero external data, zero raw rows logged.** `horizon` (`1/3/10/25`) is treated strictly as a categorical group code (`row_local`, `label_availability: unknown`). Because `train.parquet` was historically viewed during Team TIU's competition, the `ts [3061, 3601]` lockbox (`916,660` rows) is explicitly classified **`RETROSPECTIVE_HISTORICALLY_EXPOSED`** and is **incomparable** to Private LB `0.1748`. Full report: [`KAGGLE_TRAIN_ONLY_REPORT.md`](docs/forecast-v2/KAGGLE_TRAIN_ONLY_REPORT.md) (`99357b1d2cade6f0`, `72d6b4328b692b94`).

#### A. Single-Variable Legacy CV Optimism Decomposition (`E02_KAGGLE`, DEV ONLY — `2,305,763` Val Rows)

| Protocol Variant (Quarantined to Dev Folds Only — Never Lockbox) | Best Iters (F1, F2, F3) | Dev Pooled `raw_skill` | Dev Clipped Score | $\Delta$ `raw_skill` vs Strict `F0` | Share of Legacy Bias |
|---|---:|---:|---:|---:|---:|
| **`F0` Strict V2 (Fold-Local Prep/Clip + Inner Early Stop)** | `[30, 31, 63]` | **`+0.007294`** | `0.085405` | `0.000000` (ref) | — |
| `E02a` Legacy Full-Dev Prep & Clip Only (Strict Inner ES) | `[30, 35, 77]` | `+0.007634` | `0.087373` | `+0.000340` | **5.8%** (mild) |
| `E02b` Legacy Outer-Val Early Stop Only (Strict Fold-Local Prep) | `[4, 33, 22]` | `+0.012049` | `0.109768` | **`+0.004755`** | **81.1%** (**14×** larger than prep) |
| `E02c` Legacy Combined (Full-Dev Prep/Clip + Outer-Val ES) | `[4, 58, 22]` | `+0.013156` | `0.114702` | **`+0.005862`** | **100%** (**+80.4%** relative inflation) |

#### B. Strict Fold-Local Dev Ablations (`E03–E07`) & One-Time Retrospective Lockbox (`916,660` Rows)

| Model / Ablation (Strictly Fold-Local) | Dev Pooled `raw_skill` (`2.31M` rows) | Lockbox `raw_skill` (`916.7k` rows) | Lockbox Clipped Score | Lockbox Weighted RMSE | Moving-Block Bootstrap 95% CI ($B=1000$, block=20) |
|---|---:|---:|---:|---:|---|
| **`F0_lgbm_strict_median_clip` (Dev Winner, `rounds=31`)** | **`+0.007294`** | **`+0.015332`** | **`0.123824`** | **`0.002927`** | vs `fixed_ridge`: **`[+0.00500, +0.02563]`** (`P = 1.000`) · vs `zero`: `[+0.00501, +0.02583]` |
| `E04_lgbm_no_clip` (exact unclipped `F0` trees) | `+0.007294` | `+0.015332` | `0.123824` | `0.002927` | `0.0%` rows clipped (`0` high, `0` low) — guard inactive |
| `E05_lgbm_horizon_cat` (`horizon` categorical) | `+0.007286` | — *(dev only)* | — | — | Virtually identical to numeric `horizon` (`-0.000008`) |
| `E05_lgbm_no_time` (drop `ts_index`) | `+0.007180` | — *(dev only)* | — | — | Dropping `ts_index` causes minimal change (`-0.000114`) |
| `E03_lgbm_native_missing` (native NaN routing) | `+0.004327` | — *(dev only)* | — | — | Fold-local median beats native NaN (`-0.0196` clipped) |
| `E06_lgbm_recency_hl50` (exp decay HL=50%) | `+0.003843` | — *(dev only)* | — | — | Recency decay loses effective sample size in low-SNR panel |
| `E03_lgbm_median_plus_isna` (+ binary `isna` flags) | `+0.003358` | — *(dev only)* | — | — | Missingness indicators overfit (`h1` drops to `-0.066`) |
| `M2_ridge_fixed_rt07` (`w / mean(w)`, `lam=100.0`) | `-0.000131` | `+0.000131` | `0.011455` | `0.002950` | vs `zero`: `[+0.000001, +0.000309]` (`P = 0.976`) |
| `M0_zero` | `+0.000000` | `+0.000000` | `0.000000` | `0.002950` | Zero-centered competition baseline |
| `E05_lgbm_no_meta` (drop `code/sub_code/sub_category`) | `-0.000950` | — *(dev only)* | — | — | **Entity metadata is essential** — skill collapses below zero |
| `E07_lgbm_horizon_specialists` (4 separate models) | `-0.007122` | — *(dev only)* | — | — | **Cross-horizon pooling dominates** (`-0.0144` drop) |

*Key Structural Findings from `K1C` Audit:*
- **Bit-for-bit reproducibility:** `K1` and `K1C` independently reproduced `F0` lockbox `raw_skill = +0.01533227803644055` across separate Kaggle runs.
- **Rolling `sub_code` cohort churn:** `sub_category` (`5/5`) and `code` (`23/23` after Fold 1) show `0.0%` late churn, whereas **`sub_code` (`180` total) introduces `71.8%–76.9%` unseen rows on every forward evaluation window** (`704,911 / 916,660` lockbox rows). Routing unseen `sub_code`s cleanly to `UNK_CODE` preserved `code` + `sub_category` + numeric signal (`+0.02240` `raw_skill` on those unseen rows).
- **Per-horizon lockbox skill (`F0`):** `horizon=1`: `-0.00098` · `horizon=3`: `+0.00453` (`0.0673` clipped) · `horizon=10`: `+0.01164` (`0.1079`) · `horizon=25`: **`+0.02171`** (`0.1474`).

![K1 E02 Legacy Leakage Decomposition & Strict Dev Ablations](docs/forecast-v2/figures/k1_kaggle_e02_leakage_and_ablations.png)
![K1 Retrospective Lockbox Per-Horizon Skill & Per-Column Category Churn](docs/forecast-v2/figures/k1_kaggle_lockbox_horizons_and_churn.png)

---

### 2. `PUBLIC_FORECAST` — Real-World External Validation (`T09`, ~1.72M Locked Final Rows, CC BY 4.0)

Strictly trailing as-of lags/rolling statistics verified `40/40` against an independent scalar oracle; zero financial transfer claim. Data cards: [`DATA_CARD_BEIJING.md`](docs/forecast-v2/DATA_CARD_BEIJING.md) (`25dfc5b87642afcd`) & [`DATA_CARD_ELECTRICITY.md`](docs/forecast-v2/DATA_CARD_ELECTRICITY.md) (`adb07e62afa18123`).

| Dataset (CC BY 4.0) | Scope & Lockbox Split | Top Model | Lockbox MAE | Lockbox RMSE | Seasonal MASE | Naive Baseline MAE |
|---|---|---|---:|---:|---:|---:|
| **UCI Beijing PM2.5** (Dataset 501) | All 12 stations, `410,604` lockbox rows (`2016-03`–`2017-02`, leads `1/3/6/24h`) | **`CatBoost (MAE)`** (`LGBM`: `27.28`, `XGB`: `28.27`) | **`27.09 µg/m³`** | `48.62` (`XGB`: **`48.22`**) | **`0.4620`** (`m=24`) | `30.56` (Last-Known) · `57.61` (Seas-24) |
| **UCI Electricity 2011–2014** (Dataset 321) | 50 train-eligible clients, `1,310,350` lockbox rows (full year `2014`, leads `1/24/48h`) | **`XGBoost Hist`** (`LGBM`: `10.39`, `CatBoost`: `11.18`) | **`10.36 kW`** | **`23.79 kW`** | **`0.7925`** (`m=24`) · **`0.8846`** (`m=168`) | `11.29` (Seas-168) · `13.57` (Last-Known) |

![Public Multi-Horizon Forecasting Benchmarks](docs/forecast-v2/figures/p1_t09_public_benchmarks.png)

---

### 3. `SYNTHETIC_LAB` — ChronoShiftBench Regime-Shift Ablations (`T08`, 336 Lockbox Evals)

Deterministic `chronoshift-v1` testbed spanning **8 scenarios × 3 seeds × 14 variants (`336` locked evaluations)** with independent stdlib scalar oracle verification. Full report: [`ABLATION_REPORT.md`](docs/forecast-v2/ABLATION_REPORT.md) (`b8bad1910fcc5464`).

- **Legacy CV optimism (`E02_SYNTH_DIAGNOSTIC`):** Global-dev preprocessing + outer-val early stopping inflated dev `raw_skill` by `+0.026` to `+0.036` across all 480-tick regimes.
- **Confirmed Regime Trade-Off (`RQ3`):** Exponential recency weighting (`lgbm_recency_hl25`: `+0.139`) and rolling window (`rolling_50`: `+0.121`) outperformed expanding LightGBM (`+0.116`) on **`GRADUAL_DRIFT`**, while significantly degrading **`STATIONARY`** (`+0.032 → -0.059`) and **`RECURRING`** (`+0.024 → -0.107`). Dropping entity metadata (`E05`) degraded 7/8 scenarios.

![ChronoShiftBench T08 Expanding vs Recency/Rolling & XGBoost](docs/forecast-v2/figures/p1_t08_recency_and_models.png)

---

### 4. Bounded Streaming Parquet Inference (`T07 / T10`, `1,450,000` Rows × `86` Features)

Measured over **3 fresh isolated Linux subprocess repeats** using kernel `/proc/<pid>/status` **`VmHWM`** (after catching & fixing Linux `fork()` `ru_maxrss` inheritance bug `RT-06`) on an identical SHA-256 verified LightGBM bundle. Full report: [`DRIFT_REPORT.md`](docs/forecast-v2/DRIFT_REPORT.md) (`1f8931a1f274e83a`).

| Inference Mode (`1,450,000 × 86` float32 features, 4 CPU threads) | Median Peak RSS (`VmHWM`) | Peak RSS 3-Repeat Range | RAM Reduction | Median Wall Time | Throughput | Max Abs Parity Error |
|---|---:|---|---:|---:|---:|---:|
| `full_matrix` (`pq.read_table` + dense `X` + in-RAM ID set) | `1,754.8 MB` | `[1,754.2, 1,755.5] MB` | reference | `19.16 s` | `75,668 rows/s` | reference |
| **`streaming (batch = 16,384)`** (`iter_batches` + SQLite ID guard) | **`389.8 MB`** | `[386.4, 392.8] MB` | **`-77.8%` (4.50×)** | `21.09 s` | `68,741 rows/s` | **`0.0`** |
| `streaming (batch = 65,536)` | `500.6 MB` | `[499.0, 502.3] MB` | `-71.5%` (3.51×) | `20.62 s` | `70,323 rows/s` | **`0.0`** |
| `streaming (batch = 200,000)` | `727.4 MB` | `[725.5, 728.0] MB` | `-58.5%` (2.41×) | `21.20 s` | `68,390 rows/s` | **`0.0`** |

*Operational Boundary (8 GB Windows Host):* At `200,000 × 86` features locally, `full_matrix` threw Python `MemoryError`, whereas `streaming (batch=16,384)` completed cleanly in `4.24 s` at `339.3 MB` Peak RSS. *(Note: streaming bounds **inference** memory only, not training memory.)*

![1.45M Row Streaming Parquet Peak RSS & Throughput](docs/forecast-v2/figures/p1_e11_1p45m_vmhwm_rss.png)

---

### 5. Chronological Uncertainty (`T11`) & Tesla T4 GPU Sequence Baselines (`T12`)

- **Delayed-Feedback Adaptive Conformal Inference (`T11`, nominal 90% intervals — [`UNCERTAINTY_REPORT.md`](docs/forecast-v2/UNCERTAINTY_REPORT.md), `1f8931a1f274e83a`):** Static split-conformal restored stationary coverage (`83.8% → 90.3%`) but collapsed to `74.2%` (`Winkler IS = 30.06`) under `ABRUPT_DRIFT`; strictly causal delayed-feedback ACI (`gamma=0.03`, updating only when `label_available_at <= t`) recovered coverage to **`85.7%`** and cut Winkler Interval Score by **`-23.6%`** (`30.06 → 22.96`).
- **Honest Negative Neural Sequence Result (`T12`, NVIDIA Tesla T4 GPU — [`SEQUENCE_MODEL_REPORT.md`](docs/forecast-v2/SEQUENCE_MODEL_REPORT.md), `9701530217cbe6b9`):** On strictly causal `L=48` windows (exact matched valid-window IDs, 2 seeds, train-only normalization), regularized tabular **`LightGBM`** (`+0.200` to `+0.202`) and **`Ridge`** (`+0.139` to `+0.205`) outperformed both **`CausalDilatedTCN`** (`+0.082` to `+0.171`, `54.5k` params) and **`PatchTSTEncoder`** (`-0.086` to `+0.050`, `79.7k` params; strictly negative moving-block bootstrap 95% CIs vs LightGBM).

![T11 Delayed ACI Uncertainty & T12 Tesla T4 GPU Sequence Baselines](docs/forecast-v2/figures/p2_t11_uncertainty_t12_sequence.png)

---

## 🔍 Cold-Eyed Red-Team Audit (`A01–A12` & `RT-01–RT-07`)

Every engineering milestone underwent context-free adversarial review until reaching **`0 CRITICAL / 0 HIGH`**. Highlights from [`AUDIT_REGISTER.md`](docs/forecast-v2/AUDIT_REGISTER.md):

| ID | Severity | Discovery | Resolution & Proof |
|---|---|---|---|
| `RT-06` | **CRITICAL** | Linux `fork()` inherited parent `mm->hiwater_rss` (elevated by post-repeat parity check) into child `ru_maxrss` across `execve()`, falsely reporting `1,364.8 MB` on streaming repeats 1–2. | Switched Linux RSS measurement in [`streaming.py`](forecast_lab/inference/streaming.py) to `/proc/<pid>/status` **`VmHWM`** and deferred parity verification post-loop; `K4 v2` verified clean `[389.8, 392.8, 386.4] MB`. |
| `RT-07` | **HIGH** | On Kaggle `train.parquet`, `mean(weight) = 1.64 × 10⁷` (`max = 1.39 × 10¹³`) wiped out unnormalized `sklearn.Ridge(alpha ∈ {1,10,100})` into near-OLS (`-0.00589358` identical across all 3 alphas); meanwhile naively normalizing LightGBM weights without co-scaling `min_gain_to_split=0.01` & `lambda_l1=1.0` to $y^2 \sim 5\times 10^{-6}$ halted training at 1 tree (`iters=[1,1,1]`). | Normalized training weights in [`WeightedRidgeAdapter`](forecast_lab/models/adapters.py) (`mean=1.0`), added `test_rt07_ridge_sample_weight_scale_invariance` (`49/49` pytest), and re-verified on `K1C` (`72d6b4328b692b94`). |
| `RT-01` | **HIGH** | Lockbox evaluation originally checked manifest presence without re-hashing on-disk Parquet inputs. | Added cryptographic re-hashing of `forecast_inputs.parquet` and `labels.parquet` inside `evaluate_final_once` with tamper regression test. |
| `RT-03` | **HIGH** | Float `NaN` in categorical arrays stringified to `"nan"` instead of `MISSING_CODE=0`; `-1` sentinel collided with negative pre-epoch integer ticks. | Explicit float-`NaN` guard in `preprocessor.py` and `NO_SOURCE_TIME_SENTINEL = int64.min` in `asof.py`. |

---

## ⚡ Quickstart

### Install & Verify Full Test Suite (Offline, Zero Network)

```bash
# Install core + dev + optional P1 tree baselines (CatBoost/XGBoost)
pip install -e ".[dev,p1]"
# Optional CPU PyTorch for T12 causal sequence tests:
pip install --index-url https://download.pytorch.org/whl/cpu torch

# Run all 49 unit, leakage-regression, oracle, RT-07, and streaming parity tests
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/forecast_v2 -v
```

### Run End-to-End CPU Synthetic Pipeline

```bash
python -m forecast_lab doctor         --config configs/forecast-v2/synthetic_smoke.yaml
python -m forecast_lab generate       --config configs/forecast-v2/synthetic_smoke.yaml --out data_local/synthetic_lab/smoke
python -m forecast_lab validate       --config configs/forecast-v2/synthetic_smoke.yaml --data-dir data_local/synthetic_lab/smoke
python -m forecast_lab split          --config configs/forecast-v2/synthetic_smoke.yaml --data-dir data_local/synthetic_lab/smoke --out runs/forecast-v2/smoke_split
python -m forecast_lab backtest       --config configs/forecast-v2/synthetic_smoke.yaml --data-dir data_local/synthetic_lab/smoke --models zero,mean,ridge,lgbm --split runs/forecast-v2/smoke_split --out runs/forecast-v2/smoke_dev
python -m forecast_lab freeze         --run runs/forecast-v2/smoke_dev --out runs/forecast-v2/smoke_frozen
python -m forecast_lab evaluate-final --candidate runs/forecast-v2/smoke_frozen --out runs/forecast-v2/smoke_final
python -m forecast_lab benchmark-inference --candidate runs/forecast-v2/smoke_frozen --config configs/forecast-v2/synthetic_smoke.yaml --data-dir data_local/synthetic_lab/smoke --out runs/forecast-v2/smoke_perf
python -m forecast_lab report         --run runs/forecast-v2/smoke_final --perf runs/forecast-v2/smoke_perf/performance.json --out runs/forecast-v2/smoke_report
```

*(Windows PowerShell: use `$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"; python -m pytest tests/forecast_v2 -v`.)*

---

## 📁 Repository Structure

```text
.
├── notebooks/hedge_fund_top7_walk_forward.ipynb   # [IMMUTABLE V1] Team TIU Top 7/982 notebook
├── src/train_predict.py                           # [IMMUTABLE V1] Historical competition script
├── docs/technical_notes.md                        # [IMMUTABLE V1] Original competition notes
├── requirements.txt                               # [IMMUTABLE V1] Original dependency reference
├── docs/assets/kaggle_private_leaderboard_top7_tiu.png
├── forecast_lab/                                  # [V2] Isolated temporal ML & streaming package
│   ├── contracts.py, config.py, cli.py            # Namespaces, schemas, allowlist guards, CLI
│   ├── data/                                      # Registry + UCI Beijing / Electricity adapters
│   ├── synthetic/                                 # ChronoShiftBench + stdlib scalar oracle
│   ├── splits/                                    # Group-time planner + causal purging + seal
│   ├── features/                                  # Strict trailing as-of + fold-local preprocessor
│   ├── models/                                    # Zero/Mean/Ridge(RT-07)/LGBM/CatBoost/XGB/TCN/PatchTST
│   ├── evaluation/                                # Float64 metrics, ID scorer, legacy dev diagnostic
│   ├── diagnostics/                               # PSI drift, block bootstrap, split-conformal & ACI
│   ├── inference/                                 # Zero-pickle SHA-256 bundles + streaming Parquet
│   └── reporting/                                 # Artifact-driven Markdown & PNG plot generation
├── configs/forecast-v2/                           # Versioned YAML configs per isolated namespace
├── scripts/forecast_v2/                           # P0 runner + Kaggle packager & K1–K5 runners
├── tests/forecast_v2/                             # 49 unit, leakage, oracle, RT-07 & parity tests
├── docs/forecast-v2/                              # Full reports, data cards, manifests & 14 PNG plots
├── .github/workflows/forecast-v2.yml              # GitHub Actions CI (49 tests + smoke + V1 hash check)
├── pyproject.toml & requirements-v2.txt           # V2 packaging & verified environment pins
```

---

## 📚 Documentation & Evidence Index

| Report / Ledger | Scope | Verified Artifact SHA-256 (`[:16]`) |
|---|---|---|
| [`BENCHMARK_REPORT.md`](docs/forecast-v2/BENCHMARK_REPORT.md) | Master P0–P2 + `KAGGLE_TRAIN_ONLY` benchmark synthesis | All tracks cross-linked |
| [`KAGGLE_TRAIN_ONLY_REPORT.md`](docs/forecast-v2/KAGGLE_TRAIN_ONLY_REPORT.md) | `K1` + `K1C` 5.34M-row retrospective audit (`E02–E07`, `RT-07`, `sub_code` churn) | `99357b1d2cade6f0`, `72d6b4328b692b94` |
| [`ABLATION_REPORT.md`](docs/forecast-v2/ABLATION_REPORT.md) | `T08` ChronoShiftBench (8 scenarios × 3 seeds × 14 variants = 336 evals) | `b8bad1910fcc5464` |
| [`DATA_CARD_BEIJING.md`](docs/forecast-v2/DATA_CARD_BEIJING.md) | `T09` UCI Beijing PM2.5 (12 stations, 410.6k lockbox rows, CC BY 4.0) | `25dfc5b87642afcd` |
| [`DATA_CARD_ELECTRICITY.md`](docs/forecast-v2/DATA_CARD_ELECTRICITY.md) | `T09` UCI Electricity 2011–2014 (50 clients, 1.31M lockbox rows, CC BY 4.0) | `adb07e62afa18123` |
| [`DRIFT_REPORT.md`](docs/forecast-v2/DRIFT_REPORT.md) | `T10` 1.45M-row streaming Parquet RSS (`VmHWM`) & PSI drift | `1f8931a1f274e83a` |
| [`UNCERTAINTY_REPORT.md`](docs/forecast-v2/UNCERTAINTY_REPORT.md) | `T11` Quantile, Split-Conformal & Delayed-Feedback ACI | `1f8931a1f274e83a` |
| [`SEQUENCE_MODEL_REPORT.md`](docs/forecast-v2/SEQUENCE_MODEL_REPORT.md) | `T12` Tesla T4 GPU Causal Dilated TCN & PatchTST vs GBDT | `9701530217cbe6b9` |
| [`CV_EVIDENCE.md`](docs/forecast-v2/CV_EVIDENCE.md) | Claim-by-claim `CV-00..CV-06` audit ledger | All `VERIFIED` |
| [`AUDIT_REGISTER.md`](docs/forecast-v2/AUDIT_REGISTER.md) | Static V1 audit (`A01–A12`) & V2 Red-Team ledger (`RT-01–RT-07`) | `0 CRITICAL / 0 HIGH` |
| [`DECISIONS.md`](docs/forecast-v2/DECISIONS.md) · [`DATA_ACCESS.md`](docs/forecast-v2/DATA_ACCESS.md) · [`PROGRESS.md`](docs/forecast-v2/PROGRESS.md) | Architecture decisions (`D01–D10`), data rights & milestone log | [`RUN_REGISTRY.jsonl`](docs/forecast-v2/RUN_REGISTRY.jsonl) (`22` runs) |

---

## ⚖ Explicit Non-Claims & Governance

1. **Historical Competition Attribution:** Team `TIU`'s `7th / 982` (`0.1748`) standing is a historical multi-member team result preserved verbatim in V1; V2 results are personal engineering/research extensions and do **not** claim sole authorship of V1 or leaderboard improvement.
2. **Retrospective Exposure Honesty:** All `KAGGLE_TRAIN_ONLY` (`K1` / `K1C`) evaluations ran strictly offline on `train.parquet` with **zero `test.parquet` reads and zero submissions**, and are explicitly labeled `RETROSPECTIVE_HISTORICALLY_EXPOSED`.
3. **No Financial Alpha or Trading Advice:** Synthetic `ChronoShiftBench`, public air-quality/electricity benchmarks, and retrospective `train.parquet` diagnostics measure temporal ML validation methodology, robustness, and systems efficiency — **not** live trading profitability or investment advice.
4. **No Private Data Redistribution:** Raw competition files, Kaggle credentials, and downloaded UCI archives are strictly gitignored and never committed.
