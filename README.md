# Hedge Fund Time-Series Forecasting — Kaggle Top 7/982 (Top 1%)

Competition solution for **Hedge fund - Time series forecasting** on Kaggle.

- **Final standing:** 7th / 982 teams (Top 1%)
- **Team:** `TIU`
- **Final leaderboard score:** 0.1748
- **Core model:** LightGBM GBDT
- **Competition:** https://www.kaggle.com/competitions/ts-forecasting
- **Leaderboard:** https://www.kaggle.com/competitions/ts-forecasting/leaderboard

## Problem

The task is to forecast `y_target` from anonymized time-series/tabular signals for rows identified by `code`, `sub_code`, `sub_category`, forecast `horizon`, and `ts_index`.

The competition setup makes validation design especially important: the model must generalize forward in time, so a random train/validation split can give an overly optimistic estimate.

## Solution overview

The final pipeline uses a regularized **LightGBM gradient-boosted tree model** over:

- 86 anonymized numerical features (`feature_*`)
- encoded `code`, `sub_code`, and `sub_category`
- `horizon`
- `ts_index`

### What mattered most

1. **Time-aware walk-forward validation**
   - Fold 1: train first 70%, validate next 10%
   - Fold 2: train first 80%, validate next 10%
   - Fold 3: train first 90%, validate final 10%

2. **Stable model-complexity selection**
   - Train every fold with early stopping.
   - Use the **median best iteration** across folds for the final training configuration instead of trusting one split.

3. **Strong regularization**
   - bounded tree depth / leaf count
   - large minimum leaf size
   - L1/L2 penalties
   - feature subsampling and row bagging

4. **Robust prediction clipping**
   - derive the clipping range from the training target's P0.1/P99.9 range
   - expand it with a 10% buffer to reduce extreme extrapolation without aggressively truncating normal predictions

5. **Memory-efficient large-scale inference**
   - Polars Parquet loading
   - Float32 arrays
   - explicit memory cleanup
   - batched prediction over ~1.45M test rows
   - GPU training when available, with CPU fallback

## Validation design

```text
Time -------------------------------------------------------------->

Fold 1: [============= TRAIN 70% =============][ VAL 10% ][        ]
Fold 2: [================ TRAIN 80% =================][ VAL 10% ][  ]
Fold 3: [==================== TRAIN 90% ====================][VAL 10%]
```

This is intentionally chronological rather than randomized.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── hedge_fund_top7_walk_forward.ipynb
├── src/
│   └── train_predict.py
└── docs/
    └── technical_notes.md
```

## Quick start

The competition dataset is **not included**. Download `train.parquet` and `test.parquet` from Kaggle after accepting the competition rules.

The script looks for data in this order:

1. `HF_DATA_DIR` environment variable
2. `/kaggle/input/ts-forecasting`
3. `/kaggle/input/competitions/ts-forecasting`
4. local `./data`

### Local

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export HF_DATA_DIR=/path/to/competition-data
python src/train_predict.py
```

### Kaggle

Upload the repository as a Kaggle notebook/dataset or copy the notebook into a Kaggle Notebook, then point the paths to the mounted competition data.

## Reproducibility note

The original saved notebook did not preserve exact package versions, so `requirements.txt` intentionally avoids invented version pins.

There is also one methodological caveat worth documenting: median-imputation values and category vocabularies are computed once from the full training set before the walk-forward folds. This does **not** expose hidden test labels and does not invalidate final test-time training, but it means the internal fold scores are best interpreted as model-selection estimates rather than a perfectly isolated backtest.

## Why this repository is kept simple

This was a competition solution, not a production trading system. The repository therefore focuses on the actual model-selection and inference logic used for the submission instead of adding unrelated abstractions or dependencies after the fact.

---

## Forecast V2 — Leakage-Safe Temporal ML & Forecasting Research Lab

> **Strict Separation Between V1 and V2:** The historical competition notebook (`notebooks/hedge_fund_top7_walk_forward.ipynb`), script (`src/train_predict.py`), notes (`docs/technical_notes.md`), and `requirements.txt` remain **byte-identical and untouched** to preserve Team TIU's verified competition result (`7th / 982`, private score `0.1748`). Forecast V2 lives in an isolated `forecast_lab/` package for reproducible temporal ML research and infrastructure engineering. V2 synthetic results do **not** represent new Kaggle scores, financial alpha, or trading advice.

### What V2 Adds

1. **Strict Namespace & Data Rights Isolation (`forecast_lab/contracts.py`, `data/registry.py`)**
   - Hard separation between `SYNTHETIC_LAB`, `KAGGLE_TRAIN_ONLY`, and `PUBLIC_FORECAST`.
   - Enforces official competition constraints: `horizon` codes (`1/3/10/25`) in `KAGGLE_TRAIN_ONLY` are categories (never `ts_index` offsets), `label_availability: unknown` prohibits target-lag features, no test access, no external data mixing, and no submission generation.
2. **Chronological Group-Time Split Planner & Lockbox Seal (`forecast_lab/splits/planner.py`)**
   - Splits strictly on sorted unique integer `origin_time` groups, reading only `availability.parquet` (never `labels.parquet`).
   - Enforces causal label-availability purging (`label_available_at <= fit_cutoff < val_start`), inner chronological validation for early stopping, candidate freeze sealing (`candidate_seal.json`), and one-time lockbox evaluation tracked in `EXPOSURE_REGISTRY.jsonl`.
3. **Fold-Local Preprocessing & Leakage Regression Suite (`forecast_lab/features/`, `tests/forecast_v2/leakage/`)**
   - Fits medians, scalers, sorted categorical vocabularies (with explicit distinct `MISSING=0` / `UNK=1` codes), and separate `ClipPolicy` bounds strictly inside each fold's eligible training rows.
   - Automated metamorphic tests verify invariance to future feature/category/observation and outer-validation target perturbations, while intentional leaky negative controls (centered rolling, global median/clip/vocab, label column injection) are verified to trigger failure.
4. **ChronoShiftBench & Independent Scalar Oracle (`forecast_lab/synthetic/`)**
   - Deterministic `chronoshift-v1` testbed covering 10 controlled scenarios (`STATIONARY`, `ABRUPT_DRIFT`, `GRADUAL_DRIFT`, `RECURRING`, `LOW_SNR`, `MISSING_OUTAGE`, `COLD_START`, `DELAYED_LABEL`, `IRREGULAR_TIME`, `LINEAR_TEACHER`) verified against an isolated stdlib-only scalar oracle.
5. **Zero-Pickle Model Bundles & Bounded Streaming Parquet Inference (`forecast_lab/inference/`)**
   - Cryptographically hashed (SHA-256) native artifacts (`model.txt`, `preprocessor.json`, `clip_policy.json`, `ridge_weights.npz`) with path-traversal protection.
   - True bounded-memory streaming via `pyarrow.parquet.ParquetFile.iter_batches`, incremental `ParquetWriter`, and on-disk SQLite (`PRIMARY KEY`) global unique-ID validation.

### Verified P0 Results (CPU-Only `SYNTHETIC_LAB`, Intel i5-1135G7)

- **Automated Test Suite:** 44/44 tests pass (`python -m pytest tests/forecast_v2 -v`), covering metrics vs independent scalar oracle, schema/rights guards, splits/purging, leakage negative controls, real CPU Ridge/LightGBM fits, and streaming inference parity.
- **ChronoShiftBench Benchmarks (`docs/forecast-v2/BENCHMARK_REPORT.md`):**
  - Across 4 multi-horizon research scenarios (`STATIONARY`, `ABRUPT_DRIFT`, `MISSING_OUTAGE`, `DELAYED_LABEL`; 12,897 locked final instances), regularized models (`lgbm` / `ridge`) beat `zero` and `mean` on every scenario (`raw_skill` up to `+0.2126` overall and `+0.5398` at `h1`), while dev-only legacy diagnostics confirmed `+0.026` to `+0.036` CV optimism from global dev preprocessing + outer-val early stopping.
- **Streaming Parquet Benchmark (`E11`, 100,000 rows × 86 float32 features, 3 fresh subprocess repeats):**
  - `full_matrix`: `328.16 MB` median Peak RSS, `49,612 rows/s`.
  - `streaming (batch_4096)`: **`252.75 MB`** median Peak RSS (**-23.0%**), `34,408 rows/s`, **`0.0` max-abs error**.
  - `streaming (batch_16384)`: **`284.54 MB`** median Peak RSS (**-13.3%**), **`99,590 rows/s`** (**2.01×**), **`0.0` max-abs error**.
  - At 200,000 × 86 features on this 8 GB RAM host, `full_matrix` hit `MemoryError` while `streaming (batch_16384)` completed in `4.24 s` at `339.27 MB` Peak RSS.
- **Explicit Blockers:** `KAGGLE_TRAIN_ONLY` is `BLOCKED_DATA` (no local authorized `train.parquet`); `PUBLIC_FORECAST` (`beijing_pm25`) live download is `NOT_RUN` (offline-first default; opt-in `--accept-license` CLI and offline fixture tests are implemented); GPU/CUDA is `BLOCKED_RESOURCE` (CPU-only host).

### Forecast V2 Quickstart (Offline CPU Synthetic, Zero Network)

```bash
# Install V2 dependencies in an isolated virtual environment
pip install -e ".[dev]"

# Run the complete unit, split, leakage, model, and streaming test suite
python -m pytest tests/forecast_v2 -v

# Run end-to-end synthetic smoke workflow
python -m forecast_lab doctor --config configs/forecast-v2/synthetic_smoke.yaml
python -m forecast_lab generate --config configs/forecast-v2/synthetic_smoke.yaml --out data_local/synthetic_lab/chronoshift_smoke
python -m forecast_lab validate --config configs/forecast-v2/synthetic_smoke.yaml
python -m forecast_lab split --config configs/forecast-v2/synthetic_smoke.yaml --out runs/forecast-v2/synthetic_lab/smoke_split
python -m forecast_lab backtest --config configs/forecast-v2/synthetic_smoke.yaml --models zero,mean,ridge,lgbm --split runs/forecast-v2/synthetic_lab/smoke_split --out runs/forecast-v2/synthetic_lab/smoke_dev
python -m forecast_lab freeze --run runs/forecast-v2/synthetic_lab/smoke_dev --out runs/forecast-v2/synthetic_lab/smoke_frozen
python -m forecast_lab evaluate-final --candidate runs/forecast-v2/synthetic_lab/smoke_frozen --out runs/forecast-v2/synthetic_lab/smoke_final
python -m forecast_lab benchmark-inference --candidate runs/forecast-v2/synthetic_lab/smoke_frozen --config configs/forecast-v2/synthetic_smoke.yaml --out runs/forecast-v2/synthetic_lab/smoke_perf
python -m forecast_lab report --run runs/forecast-v2/synthetic_lab/smoke_final --out runs/forecast-v2/synthetic_lab/smoke_report --perf runs/forecast-v2/synthetic_lab/smoke_perf/performance.json
```

See [BENCHMARK_REPORT.md](docs/forecast-v2/BENCHMARK_REPORT.md), [AUDIT_REGISTER.md](docs/forecast-v2/AUDIT_REGISTER.md), [DATA_CARD_CHRONOSHIFT.md](docs/forecast-v2/DATA_CARD_CHRONOSHIFT.md), [MODEL_CARD_V2.md](docs/forecast-v2/MODEL_CARD_V2.md), and [CV_EVIDENCE.md](docs/forecast-v2/CV_EVIDENCE.md) for full documentation.
