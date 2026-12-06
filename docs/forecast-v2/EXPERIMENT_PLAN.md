# Pre-Registered Experiment Plan — Forecast V2 (T01)

- **Frozen date:** 2026-12-05 (prior to running any V2 experiments)
- **Active lane:** `SYNTHETIC_LAB` (CPU-only, `threads <= 4`)
- **Blocked / Conditional lanes:** `KAGGLE_TRAIN_ONLY` (`BLOCKED_DATA`), `PUBLIC_FORECAST` live download (`NOT_RUN`, adapter tested offline with fixture)

## 1. Primary Metrics & Reporting Rules

- **Primary selection metric (`SYNTHETIC_LAB`):** Pooled `raw_skill = 1 - SSE / D` (equivalently minimizing `ratio = SSE / D` and pooled weighted RMSE on fixed eligible rows), computed strictly in `float64`:
  - `D = sum(w * y^2)`
  - `SSE = sum(w * (y - yhat)^2)`
  - `ratio = SSE / D`
  - `raw_skill = 1 - ratio` (NOT called R²)
  - `clipped_score = sqrt(1 - clip(ratio, 0, 1))`
  - `weighted_rmse = sqrt(SSE / sum(w))`
  - `weighted_mae = sum(w * |y - yhat|) / sum(w)`
- **Undefined handling:** If `D <= 0` or `sum(w) <= 0`, status is `UNDEFINED` (serialized as `null` in JSON with explicit reason, never `NaN`).
- **Pooling rule:** Across disjoint validation folds, pool `SSE`, `D`, `sum_w`, `mae_num` before computing pooled scores; also report unweighted fold macro mean/std separately. Never claim average of clipped scores equals pooled score.
- **Tie-breaking rule:** On dev pooled `raw_skill`, if two candidates are within `tie_tolerance = 1e-6`, choose simpler/faster model in order `zero < mean < ridge < lgbm`.

## 2. Pre-Registered Split & Freeze Protocol

- **Chronological outer partition:** Sorted unique `origin_time` ticks `T = (t_0, ..., t_{N-1})`.
  - `i_final = floor(0.85 * N)`
  - `dev_origins = T[:i_final]`
  - `lockbox_origins = T[i_final:]`
- **Outer development folds (3 expanding folds on `dev_origins`):**
  - Fold 1: train `[0, 0.55)`, val `[0.55, 0.70)`
  - Fold 2: train `[0, 0.70)`, val `[0.70, 0.85)`
  - Fold 3: train `[0, 0.85)`, val `[0.85, 1.00)`
- **Label availability purge (`known` policy):** For every training cutoff `val_start`, keep only rows where `origin_time < val_start` AND `label_available_at <= fit_cutoff` (`fit_cutoff = max origin_time < val_start`, equivalently `label_available_at < val_start`). Reapply identically inside every inner split (earliest 85% inner train / latest 15% inner val of eligible outer train origins).
- **Candidate freeze & lockbox discipline:**
  1. Fit and evaluate all pre-registered models on dev folds using inner-dev early stopping / fixed params.
  2. Select winner strictly on dev pooled `raw_skill` (with tie-breaking) and freeze `candidate_seal.json` (model config, fixed `num_boost_round = median(inner_best_iter)` across dev folds, preprocessor config, dataset/split hashes).
  3. Fit the frozen candidate AND all pre-registered reference comparators (`zero`, `mean`, `ridge`, `lgbm`) ONCE on eligible dev data (purged relative to `lockbox_start`), then evaluate ONCE on identical locked final IDs.
  4. Never re-select or tune after viewing lockbox metrics. Record exposure in `EXPOSURE_REGISTRY.jsonl`.

## 3. Pre-Registered P0 Experiments

| Exp ID | Namespace | Dataset / Config | Controlled Comparison | Seeds | Budget | Status |
|---|---|---|---|---|---|---|
| `E00` | `SYNTHETIC_LAB` | Hand scalar fixture + tiny ChronoShiftBench fixtures | Exact float64 metrics vs scalar oracle; split invariants; leakage negative controls (full-data median, full-data clip, future vocab, centered rolling, outer-val label perturbation, random split) | 42, 101 | <30s CPU | PLANNED |
| `E01_SMOKE` | `SYNTHETIC_LAB` | `configs/forecast-v2/synthetic_smoke.yaml` (`STATIONARY`, G=6, T=240, H={1,3,6,12}, delay=2) | `M0 zero`, `M1 mean`, `M2 ridge (alpha=1.0)`, `M3 lgbm (regularized)` — dev CV -> freeze -> one-time lockbox eval | data=101, model=42 | <=120s CPU | PLANNED |
| `E01_RESEARCH` | `SYNTHETIC_LAB` | `configs/forecast-v2/synthetic_research.yaml` (4 scenarios: `STATIONARY`, `ABRUPT_DRIFT`, `MISSING_OUTAGE`, `DELAYED_LABEL`; G=12, T=480, H={1,3,6,12}) | Same 4 models (`zero`, `mean`, `ridge`, `lgbm`) evaluated per scenario with matched splits, frozen policy selected on dev, one-time lockbox per scenario; plus `E02_SYNTH_DIAGNOSTIC` comparing leaky full-dev preprocessing vs strict fold-local preprocessing on dev folds only (clearly labeled `SYNTHETIC_DIAGNOSTIC`, never Kaggle) | data=101/201, model=42 | <=300s CPU | PLANNED |
| `E02_KAGGLE` | `KAGGLE_TRAIN_ONLY` | `configs/forecast-v2/kaggle_train.yaml` | Legacy full-dev prep vs strict fold-local on Kaggle TRAIN dev | 42 | — | `BLOCKED_DATA` |
| `E08_PUBLIC` | `PUBLIC_FORECAST` | `configs/forecast-v2/beijing_pm25.yaml` | Beijing PM2.5 naive/seasonal/Ridge/LGBM | 42 | — | `NOT_RUN (OFFLINE_OPT_IN)` |
| `E11_PERF` | `SYNTHETIC_LAB` | Synthetic Parquet inference workload: 50,000 rows x 86 float32 features + 200,000 rows x 86 float32 features | Same frozen LightGBM artifact: full-matrix materialization vs true PyArrow `ParquetFile.iter_batches` streaming (`batch_size` in `{4096, 16384, 65536}`), 3 fresh subprocess repeats each, measuring peak RSS (`psutil`), end-to-end wallclock, rows/sec, p50/p95 batch latency, and exact ID prediction parity (`atol=1e-6, rtol=1e-5`) | data=303, model=42 | <=300s CPU | PLANNED |
