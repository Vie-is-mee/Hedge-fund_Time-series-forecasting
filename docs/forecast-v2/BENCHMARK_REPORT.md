# Benchmark Report — Hedge-Fund Time-Series Forecasting V2

- **Report Date:** 2026-12-05
- **Repository Revision:** Branch `research/temporal-ml-v2` (based on immutable V1 baseline commit `d3f3618ac1bfd25f8678ecf331e120df3c2fcc00`)
- **Active Evaluated Namespace:** `SYNTHETIC_LAB` (`ChronoShiftBench`, `chronoshift-v1`)
- **Blocked / Conditional Namespaces:**
  - `KAGGLE_TRAIN_ONLY`: `BLOCKED_DATA` (no local authorized `train.parquet`; zero test access; zero submissions generated)
  - `PUBLIC_FORECAST (beijing_pm25)`: `NOT_RUN (OPT_IN_OFFLINE_DEFAULT)` (adapter & rights gate verified offline via self-authored fixture)
  - `GPU / CUDA`: `BLOCKED_RESOURCE` (no NVIDIA GPU on host; Windows LightGBM 4.6.0 lacks `-DUSE_CUDA=1`)
- **Hardware & Runtime:** Intel Core i5-1135G7 (4 physical cores / 8 logical threads, capped at `threads <= 4`), 7.68 GiB total RAM, Windows 10/11, Python 3.11.8, `numpy==2.1.3`, `pyarrow==26.0.1`, `lightgbm==4.6.0`, `scikit-learn==1.6.1`, `psutil==7.2.2`.

> **Explicit Non-Claims:** Every experimental score below was measured on deterministic synthetic data (`SYNTHETIC_LAB`) to validate temporal leakage isolation, model robustness under controlled shifts, and bounded-memory streaming inference. These results do **not** measure real financial market predictability, do **not** claim improvement over historical Kaggle Team TIU private leaderboard score (`0.1748`, rank 7/982), and are **not** investment or trading advice.

---

## 1. Pre-Registered P0 Experiment Matrix Status

| Exp ID | Namespace | Engine / Data Kind | Status | Artifact Digest (`sha256[:16]`) |
|---|---|---|---|---|
| `E00` | `SYNTHETIC_LAB` | `UNIT + LEAKAGE_REGRESSION + ORACLE` | `PASS` | 44 pytest tests passing (all negative controls caught) |
| `E01_SMOKE` | `SYNTHETIC_LAB` | `REAL_MODEL + RULE_BASELINE` | `PASS` | `be6b0f837215117a` (`smoke_final/metrics.json`) |
| `E01_RESEARCH` (4 scenarios) | `SYNTHETIC_LAB` | `REAL_MODEL + RULE_BASELINE` | `PASS` | `a8866c46345df932`, `7dd7a0f02b12f2b0`, `96423b70c093e589`, `3abb801802c73ff5` |
| `E02_SYNTH_DIAGNOSTIC` | `SYNTHETIC_LAB` | `LEGACY_DIAGNOSTIC (DEV ONLY)` | `PASS` | Measured across all 5 dev splits (no lockbox access) |
| `E02_KAGGLE` | `KAGGLE_TRAIN_ONLY` | `NOT_RUN` | `BLOCKED_DATA` | No authorized local `train.parquet` |
| `E08_PUBLIC` | `PUBLIC_FORECAST` | `NOT_RUN` | `NOT_RUN` | Offline default; adapter tested with self-authored fixture |
| `E11_PERF_50K` | `SYNTHETIC_LAB` | `SYNTHETIC_SCALE (14 num + 3 cat)` | `PASS` | `4495e04bd18048ba` (`smoke_perf/performance.json`) |
| `E11_PERF_100K_86F` | `SYNTHETIC_LAB` | `SYNTHETIC_SCALE (86 num + 3 cat)` | `PASS` | `e95e93a22ccbce21` (`perf_100k/performance.json`) |
| `E11_STRESS_200K_86F` | `SYNTHETIC_LAB` | `SYNTHETIC_SCALE (86 num + 3 cat)` | `PARTIAL (FULL OOM, STREAM PASS)` | `eeb38b31dd40c0bd` (`perf_200k_streaming_only.json`) |

---

## 2. E01_SMOKE & E01_RESEARCH: Dev-Only Selection -> One-Time Locked Final Evaluation

All models were trained and evaluated on identical ordered eligible IDs per split, with fold-local preprocessing (`FoldPreprocessor`), train-only target clipping (`ClipPolicy`), inner-dev early stopping for LightGBM, and strict causal label availability purging (`label_available_at <= fit_cutoff < val_start`). Primary metric: pooled `raw_skill = 1 - SSE / D` (NOT R²; denominator $D = \sum w_i y_i^2$ is zero-centered).

### 2.1 Summary Across All 5 Synthetic Datasets (13,653 Locked Final Instances Total)

| Scenario (`seed`) | Lockbox Rows | Dev-Purged / Fin-Purged | Dev-Selected Candidate | Model | Dev Pooled `raw_skill` | Lockbox `raw_skill` | Lockbox Clipped Score | Lockbox Weighted RMSE | Lockbox Denom $D$ |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| `E01_SMOKE` (`101`, G=6, T=240) | 756 | 306 / 102 | **`zero`** | `zero` | `+0.00000` | `+0.00000` | `0.00000` | `1.29357` | 1,862.8 |
| | | | | `mean` | `-0.19727` | `-0.19836` | `0.00000` | `1.41607` | 1,862.8 |
| | | | | `ridge` | `-0.14142` | `-0.18404` | `0.00000` | `1.40759` | 1,862.8 |
| | | | | `lgbm` | `-0.37540` | `-0.34591` | `0.00000` | `1.50072` | 1,862.8 |
| `STATIONARY` (`201`, G=12, T=480) | 3,240 | 1,080 / 360 | **`lgbm`** | `zero` | `+0.00000` | `+0.00000` | `0.00000` | `1.80572` | 15,753.7 |
| | | | | `mean` | `-0.03152` | `-0.09698` | `0.00000` | `1.89125` | 15,753.7 |
| | | | | `ridge` | `+0.08353` | `+0.03176` | `0.17821` | `1.77682` | 15,753.7 |
| | | | | `lgbm` | **`+0.09360`** | `+0.03010` | `0.17348` | `1.77834` | 15,753.7 |
| `ABRUPT_DRIFT` (`202`, G=12, T=480) | 3,240 | 1,080 / 360 | **`lgbm`** | `zero` | `+0.00000` | `+0.00000` | `0.00000` | `4.09610` | 80,934.1 |
| | | | | `mean` | `+0.09073` | `+0.10561` | `0.32498` | `3.87378` | 80,934.1 |
| | | | | `ridge` | `+0.14790` | `+0.19222` | `0.43843` | `3.68145` | 80,934.1 |
| | | | | `lgbm` | **`+0.17915`** | **`+0.21259`** | `0.46107` | `3.63473` | 80,934.1 |
| `MISSING_OUTAGE` (`203`, G=12, T=480) | 3,177 | 1,061 / 357 | **`ridge`** | `zero` | `+0.00000` | `+0.00000` | `0.00000` | `3.11382` | 45,957.6 |
| | | | | `mean` | `-0.00280` | `-0.02590` | `0.00000` | `3.15389` | 45,957.6 |
| | | | | `ridge` | **`+0.12663`** | `+0.21079` | `0.45911` | `2.76625` | 45,957.6 |
| | | | | `lgbm` | `+0.11920` | `+0.28796` | `0.53661` | `2.62753` | 45,957.6 |
| `DELAYED_LABEL` (`204`, G=12, T=480, delay=5) | 3,240 | 1,512 / 504 | **`ridge`** | `zero` | `+0.00000` | `+0.00000` | `0.00000` | `2.66137` | 34,257.8 |
| | | | | `mean` | `-0.00976` | `+0.04609` | `0.21467` | `2.59932` | 34,257.8 |
| | | | | `ridge` | **`+0.19572`** | `+0.21928` | `0.46827` | `2.35154` | 34,257.8 |
| | | | | `lgbm` | `+0.19455` | `+0.27731` | `0.52660` | `2.26247` | 34,257.8 |

### 2.2 Per-Horizon Lockbox Skill (Selected Dev Candidate per Scenario)

| Scenario (Selected) | `h1` `raw_skill` ($n$) | `h3` `raw_skill` ($n$) | `h6` `raw_skill` ($n$) | `h12` `raw_skill` ($n$) | Support |
|---|---:|---:|---:|---:|---|
| `STATIONARY` (`lgbm`) | `+0.48603` (864) | `+0.05346` (840) | `-0.13763` (804) | `-0.10067` (732) | All `OK` |
| `ABRUPT_DRIFT` (`lgbm`) | `+0.52056` (864) | `+0.27823` (840) | `+0.12933` (804) | `+0.09171` (732) | All `OK` |
| `MISSING_OUTAGE` (`ridge`) | `+0.52571` (841) | `+0.38087` (825) | `+0.16824` (792) | `-0.22380` (719) | All `OK` |
| `DELAYED_LABEL` (`ridge`) | `+0.53978` (864) | `+0.34873` (840) | `+0.12270` (804) | `+0.04498` (732) | All `OK` |

### 2.3 Key Research Findings (RQ1 & RQ2)

1. **RQ1 — Methodological Optimism of Legacy Global Preprocessing + Outer-Val Early Stopping (`E02_SYNTH_DIAGNOSTIC`, DEV ONLY):**
   Comparing legacy full-dev median/vocab/clipping + outer-validation early stopping against strict fold-local V2 preprocessing + inner-dev early stopping on **identical dev folds** consistently showed positive optimism bias in the legacy protocol across every tested dataset:

   | Dataset (DEV ONLY, No Lockbox) | Legacy Diagnostic Dev `raw_skill` | Strict Fold-Local Dev `raw_skill` | Strict minus Legacy Delta |
   |---|---:|---:|---:|
   | `E01_SMOKE` (T=240) | `-0.02059` | `-0.37540` | `-0.35481` |
   | `STATIONARY` (T=480) | `+0.11933` | `+0.09360` | `-0.02573` |
   | `ABRUPT_DRIFT` (T=480) | `+0.20624` | `+0.17915` | `-0.02709` |
   | `MISSING_OUTAGE` (T=480) | `+0.15563` | `+0.11920` | `-0.03643` |
   | `DELAYED_LABEL` (T=480) | `+0.23091` | `+0.19455` | `-0.03636` |

   *Interpretation:* On these controlled synthetic series, computing statistics over the full dev block and early-stopping directly on outer validation inflated dev `raw_skill` by `+0.026` to `+0.036` on the 480-tick scenarios (and `+0.355` on tiny 240-tick smoke). This measures internal CV bias on `SYNTHETIC_LAB`; it is NOT proof of hidden-test leakage in V1.

2. **RQ2 — Honest Negative & Imperfect Selection Outcomes:**
   - On tiny `E01_SMOKE`, short series length + common-factor drift caused all learned models to exhibit negative `raw_skill`; logging unclipped `raw_skill` exposed this immediately (whereas `clipped_score` flattened all four to `0.00000`), and the dev selector correctly chose `zero`, which outperformed `mean`/`ridge`/`lgbm` on the lockbox.
   - On `MISSING_OUTAGE` and `DELAYED_LABEL`, dev selection narrowly favored `ridge` over `lgbm` (`+0.1266` vs `+0.1192` and `+0.1957` vs `+0.1946`), whereas on the lockbox pre-registered comparator `lgbm` achieved higher `raw_skill` (`+0.2880` and `+0.2773`). Per strict lockbox discipline, the dev selection was NOT retroactively changed after inspecting lockbox results.
   - Across all 4 research scenarios, `h1` exhibits strong predictability (`raw_skill` `+0.486` to `+0.540`), decaying monotonically with forecast horizon toward `h12` as AR(1) persistence dissipates.

![Walk-Forward Timeline](figures/research_abrupt_walk_forward_timeline.png)
![Abrupt Drift Model Comparison](figures/research_abrupt_model_comparison.png)
![Abrupt Drift Horizon Skill](figures/research_abrupt_horizon_errors.png)

---

## 3. E11_PERF: Full-Matrix vs True Streaming Parquet Inference (RQ4)

Measured using fresh isolated Python subprocesses (3 repeats per configuration), identical frozen 100-tree LightGBM bundle (`86` float32 numeric features + `3` categoricals = `89` model features), identical Parquet input, `threads=4`, and Windows kernel high-water mark (`peak_wset`) + 20ms `psutil` RSS polling.

### 3.1 Matched 100,000-Row × 86-Feature Workload (`perf_100k/performance.json`, `e95e93a22ccbce21`)

| Mode | Repeats | Peak RSS Median (MB) | Peak RSS Range (MB) | Elapsed Median (s) | Throughput (rows/s) | Max Abs Error vs Full |
|---|---:|---:|---|---:|---:|---:|
| `full_matrix` (whole-table load + dense `X`) | 3 | `328.16` | `[326.42, 329.87]` | `2.0156` | `49,612.5` | reference |
| `streaming (batch_4096)` | 3 | **`252.75`** (-23.0% / -75.4 MB) | `[249.79, 253.95]` | `2.9063` | `34,408.3` | **`0.0`** |
| `streaming (batch_16384)` | 3 | **`284.54`** (-13.3% / -43.6 MB) | `[283.46, 285.27]` | **`1.0041`** (2.01×) | **`99,590.0`** | **`0.0`** |
| `streaming (batch_65536)` | 3 | `333.87` (+1.7% tradeoff) | `[333.16, 341.43]` | `1.1636` | `85,939.9` | **`0.0`** |

### 3.2 Additional Matched 50,000-Row Smoke Workload (`smoke_perf/performance.json`, `4495e04bd18048ba`)

| Mode | Repeats | Peak RSS Median (MB) | Elapsed Median (s) | Throughput (rows/s) | Max Abs Error |
|---|---:|---:|---:|---:|---:|
| `full_matrix` (14 num + 3 cat) | 3 | `210.39` | `0.3393` | `147,376.8` | reference |
| `streaming (batch_4096)` | 3 | `183.17` | `0.3502` | `142,780.6` | `0.0` |
| `streaming (batch_16384)` | 3 | `193.98` | `0.2458` | `203,420.0` | `0.0` |

### 3.3 Operational Memory Boundary Observation (200,000 Rows × 86 Features on 8 GB Host)

- **`full_matrix` (200,000 rows × 86 float32 features):** Failed with Python `MemoryError` during whole-table materialization + in-memory `set(ids)` uniqueness check on this 8 GB RAM host (~821 MiB free RAM).
- **`streaming (batch_16384)` (200,000 rows × 86 float32 features, `eeb38b31dd40c0bd`):** Completed cleanly in **`4.2379 s`** (`47,193.1 rows/s`) with **`339.27 MB` Peak RSS** (only +54.7 MB above 100k despite 2× the rows) using bounded Arrow `iter_batches` + on-disk SQLite (`cache_size=-4000`) uniqueness checking.
- *Honest caveats:* OS disk page cache is warm after repeat 0; RSS includes Python + NumPy + PyArrow + LightGBM base interpreter footprint (~180 MB); streaming bounds **inference** memory only, not training memory; oversized batch `65536` on a 100k file removes the RSS benefit (+5.7 MB over full-matrix), illustrating the concrete batch-size vs RSS tradeoff.

![Streaming RSS & Throughput](figures/research_abrupt_streaming_rss_throughput.png)

---

## 4. Residual Risks & Next Priorities (P1/P2 — Not Started)

- **Blocked Real-Data Tracks:** Supplying authorized `train.parquet` via `HF_DATA_DIR` unlocks retrospective `KAGGLE_TRAIN_ONLY` dev diagnostics (`E02_KAGGLE`); opting into `--accept-license` unlocks live UCI Beijing PM2.5 multi-site benchmarking (`T09`).
- **P1 Deferred Scope (`T08`–`T10`):** Native missing vs median ablation, recency-weighted / rolling windows under drift, horizon-specialized models, CatBoost/XGBoost comparisons, grouped block-bootstrap CIs, and 1.45M-row profiling on a higher-RAM host.
- **P2 Deferred Scope (`T11`–`T13`):** Chronological quantile calibration / adaptive intervals and genuine sequence neural baseline (TCN/PatchTST) strictly on known-time datasets.
