# Benchmark Report — Hedge-Fund Time-Series Forecasting V2

- **Report Date:** 2026-12-06
- **Repository Revision:** Branch `research/temporal-ml-v2` (based on immutable V1 baseline commit `d3f3618ac1bfd25f8678ecf331e120df3c2fcc00`)
- **Evaluated Namespaces (Strictly Isolated):**
  - `SYNTHETIC_LAB` (`ChronoShiftBench`, `chronoshift-v1`, local CPU + Kaggle CPU + Tesla T4 GPU)
  - `PUBLIC_FORECAST` (UCI Beijing PM2.5 + UCI Electricity 2011–2014, Kaggle CPU, CC BY 4.0)
  - `KAGGLE_TRAIN_ONLY` (Owner-authorized `ts-forecasting` `train.parquet` ONLY — `RETROSPECTIVE_HISTORICALLY_EXPOSED`, zero `test.parquet` access, zero submissions, offline Kaggle CPU)
- **Hardware & Runtime:** Local Windows 10/11 CPU (i5-1135G7, 7.68 GiB RAM, Python 3.11.8) + 6 isolated Kaggle Linux runtimes (30 GB RAM CPU × 5 + NVIDIA Tesla T4 GPU × 1, `lightgbm 4.6.0`).

> **Explicit Non-Claims:** Every experimental score below was measured on deterministic synthetic data (`SYNTHETIC_LAB`) to validate temporal leakage isolation, model robustness under controlled shifts, and bounded-memory streaming inference. These results do **not** measure real financial market predictability, do **not** claim improvement over historical Kaggle Team TIU private leaderboard score (`0.1748`, rank 7/982), and are **not** investment or trading advice.

---

## 1. Pre-Registered P0 Experiment Matrix Status

| Exp ID | Namespace | Engine / Data Kind | Status | Artifact Digest (`sha256[:16]`) |
|---|---|---|---|---|
| `E00` | `SYNTHETIC_LAB` | `UNIT + LEAKAGE_REGRESSION + ORACLE` | `PASS` | 49 pytest tests passing (including `RT-07` Ridge weight invariance + all leaky controls caught) |
| `E01_SMOKE` | `SYNTHETIC_LAB` | `REAL_MODEL + RULE_BASELINE` | `PASS` | `be6b0f837215117a` (`smoke_final/metrics.json`) |
| `E01_RESEARCH` (4 scenarios) | `SYNTHETIC_LAB` | `REAL_MODEL + RULE_BASELINE` | `PASS` | `a8866c46345df932`, `7dd7a0f02b12f2b0`, `96423b70c093e589`, `3abb801802c73ff5` |
| `E02_SYNTH_DIAGNOSTIC` | `SYNTHETIC_LAB` | `LEGACY_DIAGNOSTIC (DEV ONLY)` | `PASS` | Measured across all 5 dev splits (no lockbox access) |
| `E02_KAGGLE` (`K1` + `K1C`) | `KAGGLE_TRAIN_ONLY` | `REAL_MODEL + LEGACY_DIAGNOSTIC (RETROSPECTIVE)` | `PASS` | `99357b1d2cade6f0` (`K1`), `72d6b4328b692b94` (`K1C` `RT-07` fix) |
| `E08_PUBLIC` (`K3` + `K1B`) | `PUBLIC_FORECAST` | `REAL_MODEL + RULE_BASELINE` | `PASS` | `25dfc5b87642afcd` (Beijing), `adb07e62afa18123` (Electricity) |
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

## 4. P1 & P2 Extended Research Results (`T08–T12` Executed Across 5 Isolated Kaggle Accounts)

Following completion of P0 (`T00–T07`) locally on CPU, P1 and P2 experiments were executed in parallel across 5 separate Kaggle accounts (excluding `account_vi`), strictly preserving namespace separation (`SYNTHETIC_LAB` vs `PUBLIC_FORECAST`, zero cross-namespace reuse, zero Kaggle `test` access).

| Task / Exp | Namespace | Kaggle Hardware & Kernel | Key Measured Result | Detailed Report & Artifact Digest |
|---|---|---|---|---|
| `T08` (`E03–E07, E09`) | `SYNTHETIC_LAB` | CPU 30 GB (`nguyenky2k6/forecast-v2-k2-chronoshift-t08-ablations`) | **8 scenarios × 3 seeds × 14 variants (336 lockbox evals):** Confirmed `RQ3` — `lgbm_recency_hl25` (`+0.139`) & `rolling_50` (`+0.121`) beat expanding `lgbm_median` (`+0.116`) on `GRADUAL_DRIFT`, but degrade `STATIONARY` (`+0.032 -> -0.059`) and `RECURRING` (`+0.024 -> -0.107`). Dropping metadata (`E05`) hurt 7/8 scenarios. | [ABLATION_REPORT.md](ABLATION_REPORT.md) (`b8bad1910fcc5464`) |
| `T09` (`E08`: Beijing PM2.5) | `PUBLIC_FORECAST` | CPU 30 GB (`namle90/forecast-v2-k3-public-beijing-pm25-t09`) | **All 12 stations, `410,604` lockbox rows (2016–2017, CC BY 4.0):** `catboost_mae` (`MAE=27.09`, `MASE=0.4620`) & `lgbm_mae` (`27.28`, `0.4653`) beat `xgboost` (`28.27`, best RMSE `48.22`), `naive_last_known` (`30.56`), `ridge` (`32.16`), and `naive_seasonal_24` (`57.61`). `40/40` oracle as-of checks passed. | [DATA_CARD_BEIJING.md](DATA_CARD_BEIJING.md) (`25dfc5b87642afcd`) |
| `T09` (`E08`: Electricity) | `PUBLIC_FORECAST` | CPU 30 GB (`khiemvn/forecast-v2-k1b-public-electricity-t09`) | **50 train-eligible clients, `1,310,350` lockbox rows (full year 2014, CC BY 4.0):** `xgboost_hist` (`MAE=10.36 kW`, `RMSE=23.79`, `MASE24=0.7925`, `MASE168=0.8846`) & `lgbm_mae` (`10.39 kW`, `MASE168=0.8874`) beat `catboost` (`11.18`), `naive_seasonal_168` (`11.29`), `ridge` (`13.51`), and `naive_last_known` (`13.57`). | [DATA_CARD_ELECTRICITY.md](DATA_CARD_ELECTRICITY.md) (`adb07e62afa18123`) |
| `T10` (`E11_1.45M` + PSI) | `SYNTHETIC_LAB` | CPU 30 GB (`trichh/forecast-v2-k4-t10-1p45m-and-t11-uncertainty` v2) | **`1,450,000` rows × `86` float32 features (3 fresh repeats, Linux `VmHWM`):** `streaming (batch=16384)` cuts Peak RSS from **`1,754.8 MB -> 389.8 MB` (-77.8% / 4.50×)** with **`0.0` max-abs error** (`21.09 s` vs `19.16 s`). `batch=65536`: `500.6 MB` (-71.5%). | [DRIFT_REPORT.md](DRIFT_REPORT.md) (`1f8931a1f274e83a`) |
| `T11` (`E10` / `RQ5`) | `SYNTHETIC_LAB` | CPU 30 GB (`trichh/forecast-v2-k4-t10-1p45m-and-t11-uncertainty` v2) | **90% Quantile / Split-Conformal / Delayed-Feedback ACI:** Static split-conformal restores stationary coverage (`83.8% -> 90.3%`) but collapses to `74.2%` (`IS=30.06`) on `ABRUPT_DRIFT`; delayed-feedback ACI (`gamma=0.03`) recovers to **`85.7%`** and cuts Winkler Interval Score **-23.6%** (`30.06 -> 22.96`). | [UNCERTAINTY_REPORT.md](UNCERTAINTY_REPORT.md) (`1f8931a1f274e83a`) |
| `T12` (`E12` T4 GPU) | `SYNTHETIC_LAB` | **NVIDIA Tesla T4** (`nguyenminhtric/forecast-v2-k5-t12-sequence-tcn-patchtst-gpu` v2) | **Honest Negative Result on Matched Valid-Window IDs (`L=48`, 2 seeds):** Regularized `LightGBM` (`+0.200` to `+0.202`) & `Ridge` (`+0.139` to `+0.205`) consistently outperform both `CausalDilatedTCN` (`+0.082` to `+0.171`, `54.5k` params) and `PatchTSTEncoder` (`-0.086` to `+0.050`, `79.7k` params; strictly negative block-bootstrap 95% CIs vs LGBM). | [SEQUENCE_MODEL_REPORT.md](SEQUENCE_MODEL_REPORT.md) (`9701530217cbe6b9`) |
| `E02_KAGGLE` (`K1` + `K1C`) | `KAGGLE_TRAIN_ONLY` (`RETROSPECTIVE_HISTORICALLY_EXPOSED`) | CPU 30 GB offline (`barakuga/forecast-v2-k1-kaggle-train-only-retrospective` & `k1c`) | **`5,337,414` rows × `86` features (`train.parquet` ONLY, zero `test` access):** Single-variable `E02` proved outer-val early stopping caused **81% (`+0.00476`)** of total `+0.00586` (+80.4% relative) legacy CV optimism vs `+0.00034` from full-dev prep/clip. Strict pooled `F0` LightGBM won dev (`+0.00729`, `rounds=31`) over all `E03–E07` ablations (`no_meta` collapsed to `-0.00095`, `horizon_specialists` `-0.00712`, `recency_hl50` `+0.00384`, `native_missing` `+0.00433`). On the `916,660`-row retrospective lockbox, `F0` achieved `raw_skill=+0.01533` (`clipped=0.12382`), beating `RT-07` weight-normalized `Ridge` (`+0.00013`) in `1,000 / 1,000` moving-block bootstrap replicates (`95% CI [+0.0050, +0.0256]`) despite `76.9%` unseen `sub_code` churn. | [KAGGLE_TRAIN_ONLY_REPORT.md](KAGGLE_TRAIN_ONLY_REPORT.md) (`99357b1d2cade6f0`, `72d6b4328b692b94`) |

![K1 E02 Leakage Decomposition & Dev Ablations](figures/k1_kaggle_e02_leakage_and_ablations.png)
![K1 Retrospective Lockbox Horizons & Category Churn](figures/k1_kaggle_lockbox_horizons_and_churn.png)

---

## 5. Residual Risks & Explicit Non-Claims

- **Retrospective Exposure Caveat (`KAGGLE_TRAIN_ONLY`):** All `K1`/`K1C` experiments ran strictly on owner-authorized `train.parquet` with `enable_internet: false`, zero `test.parquet` access, and zero submission generation. Because `train.parquet` was historically exposed during Team TIU's prior competition work, the `ts [3061, 3601]` lockbox is explicitly classified `RETROSPECTIVE_HISTORICALLY_EXPOSED` and is **not** comparable to Team TIU's private leaderboard score (`0.1748`).
- **No Domain Transfer or Financial Alpha Claim:** Public environmental/energy results (`Beijing PM2.5`, `UCI Electricity`), synthetic `ChronoShiftBench` results, and retrospective `train.parquet` diagnostics do not establish financial market alpha or trading advice.
- **Inference-Only Streaming:** Bounded Parquet streaming applies to inference; training remains in-memory on eligible fold partitions.

