# Architecture & Specification Decisions — Forecast V2

Every deviation from or refinement of `FORECAST_V2_TECHNICAL_SPEC.md` is grounded in actual workspace inspection and recorded here.

## D01 — PyArrow + NumPy Core Engine (No Forced Global Polars Install)
- **Date:** 2026-12-05
- **Context:** Spec §3.1 lists `polars` alongside `pyarrow`/`numpy` in `core`, while §14 explicitly allows PyArrow `ParquetFile.iter_batches` and §3.1 states "no forced global upgrades."
- **Evidence:** Local `I:\Python\python.exe` (Python 3.11.8) already provides `numpy 2.1.3`, `pyarrow 26.0.1`, `lightgbm 4.6.0`, `scikit-learn 1.6.1`, `scipy 1.15.3`, `psutil 7.2.2`, `pytest 9.2.0`, `PyYAML 6.0.4`, `pandas 3.0.6`, `matplotlib 3.10.3`, `catboost 1.2.10`, `xgboost 3.2.0`, `torch 2.7.1+cpu`; only `polars` is absent.
- **Decision:** Implement `forecast_lab` on `pyarrow` + `numpy` + `scikit-learn` + `lightgbm` + `psutil` + `PyYAML`, using `pyarrow.parquet.ParquetFile.iter_batches` and `ParquetWriter` for true bounded-memory Parquet streaming. Keep legacy `requirements.txt` untouched and ship `pyproject.toml` + `requirements-v2.txt` with verified pins.

## D02 — Local Repository Clone & Isolated Branch
- **Date:** 2026-12-05
- **Context:** Only the extracted `Hedge_Fund_Forecast_V2_Agent_Pack` directory existed locally under `J:\vi\AI_Competition\Kaggle\Hedge Fund_Time series forecasting\`.
- **Decision:** Cloned `https://github.com/Vie-is-mee/Hedge-fund_Time-series-forecasting.git` into `J:\vi\AI_Competition\Kaggle\Hedge Fund_Time series forecasting\Hedge-fund_Time-series-forecasting`, verified `HEAD == d3f3618ac1bfd25f8678ecf331e120df3c2fcc00`, created local branch `research/temporal-ml-v2`, and copied the 4 agent pack documents into `docs/forecast-v2/`. No push/merge/tag to remote.

## D03 — Hardware Constraints & CPU-First Sizing
- **Date:** 2026-12-05
- **Evidence:** Host is Intel i5-1135G7 (4C/8T), 7.68 GiB total RAM (~821 MiB free at probe time), no NVIDIA GPU (`nvidia-smi` absent), `lightgbm 4.6.0` lacks CUDA build (`-DUSE_CUDA=1`), and OpenCL `gpu` takes 10.5s vs 28.7ms on `cpu` for a 200-row probe.
- **Decision:** Enforce `device: cpu`, `threads <= 4`, `max_heavy_jobs = 1`. Size P0 `synthetic_research` to 4 ChronoShiftBench scenarios (`G=12, T=480, H=4` -> ~22k rows/scenario, ~88k rows total) and `E11` streaming inference benchmark to 50,000 rows x 86 features (primary) + 200,000 rows x 86 features (stress), safely exercising real peak RSS differences without exhausting 8 GB RAM. Mark GPU/CUDA tracks `BLOCKED_RESOURCE`.

## D04 — Strict Namespace Blockers & Offline-First Public Adapter
- **Date:** 2026-12-05
- **Evidence:** No authorized Kaggle `train.parquet` found locally (`HF_DATA_DIR` unset). Spec §4.2/§15 mandates offline registry by default with explicit opt-in `--accept-license` for public downloads.
- **Decision:** Mark `KAGGLE_TRAIN_ONLY` as `BLOCKED_DATA` (zero test access, zero submissions). Implement full `beijing_pm25` adapter, rights manifest, and zip-safe allowlisted `fetch-public` command tested offline via a self-authored Beijing-format fixture; keep live UCI download `NOT_RUN` unless explicitly opted in.

## D05 — Genuine As-Of Engineered Features & Bounded On-Disk Streaming ID Verification
- **Date:** 2026-12-05
- **Context:** Spec §6.3 requires as-of lag/rolling features with `feature_max_source_time <= origin_time` and centered-rolling negative controls; Spec §14 warns against holding millions of IDs in an in-memory Python `set` during streaming verification.
- **Decision:**
  1. In `public_asof` mode (used by `SYNTHETIC_LAB` and `PUBLIC_FORECAST`), compute deterministic trailing as-of features (`obs_v_lag_1`, `obs_v_lag_3`, `obs_v_lag_6`, `obs_v_roll_mean_6`, `obs_v_roll_std_6`) strictly from raw observations with `obs_available_at <= origin_time`, alongside contemporaneous covariates `x0..x{F-1}` (observed at `t` with `obs_available_at <= origin_time`), and verify `feature_max_source_time <= origin_time` via an independent scalar oracle.
  2. In `KAGGLE_TRAIN_ONLY` (`row_local` mode), prohibit any target-lag or rolling-target features and assert `lead_steps is None`.
  3. In streaming Parquet inference, validate global ID uniqueness using a temporary on-disk SQLite database (`PRIMARY KEY`) instead of an in-memory Python set, ensuring truly bounded RAM.

## D06 — Legacy Tracked `.pyc` Preservation Choice
- **Date:** 2026-12-05
- **Context:** `src/__pycache__/train_predict.cpython-313.pyc` is tracked in baseline `HEAD`.
- **Decision:** Preserve all files under `src/`, `notebooks/`, `docs/technical_notes.md`, and `requirements.txt` completely untouched on `research/temporal-ml-v2` so `git diff main -- src/ notebooks/ docs/technical_notes.md requirements.txt` is strictly empty. Add `__pycache__/` and `*.pyc` to `.gitignore` so no new bytecode files can ever be tracked.

## D07 — Low-RAM Windows Systems Hardening & Matched E11 Scale
- **Date:** 2026-12-05
- **Evidence:** On the 7.68 GiB Windows host (~821 MiB free physical RAM / tight pagefile):
  1. Calling `psutil.Process.children(recursive=True)` every 20 ms threw `OSError: [WinError 1455] The paging file is too small`.
  2. Eager top-level imports (`lightgbm`, `sklearn`, `scipy`, `matplotlib`) in `cli.py` + parent process caused DLL commit exhaustion when spawning subprocesses.
  3. Full-matrix materialization (`pq.read_table` + `set(ids)`) hit a genuine Python `MemoryError` at 200,000 rows × 86 float32 features, whereas streaming (`batch_16384`) succeeded at `339.27 MB` Peak RSS.
- **Decision:**
  1. Switched `cli.py`, `preprocessor.py`, `adapters.py`, and `streaming.py` to lazy heavy imports so lightweight CLI commands and LightGBM streaming workers never load `sklearn`/`matplotlib`.
  2. Measured subprocess Peak RSS using OS high-water mark (`peak_wset` on Windows / `ru_maxrss` on Linux) combined with direct single-process `psutil` polling (no `_ppid_map` snapshot).
  3. Hardened SQLite streaming ID uniqueness check with `PRAGMA journal_mode = OFF`, `PRAGMA cache_size = -4000` (4 MB cap), and per-batch `commit()`.
  4. Sized matched `E11` comparison to 100,000 rows × 86 features (both full-matrix and streaming succeed across 3 fresh repeats) plus 50,000 rows smoke, and logged the 200,000-row full-matrix `MemoryError` vs streaming pass honestly as an operational boundary observation.

## D08 — Cold-Eyed Red-Team Audit Hardening (RT-01 through RT-04)
- **Date:** 2026-12-05
- **Findings fixed before G3 completion:**
  - `RT-01`: Added `dataset_manifest.json` + underlying `forecast_inputs.parquet` / `labels.parquet` SHA-256 verification inside `evaluate_final_once` so post-freeze dataset tampering fails closed.
  - `RT-02`: Capped SQLite page cache and committed per batch in `predict_streaming_parquet`.
  - `RT-03`: Guarded `_extract_cat_strings` against float `NaN` becoming literal string `"nan"` instead of `MISSING_CODE = 0`; used `NO_SOURCE_TIME_SENTINEL = int64.min` in `asof.py` so negative pre-epoch integer ticks never collide with `-1`.
  - `RT-04`: Added explicit lockbox ID disjointness assertion inside `run_legacy_diagnostic_dev_only` and allowlist re-validation inside `FoldPreprocessorArtifact.from_dict`.

## D09 — Parallel 5-Account Kaggle P1/P2 Execution & RT-06 Linux `VmHWM` Fix
- **Date:** 2026-12-05
- **Context:** Owner authorized running parallel CPU/GPU experiments across available Kaggle accounts in `J:\.kaggle` strictly excluding `account_vi`.
- **Evidence & Operational Findings:**
  1. `account_khiem` had not accepted `ts-forecasting` competition rules (Kaggle rejected mounting `competition_sources: ["ts-forecasting"]`); kept `KAGGLE_TRAIN_ONLY` honestly `BLOCKED_RIGHTS` without bypassing rules, and assigned `account_khiem`'s free 30 GB CPU slot to UCI `ElectricityLoadDiagrams20112014` (`D-P2`, CC BY 4.0).
  2. `K3` v1 (`beijing_pm25`) exposed a nested-zip bug in `public_beijing.py` (outer UCI archive contained metadata CSVs alongside inner `PRSA2017_Data_*.zip`, causing `if not csv_files:` to skip inner extraction). Fixed `public_beijing.py` to always safely extract nested `.zip` files and filter `PRSA_Data_*.csv` excluding `__MACOSX/`.
  3. `K5` v1 (`account_triet_2`, T4 GPU) stayed `QUEUED` past 10 minutes; per `kaggle-queued-recovery` policy, re-pushed `v2` which immediately entered `RUNNING` and completed in `216.4 s` on `Tesla T4`.
  4. **`RT-06` (Critical Linux RSS Measurement Bug Fixed):** On `K4` v1 (`1.45M` rows × 86f), `stream_batch_16384` measured `391.6 MB` on repeat 0, then `1,364.8 MB` on repeats 1–2 because parent `verify_prediction_parity_by_id` raised parent `mm->hiwater_rss`, which Linux `fork()` inherits into child `ru_maxrss` even across `execve()`. Patched `forecast_lab/inference/streaming.py` to read Linux `/proc/<pid>/status` **`VmHWM`** (reset cleanly on `execve`) and defer parity verification until after all timed RSS repeats, then re-ran `K4` v2 to confirm clean 3-repeat `VmHWM` `[389.8, 392.8, 386.4] MB` (-77.8% vs `full_matrix`'s `1,754.8 MB`).

## D10 — Owner-Authorized `KAGGLE_TRAIN_ONLY` Execution (`K1` & `K1C`) and `RT-07` Weight-Scale Fix
- **Date:** 2026-12-06
- **Context:** Owner explicitly authorized using their competition account (`account_vi` / `barakuga`) solely to complete the remaining conditional `KAGGLE_TRAIN_ONLY` retrospective track on `train.parquet` (`enable_internet: false`, `is_private: true`, zero `test.parquet` access, zero submission output).
- **Evidence & Cold-Eyed Audit Fixes:**
  1. **Pre-flight dynamic schema discovery:** Caught and fixed hardcoded `feature_0..feature_85` in `k1_kaggle_train_only.py` prior to launch; real `train.parquet` (`5,337,414` rows, `sha256[:16] = ed0b22d32ea9d2ac`) names its 86 columns `feature_a..feature_ch`. Used dynamic `[c for c in schema if c.startswith("feature_")]` guarded by `assert_predictor_allowlist_safe` plus compact dictionary-backed train-only LUTs (bit-for-bit verified against brute-force string encoding, keeping peak RAM at `7.9 GB` on 5.34M rows).
  2. **`RT-07` (HIGH — Weight-Scale Invariance Bug Caught & Fixed):** Cold-eyed inspection of `K1` logs revealed `mean(weight) = 1.64 × 10⁷` (`max = 1.39 × 10¹³`), causing unnormalized `sklearn.linear_model.Ridge(alpha ∈ {1, 10, 100})` to collapse into unregularized OLS (identical `-0.00589358` across all 3 alphas). Patched `WeightedRidgeAdapter` in `forecast_lab/models/adapters.py` to normalize training `sample_weight` to mean `1.0` by default, added `test_rt07_ridge_sample_weight_scale_invariance` (49/49 pytest pass), and executed companion audit kernel `K1C` (`72d6b4328b692b94`) proving strict pooled `F0` LightGBM (`+0.01533`) still beats properly regularized `Ridge` (`+0.00013`) in `1,000 / 1,000` temporal bootstrap blocks (`95% CI [+0.0050, +0.0256]`) while bit-for-bit reproducing `F0` lockbox metrics (`0.01533227803644055`).
  3. **LightGBM Weight-Scale Coupling & `sub_code` Churn Documented:** `K1C` further proved that naively normalizing training weights to mean `1.0` in LightGBM without co-scaling `min_gain_to_split=0.01` and `lambda_l1=1.0` to $y^2 \sim 5 \times 10^{-6}$ freezes training at 1 tree (`best_iterations = [1, 1, 1]`), and proved `sub_code` (`180` total) drives 100% of late category churn (`71.8%–76.9%` unseen rows per forward split vs `0%` for `code` and `sub_category` after Fold 1).
