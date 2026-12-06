# Model Card — Forecast V2 Baseline & Research Suite

- **Package:** `forecast_lab` v2.0.0 (isolated from immutable V1 historical competition solution)
- **Active Evaluated Namespace:** `SYNTHETIC_LAB` (`ChronoShiftBench`, `chronoshift-v1`)
- **Blocked / Conditional Namespaces:** `KAGGLE_TRAIN_ONLY` (`BLOCKED_DATA`), `PUBLIC_FORECAST` (`NOT_RUN`, opt-in offline default)
- **Hardware / Runtime:** CPU-only (`Intel Core i5-1135G7`, 4 physical cores, `threads <= 4`), Python 3.11.8, LightGBM 4.6.0, scikit-learn 1.6.1, PyArrow 26.0.1, NumPy 2.1.3.

## 1. Model Families Implemented

| ID | Adapter | Engine Kind | Feature Representation | Regularization & Selection Protocol | Serialization Format (Zero Pickle) |
|---|---|---|---|---|---|
| `M0` | `ZeroAdapter` (`zero`) | `RULE_BASELINE` | None (all $\hat{y} = 0$) | Sanity anchor (`raw_skill = 0`, `clipped_score = 0` when $D > 0$) | `zero_model.json` |
| `M1` | `WeightedMeanAdapter` (`mean`) | `RULE_BASELINE` | None ($\sum w_i y_i / \sum w_i$ fit on train only) | Strictly eligible training targets and weights | `mean_model.json` |
| `M2` | `WeightedRidgeAdapter` (`ridge`) | `REAL_MODEL` | Standardized numeric + sparse one-hot categoricals (train-only medians/scaler/vocab) | L2 regularization (`alpha=1.0`, `solver="lsqr"`, exact `sample_weight`) | `ridge_model.json` + `ridge_weights.npz` (float64) |
| `M3` | `LightGBMAdapter` (`lgbm`) | `REAL_MODEL` | Float32 numeric + explicit non-negative `MISSING=0` / `UNK=1` / known `>=2` categoricals | Regularized GBDT (`objective="regression"`, `metric="rmse"`, `deterministic=True`, `force_col_wise=True`), early stopping STRICTLY on inner chronological dev split, refit on eligible outer train with fixed rounds | Native `model.txt` + SHA-256 manifest |

## 2. Leakage & Safety Controls

- **Predictor Allowlist:** `id`, `y`, `y_target`, `sample_weight`, `weight`, `target_time`, `label_available_at`, `true_signal`, `regime_id`, `partition`, and `feature_target*` patterns are hard-blocked at config, schema, and preprocessor boundaries.
- **Fold-Local Preprocessing:** Imputation medians, scalers, categorical vocabularies, and separate `ClipPolicy` bounds (`P0.1/P99.9 + 10% buffer`) are fit strictly inside each fold's eligible training rows.
- **Candidate Freeze & One-Time Lockbox:** Model selection occurs strictly on dev pooled `raw_skill`. Once `candidate_seal.json` is written, `evaluate-final` verifies bundle, split, and dataset file SHA-256 digests and records irreversible exposure in `EXPOSURE_REGISTRY.jsonl`.
- **Artifact Integrity:** Every bundle file is hashed (SHA-256) and verified on load with path-traversal protection (`safe_resolve_under`). No arbitrary `pickle` deserialization is used.

## 3. Explicit Limitations & Non-Claims

1. **Not a trading or investment system:** No broker API, portfolio sizing, Sharpe ratio, or financial advice is implemented or implied.
2. **Not a Kaggle leaderboard improvement claim:** Historical Team TIU performance (7th / 982, private score 0.1748) belongs strictly to immutable V1 artifacts (`notebooks/hedge_fund_top7_walk_forward.ipynb`, `src/train_predict.py`). V2 synthetic results do not measure financial predictability.
3. **CPU-only measurement:** Local host lacks an NVIDIA GPU and Windows LightGBM wheel lacks CUDA support; GPU/T4 tracks are explicitly `BLOCKED_RESOURCE`.
4. **Inference-only streaming:** Streaming Parquet execution (`ParquetFile.iter_batches`) bounds inference RAM; model training remains in-memory on eligible fold slices.
