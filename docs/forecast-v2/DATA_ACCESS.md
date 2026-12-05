# Data Access, Rights & Namespace Isolation — Forecast V2

- **Updated UTC:** 2026-12-05T18:45:00Z
- **Namespace Isolation Rule:** `KAGGLE_TRAIN_ONLY`, `PUBLIC_FORECAST`, and `SYNTHETIC_LAB` are strictly disjoint namespaces executed on separate kernels/directories with zero cross-namespace reuse.

| Namespace | Dataset | Status | Label Availability Policy | Rights, Verification & Blocker Detail |
|---|---|---|---|---|
| `SYNTHETIC_LAB` | `ChronoShiftBench` (`chronoshift-v1`) | `PASS (EXECUTED)` | `known` (`target_time = origin + lead`, `label_available_at = target + delay`) | Self-authored deterministic NumPy/PyArrow generator (`T02–T08, T10–T12`). Zero external or Kaggle data. |
| `PUBLIC_FORECAST` | UCI Beijing Multi-Site Air Quality (Dataset 501) | `PASS (EXECUTED ON KAGGLE CPU)` | `known` (`Asia/Shanghai` hourly grid, zero-latency met + trailing PM2.5 lags) | CC BY 4.0 (Song Chen, 2017; DOI `10.24432/C5RK5G`). Explicit `--accept-license`, allowlisted UCI HTTPS, archive `sha256[:16] = b04da438b2f331ac`, raw data never committed to git. |
| `PUBLIC_FORECAST` | UCI ElectricityLoadDiagrams20112014 (Dataset 321) | `PASS (EXECUTED ON KAGGLE CPU)` | `known` (96 slots/day Portuguese local clock -> hourly mean kW) | CC BY 4.0 (Artur Trindade, 2015; DOI `10.24432/C58C86`). Allowlisted UCI HTTPS, 50 train-only eligible clients, raw data never committed to git. |
| `KAGGLE_TRAIN_ONLY` | `ts-forecasting` (`train.parquet` only) | `BLOCKED_RIGHTS / BLOCKED_DATA` | `unknown` (`horizon` `1/3/10/25` are categories, NOT `ts_index` offsets; `row_local` only) | Local `HF_DATA_DIR` unset; non-`account_vi` Kaggle account (`account_khiem`) had not accepted competition rules (`403` mount refusal); `account_vi` strictly excluded per owner instruction. Never bypassed; zero `test.parquet` access; zero submissions generated. |
