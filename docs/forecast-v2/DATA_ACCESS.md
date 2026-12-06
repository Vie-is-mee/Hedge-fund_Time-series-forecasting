# Data Access, Rights & Namespace Isolation — Forecast V2

- **Updated UTC:** 2026-12-06T08:05:00Z
- **Namespace Isolation Rule:** `KAGGLE_TRAIN_ONLY`, `PUBLIC_FORECAST`, and `SYNTHETIC_LAB` are strictly disjoint namespaces executed on separate kernels/directories with zero cross-namespace reuse.

| Namespace | Dataset | Status | Label Availability Policy | Rights, Verification & Blocker Detail |
|---|---|---|---|---|
| `SYNTHETIC_LAB` | `ChronoShiftBench` (`chronoshift-v1`) | `PASS (EXECUTED)` | `known` (`target_time = origin + lead`, `label_available_at = target + delay`) | Self-authored deterministic NumPy/PyArrow generator (`T02–T08, T10–T12`). Zero external or Kaggle data. |
| `PUBLIC_FORECAST` | UCI Beijing Multi-Site Air Quality (Dataset 501) | `PASS (EXECUTED ON KAGGLE CPU)` | `known` (`Asia/Shanghai` hourly grid, zero-latency met + trailing PM2.5 lags) | CC BY 4.0 (Song Chen, 2017; DOI `10.24432/C5RK5G`). Explicit `--accept-license`, allowlisted UCI HTTPS, archive `sha256[:16] = b04da438b2f331ac`, raw data never committed to git. |
| `PUBLIC_FORECAST` | UCI ElectricityLoadDiagrams20112014 (Dataset 321) | `PASS (EXECUTED ON KAGGLE CPU)` | `known` (96 slots/day Portuguese local clock -> hourly mean kW) | CC BY 4.0 (Artur Trindade, 2015; DOI `10.24432/C58C86`). Allowlisted UCI HTTPS, 50 train-only eligible clients, raw data never committed to git. |
| `KAGGLE_TRAIN_ONLY` | `ts-forecasting` (`train.parquet` only, `sha256[:16] = ed0b22d32ea9d2ac`) | `PASS (RETROSPECTIVE TRAIN-ONLY ON OWNER ACCOUNT)` | `unknown` (`horizon` `1/3/10/25` are categories, NOT `ts_index` offsets; `row_local` only) | Executed offline (`enable_internet: false`, `is_private: true`) on owner-authorized competition account (`barakuga`, 2026-12-06) via `K1` (`99357b1d2cade6f0`) and `K1C` (`72d6b4328b692b94`). Strictly read `train.parquet` only (`5,337,414` rows); zero `test.parquet` access; zero submissions; zero external data; zero raw rows logged. Lockbox explicitly labeled `RETROSPECTIVE_HISTORICALLY_EXPOSED`. |
