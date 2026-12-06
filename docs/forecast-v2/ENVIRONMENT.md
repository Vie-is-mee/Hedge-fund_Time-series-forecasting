# Environment Probe — Forecast V2 (T01)

- **Captured UTC:** 2026-12-05T16:45:00Z
- **OS:** Windows 10/11 (`Windows-10-10.0.26300-SP0`, PowerShell 5.1)
- **CPU:** 11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz — 4 physical cores, 8 logical processors
- **Memory:** 7,859.3 MiB total physical RAM (`8,241,061,888` bytes); ~821 MiB available at probe time
- **Disk free:** `C:\` 4.86 GB, `I:\` 16.04 GB, `J:\` 8.05 GB
- **NVIDIA GPU:** None (`nvidia-smi` not found)

## Selected Python Runtime

- **Interpreter:** `I:\Python\python.exe` — Python `3.11.8` (`MSC v.1937 64 bit (AMD64)`)
- **Pinned verified packages (already installed, zero global upgrades performed):**
  - `numpy==2.1.3`
  - `pyarrow==26.0.1`
  - `lightgbm==4.6.0`
  - `scikit-learn==1.6.1`
  - `scipy==1.15.3`
  - `psutil==7.2.2`
  - `pytest==9.2.0`
  - `PyYAML==6.0.4`
  - `pandas==3.0.6`
  - `matplotlib==3.10.3`
  - Optional P1/P2 already present: `catboost==1.2.10`, `xgboost==3.2.0`, `torch==2.7.1+cpu`
  - Not installed: `polars` (see `DECISIONS.md` D01: V2 core uses `pyarrow` + `numpy` directly, supporting native `ParquetFile.iter_batches` streaming without modifying global Python packages)

## Live LightGBM Device Probe (200 rows x 6 float32 features, 10 rounds)

| Requested Backend | Probe Result | Elapsed (ms) | Diagnostic Detail |
|---|---|---|---|
| `cpu` | `PASS` | `28.7` | `deterministic=True`, `force_col_wise=True`, `num_threads=4`, finite predictions verified |
| `cuda` | `FAIL` | — | `LightGBMError: CUDA Tree Learner was not enabled in this build. Please recompile with CMake option -DUSE_CUDA=1` |
| `gpu` (OpenCL) | `PASS (NOT_RECOMMENDED)` | `10,496.1` | Runs on Intel integrated OpenCL device; ~366x slower on small probe due to kernel build overhead |

## Resource Budgets Enforced for Local CPU Execution

- **Default device:** `cpu` (CUDA/T4 GPU tracks marked `BLOCKED_RESOURCE`)
- **CPU thread cap:** `<= 4` (matches physical core count; avoids hyperthread oversubscription)
- **Concurrent heavy jobs:** `1`
- **P0 smoke budget:** `<= 600s`, `<= 100,000` rows, soft RSS monitoring target `<= 1,536 MB`
- **P0 streaming inference benchmark (`E11`):** sized to fit safely inside 8 GB host RAM (50,000 rows x 86 features primary + 200,000 rows x 86 features stress workload; 1.45M-row workload deferred to P1 `T10` or higher-RAM host)
