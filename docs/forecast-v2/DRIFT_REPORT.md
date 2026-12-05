# Full-Scale Streaming Inference (1.45M Rows) & Drift Diagnostics Report (`T10`)

- **Executed UTC:** 2026-12-05 (Kaggle Linux x86_64, 4 CPU cores, 30 GB RAM; `trichh/forecast-v2-k4-t10-1p45m-and-t11-uncertainty` v2)
- **Namespace:** `SYNTHETIC_LAB` (`SYNTHETIC_SCALE_INFERENCE_WORKLOAD`; zero Kaggle data)
- **Artifact Digest:** `k4_t10_t11_results.json` (`sha256[:16] = 1f8931a1f274e83a`, wallclock `334.0 s`)

## 1. Full-Scale `E11` Streaming vs Full-Matrix Benchmark (`1,450,000` Rows × `86` Float32 Features)

Matches the exact dimensionality and row scale of the historical competition test matrix (`~1.447M` rows × `86` numeric + `3` categorical features; `696.5 MB` compressed Parquet on disk), using an identical frozen 100-tree LightGBM bundle, `threads=4`, 3 fresh isolated subprocess repeats per configuration, and exact Linux kernel `/proc/<pid>/status` **`VmHWM`** (reset cleanly on `execve`, fixing the Linux `fork()` `ru_maxrss` inheritance bug caught during `RT-06` audit!).

| Mode (`1,450,000` rows × 86f, 3 repeats) | Median Peak RSS — `VmHWM` (MB) | Per-Repeat `VmHWM` (MB) | Peak RSS Reduction vs Full | Median Elapsed (s) | Median Throughput (rows/s) | p50 / p95 Batch Latency (ms) | Max Abs ID Parity Error |
|---|---:|---|---:|---:|---:|---|---:|
| `full_matrix` (whole-table load + dense `X`) | **`1,754.8`** | `[1753.4, 1754.8, 1756.0]` | reference | `19.16` | `75,668` | — | reference |
| `streaming (batch_16384)` | **`389.8`** | `[389.8, 392.8, 386.4]` | **`-77.8%` (4.50× lower)** | `21.09` (+10.1%) | `68,741` | `227.4 / 239.1` | **`0.0`** |
| `streaming (batch_65536)` | **`500.6`** | `[500.6, 521.9, 499.3]` | **`-71.5%` (3.51× lower)** | `20.62` (+7.6%) | `70,323` | `894.6 / 969.1` | **`0.0`** |
| `streaming (batch_200000)` | **`727.4`** | `[727.4, 723.0, 727.4]` | **`-58.5%` (2.41× lower)** | `21.20` (+10.6%) | `68,392` | `2,818.3 / 2,905.0` | **`0.0`** |

- **Honest Engineering Trade-off:** Streaming Parquet via `ParquetFile.iter_batches` + incremental `ParquetWriter` + bounded on-disk SQLite (`cache_size=-4000`, `journal_mode=OFF`) slashes Peak RSS by **77.8% (`1,754.8 MB -> 389.8 MB`)** with exact bitwise parity (`0.0` error over all 1.45M IDs) at a modest ~7.6%–10.6% end-to-end wallclock I/O trade-off. This streams **inference** only (not training); OS disk page cache is warm after repeat 0.
- **Systems Bug Caught During Audit (`RT-06`):** On our first Linux Kaggle run (`v1`), calling `verify_prediction_parity_by_id` inside the parent between repeats bumped parent `mm->hiwater_rss` to `1,364.8 MB`, which Linux `fork()` inherited into child `ru_maxrss` even across `execve()`. Switching to `/proc/<pid>/status` `VmHWM` and moving parity verification after all timed repeats eliminated the measurement artifact completely (`[389.8, 392.8, 386.4]` across all 3 repeats).

![1.45M Streaming VmHWM RSS and Throughput](figures/p1_e11_1p45m_vmhwm_rss.png)

## 2. Feature PSI Drift Diagnostics (Train-Defined Quantile Bins, `n_bins=10`, `eps=1e-6`)

| Scenario (`train` vs `lockbox`, `G=12, T=600`) | `x0` PSI | `x1` PSI | `obs_v_current` PSI | `obs_v_roll_mean_6` PSI | Interpretation |
|---|---:|---:|---:|---:|---|
| `STATIONARY` | `0.2607` | `0.4024` | `0.2449` | `0.3886` | Common AR(1) factor $f_t$ wandering creates finite-window covariate variation even without structural parameter shift (proves PSI alone cannot diagnose concept shift!). |
| `ABRUPT_DRIFT` | `0.4041` | `0.3407` | `0.4519` | `0.7950` | Strong covariate + sign-flip shift reflected in `x0` and rolling target statistics. |
| `GRADUAL_DRIFT` | `0.5239` | `0.2414` | `0.2896` | `0.4150` | Smoothly drifting covariate mean shifts `x0` PSI above `0.52`. |
| `DELAYED_LABEL` | `0.2579` | `0.3484` | `0.2143` | `0.3358` | Matches stationary feature profile; impact is strictly on label arrival delay (`d_label=5`). |
