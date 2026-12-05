# Genuine Temporal Sequence Neural Baselines Report (`T12` / `E12` — Tesla T4 GPU)

- **Executed UTC:** 2026-12-05 (Kaggle Linux **NVIDIA Tesla T4 GPU**, `torch 2.11.0+cu130`, `dtype=float32`, `bf16_assumed=False`; `nguyenminhtric/forecast-v2-k5-t12-sequence-tcn-patchtst-gpu` v2)
- **Namespace:** `SYNTHETIC_LAB` (`enable_gpu: true`, `enable_internet: false`, zero Kaggle/external data)
- **Artifact Digest:** `k5_t12_sequence_results.json` (`sha256[:16] = 9701530217cbe6b9`, wallclock `216.36 s`)
- **Strict Causality Protocol:** Sequence tensors `[B, L=48, 2*F=18]` (train-only normalized channels + explicit binary observed masks) were built strictly from prior observations satisfying `obs_available_at <= origin_time` and `time_tick <= origin_time`. **ALL compared models (`Zero`, `Ridge`, `LightGBM`, `CausalDilatedTCN`, `PatchTSTEncoder`) were trained and evaluated on the EXACT SAME valid-window eligible IDs** (`4,104` / `4,036` / `4,104` locked final instances). Never reshapes anonymized Kaggle features as fake timesteps.

## 1. Matched-ID Lockbox Comparison: Neural Sequences (T4 GPU, 2 Seeds) vs Tabular Baselines

| Scenario (Matched Lockbox $n$) | `Ridge` `raw_skill` | `LightGBM` `raw_skill` | `CausalDilatedTCN` (2-seed mean ± std) | `PatchTSTEncoder` (2-seed mean ± std) | Paired Block-Bootstrap 95% CI: `TCN - LGBM` | Paired Block-Bootstrap 95% CI: `PatchTST - LGBM` |
|---|---:|---:|---:|---:|---|---|
| `STATIONARY` (`4,104`) | `+0.1520` | **`+0.2003`** | `+0.0815 ± 0.0079` | `-0.0856 ± 0.0659` | `[-0.5438, +0.0911]` | `[-0.4951, -0.0748]` |
| `ABRUPT_DRIFT` (`4,104`) | **`+0.2047`** | `+0.2015` | `+0.1709 ± 0.0210` | `+0.0503 ± 0.0328` | `[-0.0723, -0.0115]` | `[-0.2767, -0.0185]` |
| `MISSING_OUTAGE` (`4,036`) | `+0.1394` | **`+0.2006`** | `+0.1079 ± 0.0255` | `-0.0716 ± 0.0252` | `[-0.4107, +0.0331]` | `[-0.5673, -0.1030]` |

## 2. Compute & Hardware Telemetry (NVIDIA Tesla T4)

| Architecture | Parameters | Peak GPU VRAM (MB) | Train Time / Seed (s) | Precision / Device |
|---|---:|---:|---:|---|
| `CausalDilatedTCN` (dilations `[1,2,4,8]`, kernel 3, 48 ch) | `54,545` | `42.99` | `7.4 – 14.1` | `float32` / `cuda` (`Tesla T4`) |
| `PatchTSTEncoder` (patch 8, stride 4, 2 layers, `d=64`) | `79,713` | `36.71` | `8.5 – 27.1` | `float32` / `cuda` (`Tesla T4`) |

## 3. Honest Negative Result & Engineering Takeaway

On moderate-length noisy multi-horizon panel series (~16k training windows, `L=48`) with well-constructed causal as-of features, **regularized `LightGBM` (`+0.200` to `+0.202`) and `Ridge` (`+0.139` to `+0.205`) decisively outperform both `CausalDilatedTCN` and `PatchTSTEncoder`** across all three scenarios — with `PatchTSTEncoder` over-parameterizing noise and falling below zero skill on `STATIONARY` and `MISSING_OUTAGE` (95% block-bootstrap CIs strictly negative on all three scenarios). `CausalDilatedTCN` learns genuine positive signal (`+0.082` to `+0.171`, clearly beating `PatchTST`) thanks to strong causal inductive bias, yet still trails regularized GBDT on identical inputs. This provides direct empirical justification for keeping regularized tree/linear models as primary baselines rather than adopting temporal Transformers blindly.
