# Chronological Uncertainty & Delayed-Feedback Calibration Report (`T11` / `E10` / `RQ5`)

- **Executed UTC:** 2026-12-05 (Kaggle Linux CPU; `trichh/forecast-v2-k4-t10-1p45m-and-t11-uncertainty` v2)
- **Namespace:** `SYNTHETIC_LAB` (strictly known label availability `label_available_at = origin_time + lead_steps + label_delay_ticks`; NEVER run on unknown-availability Kaggle data)
- **Artifact Digest:** `k4_t10_t11_results.json` (`sha256[:16] = 1f8931a1f274e83a`)
- **Method:** LightGBM quantile triplet (`alpha = 0.05, 0.50, 0.95` for nominal **90%** intervals) fit on earliest 75% of dev (with purged inner ES), evaluated with (1) Raw sorted quantile intervals, (2) Chronological Split-Conformal calibration (`rank = ceil((n+1)*(1-alpha))`) fit strictly on held-out latest 25% of dev, and (3) Delayed-Feedback Adaptive Conformal Inference (`ACI`, inspired by Gibbs & Candès 2021/2024) ingesting residuals strictly once `label_available_at <= t`.

## 1. Empirical 90% Prediction Interval Comparison Across Regimes

| Scenario (`d_label`) | Method | Empirical Coverage (Target `0.900`) | Coverage Gap | Mean Width | Winkler Interval Score (lower better) |
|---|---|---:|---:|---:|---:|
| `STATIONARY` (`d=2`) | Raw Quantile | `0.838` | `-0.062` | `6.28` | `8.43` |
| | Split-Conformal (static) | **`0.903`** | `+0.003` | `6.86` | **`8.27`** |
| | Delayed ACI (`gamma=0.01`) | `0.899` | `-0.001` | `7.02` | `8.55` |
| | Delayed ACI (`gamma=0.03`) | `0.900` | `+0.000` | `7.05` | `8.58` |
| `DELAYED_LABEL` (`d=5`) | Raw Quantile | `0.854` | `-0.046` | `7.16` | `8.95` |
| | Split-Conformal (static) | **`0.904`** | `+0.004` | `7.62` | **`8.85`** |
| | Delayed ACI (`gamma=0.01`) | `0.904` | `+0.004` | `7.74` | `9.09` |
| | Delayed ACI (`gamma=0.03`) | `0.901` | `+0.001` | `7.70` | `9.09` |
| `ABRUPT_DRIFT` (`d=2`) | Raw Quantile | `0.742` | `-0.158` | `6.17` | `30.06` |
| | Split-Conformal (static) | `0.742` | `-0.158` | `6.17` | `30.06` |
| | Delayed ACI (`gamma=0.01`) | `0.848` | `-0.052` | `12.33` | `22.97` |
| | Delayed ACI (`gamma=0.03`) | **`0.857`** | `-0.043` | `13.72` | **`22.96` (-23.6%)** |
| `GRADUAL_DRIFT` (`d=2`) | Raw / Static / ACI | `0.956` | `+0.056` | `6.02` | `6.86` |

## 2. Scientific Findings & Honest Caveats (RQ5)

1. **Stationary & Delayed Stationary Regimes:** Uncalibrated LightGBM quantiles systematically under-cover (`83.8%–85.4%`); chronological split-conformal calibration accurately restores ~`90.3%–90.4%` empirical coverage while achieving the best Winkler Interval Score (`8.27` / `8.85`).
2. **Abrupt Concept Drift (`ABRUPT_DRIFT`):** Both raw quantiles and static split-conformal suffer severe coverage collapse (`74.2%`, `IS = 30.06`) because exchangeability fails completely after the regime switch. Delayed-feedback ACI (`gamma=0.03`) adapts online solely from causally arrived residuals (`label_available_at <= t`), recovering coverage to **`85.7%`** and reducing Winkler Interval Score by **23.6% (`30.06 -> 22.96`)** at the necessary cost of wider intervals (`6.17 -> 13.72`).
3. **Explicit Non-Guarantee:** Time-series dependence and distribution shift violate split-conformal exchangeability; results above are empirical coverage/width trade-offs, NOT finite-sample distribution-free guarantees.

![T11 Calibration and T12 Sequence Models](figures/p2_t11_uncertainty_t12_sequence.png)
