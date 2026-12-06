# Data Card — ChronoShiftBench (`chronoshift-v1`)

- **Namespace:** `SYNTHETIC_LAB` (strictly isolated from `KAGGLE_TRAIN_ONLY` and `PUBLIC_FORECAST`)
- **Provenance:** Self-authored deterministic NumPy/PyArrow data generating process (`forecast_lab/synthetic/chronoshift.py`)
- **License:** Project-authored (MIT-compatible; zero external or restricted data)
- **Intended Use:** Controlled engineering and temporal validation testbed for leakage regression, delayed-label causal purging, regime-shift robustness, missingness/outage handling, and streaming inference parity.
- **Explicit Non-Claims:** ChronoShiftBench is **not** a replica of Kaggle `ts-forecasting` data and does **not** measure real financial market predictability, alpha, or trading performance.

## Data Generating Process (`chronoshift-v1`)

- **RNG Isolation:** Deterministic `np.random.SeedSequence([1001, seed]).spawn(9)` separating common factor, group parameters, innovations, observation noise, covariates, MAR missingness, irregular drops, weights, and label masking.
- **Latent Dynamics (with 64-tick burn-in):**
  - Common factor: $f_t = 0.8 f_{t-1} + \varepsilon^{(f)}_t$, $\varepsilon^{(f)}_t \sim \mathcal{N}(0, 0.6^2)$
  - Group latent state: $z_{g,t} = \phi_r z_{g,t-1} + a_g f_t + 0.15\sin(2\pi t/24 + \psi_g) + \varepsilon_{g,t}$
  - Signed observed target series: $v_{g,t} = b_g + \beta_r z_{g,t} + 0.20 f_t + 0.15 (z_{g,t}^2 - 1) + \eta_{g,t}$
  - Supervised forecast target: $y_{g,t,h} = v_{g,t+h}$ with explicit `target_time = t + h` and `label_available_at = t + h + d_label`.
- **Scenario Families Implemented (10):**
  1. `STATIONARY` — fixed $\phi=0.55, \sigma=0.70, \beta=1.0$
  2. `ABRUPT_DRIFT` — regime shift at 60% and 85% of $T$ (sign flip $\beta: 1.0 \to -0.6 \to -0.8$ + covariate shift)
  3. `GRADUAL_DRIFT` — smooth linear interpolation of $\beta$ from $1.0 \to -0.6$ across $[0.50T, 0.75T]$
  4. `RECURRING` — switch at 45%, revert at 75%
  5. `LOW_SNR` — elevated $\eta$ observation noise ($\sigma_\eta = 2.2$) and weaker signal
  6. `MISSING_OUTAGE` — MAR feature/observation missingness + block outage $[0.72T, 0.78T]$ on alternating groups + 2% missing labels
  7. `COLD_START` — late group and unseen category born only at $t \ge 0.85T$
  8. `DELAYED_LABEL` — elevated supervised feedback delay $d_{\text{label}} \ge 5$ ticks
  9. `IRREGULAR_TIME` — 15% dropped ticks per series so exact-timestamp lag diverges from row-position lag
  10. `LINEAR_TEACHER` — exact analytical regression control $y = 2x_0 - 1.5x_1 + 0.3x_2$ (optional noise-free mode)

## Physical File Separation

- `observations.parquet`: Raw observed signals (`v_obs`, `x0..x{F-1}`, `obs_available_at`).
- `forecast_inputs.parquet`: Strict predictor view + trailing as-of features (`feature_max_source_time <= origin_time`). Contains **zero** target, weight, or oracle columns.
- `availability.parquet`: Split planner metadata (`id`, `origin_time`, `target_time`, `label_available_at`, `has_valid_label`). Contains **zero** `y` or `sample_weight`.
- `labels.parquet`: Scorer-only (`id`, `y`, `sample_weight`).
- `oracle_metadata.parquet`: Hidden diagnostic truth (`scenario_id`, `regime_id`, `true_signal`, `corruption_tag`). Never enters model inputs.
