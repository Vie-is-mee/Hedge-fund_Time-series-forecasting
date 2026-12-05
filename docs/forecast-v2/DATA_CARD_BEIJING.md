# Data Card — UCI Beijing Multi-Site Air Quality (`beijing_pm25`)

- **Namespace:** `PUBLIC_FORECAST` (strictly isolated from `KAGGLE_TRAIN_ONLY` and `SYNTHETIC_LAB`)
- **Status in Current Workspace:** `NOT_RUN (OPT_IN_OFFLINE_DEFAULT)` — adapter, schema validator, rights gate, and zip-safe allowlisted downloader are implemented and unit-tested offline using a self-authored Beijing-format fixture. No external archive is downloaded automatically.
- **Official Source:** [UCI Machine Learning Repository — Dataset 501](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)
- **DOI:** `https://doi.org/10.24432/C5RK5G`
- **Attribution:** Song Chen (2017), *Beijing Multi-Site Air-Quality Data*.
- **License:** CC BY 4.0 (metadata verified 2026-12-05; re-verify at download time).
- **Redistribution Policy:** Raw CSV/ZIP archives are NOT committed to git (`data_local/` is gitignored). Users explicitly opt in via:
  ```bash
  python -m forecast_lab fetch-public --dataset beijing_pm25 --out data_local/public_forecast/beijing_pm25 --accept-license
  ```

## Task & Causal Feature Assumptions

- **Target:** Hourly station `PM2.5` at future lead $t + h$ for $h \in \{1, 3, 6, 24\}$ hours (`Asia/Shanghai` civil clock, no DST observed).
- **Observed Features (as-of $\le t$):** Contemporaneous observed meteorology (`TEMP`, `PRES`, `DEWP`, `RAIN`, `WSPM`) under explicit zero-latency (or configurable `observation_delay_hours`) assumption, strict trailing `PM2.5` lags `{1, 3, 6, 12, 24}`, trailing 24h rolling mean/std, and deterministic calendar encodings (`hour_sin/cos`, `dow_sin/cos`). **No future weather covariates are used.**
- **Missing Targets:** Rows with missing future `PM2.5` are excluded identically across all compared models with exclusion counts logged in `scenario_manifest.json`.
- **Non-Claim:** Air-quality forecasting accuracy does **not** transfer to or validate financial return prediction or Kaggle `ts-forecasting` leaderboard performance.
