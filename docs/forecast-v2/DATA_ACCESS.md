# Data Access, Rights & Namespace Isolation — Forecast V2 (T01)

- **Audited UTC:** 2026-12-05T16:45:00Z
- **Namespace Isolation Rule:** `KAGGLE_TRAIN_ONLY`, `PUBLIC_FORECAST`, and `SYNTHETIC_LAB` are strictly disjoint namespaces. No cross-namespace dataset reads, pretraining, feature/scaler reuse, or combined scoreboards are permitted.

| Namespace | Status | Local Availability | Label Availability Policy | Rights & Constraints |
|---|---|---|---|---|
| `SYNTHETIC_LAB` | `READY` | Self-authored deterministic `chronoshift-v1` generator (offline, zero network) | `known` (`target_time = origin_time + lead_steps`, `label_available_at = target_time + label_delay_ticks`) | Self-authored research testbed. Never presented as financial or Kaggle prediction quality. |
| `KAGGLE_TRAIN_ONLY` | `BLOCKED_DATA` | `HF_DATA_DIR` unset; no local `train.parquet` found on `C:\`, `I:\`, `J:\` | `unknown` (`horizon` codes `1/3/10/25` are categories, NOT `ts_index` lead steps; `lead_steps=null`, `target_time=null`, `label_available_at=null`) | Competition rules prohibit external data and future data. No test dataset download/access, no submission generation, no credential scraping. If user supplies authorized `train.parquet` later, runs only as retrospective post-competition research (`RETROSPECTIVE_EXPOSED`). |
| `PUBLIC_FORECAST` (`beijing_pm25`) | `NOT_RUN (OPT_IN_OFFLINE_DEFAULT)` | Not downloaded (offline-first default per spec §4.2/§15) | `known` (`target_time = origin_time + h`, explicit zero-latency or 1h-delay assumption, timezone `Asia/Shanghai`) | UCI Dataset 501 (Song Chen, 2017), CC BY 4.0, DOI `10.24432/C5RK5G`. Adapter + rights gate + allowlisted `fetch-public --dataset beijing_pm25 --accept-license` implemented and tested offline with self-authored fixture; live download requires explicit opt-in flag. |
| `PUBLIC_FORECAST` (`electricity`) | `DEFERRED_P1` | Not downloaded (~249 MB archive / ~678 MB text) | `known` (15-min/hourly Portuguese local clock with documented DST slots) | UCI Dataset 321 (Artur Trindade, 2015), CC BY 4.0, DOI `10.24432/C58C86`. Deferred to P1 (`T09`) after P0 gates and disk check. |

## Explicitly Prohibited Actions

1. Never read, download, or score Kaggle `test.parquet`.
2. Never generate competition submission CSVs in V2.
3. Never treat Kaggle `horizon` codes as `ts_index` step counts or create target-lag features in `KAGGLE_TRAIN_ONLY`.
4. Never substitute synthetic or public scores for Kaggle competition performance.
5. Never commit raw external datasets, credentials, or large run artifacts to git.
