# Hedge-fund Time-series Forecasting V2
## Leakage-Safe Temporal ML & Forecasting Research Lab

**Spec version:** 2.0.0-proposed | **Ngày:** 2026-12-05 | **Owner:** developer của dự án; xác minh đóng góp cá nhân trước khi công bố.
**Repository:** https://github.com/Vie-is-mee/Hedge-fund_Time-series-forecasting
**Revision đã đọc:** commit `d3f3618ac1bfd25f8678ecf331e120df3c2fcc00`, tree `5af6126f6f40da434babed187a3b7766051def6c` (ref `main`; đối chiếu lại tại workspace). Đây là đặc tả công việc, KHÔNG phải báo cáo kết quả đã chạy.
**Mục tiêu:** nâng cấp một solution Kaggle có thành tích thật thành research/engineering lab có thể tái lập, đánh giá thời gian đúng, đo lường chất lượng ngoài mẫu, hiểu sự thay đổi phân phối và vận hành inference trên dữ liệu lớn. Không phát triển hệ thống giao dịch hoặc dự báo lợi nhuận đầu tư.

> Đọc cùng `FORECAST_V2_AGENT_MASTER_PROMPT.md` và `FORECAST_V2_TASK_GRAPH.json`. P0 là MVP kỹ thuật có bằng chứng; P1/P2 có điều kiện. Không ép hoàn thành mọi nghiên cứu trong một đêm. Mỗi gate phải có output thật, kiểm thử, trạng thái và blocker. Không thay file lịch sử để làm đẹp kết quả.

## 0. Các sự thật phải giữ nguyên và ranh giới nghiên cứu

- README gốc ghi Team TIU, hạng 7/982, score private 0.1748. Kiểm tra ngày 2026-12-05: bảng private chính thức ghi TIU thứ 7, 0.1748; trang overview ghi 982 teams. Giữ link [leaderboard](https://www.kaggle.com/competitions/ts-forecasting/leaderboard) và [overview](https://www.kaggle.com/competitions/ts-forecasting). Thành tích là của đội; xác minh vai trò cá nhân. Không gán kết quả cho V2 hoặc tự nhận cá nhân hạng 7.
- Cuộc thi kết thúc 07/04/2026 theo overview. Code gốc là solution LightGBM GBDT, không phải hệ thống giao dịch production. Không dùng score thành phần để tuyên bố lợi nhuận, Sharpe, khả năng kiếm tiền hoặc alpha. Score 0.1748 không phải R² 17.48% hay mức tăng lợi nhuận.
- Theo [data description](https://www.kaggle.com/competitions/ts-forecasting/data), `id` biểu diễn tổ hợp code/sub_code/sub_category/horizon/ts_index; `weight` chỉ dùng loss/evaluation; `feature_*` có 86 biến số; `horizon` là nhóm phân loại điển hình 1/3/10/25, **không biểu diễn chênh lệch ts_index**. Không giả định `label_available_at=t+horizon`. Không suy ra mã là ticker, lợi suất, giá hoặc tần suất thời gian cụ thể.
- [Overview/rules](https://www.kaggle.com/competitions/ts-forecasting/rules) yêu cầu không dùng dữ liệu tương lai, external data bị cấm đối với cuộc thi. Chỉ dataset được phép. Không download test theo mặc định, không dùng hidden test/public LB để tuning, không nộp submission mới, không so điểm V2 với private 0.1748 như cùng test. Mọi thực nghiệm K chỉ trên TRAIN có quyền, xem là nghiên cứu hậu cuộc thi. Nếu bất kỳ nội dung nào mâu thuẫn điều khoản, dừng nhánh K và ghi blocker. Không đưa dữ liệu/quyền truy cập Kaggle, predictions hoặc weights chưa rõ quyền lên git.
- Ba namespace dữ liệu **KAGGLE_TRAIN_ONLY**, **PUBLIC_FORECAST**, **SYNTHETIC_LAB** bất khả trộn. Config/model registry, feature store, scaler, folds, artifacts, report và experiment IDs phân tách. Không pretrain/tune/transfer từ public/synthetic sang một model gắn nhãn competition-aligned; không tạo submission từ V2. Tests synthetic chạy riêng, không phải kết quả Kaggle. Code chung là cơ sở hạ tầng, không phải dữ liệu chung. Không tìm hiểu dữ liệu ẩn danh bằng nguồn bên ngoài.
- Giữ nguyên `notebooks/hedge_fund_top7_walk_forward.ipynb`, `src/train_predict.py`, `docs/technical_notes.md` và thành tích lịch sử; tag hoặc manifest baseline cục bộ, không tạo/đẩy tag remote khi chưa có phép. Tệp baseline lịch sử có thể có lỗi phương pháp; bảo tồn để đối chiếu, không che giấu, không coi đó là lỗi cuộc thi đã được BTC xác nhận. README gốc chỉ sửa bằng mục bổ sung phân biệt V1/V2, không thay nghĩa lịch sử.
- Không coi dataset TRAIN đã xem từ cuộc thi là hoàn toàn chưa từng tiếp xúc. Lockbox cuối chỉ là **retrospective locked evaluation**: được khóa trước thay đổi V2, nhưng có thể đã ảnh hưởng nghiên cứu cũ. Chỉ gọi prospective/unseen nếu có nguồn mới, xác minh lịch sử exposure và độc lập đủ điều kiện. Không lặp lại test để chọn phương án tốt nhất.
- CPU-first. GPU T4 nếu có, không mặc định CUDA LightGBM khả dụng. Không yêu cầu server, cloud, API trả phí, GPU dài giờ hoặc cài driver hệ thống khi chưa có phép. Không tự push/merge/deploy. Không đăng notebook có credentials.

## 1. Audit repo và các giả thuyết phải kiểm chứng (T00–T01)

Đã đọc chọn lọc `README.md`, `docs/technical_notes.md`, `src/train_predict.py`, `requirements.txt` và cây 6 file. Chưa chạy notebook, chưa tải dataset, chưa kiểm chứng dependency hoặc hiệu năng thực tế. Mỗi nhận định tĩnh phải có test reproducer hoặc lý do `NOT_TESTABLE` ở workspace. Không sửa notebook gốc.

| ID | Bằng chứng mã hiện tại | Rủi ro / giả thuyết | Cách xác nhận và thay đổi |
|---|---|---|---|
| A01 | `main`: tính percentile target P0.1/P99.9 và buffer 10% trước masks | Clipping dùng nhãn validation tương lai trong fold | Perturb validation labels; fit artifact của train không được đổi. P0 fit clip chỉ train, giữ leaky diagnostic riêng. |
| A02 | `main`: median mỗi feature trên full train, fill null/nan trước split | Validation contamination, không phải khẳng định hidden-test leak | Append future-only outlier/NaN; median train phải không đổi. |
| A03 | `main`: `cat_maps` từ full train trước masks | Nhìn trước category xuất hiện sau; `Int16` nguy cơ overflow nếu cardinality lớn | Fit train vocabulary với MISSING/UNK rõ ràng, kiểm thử unseen/null/cardinality. LightGBM negative codes treated missing; không dựa vào -1 nếu cần phân biệt. |
| A04 | Split phần trăm theo `ts_min + span * fraction`, không phải row-count 70/10 | Có thể không cân bằng thời gian/dữ liệu hoặc fold rỗng; README dễ gây hiểu nhầm | Audit số unique times, counts, gaps, min/max, no overlap theo time; giữ legacy exact split lane. |
| A05 | `best_iteration` chọn từ 3 outer validation, sau đó lại early stop trên 90/10 cuối | Không phải holdout độc lập để chọn model; fit cuối code chỉ dùng 90% thời gian train, không phải refit full | Nested temporal dev rồi một lockbox; train final candidate trên tất cả eligible train với fixed rounds sau khi chốt research, tách khỏi score lockbox. Không tự gọi code gốc full train. |
| A06 | `metric=rmse`, score competition là clipped normalized weighted squared error | Early stopping weighted RMSE có cùng thứ tự với unclipped normalized SSE trên cùng fold nếu denominator cố định; clipped score mất phân giải | Verify trọng số, log ratio/raw skill + score, dùng weighted loss; không gọi metric khác là lỗi mặc định. |
| A07 | `detect_device()` chỉ `nvidia-smi`, chọn cuda; fallback bắt mọi LightGBMError | GPU tồn tại không đồng nghĩa LightGBM build có CUDA; lỗi data/schema bị che | Tiny fit probe, phân loại unsupported/OOM/config/schema; chỉ fallback lỗi device được nhận diện, ghi actual backend. |
| A08 | `.collect()` full train/test; `x_test` đầy đủ rồi mới predict 200k | Prediction batch không đồng nghĩa streaming input | Benchmark whole-matrix vs Arrow iter_batches, input/output I/O + peak RSS; kiểm tra dự đoán theo id. |
| A09 | Dự đoán test xong mới kiểm NaN/Inf; row count warning | Sai schema, thiếu dòng, trùng ID, order không đảm bảo | Validate schema/order/uniqueness, fail closed; tuyệt đối không phát sinh submission trong P0. |
| A10 | No tests/CI/lock in tree; `.pyc` tracked; README liệt kê `.gitignore` nhưng tree không có | Khó tái lập, dependency drift và cache file | Freeze env thực tế, add gitignore, tests/CI; không xóa artifact lịch sử tự ý. |
| A11 | `id` không vào all_features, `weight` loss only, `ts_index` numeric, horizon numeric | Phải giữ exclusion đúng; horizon có thể cần categorical variant; ts_index có thể overfit drift | feature allowlist, metadata-only/no-time/no-cat ablation. Không suy ra semantics của 86 feature. |
| A12 | Inference stateless theo row sau fit, nhưng load test full | Không chứng minh trình tự và invariance; sequential rule cần đối chiếu | Tách test synthetic prefix invariance; K only train validation, không chạy test. Nếu train/test overlap bị nghi ngờ, stop và audit, không kết luận vi phạm nếu chưa có dữ liệu. |

Đầu ra audit: `docs/forecast-v2/AUDIT_REGISTER.md` bảng claim/path/line/current revision/reproducer/status/severity/decision; `BASELINE_MANIFEST.json` hashes; `ENVIRONMENT.md` CPU/RAM/OS/Python/GPU/device probe; `DATA_ACCESS.md` namespace quyền và blocker. Ghi `CONFIRMED_STATIC`, `REPRODUCED`, `NOT_REPRODUCED`, `BLOCKED` khác nhau. Nếu local revision khác, ưu tiên code thực tế, ghi diff; không overwrite dirty worktree. `git status --short`, `git rev-parse HEAD`, `git ls-tree -r HEAD`, hash byte gốc. Tạo branch cục bộ `research/temporal-ml-v2` chỉ khi workspace sạch hoặc được cô lập; nếu không, dùng worktree riêng an toàn hoặc dừng thao tác phá hoại.

## 2. Phạm vi và nguyên tắc thiết kế

### 2.1 P0 (must have, CPU lane)

1. Baseline freeze, quyền dữ liệu, schema validation, split manifests và leakage guard; chạy được bằng synthetic mini không cần mạng.
2. Fold-local transformer, strict chronological backtester, zero/weighted-mean/Ridge/LightGBM baseline; metric chính xác; fold vs lockbox tách rời.
3. Dataset generator deterministic có nhãn sẵn sàng theo thời gian, biến đổi regime, thiếu dữ liệu và group/horizon. Invariant tests + intentional negative controls; không dùng generator làm bằng chứng độ chính xác real market.
4. P0 external: UCI Beijing PM2.5 pilot nếu được tải đúng license, fit model riêng; nếu không có mạng/rights, script và dry-run mock rõ nhãn + blocker, không gán kết quả thực nghiệm công khai giả.
5. Artifact model/preprocessor/feature contract, batch inference streaming và benchmark thật trên synthetic, fail closed on corrupt inputs; report, CI CPU, README/CV evidence.
6. K lane nếu TRAIN đã có quyền: audit schema, legacy replay, strict folds, lockbox nếu chưa bị exposure. Nếu không, `KAGGLE_TRAIN_ONLY: BLOCKED_DATA`, không lấy dataset thay thế rồi đặt tên Kaggle score. Không hứa improved score.

### 2.2 P1 (research depth)

Nested CV đầy đủ, CatBoost/XGBoost, horizon-specific vs pooled, recency-weighted training, missing/native ablation, feature family tests, grouped bootstrap, drift slices, quantile & interval calibration trên dataset có label availability, real public multi-series benchmark, larger synthetic 1.45M input và profiling. Mỗi tính năng phải liên kết giả thuyết.

### 2.3 P2 (optional)

TCN hoặc PatchTST trên public/synthetic có chuỗi đúng; custom temporal neural encoder trên dữ liệu Kaggle TRAIN chỉ khi chronology, features, group identity, availability được xác nhận và no external weights. Online adaptive intervals chỉ khi nhãn được trả về đúng thời điểm. Optional MLflow local/ONNX parity/dashboard tĩnh; không xây microservices, Kafka, Kubernetes, trading bot hoặc UI nếu không phục vụ benchmark.

### 2.4 Research questions

- RQ1: Fold-local preprocessing và chọn model theo thời gian ảnh hưởng score ước lượng thế nào so với legacy? Không mặc định score giảm; khác biệt không phải proof hidden-test leak.
- RQ2: Regularized boosting có vượt zero/linear trên lockbox? Nhóm horizon/category nào được lợi, nhóm nào không?
- RQ3: Recency window/recency decay giúp dự báo khi regime shift nhưng có hại khi stationary không? Đánh giá paired cùng task, không chọn policy theo lockbox.
- RQ4: Có thể giảm RAM, I/O và latency bằng bounded streaming mà giữ parity dự đoán theo ID? So hardware/thread/backend đồng nhất.
- RQ5: Quantile + chronological calibration có tăng interval reliability trong drift? Đánh đổi coverage và width; không bảo đảm coverage finite-sample under arbitrary shift.

## 3. Kiến trúc mục tiêu và luồng dữ liệu

```mermaid
flowchart TD
  A[Namespace-specific dataset registry] --> B[Schema audit + immutable dataset manifest]
  B --> C[Time-index / label availability + split planner]
  C --> D[Train-only feature/preprocess fit]
  C --> E[Inner dev / outer development / locked final]
  D --> F[Model adapters: zero / linear / trees / optional neural]
  F --> G[Prediction ledger + metrics + paired diagnostics]
  E --> G
  G --> H[Development-only selection + freeze candidate]
  H --> I[Locked final evaluation once]
  H --> J[Model artifact + preprocessor + feature manifest]
  J --> K[Streaming inference + parity / memory checks]
  I --> L[Benchmark report / dataset & model cards / CV evidence]
  K --> L
```

`label availability` là policy per track, không mặc định có cho K. Evaluation process chỉ cấp view tương ứng cho fit; scorer có quyền label, inference không. Dataset adapters không import model registry; feature pipeline không access scorer or validation labels. Synthetic oracle không import model pipeline hoặc metric production, có implementation độc lập cho controls. Data plane read-only raw, processed Parquet derived immutable, run artifacts append-only. Control plane CLI/config, run manifests, hashes, budget. No cross-namespace artifact reuse.

### 3.1 Suggested directory layout

```text
Hedge-fund_Time-series-forecasting/
  notebooks/hedge_fund_top7_walk_forward.ipynb  # immutable history
  src/train_predict.py                         # immutable history
  docs/technical_notes.md                     # immutable history
  forecast_lab/                               # isolated importable V2 package
    __init__.py
    cli.py          config.py       contracts.py
    data/           splits/         features/
    models/         evaluation/     artifacts/
    inference/      diagnostics/    synthetic/
  configs/forecast-v2/{synthetic_smoke,synthetic_research,kaggle_train,beijing_pm25,electricity}.yaml
  tests/forecast_v2/{unit,integration,leakage,fixtures}/
  scripts/forecast_v2/                         # thin CLI wrappers if needed
  docs/forecast-v2/{spec,prompt,task graph,README,...}
  data_local/{kaggle_train_only,public_forecast,synthetic_lab}/ # ignored
  runs/forecast-v2/<namespace>/<run_id>/       # ignored by default
  pyproject.toml (or dedicated requirements-v2 + tested lock)
  .github/workflows/forecast-v2.yml             # CPU-only synthetic CI
```

Choose small modules with clear responsibilities; combine folders where code small. Not mandatory use Pydantic if dataclasses + validation suffice. Do not modify legacy runtime imports. Python 3.11 or 3.12 candidate, verify packages on actual environment (existing pyc indicates Python 3.13 use at some time, not exact legacy version). Local Windows CPU and Linux Kaggle CPU/T4 lanes; lock only versions installed/tested. Dependency groups `core` numpy, polars, pyarrow, lightgbm, scikit-learn, psutil; pytest; optional catboost/xgboost/torch/plot libs; no mandatory heavyweight MLflow or deep model to run P0. Preserve requirements.txt historical loose pins; add V2-specific lock with hashes if tool supports. `uv` or venv/pip accepted; no forced global upgrades.

### 3.2 State / failure model

Run states `PLANNED -> VALIDATING -> SPLIT_FROZEN -> TRAINING -> DEV_EVALUATED -> CANDIDATE_FROZEN -> LOCKBOX_EVALUATED -> REPORTED`; failures `BLOCKED_DATA`, `BLOCKED_RIGHTS`, `BLOCKED_RESOURCE`, `INVALID_SCHEMA`, `INVALID_SPLIT`, `FIT_ERROR`, `PREDICT_ERROR`, `INVALID_METRIC`, `CANCELLED`, `NOT_RUN`. A pipeline with missing/failed folds cannot silently be `COMPLETED`. Each fold `PENDING/RUNNING/COMPLETED/FAILED/NOT_RUN`. Resume only exact config/code/data/split/device/dependency hashes match; otherwise new run_id. Atomic writes temp + fsync as appropriate + replace; no overwrite complete run, no `latest.csv` masquerading as immutable artifact. Keep failed runs. CLI exit nonzero on failed required stage. Reports generated only from stored artifacts, not model API text. Preserve raw logs locally; redact data/paths if publish. No secrets in manifests.

## 4. Dataset contract and availability model (T02)

### 4.1 Canonical schema

One forecast instance per `(series_id, origin_time, horizon_id)`; Kaggle source IDs retained verbatim; define `series_id` as lossless tuple of `code,sub_code,sub_category`, not concatenation without escaping. Use `(series_id,horizon_id)` key for per-horizon history if needed; separate horizon group vs lead. IDs case-sensitive strings, unique, stable. `origin_time`: int64 tick for K/S or UTC-aware datetime integer nanos/seconds chosen and documented for public. No mixing of units. Use integer tick for public if map to exact UTC hour, preserve human timestamp/timezone metadata. `horizon_id`: categorical string/int; `lead_steps`: nullable integer, positive only when known; `target_time`: nullable; `label_available_at`: nullable; `feature_asof`: latest source time for engineered features; per-feature provenance metadata. `y`: finite numeric or explicitly missing (exclude by rule declared before scoring), `sample_weight`: finite >=0; train/eval only. `x_*`: numeric allowlist; source categoricals are explicit. `partition`: role in separate manifest, not a model feature. `source_row_index`: original order for join/parity only. `dataset_namespace`, `dataset_id`, `schema_version`, `content_sha256`: artifact metadata not model features. Optional `scenario_id`, `regime_id`, `corruption_tag`, `true_signal` are gold-only for synthetic diagnostics, NEVER predictor input.

| Field | KAGGLE_TRAIN_ONLY | PUBLIC_FORECAST | SYNTHETIC_LAB |
|---|---|---|---|
| `origin_time` | ts_index (integer; no timestamp semantics assumed) | hour/day mapped from actual observed time | discrete tick |
| `horizon_id` | original 1/3/10/25 or values audited | explicit lead group | explicit lead group |
| `lead_steps` | null unless organizer documents actual mapping | known h | known h |
| `target_time` | unknown by default | origin+h | origin+h |
| `label_available_at` | unknown; no online label features | target_time + declared latency assumption | target_time+synthetic delay |
| `weight` | source `weight`, training/evaluation only | 1 default | deterministic positive, may include zero controls |
| target | `y_target` | observed value at future target time | simulated future value |

**No cheating with labels:** even if target column is in raw file, fit and feature routines receive train indices and eligible label mask only; validation/test y accessed only by evaluator (inner tuning uses inner labels explicitly). For K unknown availability, hard-code `availability_status: UNKNOWN`, prohibit target lag/rolling, online label updates, exact interval purge and conformal update from guessed horizon. May evaluate origin-time gap sensitivity explicitly labelled heuristic, not claim strict causality. Official competition describes features at ts_index; rely on description, cannot independently verify engineered feature data lineage, disclose.

### 4.2 Dataset registry & manifest

`DatasetSpec` strict keys: `namespace`, `dataset_id`, `source_uri`, `source_revision`, `license_id_or_terms`, `license_verified_on`, `use_allowed`, `redistribution_allowed`, `download_mode`, `raw_paths`, `expected_hashes` (only if known, else compute after authorized download), `timezone`, `time_unit`, `schema_map`, `features`, `weight_policy`, `label_availability_policy`, `known_future_covariates`, `forbidden_columns`, `partition_strategy`, `exposure_status`, `synthetic_seed/version` optional. Unknown rights -> refuse source; no fake license. `DatasetManifest`: raw hashes & byte counts, processed hashes, adapter hash/version, counts, time min/max/unique/gaps, unique ids, group cardinality, horizon distribution, missing/nonfinite rates, invalid rows rejected, label availability status, exclusion ledger hash, rights record, input file order. Public/synthetic reports may include aggregate distributions; K raw rows not published. No report on future test distribution during model selection. Offline registry by default, explicit `--download` and dataset allowlist only, read limits and checksum; no Kaggle credentials scraping. Never log API keys.

### 4.3 Validation

- Assert columns/roles, exact expected feature order or explicit reorder, dtype compatibility (before casts), no target/weight/id/time-of-label/partition/latent-truth leak into model input. Origin `ts_index` may be feature in declared variants; allowlist exact, not `startswith` alone when unexpected `feature_target` appears. K expected 86 feature cols verify actual exact schema; unexpected diff requires review, no silently dropping column.
- Unique ID and natural key; if duplicate, fail with counts, not blindly dedup. Validate all rows for training permitted, no future namespace. Time monotonic per series for rolling; no float cast ts if loss > tolerance or range overflow. Categorical `int32` or strings; do not cast to Int16 without range check. Missing category distinct UNK. IDs retained string exact leading zeros. Finite target/weight, negative weights invalid, zero allowed but all-zero evaluation invalid. `np.isinf` features map to missing only under documented policy before fitting; no zero=missing assumption. All-null train col: keep constant 0 with indicator or drop based on TRAIN ONLY, artifact exact. Validation/test transform same schema. Input errors include counts and safe reason, no full rows in public log.
- Public adapter: sort chronologically after validating timestamps; resampling explicitly documented; duplicate local timestamps/DST not silently resolved; all missing label rows excluded based on fixed rule and denominator reported. No interpolation from future for features or target. For multi-site data, no split random by row; group entire timestamps.
- Data profile for modeling fit only development/fit partitions. Locked final data may be checked for schema/IDs mechanically (without exposing distribution or labels to developers). Freeze split plan before fitting. Do not inspect lockbox results until candidate freeze. Hash source file may require read; hash is not model feature.

## 5. Leakage-safe split planner and training protocol (T03)

### 5.1 Exact legacy comparator (L0)

Keep historical notebook/script immutable. On authorized TRAIN only, reproduce legacy splits (`ts_min + (ts_max-ts_min)*fraction` with original `<=`/`>` masks), full-train impute/vocab/clip only in **LEAKY_DIAGNOSTIC** mode within the outer development region, never actual lockbox. Do not run original end-to-end script as it reads test. Build a small isolated legacy adapter referencing exact logic/hash and note any differences due to versions/round counts. Report historical 0.1748 separately; L0 not a valid unbiased comparator, not deployed, no prediction export. If user authorizes original reproduction later, use separate worktree and rule review; not needed now. Record `LEGACY_DEVELOPMENT_ONLY` not claim notebook identical when not run. Exact legacy 70–80 etc on entire TRAIN would expose lockbox; prohibited in strict research. For L0 vs L1, freeze same development-only data and fold boundaries, compare full-dev fit vs fold-fit on same dev folds. Optional historical exact split reproduction on all TRAIN ONLY in separate exposure experiment after final test and declare lockbox invalid for future revisions.

### 5.2 Strict V2 protocol

Use sorted unique origin times `T=(t0,...,tN-1)`, not percentages of rows. Need enough distinct times for folds; otherwise raise `INVALID_SPLIT`. P0 default final lockbox last 15% of unique time groups, calibration if needed separated later within dev, no fractional times. Define `i_final=floor(0.85*N)`, `dev_origins=T[:i_final]`, `lockbox_origins=T[i_final:]`. Note prior legacy folds and research may have seen it; `lockbox_exposure=RETROSPECTIVE`. For public choose fixed source time windows in §9; preserve outer boundaries. For synthetic seeds independent and chronological split, `lockbox` withheld labels and generator truth. Development fold boundaries on dev unique times for 3 expanding folds: `(0.55,0.70)`, `(0.70,0.85)`, `(0.85,1.00)` as `(train_fraction,val_end_fraction)`, floors; with validation nonempty, all time groups whole. Fold train includes earlier times only. P0 fast mode 2 folds explicit; benchmark reports mode. All variants evaluate identical ordered eligible IDs per split. `dev_end` may be truncated by availability: apply label availability filtering relative to each fit cutoff; do not truncate validation by looking at model predictions. Per-fold sample weights retained. For irregular time, report duration and unique groups; do not claim equal calendar durations. For K `gap_ticks` is count of distinct origin groups removed from fit before validation (0 primary, 1/5/25 sensitivity if feasible, no equivalence to horizon codes). Use same gap for compared variants and report sample loss. Exact time gap if known in public: eligibility with cutoff `label_available_at <= fit_cutoff` and `origin_time < val_start`, fit_cutoff defined latest allowed timestamp before earliest validation origin. If event at same tick, declare observation/label arrival order; default strict `< val_start` for fit labels. For nonnegative delay and actual `target_time` known, this enforces purge. Gap heuristic optional beyond this. No training on later time or embargo tuned on test; no random KFold. `TimeSeriesSplit(gap=...)` on rows not directly safe for panel data; implement own time-group planner and compare simple tests to sklearn on regular single series. 

**Inner selection:** for each outer dev fold, last 15% of eligible unique TRAIN time groups as inner validation, earliest 85% inner train; reapply availability/purge for inner cutoff. Fit transformer/clip/weights on inner train, early stop/tune there only, choose rounds/model params, then refit on full eligible outer train with fixed rounds and fit fresh transformer; no outer labels in early stopping. Evaluate outer val once per planned variant. Outer dev scores may select candidate; outer val not independent final. For P0 no search: fixed params or small fixed grid on inner train only. If too small for inner, fixed rounds declared pre-run and no early stopping. Record all attempted trials incl failed. Use one common model selection metric: maximize pooled raw skill (K) or minimize pooled weighted RMSE; ties within declared tolerance choose simpler/faster using dev only. Raw skill works across nonzero denom, do not optimize clipped flat score. External public select MAE or MASE predefined. Never compare loss scales across datasets as leaderboard.

**Final evaluation:** after dev, freeze `candidate_id`, hyperparams, seed, feature pipeline, clip mode, training cutoff and selected round count (e.g. median inner best_iteration across dev folds, not final labels). Fit on entire eligible dev at lockbox start. Scorer evaluates fixed candidate and pre-registered reference model(s) on exactly same lockbox IDs; no tuning after result. Separate final refit for future research inference only if user needs and permitted, no lockbox metric on refit. Do not relabel already exposed lockbox as test; if model selected after viewing lockbox, `EXPOSED_DEV` and new dataset/version or report exploratory. For public/synth record origin+label cutoffs; labels for final scoring can arrive later than prediction, only scoring receives them.

### 5.3 Split artifacts

`split_manifest.json` schema: `split_id`, `dataset_manifest_sha`, `planner_version`, `namespace`, `origin_unit`, `availability_status`, `availability_policy`, `gap_groups`, `label_cutoff_policy`, `exposure_status`, `folds[{id,train_start,train_end,val_start,val_end,fit_cutoff,train_count,val_count,train_time_count,val_time_count,purged_count,train_ids_file,val_ids_file,inner_split_hash,eligible_train_ids_sha,val_ids_sha}]`, lockbox ranges & separate sealed IDs hash, `excluded_counts` per reason. Write ordered IDs or compressed Parquet partitions, canonical hash deterministic sorted IDs by time/group/id; avoid giant JSON per row. Assert intersection empty per fold; all val time groups disjoint; all train time strictly before val; label availability filter when known; same row set across variants; no split fit recomputation inside model. Test repeated timestamps, missing time groups, non-monotonic file order, tiny dataset, exact cutoffs, empty fold, tail group, unavailable labels, boundary same-time arrival, source ID parity. Use integer/ISO comparison not floats.

## 6. Feature engineering and preprocessing (T04)

### 6.1 Contract

`Preprocessor.fit(train_view, config) -> FitArtifact`; `transform(feature_view, artifact) -> Matrix/FeatureBatch`; fit receives only allowlisted features plus target only for clipping in separate `ClipPolicy.fit`, and optional sample weights for weighting policy. No hidden global dataframe, no `.fit_transform` entire split, no target in feature transformer. Store exact `train_ids_sha`, `fit_cutoff`, `feature_order`, `schema_hash`, `imputation_medians`, `missing_policy`, `category_map` sorted stable by canonical strings, `unknown/missing codes`, scaler means/std, `clip_lo/hi`, transforms/version and dependencies, dtype. Transform never refits, cache key includes namespace, dataset hash, split hash, feature config hash, fit_ids hash and preprocessing version. No shared mutable scaler across folds, no global normalizer learned from evaluation. Safe serialization JSON + numeric arrays, native model text; do not unpickle arbitrary downloads. Model bundle signature/hash and path traversal protection.

### 6.2 Feature modes (K primary)

- `F0 legacy_inputs`: 86 original feature columns + encoded code/sub_code/sub_category + horizon + ts_index. Strict version fold-local median imputation and known category encodings, `horizon` numeric as legacy for matched L0/L1. Clip fit-only P0.1/P99.9 + 10% range. Do not leak y or w as predictor. Use float32 features with checks for integer exactness, if time index too large keep scaled centered fit-only or float64; log. Preserve real zeros.
- `F1 native_missing`: LightGBM native NaNs vs fit median, both on same rows. Missing indicators optional `F2`; no future imputation. For linear: fold-local numeric median + standard scaler with zero-variance handling, sparse one-hot for categories `handle_unknown=ignore` or reserved UNK, fit inside fold; weighted Ridge; memory guard (many categories), do not dense huge one-hot. CatBoost raw strings + reserved missing token, no future target encoding; evaluation feature representation inherent differences documented. XGBoost optional native categorical supported by tested version, else same train-only one-hot with guard. LightGBM cat IDs nonnegative < int32 max, MISSING/UNK codes distinct and not conflated with valid -1; confirm how model handles unseen code, report no learned effect if absent train. `horizon` categorical ablation. If encoding numeric stored in float32, require codes <2^24 for exactness or native categorical storage. 
- `F3 no_meta`, `F4 no_time`, `F5 horizon_categorical`, `F6 feature_missingness_only` diagnostic. Feature importances gain != causation. Grouped permutation on dev only with permutation block strategy documented; do not shuffle future-derived values to claim causal attribution. Feature selection by dev only. `ts_index` can exploit trends not illegal per se if available; measure drift sensitivity.
- **No target lag K** because availability unknown. No cross-sectional aggregate from rows at same tick unless contemporaneous batch access explicitly allowed and complete; default K row-local. No lag/rolling anonymized features P0; P1 may explore past feature history only if time/group ordering and access guaranteed, strict past `<t`, reset/unknown group; no future dependence, no cross namespace. Cannot identify true financial semantics.

### 6.3 Public/synthetic known-time features

`F_public_base`: lag values of already available target observations and covariates at forecast origin, time/calendar deterministic from origin and known target timestamp, group/site/horizon identity. `lag_j` based on exact timestamp (not row positions over gaps); use last available `y` only if observation timestamp and publication delay satisfy `available_at <= origin_time`; declare observation order. For h-step target row, do not lag `y_target` column naively (it is future target). Build from raw observed series `v_s(t)` before constructing target `y=v_s(t+h)`, join feature timestamps `<=t`. `rolling_mean/std/min/max` over strictly prior window or inclusive current observation if explicitly available, no centered rolling, no backward fill, no interpolation from future. Calendar future allowed only deterministic calendar, not observed future weather/consumption. At time t, measured weather at t allowed under declared immediate availability assumption; if unavailable omit or lag. No aggregate contemporaneous missing group values from later rows; define same-tick order. Store `feature_max_source_time` in debug ledger; assert <= origin, for observation-derived features also availability <= origin. Missing observations handled via missing indicators/last known within max age only. Fit normalization on eligible train, never full series. Generate features streaming state per series, ensure state excludes raw target at t+h before arrival; no test label updates unless protocol explicitly online and availability known. Default fixed-model rolling-origin evaluation can use newly observed past raw signals as input (not refit). Clearly distinguish `FIXED_ORIGIN_MULTI_STEP` vs `ROLLING_ORIGIN_FIXED_MODEL` (primary) and `ONLINE_UPDATE` (P2). Do not compare these as identical tasks.

### 6.4 Invariants and intentional negative controls

1. Future feature perturbation: replace every observation/feature after cutoff with extreme values, or append new categories; fit preprocess & predictions up to cutoff unchanged (hash artifact + prediction tolerance). No future target changes should influence past predictions. Use public/synthetic full feature build to catch centered rolling. K fold-local fit only.
2. Validation target perturbation: permute/scale outer val labels; fit artifact, early stopping and candidate predictions on that fold unchanged; only evaluator metrics may change. Inner labels may affect selection by design; test correct boundary. Test clipping thresholds unaffected by outer val y.
3. Prefix invariance: for deterministic trained frozen model and given prefix rows, compare predictions generated from prefix vs same prefix in longer stream, by ID. Test future categories/values/missing, varying batch boundaries, out-of-order rejection. For online state explicitly replay same prefix with same initial checkpoint; future suffix cannot alter prefix. A pass is necessary, not sufficient proof of no leakage. 
4. Target availability: synthetic delayed labels near cutoff excluded; injected future-only target feature rejected by allowlist and as-of check. Verify `lead_steps` semantics not from K horizon code. `weight`, `id`, `true_signal`, `regime_id`, `label_available_at`, `target_time` never sneaked into model except declared deterministic known-calendar feature derived from known target_time public only.
5. Sentinel intentionally leaky configs in TESTS ONLY (centered rolling, full-split median, y future proxy, random row split) must fail guard or invariance; demonstrate detector sensitivity. No production option `--allow-leak` and no public training results mixing leaky models. Legacy diagnostic separate process/no export. Assertions test both positive and negative controls. Property-based randomized small arrays optional Hypothesis. Report which leakage modes are not covered.

## 7. Model adapters and selection (T05)

Uniform `ModelAdapter.fit(X_train,y_train,w_train,inner_eval?,params,seed)`, `predict(X)`, `save/load`, `describe()` model actual device/threads/features/version/best_iteration. Model input only feature view. Train and validation masks from planner, not adapter. Separate clipping policy and calibration; model output raw predictions, optional clipping is postprocess declared. All seeds frozen config (42 baseline, research 42/2026/2027 if budget), set RNG in Python/numpy/model; CPU LightGBM deterministic and force_col_wise or force_row_wise per tested version; record actual environment, not claim bitwise across platforms/GPU. For zero/mean, fit no-op or weighted mean computed only fit rows. Zero baseline official score 0 when denom>0; mean may underperform zero. 

| ID | Model / purpose | P0/P1 | Default / limits |
|---|---|---|---|
| M0 | Zero (K/signed synth) | P0 | all yhat=0; metric sanity |
| M1 | Weighted train mean | P0 | denominator sum w>0; no per-group future stats |
| M2 | Weighted Ridge | P0 | alpha fixed 1.0 then tiny grid [0.1,1,10,100] on inner dev; sparse safe, sample_weight support verify |
| M3 | LightGBM regularized (strict legacy) | P0 | leaves63 depth6 min_data500 l1/l2 1, ff .70 bf .80 freq5 LR .05 max_bin127; min leaf too large for smoke adapt config declared, not compare mismatched params as exact baseline |
| M4 | Native missing LightGBM | P1 | M3 same folds/round policy, no median, categorical horizon ablation separate |
| M5 | CatBoost | P1 | depth6/8, iterations bound, ordered boosting/time option verified or explicit inner split, no target encoding fit on eval |
| M6 | XGBoost hist | P1 optional | depth4/6, bounded rounds, same weights and folds, categorical support tested |
| M7 | Horizon specialists | P1 | one model per horizon vs pooled M3, fallback to pooled if train count insufficient; rule chosen dev, report total compute and all groups |
| M8 | Recency-aware | P1 | rolling last 50/75% fit time groups vs expanding; exponential time weights with half-life 25/50% of fit span; multiply original loss weight only in train, eval original weights |
| M9 | Dev-stacked/blended | P1 optional | convex weights >=0 sum1 fit from OOF dev predictions only; no test weights; nested or held-out blending development; compare budget and variance |
| M10 | TCN or PatchTST | P2 | only sequence defined, see §13; no reshape 86 anonymized features into fake timesteps |

`LightGBM` baseline uses `objective=regression`, `metric=rmse` with sample weights (check reference weighting), original max rounds 3000/patience150 on full lane. P0 smoke 150 rounds/fixed 50–100 or early stop 20, documented; max_bin 63/127 depending config and budget, never tune on final. Tiny fit test picks cpu default. Detect GPU `nvidia-smi` informational, then actual small `lgb.train` with backend `cpu`/OpenCL `gpu`/Linux `cuda`; identify build and GPU memory, no system install. Fallback only recognized device unavailable/OOM under policy; generic schema errors propagate. If fallback used, run ID/device variant differs, no GPU benchmark claim. CPU thread cap 4–8 or min available; avoid nested parallelism. Compare models fairly: same IDs/feature availability, metric/weights, deterministic seeds, documented model-specific encoding, matched time budget or trial budget, record wallclock and compute. No claim deep model superior without matched evidence.

Clipping experiment C0 none vs C1 legacy fit-train target percentile P0.1/P99.9 + 0.10*(hi-lo). For finite y only, quantile method pinned; all same target yields constant bounds, log; clip fit eligible training only, unweighted per original; weighted quantiles optional separate. Outer/lockbox labels not used. Record raw and clipped scores, fraction clipped low/high, magnitude and slice. Clip may harm score under shift; choose dev, no automatic improvement. Additional shrinkage `yhat'=lambda*yhat` with lambda selected from [0.5,0.75,1] on inner/dev only optional; no fit lambda on evaluation. Negative raw skill displayed even when official score clips to 0.

## 8. Evaluation design: metric correctness, failure handling, evidence (T05–T06)

### 8.1 Competition metric

For finite predictions, target y, nonnegative weights w and `D=sum(w*y^2)>0`, compute `SSE=sum(w*(y-yhat)^2)` and ratio `r=SSE/D` with float64 accumulation (stable compensated/chunk sum if necessary). `raw_skill = 1-r`, `score = sqrt(1-clip(r,0,1))` official formula. Weighted RMSE `sqrt(SSE/sum(w))`, weighted MAE `sum(w*abs(y-yhat))/sum(w)`. **Do not call raw_skill R²** (denominator zero-centered, not mean-centered). For D=0 or total weight=0 strict metric `UNDEFINED`, preserve n/D/SSE, no divide-by-zero, exclude from macro with count; historical comparator may return 0 per legacy documented separately. No silent clip NaN/Inf, missing prediction or negative weight -> invalid evaluation. Official formula on exact row coverage. Report denominator and ratio because official score saturates at 0, small score deltas not equivalent raw skill deltas. Aggregate pooled score from sum SSE and D across disjoint folds, NOT average clipped scores; also report unweighted macro fold mean/std separately. If repeat seeds same validation rows, do not pool duplicate IDs as independent observations; per-seed metric + distribution. All requested rows, predicted exactly once; failure fold not impute score by favorable subset, report completion & conditional scores, if missing required fold mark pooled all incomplete. No selective re-run of poor outcomes. 

### 8.2 Public forecasting metrics

Default weight 1; MAE/RMSE per horizon & site and pooled; optionally normalized MAE and MASE per series/horizon using naive seasonal lag denominator from FIT TRAIN only: mean absolute difference of valid paired observations season m (`24` for hourly daily periodic, `168` weekly optional predefined; for irregular no invented spacing). Undefined when denominator zero/insufficient, report counts; macro MASE across valid series/horizons vs micro MAE explicitly. Naive last-known, seasonal naive use only available values at origin. Seasonal naive target y(t+h) estimate y(t+h-m*k) choosing smallest positive k so reference time <=origin and observed/available; for h<=m and exact valid prior, reference t+h-m; missing fallback last known or train mean, declared. Compare same evaluated IDs, no easier subset per model. Do not report competition score on public tasks as Kaggle score; if generic skill used name `zero_relative_skill_public`. Synthetic signed task primary raw_skill+weighted RMSE, known latent signal diagnostics separate.

### 8.3 Per-slice and uncertainty

Report counts, sum weights, missing/unseen categories, horizon group, series/subcategory where sample min e.g. 100 rows/10 distinct times or mark `LOW_SUPPORT`, dev fold period, drift regime (synthetic gold-only diagnostic), target magnitude bins thresholds fit on train, feature missingness bins. Residual mean, RMSE, bias, correlation optional, calibration of point estimates not probability. Report time profiles by fixed equal time groups and outlier effect. Do not rank tiny subgroups. Score differences paired per common ID and temporal block. P1 moving-block bootstrap by **origin_time groups**, include all series/horizons in sampled block preserving cross-sectional dependence. Fixed block length chosen via dev autocorrelation or predeclared 20 distinct times (sensitivity 10/50), B=1000 seed2026, no independently resampling rows; if too few blocks label interval exploratory, report support. Delta weighted SSE/skill recomputed per replicate; CIs percentile, no causal or guaranteed significance claim, avoid multiple test fishing. Repeat seeds if budget, same split; disclose selection bias. P0 descriptive fold dispersion enough, do not fake CI. Primary RQ comparisons pre-register candidate configs, failure and tie handling before run.

### 8.4 Prediction ledger and scoring interface

`predictions.parquet` columns `run_id, namespace, dataset_id, fold_id, model_id, seed, id, series_id, origin_time, horizon_id, yhat_raw, yhat_final, pred_status, model_artifact_sha`; optional `lower/upper`; **no y/weight in inference output**. `labels.parquet` scorer-only, join by exact unique id and split; fail if mismatch. `metrics.json` includes n, coverage, SSE, D, sum_w, MAE numerator, weighted_rmse, raw_skill, clipped_score, undefined reason, runtime/device and slice file hash. Include `status`, `engine=REAL_MODEL|RULE_BASELINE|MOCK_TEST|LEGACY_DIAGNOSTIC` and `data_kind`. A trained LightGBM on synthetic is REAL_MODEL + SYNTHETIC_LAB, not real finance. No report mixes mock/fixture scores as model result. `assert_metric` hand example y=[1,-2], yhat=[0.5,-1], w=[2,1] => D=6, SSE=1.5, r=.25, raw_skill=.75, score=sqrt(.75), weighted RMSE=sqrt(.5); zero yhat score=0; bad yhat score floor 0 and negative raw_skill; zero denominator undefined. Independent reference scalar implementation in tests compare to vectorized/chunked, float64 tolerance e.g. rtol1e-10 abs1e-12; robust across batch sizes. Ensure JSON strict no NaN (null + reason).

## 9. Public datasets (P0/P1, strictly separate namespace)

All public datasets are independent forecasting tasks, never merged with Kaggle data, never used to model/submit to competition or to infer identity of anonymized features. Track-specific configs and results. Verify license at download and cite source, upstream version, hash, transformation and data card. No claim financial domain validation from energy/environment datasets. Prefer small real source first; no network required for CI.

### 9.1 D-P1 Beijing Multi-Site Air Quality (P0 recommended)

Official: https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data ; DOI https://doi.org/10.24432/C5RK5G ; UCI metadata retrieved 2026-12-05 lists 12 stations, 420,768 hourly rows from 2013-03-01 to 2017-02-28 and missing NA, CC BY 4.0. Source attribution to Song Chen (2017); verify actual data package `PRSA2017_Data_20130301-20170228.zip`, expected ~7.6 MB, official download link at dataset page. Do not assume mirror schema. Download script `fetch_public --dataset beijing_pm25 --accept-license` uses allowlisted UCI HTTPS, explicit opt-in; zip safe path, max extracted bytes, hash after extraction, schema verify year/month/day/hour/station/PM2.5 and measured weather columns. Do not commit raw unless license attribution and user consent; download instructions sufficient.

Task: hourly multi-site PM2.5 forecast `v_s(t+h)`, h in {1,3,6,24} hours, no future weather. Interpret source local civil time Asia/Shanghai (verify timezone metadata; if not documented declare assumption; no DST in observed period expected verify). Construct exact hourly grid per station; gaps as missing, no future interpolation. Raw measured PM2.5 at t available under explicit zero-latency assumption, sensitivity delay 1h or omit current value. Meteorology observed at t or lag <=t under same assumption, not t+h; optional current measurements of other pollutants only if available, list exact features. Baselines last observation, daily seasonal naive, train mean, Ridge, LGBM with lags {1,3,6,12,24,48,168} plus current as separate feature, trailing 6/24/168h mean/std min_periods config, hour/day/week sin/cos, station categorical, horizon ID categorical. Do not include target row's future pollution/met fields. Missing future y excluded before scoring for all models, counts per station/h. Avoid lookahead fills. 

Pilot CPU: choose fixed stations e.g. Aotizhongxin, Changping, Dingling (verify names exist, otherwise deterministic sorted first 3, declare prior to scores), use last complete two-year span if runtime constrained with fixed dates before any metric; prefer full 12 stations because modest size, but transformed 4 horizons ~1.68M rows before exclusions. Smoke subset 3 stations + chronological limited window (e.g. 2015-01-01 through 2016-03-31) and report subset only. Full research split origin train-dev 2013-03-01 through 2016-02-29, lockbox 2016-03-01 through 2017-02-28 inclusive; dev folds inside train-dev; purge training rows with target/available timestamp >= validation origin. Lockbox final origins whose target within raw observed data; no final refit selection. If requested full period not available, fail schema, not silently use alternative dates. For smoke choose explicit final 2016-01-01 through 2016-03-31 and available target bounds, feature warmup uses prior observed inputs permitted. Metric MAE primary, RMSE, seasonal MASE; per h/station, missing-label exclusion count, inference time. Dataset license and source citation in `DATA_CARD_BEIJING.md`. 

### 9.2 D-P2 UCI ElectricityLoadDiagrams20112014 (P1 large-scale)

Official: https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014 ; DOI https://doi.org/10.24432/C58C86 ; Artur Trindade (2015), CC BY 4.0 verified metadata 2026-12-05. 370 clients, 15-minute measurements, source Portuguese local clock with DST adjustment/zero padding documented; archive ~249 MB, text ~678 MB. Check disk/RAM before download; do not fetch entire archive for P0. Parsing semicolon, decimal locale as actual header, source time semantics documented; don't invent UTC ordering from artificial DST representation. For P1 prefer hourly aggregate on dataset's fixed 96 slots/day representation, retain local slot time and explicit synthetic clock coordinate, treat DST and pre-activation zero special cases as source-defined rather than interpolation. If converting average kW each 15 minutes to kWh, divide by 4 then sum; document unit/assumption; alternatively hourly mean kW, never mix. Select clients deterministically using training-only eligibility (min history/activation, no future distribution) and freeze IDs before eval. Pilot e.g. 20 clients; full 370 optional. Lead 1/24/48 hours, lags 1,24,168, season m=24 or 168 predefined. Last contiguous year 2014 as locked final; dev earlier, source range verify. Daily/weekly seasonal baseline, Ridge/LGBM/optional neural. No normalization fitted full series. Report separate full vs subset, DST/exclusion policy, MAE/MASE/peak memory, no claims on stock returns.

### 9.3 D-P3 Monash forecasting archive (P1 optional)

Official https://forecastingdata.org/ ; reference paper https://arxiv.org/abs/2105.06643 ; select one curated hourly/weekly electricity/traffic dataset with explicit license and fixed official split/forecast horizon, not bulk 8GB mirror. Use original archive metadata and per-dataset license rather than blanket mirror license. Some public series may overlap UCI sources; detect/document overlap, not independent replication. If official fixed-origin task, maintain fixed-origin and compare like-for-like or explicitly separate rolling-origin protocol. Source-specific metric (MASE/sMAPE if defined with zero handling), not pooled across tasks with different units. Agent can skip until P0/P1 primary done.

### 9.4 Dataset rights & resource gates

`download-manifest.json`: URL, date, license, citation, bytes/hash, extractor version, observed columns, transform config, approved scope. Treat external files untrusted: no exec notebook/scripts from dataset, no pickle, zip path/size/ratio caps, safe Parquet/CSV parser. Check available disk > 2x raw+processed estimate; user-approved quotas; network failure -> BLOCKED_DATA not fake result. CI uses self-authored tiny fixture only. No real personal financial records needed. Public test/train splits kept separate from K even if same package. 

## 10. Synthetic benchmark: ChronoShiftBench (T02/T06)

Goal: controlled environments with known DGP, label availability, distribution shift, signal-to-noise, groups and ground truth. This is an engineering/ML testbed, not synthetic replica of actual Kaggle data or market. Version `chronoshift-v1`. Generator pure Python/numpy, Parquet via Arrow/Polars; CPU deterministic. No LLM required. DGP specs and independent expected-state/eligibility oracle in tests. Separate generator seeds from training seed. Keep all scenario variants of same base seed/scenario family in same exposure partition. Output raw observed history, forecast features built by shared legal adapter, and labels/gold in separate file. Synthetic oracle reads latent parameters only to compute true conditional signal for diagnostics, never model input. Do not train to predict generator IDs/hidden regime labels. Include independent manual hand-computed tiny fixture for exact lags and availability; generator and feature builder must not share same as-of code for oracle.

### 10.1 Data generating process (explicit)

For each seed `s0`, generate T ticks (burn-in B=64), G entities and horizons H={1,3,6,12} actual lead steps. For reproducibility use `np.random.SeedSequence([version_int, s0]).spawn` for latent series, noise, weights, corruption, missingness and category birth; no reseeding per row from Python hash. Use fixed RNG algorithm and record numpy version; reproducibility within pinned env; cross-platform hash tolerance if floating differences. Time t=0..T-1 (observations); burn-in earlier latent samples before output. Each group g: offset b_g~N(0,0.3), sensitivity a_g~Uniform(0.7,1.3), category from deterministic g%5 with new category at late group birth; avoid entity leakage between scenario train/test if separate group holdout. 

- Common factor `f_t = 0.8*f_(t-1)+N(0,0.6^2)`; group latent `z_g,t = phi_r*z_g,t-1 + a_g*f_t + 0.15*sin(2*pi*t/24 + phase_g) + eps_g,t`, `eps~N(0,sigma_r^2)`. Stationary r0 phi .55 sigma .7; regime r1 phi .15 sigma 1.2, sign-changing beta below; r2 phi .8 sigma .5. Innovations independent across time except f common. Generate sequentially, initial state zero or burn-in, no future feature. 
- Observed signed series `v_g,t=b_g + beta_r*z_g,t + 0.20*f_t + 0.15*(z_g,t^2 - 1) + eta_g,t` (eta standard noise scaled by scenario SNR, `beta_r=1.0` initially; after abrupt change `-0.6`, gradual interpolate 1 -> -0.6 over predeclared window, recurring revert). Standardize? only fit model preprocessing later; do not use whole-sequence normalization. Covariates observable at t `x0=z+measurement_noise`, `x1=f+noise`, `x2=sin(2*pi*t/24)`, `x3=lagged observed v`, `x4=independent noise`; additional 16 or 86 decoy/weak channels generated using known past+noise, exact versioned formula e.g. alternating random noise and 0.2*z+noise. Raw observed v not hidden except when missing. `y_{g,t,h}=v_{g,t+h}`; source raw observations at time t are available at `t+d_obs` (d_obs=0 or 1); supervised label availability `a=t+h+d_label` (d_label=0/2/5 by config). If d_label > obs delay and v is observed, document label as delayed supervised feedback policy; do not use same target through a shortcut; model may use raw v only under raw availability independent of supervised label table. 
- `target_time=t+h`, valid origins t<=T-1-h, label value from uncorrupted or observed v per scenario declared: default true v before feature missingness, label missing scenario randomly masks target then all models exclude. No future sample weight predictor: w deterministic per group/horizon e.g. `w=0.5+0.5*(g%3)+0.1*h` plus optional some zero (seed, 5% controlled); stored gold/eval only. Never derive weights from prediction. 
- Missingness MAR: Bernoulli p=.05/.25 conditioned on contemporaneous group/feature not future; block outage [0.72T,0.78T] for subset groups; no corruption of gold hidden signal. MCAR and regime-dependent missing explicit. Cold start groups become active only at >=0.85T, no earlier rows from them. Unseen categorical IDs, null, extreme/NaN/Inf invalid controls separate. Duplicate IDs intentionally injected only negative fixture. Nonstationary feature drift via offset +2 for covariate after change, not label leak. Irregular missing ticks randomly drop observation rows, no row-based lag across gaps. Timestamp shuffled input stress but canonicalizer verifies/reorders for offline if documented, streaming rejects out-of-order. 
- Gold diagnostic: independently derived one-step latent conditional expectation optional only where analytically defined. Because nonlinear terms/noise/hidden f complicate exact Bayes predictor, **do not claim oracle upper bound** from latent true signal. Oracle used for eligibility and feature source timestamps, scenario ground truth, explicit target extraction, not optimal forecast. If want exact known regression oracle, define separate `LINEAR_TEACHER` fixture `y = 2*x0 - 1.5*x1 + 0.3*x2 + eps`, with x observed at t, label available t+h+delay, no future leaked features. Noise-free oracle expected SSE0 test, independent scalar formulas. Not same task as latent time series; tag fixture.

### 10.2 Scenario families and sizes (targets, not existing data)

| Family | Controlled change | Expected property (not guaranteed model performance) |
|---|---|---|
| STATIONARY | fixed phi/beta/noise | compare stable baseline |
| ABRUPT_DRIFT | change at 60% and/or 85% | recency adaptation test |
| GRADUAL_DRIFT | 50–75% beta interpolation | calibration lag |
| RECURRING | switch then revert | rolling vs expanding trade-off |
| LOW_SNR | larger eta/decoys | zero baseline, regularization |
| MISSING_OUTAGE | MCAR + group outages | native missing vs median |
| COLD_START | unseen group/category late | unknown handling, no future vocab |
| DELAYED_LABEL | variable lag d_label | purge eligibility, update delay |
| IRREGULAR_TIME | dropped ticks | exact lags, split counts |
| LEAKAGE_TRAPS | intentional invalid input/feature | guard rejection only, not primary ML metric |

P0 smoke: 1 seed, G=6 T=240 H=4 -> <=5760 forecast rows before exclusions, 8 numeric features + metadata, stationary + tiny drift. CI mini G=3 T=96 H={1,3} and dedicated 12-tick hand fixture; no heavy training. P0 research: 3–4 fixed families (stationary, abrupt, missing, delayed) x separate seed(s) e.g. `101,102` dev, `201,202` final scenario evaluation; G=12 T=1200 H=4 -> ~57,600 rows per scenario before exclusions. To avoid inflating scale, report actual generated row/time/group counts and unique scenario seeds. Pick scenario split before generating held-out, store `EXPOSURE_REGISTRY.jsonl`. Each scenario also chronological dev/lockbox. For cross-scenario stress, train separate model per scenario on its own earlier dev times using **frozen policy selected on development families/seeds**; don't inspect final scenarios to choose params. This measures robustness of training procedure, not zero-shot transfer. For actual OOD unseen groups, define predeclared groups born only in final; model no training on them. Can keep all scenario raw inputs accessible to validator but only scorer has final labels; don't expose oracle to coding agent implementing pipeline after freeze. P1 research 8 non-trap families x 3 independent seeds, G=32 T=2000 H=4 ~256k rows per scenario, resource cap decide exact before run; full grid optional. P1 scale benchmark 1,450,000 deterministic rows of *feature matrix inference only* generated in streaming chunks, 86 features, no target necessary; explicitly `SYNTHETIC_SCALE`, not claim same data/score as Kaggle. Generate row counts exact and separate labels if evaluating; memory cap, no full materialization in generator.

### 10.3 Independent checks & dataset artifacts

Each generated version: `scenario_manifest.json` seed/parameters/transition ticks/feature list/true time/label policy/rights (self-authored, choose license with owner)/data hashes; `observations.parquet`, `forecast_inputs.parquet`, scorer-only `labels.parquet`, `oracle_metadata.parquet` (hidden diagnostics), split & exposure manifests. Use deterministic order/time partition files, SHA-256 exact pinned env, verify two runs same small dataset; if Parquet metadata nondeterminism hash canonical logical rows separately. Test future suffix perturbation and prefix generation (RNG stream handling: appending T changes vectorized random draw order; invariance test on fixed generated raw prefix + mutated suffix; generator prefix stability separate claim if implemented). Verify `target_time` and `label_available_at` via independent scalar reference; no target at t+h in input feature column; known missing event. Verify all rows synthetic provenance. Gold answers from DGP not LLM; no need language model. Do not choose only scenarios where method wins.

## 11. Experiment registry and ablation plan (T06/T08–T10)

Pre-register `EXPERIMENT_PLAN.md` and config hashes on development; change log, budgets. Use `comparison_group_id` same dataset/split/seed/metric/hardware for fair comparisons. Different dataset or evaluation mode separate tables. All compare models with same target/eligible IDs and weights, except deliberately measured sample loss in gap sensitivity clearly report. 

| Experiment | Hypothesis / controlled comparison | Primary metric | Required evidence |
|---|---|---|---|
| E00 | Hand metric/split oracle, synthetic negative controls | exact tests | pytest and failure report |
| E01 | M0/M1/M2/M3 on synthetic dev then frozen final | raw skill/weighted RMSE | run manifests, paired predictions, fold counts |
| E02 | Legacy full-dev prep vs strict fold-local on same K dev; if blocked use synthetic diagnostic but not K claim | difference raw skill and clipping, fitted hashes | same fold IDs, changes from 1 variable at time, no lockbox exposure |
| E03 | Median vs native missing vs + indicators | raw skill/MAE, missing slice | same M3 params/rounds policy |
| E04 | Clip none vs fold-local clip | raw skill/MAE, tails | raw+clipped results, fraction clipped |
| E05 | remove metadata/no-time/horizon categorical | raw skill by horizon/group | matched dataset/feature allowlist |
| E06 | expanding vs rolling vs recency weight | drift slice + overall loss | freeze half-life/window on dev, eval orig weights |
| E07 | pooled vs horizon-specialized | per h + pooled, cost | fallback logs, training budget |
| E08 | public Beijing naive/seasonal/Ridge/LGBM | MAE + MASE per lead | same origin protocol, source/license/hash |
| E09 | LGBM vs CatBoost/XGBoost if available | same primary metric | device/trials/compute documented |
| E10 | drift quantile/calibration | coverage, interval width, pinball | known availability dataset only |
| E11 | full matrix vs true streaming | peak RSS, throughput, parity | same artifact/inputs/hardware, repeated runs |
| E12 | optional sequence model vs LGBM public/synth | MAE/MASE, params/RAM | true windows, train-only normalization |

P0 mandatory E00/E01/E11 small scale; E02 conditional K rights/data; E08 conditional download, otherwise explicit `NOT_RUN`; E03/E04 quick optional if E01 gates done. P1 E02/E03–E10 as resources permit, do not use lockbox repeatedly for each ablation selection: development all variants; pre-register final handful references/candidate(s) and report once. Mark null metrics for NOT_RUN. Research claims based on observed delta and limitations, negative outcomes accepted. Report `best_iteration` and number of samples per fold, selected config prior to final.

## 12. Drift analysis and uncertainty (P1 only, not investment advice)

- Time profile per fixed window (e.g. 50 unique origins or public week), target mean/std observed labels only after arrival, feature missing/unseen, residual mean/MAE/raw skill. Feature drift compare fit reference vs later feature windows: train-defined quantile bins with epsilon smoothing PSI = sum((p-q)log(p/q)), JS or KS diagnostic optional; constant/all-null and sparse categories explicit, min support. Thresholds from dev or conventional heuristic clearly label not guarantees; no statistical p-values treating correlated rows IID. Model monitoring offline simulation, no real production alert claims. If live label availability unknown K, no online retraining or target error monitor at time t. Retrospective labels available for evaluation only. Use plots plus table, distinguish covariate shift, concept shift synthetic known, label distribution shift; cannot infer cause merely from PSI. 
- Quantile models (`objective=quantile`, alpha=.05,.5,.95 for nominal 90% intervals) on known-time public/synth; fit train, choose params inner dev; calibration last chronological slice of dev, separate fit/calibration label eligibility, no lockbox labels. Enforce lower<=upper by sorting endpoints, record crossing frequency; median point may not lie in interval if independently trained, explicitly check. Weighted pinball `rho_tau(e)=e*(tau - I[e<0])`, unweighted primary public; empirical interval coverage `mean(y in [l,u])`, mean width, interval score `u-l + (2/alpha)*(l-y)_+ + (2/alpha)*(y-u)_+`, per horizon and drift window. Handle invalid endpoints separately. 
- Chronological residual calibration (split conformal-inspired): residual score `max(l_i-y_i,y_i-u_i,0)` for calibration rows with available labels before evaluation. Choose finite-sample empirical quantile rank `ceil((n+1)*(1-alpha))` (1-index) if <= n, else no finite bound -> flag `INSUFFICIENT_CALIBRATION`. `interval=[l-q,u+q]`. Under exchangeability standard split conformal marginal guarantee may apply; time-series dependence/drift violates assumption, so report empirical coverage, not distribution-free guarantee. Calibration per horizon if enough samples e.g. >=100 and declared rule else pooled fallback with caveat; group small samples not overclaim. For K unknown label timing only optional offline descriptive interval coverage if appropriate, no causal adaptive claim.
- P2 adaptive conformal-inspired online update for public/synth only: prediction at origin t made with state of residuals whose `available_at <=t` under explicit arrival order; queued predictions, later labels match exact id, update bounded calibration window/alpha (`alpha_{t+1}=clip(alpha_t+gamma*(alpha_target-error_t),eps,1-eps)`; error_t=1 if outside issued interval, update only on label arrival, no future revision; specify if multiple arrivals sort by timestamp/id, fixed gamma dev). Compare static vs rolling vs adaptive under same label delay/seed. This is inspired by ACI, not exact paper replication unless independently implement theorem assumptions; measure coverage-width tradeoff, warmup, delays; no promise coverage guarantees. Source [Gibbs & Candès 2021](https://papers.neurips.cc/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html), [2024 JMLR](https://jmlr.org/papers/v25/22-1218.html). 

## 13. Optional deep learning (P2, only if valid sequence)

TCN with causal Conv1d, dilation [1,2,4,8], kernel3, residual blocks 32/64 channels, last-step pooling plus horizon embedding/site embedding; explicit mask for missing and padded sequence; input `[B,L,F]` with L actual prior time steps (e.g. 48/168 hourly), feature tensor built from observations known <=origin, no centered convolution/future padding. Predict single requested lead with categorical head or vector heads if same target coverage; mask missing targets loss normalized by weights. Compare to Ridge/LGBM on identical valid rows; sequence windows may drop warmup, restrict all models to same IDs for matched comparison and report original coverage. Train-only normalizer, chronological split before windows labels, train label availability, history from earlier observations allowed for val if available. T4: fp32 or tested fp16+GradScaler, no native BF16 assumption; batch64/128 with OOM safe retry recorded, epochs <=20 early stop inner, seed 42/2026, gradient clipping, checkpoint best inner loss, params/FLOPs if measured. CPU tiny network smoke not quality benchmark. PatchTST optional on public/synth actual sequences; cite https://arxiv.org/abs/2211.14730, pin repo/package and license, no external pretrained weights K. Don't blindly use time series foundation models because anonymized features do not form a univariate price sequence; if public foundation model benchmark optional check pretraining contamination, protocol compatibility, license and budget. Do not reshape feature axis as time. No need deep learning if tree results better; document negative result. 

## 14. Memory-efficient inference and artifact engineering (T07/T10)

Legacy script batches `model.predict` but full `.collect()` and full `x_test`. V2 uses actual streaming Parquet/Arrow `ParquetFile.iter_batches` or Polars batched supported API (verify installed version). For stateless row-local inputs, batch transformation and prediction only; write incremental Parquet ledger/CSV temp (public/synth only), bounded RAM, no accumulate full x/preds/ids. Maintain feature order, dtype, frozen transform. For order-sensitive features, input must be globally sorted by origin time and group, if same tick spans batches preserve full tick semantics or enforce strictly previous state; don't external-sort test for competition without permission, K no test. For public/synth build sorted input offline, track source row index, compare by ID. Do not aggregate future in reader. Batch sizes [4096,16384,65536,200000] choose dev/predeclared; `num_threads` cap; separate full-matrix comparator under RAM guard, optional smaller subset if full OOM, never claim unmatched scale improvement. No `read_table` all data in streaming code. Use incremental writer, verify row counts & exact ID uniqueness via on-disk SQLite unique key or sorted source IDs/rolling manifest (bounded memory; avoid Python set of millions if measuring streaming); output order canonical source order or explicitly join, test duplicates/omissions. Atomic final commit after validation; cancellation/error cleans temp or marks resumable safe boundary; no partial success. No auto submission.

Model artifact bundle `manifest.json`, `model.txt` native LGBM, `preprocessor.json`, `feature_manifest.json`, `config_resolved.json`, `metrics_ref.json`, `train_split_sha`, `dependency_lock`, `model_card.md`. Verify namespace, schema/hash/versions, actual model feature names, model digest on load; fail mismatched config; safe file paths, no arbitrary pickle from remote; Ridge arrays/coeff metadata safe inference or joblib only trusted own local artifact with caution; serialize scaler/categories and validate parity. Inference does not access labels or train dataset; only bundle and feature view. `predict --namespace ... --artifact ... --input ... --out ... --batch-size ...`; enforce namespace no cross. P0 separate in-memory vs streaming comparison using same fitted artifact and identical synthetic input (small 50k rows or measured exact count). Full scale P1 1.45M rows/86 float32 features ~0.5GB raw matrix plus copies; memory estimates not measurements. Train memory also measure; not claim streaming training when only inference is streamed. 

Benchmark protocol: fresh subprocess per run to measure RSS including Python imports/data/model, warmup on fixed tiny data before timed segment or separately record cold start; measure wall time end-to-end (open->write verified output), stage read/preprocess/predict/write/validation, model-only throughput optionally. `psutil` poll RSS incl children at ~20–50ms, or OS high-water mark with platform caveat; process tree may double-count shared pages, disclose; Python tracemalloc not enough for native arrays; GPU peak allocated/reserved if applicable, GPU driver memory separate. Record CPU, threads, RAM, disk, file format/compression, model, seed, version, batch size, n, rows/sec, p50/p95 batch latency (not request latency), peak RSS, output bytes, cache state, cold/warm. Run >=3 fresh repeats each if budget; report median/range not cherry-pick; if disk cache controlled impossible label warm/cold assumption. Compare exact rows, predictions by id tolerance atol1e-6 rtol1e-5 (set stricter if appropriate, no widening after seeing errors), metric parity and max abs error, finite outputs. P0 goal lower peak RSS while preserving parity, not guaranteed percentage. If slower due to I/O tradeoff report. Test batch1, last partial, invalid schema, duplicate id, corrupted bundle, unknown category, missing feature, order, empty input (defined error), interrupted write, cross-namespace. P1 optional ONNX export only if tested cat handling and parity; not needed to claim inference efficiency. 

## 15. CLI, configuration, reproducibility (T02–T07)

Implement `python -m forecast_lab ...` or installed `forecast-lab` console entry point with predictable help/exit codes. Names below are required target interfaces, not existing commands. Use paths relative to repo root, resolve config and local data path explicitly, no default download or paid network call, no auto-deploy. Windows PowerShell and Linux commands in docs. Output paths never overwrite existing successful runs. Use one command for CPU smoke end-to-end and one for tests. `--dry-run` prints resolved plan and required resources without reading locked labels or fitting. `--budget-seconds`, `--max-rows`, `--threads`, `--ram-limit-mb` per lane; if capped subset, freeze IDs before scoring and declare subset. For resource enforcement use subprocess timeouts or supported callback; do not pretend a soft RSS monitor is hard limit. Exit gracefully and mark incomplete.

```bash
python -m forecast_lab doctor --config configs/forecast-v2/synthetic_smoke.yaml
python -m forecast_lab generate --config configs/forecast-v2/synthetic_smoke.yaml --out data_local/synthetic_lab/chronoshift_smoke
python -m forecast_lab validate --config configs/forecast-v2/synthetic_smoke.yaml
python -m forecast_lab split --config configs/forecast-v2/synthetic_smoke.yaml --out runs/forecast-v2/synthetic_lab/smoke_split
python -m forecast_lab backtest --config configs/forecast-v2/synthetic_smoke.yaml --models zero,mean,ridge,lgbm --split runs/forecast-v2/synthetic_lab/smoke_split --out runs/forecast-v2/synthetic_lab/smoke_dev
python -m forecast_lab freeze --run runs/forecast-v2/synthetic_lab/smoke_dev --out runs/forecast-v2/synthetic_lab/smoke_frozen
python -m forecast_lab evaluate-final --candidate runs/forecast-v2/synthetic_lab/smoke_frozen --out runs/forecast-v2/synthetic_lab/smoke_final
python -m forecast_lab benchmark-inference --candidate runs/forecast-v2/synthetic_lab/smoke_frozen --config configs/forecast-v2/synthetic_smoke.yaml --out runs/forecast-v2/synthetic_lab/smoke_perf
python -m forecast_lab report --run runs/forecast-v2/synthetic_lab/smoke_final --out runs/forecast-v2/synthetic_lab/smoke_report
python -m pytest tests/forecast_v2 -q
```

`evaluate-final` needs seal; scorer-only final labels accessible to evaluation process, code cannot guarantee truly blind holdout against workspace owner; registry tracks whether exposed. Refuse second evaluation for same dataset lockbox + candidate unless explicit replay with same artifacts hash (no new fit), or new pre-registered candidate set allowed in same one-time final batch. Never block storing failed final rows; if infrastructure failure, allow exact config restart before metric exposure, document. `doctor` no credential print, check disk, packages, GPU optional, data access. `fetch-public` explicit `--dataset beijing_pm25 --accept-license` prior; K only use existing TRAIN path `--train-path` or user-provided `HF_DATA_DIR` and data rights flag. Do not accept arbitrary URLs. `legacy-diagnostic` only on dev split, exits if candidate references final. `validate` does not print final label distribution. `report` regenerates Markdown/JSON from run artifacts, no fabricated plots when no data.

Example config schema (agent may adjust syntax after testing, preserve semantics):

```yaml
schema_version: 2
namespace: SYNTHETIC_LAB
dataset_id: chronoshift_smoke_v1
seed: 42
data:
  raw_dir: data_local/synthetic_lab/chronoshift_smoke
  label_availability: known
  observation_delay_ticks: 0
  label_delay_ticks: 2
  synthetic:
    generator_version: chronoshift-v1
    scenario: STATIONARY
    seed: 101
    groups: 6
    ticks: 240
    leads: [1, 3, 6, 12]
    feature_count: 8
splits:
  final_fraction: 0.15
  dev_folds: [[0.55, 0.70], [0.70, 0.85], [0.85, 1.00]]
  inner_val_fraction: 0.15
  gap_groups: 0
  cutoff: strict_before_val_origin
  exposure_status: synthetic_same_author_locked
features:
  policy: public_asof
  allowed_numeric: [x0, x1, x2, x3, x4, x5, x6, x7]
  categoricals: [series_id, horizon_id]
  include_origin_numeric: false
  imputation: fold_median
  clip: fit_target_percentile_0p1_99p9_buffer10
models:
  names: [zero, mean, ridge, lgbm]
  ridge: {alpha: 1.0}
  lgbm: {num_leaves: 15, max_depth: 4, min_data_in_leaf: 20, learning_rate: 0.05, max_rounds: 150, patience: 20}
  device: cpu
  threads: 4
selection:
  primary_metric: raw_skill
  tie_tolerance: 0.000001
  trial_budget: 1
inference:
  batch_sizes: [4096, 16384]
  parity_atol: 0.000001
  parity_rtol: 0.00001
budget:
  max_seconds: 600
  max_rows: 100000
  max_rss_mb: 2048
```

This smoke config is a design default, not optimal model parameters; verify resource and timing. Strict unknown-field rejection, config hash canonical sorted JSON from YAML parser safe_load. Config `kaggle_train` must declare `label_availability: unknown`, `features.policy: row_local`, `leads: null`, `allow_external_data: false`, `allow_submission: false`, explicit `rights_confirmed` by owner, `historical_exposure`. Public config explicit date splits and timezone. Reject namespace-inconsistent options. Never put access tokens in YAML.

### 15.1 Run manifest and file contracts

`run_manifest.json`: run_id (UTC timestamp+random suffix), created/ended UTC, source commit + dirty diff hash (if dirty, record no private diff content), dependency/OS/hardware versions, deterministic flags/seeds, namespace+dataset manifest sha, config sha, split sha, fit IDs sha, model backend actual/requested, stage status, resource bounds, per-fold metrics/prediction/model refs, exposure role, warnings, failure reasons. `attempts.jsonl`: per-stage fold/model/seed attempt_id, begin/end, exit/error type, retry reason, device fallback. `metrics.json` summary plus per-fold/per-slice JSON/Parquet; `predictions.parquet` per model fold; `fit_artifacts/`, `candidate_seal.json`, `performance.json`, `report.md`, `checksums.sha256`. Do not include secrets, raw private data or signed URLs. All paths validated relative to run dir. `RUN_REGISTRY.jsonl` append-only pointers and statuses (do not add large artifacts to git). Hash validation on resume; record artifact schema version; read-only scorer join. Report table from metric file not text hallucination. One run ID per configuration; comparison script exact split/row/mode checks and rejects incomparable namespace, dataset hash or metric version. 

### 15.2 Benchmark figures/report

English README + `BENCHMARK_REPORT.md` with dated version and hardware, data cards and license, problem and nonclaims; table showing each model + fold count + row count + primary metric + fold dispersion + raw skill/score/weighted error (K), MAE/MASE (public), model size/RSS/train sec; clearly label synthetic. Plot actual values only: walk-forward timeline with boundaries, residual over time, horizon errors + denominators, drift vs loss, memory/throughput tradeoff, interval coverage/width if done. Generate plots offline from artifacts, save PNG/SVG; add accessible textual tables. No fake leaderboard graphics. Missing metrics use `NOT_RUN` or `BLOCKED_DATA`, not 0. If no training data permitted, README retains historical competition result and says V2 evaluated synthetic only. 

## 16. Testing and security/reliability (T02–T07)

| Test layer | Required cases |
|---|---|
| Unit metric | hand vector, random finite vector vs independent scalar reference, zero predictions, score clipping, zero/negative weights, zero target energy, NaN/Inf, exact join coverage, pooled vs average; unequal fold sizes |
| Schema | duplicate ID/natural key, missing feature/target, type overflow, unexpected columns/feature_target, missing category vs unseen, all-null, +/-Inf, strings, time parsing, wrong namespace and forbidden fields |
| Split | repeated time across series, missing ticks, no row split, no overlaps, purge known target availability, unknown K horizon not used, tail coverage, empty fold, inner and outer isolation, deterministic manifest |
| Preprocess | median/vocab/scaler/clip train-only; future suffix + val label perturbation; native missing/zero; serialize/reload, column order, unknown category and cardinality |
| As-of | lag exact time, no centered/future fill, label delay, late arrival, same tick policy, group reset, missing observation, duplicate IDs, cold start, known calendar only; oracle independent |
| Models | real tiny LGBM/Ridge fit finite output, seed/serialization parity, correct weight effect, early stop inner not outer, model error not silently fallback, model input excludes target and weight |
| Inference | full vs streamed by ID parity, batch boundary and final batch, cancellation/error cleanup, wrong artifact hash, duplicate and missing ids, input order rejection when needed, no labels loaded, memory bounded on generated input |
| Evaluation | missing failed folds status, no favorable subsets, frozen run mismatch, no lockbox refit, metric undefined, report exact source, no fake score on blocked model |
| Rights | no test access/no auto submission in K V2; external artifacts forbidden K; no download default; path traversal zip safety; no secrets in logs; raw data ignored |
| Integration | fresh clone CPU smoke, repeat generation hash, backtest/freeze/final/report, CLI dry run, CI no secrets/no external datasets, include negative control tests fail as expected |

Use pytest parameterization and tiny data. CI GitHub Actions CPU-only on pull request/push to candidate branch if user approves later; local validation first. Pin action/dependency versions based on actual available releases, no remote actions initiated by agent without approval. CI runtime target <5min on tiny fixture, measured not guaranteed; matrix at least Linux Python tested, Windows optional after verifying. `ruff`/format optional, avoid mass reformat legacy. Add `.gitignore` for `data_local`, runs, .env, secrets, caches, models/checkpoints; existing tracked `.pyc` remove from candidate only after baseline preserved and note change. `git diff --check`, `git status`, `python -m pytest`, actual smoke CLI. Unit pass counts logged not equivalent ML performance. No tests asserting improvement on stochastic model unless stable known synthetic noise-free toy; assert correctness/invariants and record quality as metric.

Security: no trade execution or broker API. No private finance dataset, no network by default. No loading unknown model pickles or unsafe remote code. Dataset path guard, safe archive extraction, verify license/download hash, limits. Keys via user environment, never read/print unrelated secrets; no Kaggle test data or credential transfer. Report aggregate only for restricted data; no leaking labels or raw examples in public benchmark. No external paid downloads; ask approval only if necessary; otherwise CPU lane. If repo has company files or teammates' private data, don't upload; user approval needed for sharing. 

## 17. Task gates and exact definition of done

The JSON task graph is authoritative for task IDs/dependencies. Agent may adjust paths/interfaces in `DECISIONS.md` only if needed and preserve scientific invariants. Each task deliverable must contain `status: PASS|PARTIAL|BLOCKED|FAIL|NOT_RUN`, test/command and exit code, source diff, artifact path/hash, measured vs planned, next dependencies. A gate can pass on CPU lane with explicitly conditional K/public work blocked; must not claim blocked data track passed. If user has 1–2 hours, complete T00–T04 and minimum synthetic metric smoke; if more, finish T05–T07. Avoid starting P2 before P0 proof.

### G0 — Audit / freeze (T00,T01)
- Verify commit/worktree, baseline hash, paths, leaderboard and rules citations, rights/availability, env probe. No actual Kaggle test read. Baseline history byte hashes unchanged. Exposure status explicit. Reproduce at least two static issues with small fixtures (full-data median/clip/vocab and false streaming definition). Write audit and plan. PASS means verified evidence or blocker, not all source issues fixed.

### G1 — Temporal data correctness (T02,T03,T04)
- Schema/registry/synthetic small generator and independent oracle; split planner strict group-time, known availability purge, K unknown availability guard. Transformer fold-local and artifact. At least negative control future-data tests detect intentional leakage, and valid pipeline passes. No label test contamination. CPU CI fixtures runnable. PASS requires exact metric and split invariant tests, not merely code written.

### G2 — Real-model benchmark (T05,T06)
- Actual CPU baseline fits zero/mean/Ridge/LightGBM on synthetic with same splits. Predictions ledger, weighted metrics, report, error statuses, freeze and final eval of predeclared models. E00/E01 outputs. Compare dev only, report final once; no improvement requirement. K dev comparison only if authorized TRAIN; report blocked otherwise. Public Beijing pilot if feasible, separate namespace. Include one no-leakage audit summary and failed-run example. PASS core CPU research lane; track-specific state separate.

### G3 — Reproducible release (T07)
- Model artifact safe save/load, true streaming input and parity tests + measured performance on synthetic. README, reproducibility guide, dataset/model cards, benchmark report, CV evidence, license notes, CI tests. Preserve baseline files and exact historical claims. Verify zip/fresh environment if available; if no actual fresh clone, document local run only. P0 release status not production-ready. 

### G4 — Robustness and external validation (T08,T09,T10)
- If resources, expand scenarios, compare native missing/clipping/meta/time/horizon specialists/recency and CatBoost; pre-register, same split, negative results retained. Beijing full or pilot declared, optional UCI electricity with resource check. Drift/paired block bootstrap and actual inference scale benchmark. PASS per completed experiment only, not force all optional datasets. K no external mixing.

### G5 — Uncertainty / advanced modeling (T11,T12,T13)
- Quantile/static calibration, known label availability, actual coverage & width; optional adaptive or sequence model only after valid data, T4 resources and compute budget. Model comparison honest. Final documentation update and review of limitations, not speculative claims. Skip when no value. 

## 18. Priority by available time and resource budget

**Priority A (first useful commit):** 20–40min audit baseline/rights and schema, 1–2h split+fold-local preprocessing+invariants, 1–2h real synthetic baseline/metrics, 45–90min artifacts+streaming+README; estimates illustrative, agent report actual elapsed, no promise. If K data accessible, run a small predeclared dev time subset on CPU, document subset, full scale may take longer; not mandatory. No tuning on final. Public Beijing download only after rights and disk, then small subset real benchmark as distinct track. P0 CPU threads ≤ min(4, available); smoke budget target ≤600s, process memory target ≤2GB subject to hardware. If resources insufficient shrink config before run, new ID, no compare across mismatched scales. Kaggle T4 optional P1/P2; do not assume native BF16, GPU build or unlimited session. Limit concurrent model jobs to 1 heavy process to avoid OOM; no install driver/system changes. 

**When time is limited:** finish robust split/metric tests and real CPU synthetic results before any UI, deep learning, API, model serving, MLflow. Value to recruiters is evidence of engineering and scientific judgment, not framework count. Public pilot more valuable than 10 half-implemented algorithms. If model quality not better, report what changed and why; reproducible honest negative result is useful.

## 19. Research interpretation and CV evidence

Create `CV_EVIDENCE.md`: claim ID, status `VERIFIED|PARTIAL|NOT_READY`, exact English bullet, user's contribution (not assumed), code/commit, dataset/namespace, split type/exposure, benchmark artifact hash, denominator, comparator, metric and units, date/hardware, limitation. Distinguish team competition result and personal V2 work. Include prior verified competition result: `Team TIU ranked 7th of 982 teams (private score 0.1748) in Kaggle's Hedge fund - Time series forecasting competition` if user's membership confirmed. No prize, alpha, performance on money or leaderboard improvement claim. Historical score vs strict retrospective evaluation incomparable. 

Target bullets (only activate after proof):
- Designed a time-aware evaluation pipeline with fold-local preprocessing, grouped walk-forward validation, explicit label-availability policies, and future-data perturbation tests for multi-horizon regression.
- Benchmarked weighted linear and gradient-boosted models on [N] held-out forecast instances under matched temporal evaluation conditions, reporting normalized weighted error and horizon-level performance.
- Built a deterministic synthetic forecasting testbed spanning [S] regime-shift scenarios and [G] series groups, with delayed-label controls and leakage regression tests.
- Implemented streaming Parquet inference with reproducible model bundles, preserving prediction parity over [N] rows while reducing measured peak RSS from [A] MB to [B] MB on [hardware].
- Evaluated time-series models on [verified public dataset], comparing [baseline] and [candidate] across [H] forecast leads with chronological splits and per-horizon error metrics.
- (P1 if proven) Compared expanding/rolling/recency-weighted models under controlled regime shifts and reported coverage/width trade-offs for chronological prediction intervals.

No metric placeholders in actual CV. Claim `production` only if truly deployed and validated; otherwise research-grade/engineering prototype. Report limitations: Kaggle horizon codes/unknown label availability, historical exposure, external tasks nonfinancial, synthetic DGP simplified, small seeds, possible model/device nondeterminism, dataset rights, missing infrastructure. Portfolio README quickstart should work from fresh clone CPU synthetic; actual run logs (sanitized) and diagrams. Interview notes: leakage vs overfitting; group-wise split; why known horizon not same as code; normalized zero baseline metric; early stopping isolation; category encoding; evidence for memory vs batching; model selection when performance fails; conditional/strict conformal guarantee; reason not to use transformer blindly. User must understand each contribution, not merely send agent output.

## 20. References (verified public sources and implementation reading list)

Verified 2026-12-05:
1. Official Kaggle [overview](https://www.kaggle.com/competitions/ts-forecasting), [data](https://www.kaggle.com/competitions/ts-forecasting/data), [rules](https://www.kaggle.com/competitions/ts-forecasting/rules), [private leaderboard](https://www.kaggle.com/competitions/ts-forecasting/leaderboard). Use exact metric and restriction; keep score historic.
2. sklearn [TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html): expanding time folds and gap; row-based split not sufficient for panel; adapt on groups and availability.
3. LightGBM [Advanced Topics](https://lightgbm.readthedocs.io/en/stable/Advanced-Topics.html) (native missing, category encoding), [Parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html), [Installation Guide](https://lightgbm.readthedocs.io/en/latest/Installation-Guide.html). Check docs for pinned version; CPU/CUDA/OpenCL differ, no GPU promise.
4. Arrow [ParquetFile.iter_batches](https://arrow.apache.org/docs/python/generated/pyarrow.parquet.ParquetFile.html) for bounded input streaming; exact API test in env.
5. Chen, S. (2017), [Beijing Multi-Site Air Quality](https://doi.org/10.24432/C5RK5G), CC BY 4.0, UCI. [Dataset metadata](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data).
6. Trindade, A. (2015), [ElectricityLoadDiagrams20112014](https://doi.org/10.24432/C58C86), CC BY 4.0, [UCI metadata](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014).
7. [Monash Forecasting Repository](https://forecastingdata.org/) and [Monash Time Series Forecasting Archive](https://arxiv.org/abs/2105.06643). Check per-dataset license, split/horizon and official protocol. 
8. Gibbs & Candès, Adaptive Conformal Inference Under Distribution Shift, [NeurIPS 2021](https://papers.neurips.cc/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html); [Conformal Inference for Online Prediction with Arbitrary Distribution Shifts, JMLR 2024](https://jmlr.org/papers/v25/22-1218.html). Research basis for optional adaptive uncertainty, not blanket coverage claim.
9. Nie et al., [PatchTST](https://arxiv.org/abs/2211.14730), actual temporal patches; optional P2 public/synth. Don't treat anonymized feature vector as time series.
10. [Project repo](https://github.com/Vie-is-mee/Hedge-fund_Time-series-forecasting), [legacy script](https://github.com/Vie-is-mee/Hedge-fund_Time-series-forecasting/blob/main/src/train_predict.py), [technical notes](https://github.com/Vie-is-mee/Hedge-fund_Time-series-forecasting/blob/main/docs/technical_notes.md). Agent should record exact local revision and read full notebook before legacy reproduction.

**Final nonclaims:** No repo mutation or code/dataset experiments were performed in producing this specification. Actual dataset access, file hashes, versions, hardware, license confirmation, numerical results, and role ownership must be checked during execution. Architecture and split sizes, experiment grids, scenarios and resource targets are proposed defaults. Correct them when evidence warrants, not to improve apparent results. POSEIDON and other repos out of scope.
