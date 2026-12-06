"""Offline DatasetRegistry, rights gate, and strict schema/manifest validator.

Security & leakage guarantees:
- Offline by default; refuses unknown rights or cross-namespace access.
- `validate_dataset_dir` validates forecast_inputs + availability mechanically
  WITHOUT printing or exposing locked final label distributions.
- Rejects duplicate IDs, duplicate natural keys (series_id, origin_time, horizon_id),
  forbidden predictor columns, negative weights, non-finite weights, and
  KAGGLE_TRAIN_ONLY horizon-as-lead misuse.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from forecast_lab.config import ExperimentConfig
from forecast_lab.contracts import (
    AvailabilityPolicy,
    DataRightsError,
    DatasetManifest,
    DatasetSpec,
    LeakageViolationError,
    Namespace,
    NamespaceViolationError,
    RunStatus,
    SchemaContractError,
    assert_predictor_allowlist_safe,
    assert_same_namespace,
    atomic_write_json,
    sha256_arrow_table_logical,
    sha256_file,
    utc_now_iso,
)
from forecast_lab.features.asof import assert_asof_monotonic_audit

ADAPTER_VERSION = "2.0.0"

REQUIRED_INPUT_COLS = {"id", "series_id", "origin_time", "horizon_id"}
REQUIRED_AVAIL_COLS = {
    "id",
    "series_id",
    "origin_time",
    "horizon_id",
    "lead_steps",
    "target_time",
    "label_available_at",
    "has_valid_label",
}
REQUIRED_LABEL_COLS = {"id", "y", "sample_weight"}


def built_in_dataset_specs() -> dict[str, DatasetSpec]:
    """Static offline dataset registry with explicit verified rights metadata."""
    return {
        "chronoshift_smoke_v1": DatasetSpec(
            namespace=Namespace.SYNTHETIC_LAB.value,
            dataset_id="chronoshift_smoke_v1",
            source_uri="local://synthetic/chronoshift-v1",
            source_revision="chronoshift-v1",
            license_id_or_terms="MIT-compatible-project-authored",
            license_verified_on="2026-12-05",
            use_allowed=True,
            redistribution_allowed=True,
            download_mode="local_generator",
            raw_paths=["data_local/synthetic_lab/chronoshift_smoke"],
            expected_hashes={},
            timezone="NONE_DISCRETE_TICK",
            time_unit="tick",
            schema_map={"origin_time": "origin_time", "series_id": "series_id", "horizon_id": "horizon_id"},
            features=["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"],
            weight_policy="deterministic_group_horizon_eval_only",
            label_availability_policy="known",
            known_future_covariates=[],
            forbidden_columns=["id", "y", "sample_weight", "target_time", "label_available_at", "true_signal", "regime_id"],
            partition_strategy="chronological_unique_origin_groups",
            exposure_status="synthetic_same_author_locked",
            synthetic_seed=101,
            synthetic_version="chronoshift-v1",
        ),
        "beijing_pm25": DatasetSpec(
            namespace=Namespace.PUBLIC_FORECAST.value,
            dataset_id="beijing_pm25",
            source_uri="https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip",
            source_revision="UCI-501-PRSA2017_Data_20130301-20170228",
            license_id_or_terms="CC-BY-4.0 (Song Chen, 2017; DOI:10.24432/C5RK5G)",
            license_verified_on="2026-12-05",
            use_allowed=True,
            redistribution_allowed=False,
            download_mode="explicit_opt_in_https",
            raw_paths=["data_local/public_forecast/beijing_pm25"],
            expected_hashes={},
            timezone="Asia/Shanghai",
            time_unit="hour_tick",
            schema_map={"origin_time": "origin_time", "series_id": "station", "horizon_id": "horizon_id"},
            features=["TEMP", "PRES", "DEWP", "RAIN", "WSPM", "PM2.5_current"],
            weight_policy="uniform_1",
            label_availability_policy="known",
            known_future_covariates=["hour_sin", "hour_cos", "dow_sin", "dow_cos"],
            forbidden_columns=["id", "y", "sample_weight", "target_time", "label_available_at"],
            partition_strategy="fixed_chronological_dates",
            exposure_status="public_benchmark_locked_final",
        ),
        "kaggle_ts_forecasting_train": DatasetSpec(
            namespace=Namespace.KAGGLE_TRAIN_ONLY.value,
            dataset_id="kaggle_ts_forecasting_train",
            source_uri="https://www.kaggle.com/competitions/ts-forecasting/data",
            source_revision="post-competition-train-only",
            license_id_or_terms="Kaggle Competition Rules (train-only retrospective research; no external data; no test access)",
            license_verified_on="2026-12-05",
            use_allowed=False,
            redistribution_allowed=False,
            download_mode="manual_user_authorized_local_path",
            raw_paths=["data_local/kaggle_train_only/train.parquet"],
            expected_hashes={},
            timezone="NONE_ANONYMIZED_TS_INDEX",
            time_unit="ts_index",
            schema_map={"origin_time": "ts_index", "horizon_id": "horizon"},
            features=[f"feature_{i}" for i in range(86)],
            weight_policy="source_weight_eval_and_loss_only",
            label_availability_policy="unknown",
            known_future_covariates=[],
            forbidden_columns=["id", "y_target", "weight", "target_time", "label_available_at"],
            partition_strategy="chronological_unique_origin_groups",
            exposure_status="retrospective_historically_exposed",
        ),
    }


def check_dataset_rights(cfg: ExperimentConfig) -> dict[str, Any]:
    """Verify rights & namespace rules before opening dataset files."""
    ns = Namespace(cfg.namespace)
    if ns == Namespace.KAGGLE_TRAIN_ONLY:
        if not cfg.kaggle or not cfg.kaggle.get("rights_confirmed", False):
            raise DataRightsError(
                "KAGGLE_TRAIN_ONLY requires explicit owner rights_confirmed=true and local train.parquet.",
                status=RunStatus.BLOCKED_RIGHTS,
            )
        train_path = Path(str(cfg.kaggle.get("train_path", "")))
        if not train_path.exists():
            raise DataRightsError(
                f"KAGGLE_TRAIN_ONLY train.parquet not found at '{train_path}'. "
                "Do not download test.parquet or substitute external data.",
                status=RunStatus.BLOCKED_DATA,
            )
        return {
            "namespace": ns.value,
            "use_allowed": True,
            "redistribution_allowed": False,
            "allow_external_data": False,
            "allow_submission": False,
            "source_policy": "authorized_local_train_only",
        }
    if ns == Namespace.SYNTHETIC_LAB:
        return {
            "namespace": ns.value,
            "use_allowed": True,
            "redistribution_allowed": True,
            "source_policy": "self_authored_synthetic_chronoshift",
        }
    if ns == Namespace.PUBLIC_FORECAST:
        if not cfg.rights.get("use_allowed", False):
            raise DataRightsError(
                "PUBLIC_FORECAST config must explicitly record verified rights.use_allowed=true and license_id.",
                status=RunStatus.BLOCKED_RIGHTS,
            )
        return dict(cfg.rights)
    raise NamespaceViolationError(f"Unsupported namespace: {cfg.namespace}")


def _assert_unique_keys(
    ids: list[str],
    series_ids: list[str],
    origins: np.ndarray,
    horizons: list[str],
    context: str,
) -> None:
    if len(ids) == 0:
        raise SchemaContractError(f"{context}: empty table (0 rows).")
    id_counts = Counter(ids)
    dup_ids = [k for k, v in id_counts.items() if v > 1]
    if dup_ids:
        raise SchemaContractError(
            f"{context}: found {len(dup_ids)} duplicate id value(s) (total rows={len(ids)}, unique={len(id_counts)})."
        )
    nat_keys = list(zip(series_ids, origins.tolist(), horizons))
    nat_counts = Counter(nat_keys)
    dup_nat = sum(1 for v in nat_counts.values() if v > 1)
    if dup_nat > 0:
        raise SchemaContractError(
            f"{context}: found {dup_nat} duplicate natural key (series_id, origin_time, horizon_id)."
        )


def validate_dataset_dir(
    cfg: ExperimentConfig,
    raw_dir: str | Path | None = None,
    *,
    write_manifest: bool = True,
) -> DatasetManifest:
    """Validate canonical V2 dataset directory and produce DatasetManifest.

    Note: Checks labels.parquet strictly for mechanical schema, exact ID alignment,
    and non-negative/finite weights WITHOUT exposing or printing target distributions.
    """
    rights = check_dataset_rights(cfg)
    data_dir = Path(raw_dir) if raw_dir is not None else Path(cfg.raw_dir)
    if not data_dir.exists():
        raise DataRightsError(
            f"Dataset directory does not exist: {data_dir}",
            status=RunStatus.BLOCKED_DATA,
        )

    # Check scenario/dataset manifest namespace if present
    scen_manifest_path = data_dir / "scenario_manifest.json"
    if scen_manifest_path.exists():
        with scen_manifest_path.open("r", encoding="utf-8") as fh:
            sm = json.load(fh)
        if "namespace" in sm:
            assert_same_namespace(cfg.namespace, sm["namespace"], "scenario_manifest.json")

    fi_path = data_dir / "forecast_inputs.parquet"
    av_path = data_dir / "availability.parquet"
    lbl_path = data_dir / "labels.parquet"
    for req_p in (fi_path, av_path, lbl_path):
        if not req_p.exists():
            raise SchemaContractError(f"Required dataset table missing: {req_p.name} in {data_dir}")

    fi = pq.read_table(fi_path)
    av = pq.read_table(av_path)
    lbl = pq.read_table(lbl_path)

    # 1. Column presence & forbidden leak check in forecast_inputs
    fi_cols = set(fi.column_names)
    missing_fi = REQUIRED_INPUT_COLS - fi_cols
    if missing_fi:
        raise SchemaContractError(f"forecast_inputs.parquet missing required columns: {sorted(missing_fi)}")

    # Ensure no scorer-only target/weight/oracle columns snuck into forecast_inputs.parquet
    forbidden_in_inputs = fi_cols & {"y", "y_target", "sample_weight", "weight", "true_signal", "regime_id", "label_available_at"}
    if forbidden_in_inputs:
        raise LeakageViolationError(
            f"Forbidden label/weight/oracle column(s) found inside forecast_inputs.parquet: {sorted(forbidden_in_inputs)}"
        )

    # Validate configured predictor allowlist exists and is safe
    declared_predictors = list(cfg.features.allowed_numeric) + list(cfg.features.categoricals)
    if cfg.features.include_origin_numeric:
        declared_predictors.append("origin_time")
    assert_predictor_allowlist_safe(declared_predictors)
    missing_pred = [c for c in declared_predictors if c not in fi_cols]
    if missing_pred:
        raise SchemaContractError(
            f"Configured predictor column(s) missing from forecast_inputs.parquet: {missing_pred}"
        )

    # 2. Validate availability table schema and alignment
    av_cols = set(av.column_names)
    missing_av = REQUIRED_AVAIL_COLS - av_cols
    if missing_av:
        raise SchemaContractError(f"availability.parquet missing required columns: {sorted(missing_av)}")

    lbl_cols = set(lbl.column_names)
    missing_lbl = REQUIRED_LABEL_COLS - lbl_cols
    if missing_lbl:
        raise SchemaContractError(f"labels.parquet missing required columns: {sorted(missing_lbl)}")

    # Row count and exact ID set checks
    fi_ids = [str(x) for x in fi["id"].to_pylist()]
    fi_series = [str(x) for x in fi["series_id"].to_pylist()]
    fi_origins = fi["origin_time"].to_numpy(zero_copy_only=False)
    if not np.issubdtype(fi_origins.dtype, np.integer):
        raise SchemaContractError(f"origin_time must be integer dtype, got {fi_origins.dtype}")
    fi_origins = fi_origins.astype(np.int64, copy=False)
    fi_horizons = [str(x) for x in fi["horizon_id"].to_pylist()]
    _assert_unique_keys(fi_ids, fi_series, fi_origins, fi_horizons, "forecast_inputs.parquet")

    av_ids = [str(x) for x in av["id"].to_pylist()]
    lbl_ids = [str(x) for x in lbl["id"].to_pylist()]
    if set(av_ids) != set(fi_ids) or len(av_ids) != len(fi_ids):
        raise SchemaContractError("availability.parquet IDs do not exactly match forecast_inputs.parquet IDs.")
    if set(lbl_ids) != set(fi_ids) or len(lbl_ids) != len(fi_ids):
        raise SchemaContractError("labels.parquet IDs do not exactly match forecast_inputs.parquet IDs.")

    # 3. Validate availability policy semantics
    avail_policy = AvailabilityPolicy(cfg.label_availability)
    lead_list = av["lead_steps"].to_pylist()
    target_t_list = av["target_time"].to_pylist()
    avail_t_list = av["label_available_at"].to_pylist()
    av_orig_list = av["origin_time"].to_pylist()
    has_valid_list = [bool(x) for x in av["has_valid_label"].to_pylist()]

    if avail_policy == AvailabilityPolicy.UNKNOWN:
        if any(x is not None for x in lead_list):
            raise LeakageViolationError(
                "availability_policy='unknown' (e.g. KAGGLE_TRAIN_ONLY) requires lead_steps to be null."
            )
    else:
        for orig_t, lead_s, tgt_t, lab_t in zip(av_orig_list, lead_list, target_t_list, avail_t_list):
            if lead_s is None or int(lead_s) <= 0:
                raise SchemaContractError("Known availability requires positive integer lead_steps.")
            if tgt_t is None or int(tgt_t) != int(orig_t) + int(lead_s):
                raise SchemaContractError(
                    f"target_time mismatch: expected {int(orig_t) + int(lead_s)}, got {tgt_t}"
                )
            if lab_t is None or int(lab_t) < int(tgt_t):
                raise LeakageViolationError(
                    f"Illegal label_available_at={lab_t} < target_time={tgt_t}"
                )

    # 4. As-of audit if feature_max_source_time is present
    if "feature_max_source_time" in fi_cols:
        max_src = fi["feature_max_source_time"].to_numpy(zero_copy_only=False).astype(np.int64)
        assert_asof_monotonic_audit(fi_origins, max_src)

    # 5. Mechanical numeric feature checks (missing rate & non-finite counts)
    missing_rates: dict[str, float] = {}
    nonfinite_counts: dict[str, int] = {}
    n_rows = int(fi.num_rows)
    for col in cfg.features.allowed_numeric:
        arr = fi[col].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        n_nan = int(np.isnan(arr).sum())
        n_inf = int(np.isinf(arr).sum())
        missing_rates[col] = round(n_nan / max(1, n_rows), 6)
        nonfinite_counts[col] = n_inf

    # 6. Mechanical label & weight validity check (NO target distribution logged!)
    w_arr = lbl["sample_weight"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    if not np.all(np.isfinite(w_arr)):
        raise SchemaContractError("labels.parquet contains non-finite sample_weight values.")
    if np.any(w_arr < 0.0):
        raise SchemaContractError("labels.parquet contains negative sample_weight values.")
    y_arr = lbl["y"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    if np.any(np.isinf(y_arr)):
        raise SchemaContractError("labels.parquet contains +/-Inf target values.")

    # Verify has_valid_label agrees mechanically with finite y
    lbl_valid_by_id = {lid: bool(np.isfinite(yv)) for lid, yv in zip(lbl_ids, y_arr)}
    for aid, flag in zip(av_ids, has_valid_list):
        if lbl_valid_by_id[aid] != flag:
            raise SchemaContractError(
                f"has_valid_label mismatch for id='{aid}' between availability.parquet and labels.parquet."
            )

    uniq_origins = sorted(set(fi_origins.tolist()))
    origin_min = int(uniq_origins[0])
    origin_max = int(uniq_origins[-1])
    expected_span = origin_max - origin_min + 1
    origin_gap_count = int(expected_span - len(uniq_origins))
    horizon_dist = dict(sorted(Counter(fi_horizons).items()))
    valid_cnt = int(sum(has_valid_list))

    manifest = DatasetManifest(
        schema_version="2.0",
        namespace=cfg.namespace,
        dataset_id=cfg.dataset_id,
        created_utc=utc_now_iso(),
        adapter_version=ADAPTER_VERSION,
        raw_hashes={
            "forecast_inputs.parquet": sha256_file(fi_path),
            "availability.parquet": sha256_file(av_path),
            "labels.parquet": sha256_file(lbl_path),
        },
        raw_bytes={
            "forecast_inputs.parquet": fi_path.stat().st_size,
            "availability.parquet": av_path.stat().st_size,
            "labels.parquet": lbl_path.stat().st_size,
        },
        logical_hashes={
            "forecast_inputs.parquet": sha256_arrow_table_logical(fi, ["origin_time", "series_id", "horizon_id", "id"]),
            "availability.parquet": sha256_arrow_table_logical(av, ["origin_time", "series_id", "horizon_id", "id"]),
            "labels.parquet": sha256_arrow_table_logical(lbl, ["id"]),
        },
        row_count=n_rows,
        valid_label_count=valid_cnt,
        missing_label_count=n_rows - valid_cnt,
        unique_id_count=len(fi_ids),
        unique_series_count=len(set(fi_series)),
        unique_origin_count=len(uniq_origins),
        origin_min=origin_min,
        origin_max=origin_max,
        origin_gap_count=origin_gap_count,
        horizon_distribution=horizon_dist,
        missing_feature_rates=missing_rates,
        nonfinite_feature_counts=nonfinite_counts,
        label_availability_status=cfg.label_availability,
        exposure_status=cfg.splits.exposure_status,
        rights_record=rights,
        input_file_order=["forecast_inputs.parquet", "availability.parquet", "labels.parquet"],
    )
    if write_manifest:
        atomic_write_json(data_dir / "dataset_manifest.json", manifest.to_dict())
    return manifest
