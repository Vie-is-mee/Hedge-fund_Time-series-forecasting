"""Core contracts, namespaces, exceptions, atomic I/O, and canonical hashing."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


class Namespace(str, Enum):
    SYNTHETIC_LAB = "SYNTHETIC_LAB"
    KAGGLE_TRAIN_ONLY = "KAGGLE_TRAIN_ONLY"
    PUBLIC_FORECAST = "PUBLIC_FORECAST"


class AvailabilityPolicy(str, Enum):
    KNOWN = "known"
    UNKNOWN = "unknown"


class FeaturePolicy(str, Enum):
    PUBLIC_ASOF = "public_asof"
    ROW_LOCAL = "row_local"


class RunStatus(str, Enum):
    PLANNED = "PLANNED"
    VALIDATING = "VALIDATING"
    SPLIT_FROZEN = "SPLIT_FROZEN"
    TRAINING = "TRAINING"
    DEV_EVALUATED = "DEV_EVALUATED"
    CANDIDATE_FROZEN = "CANDIDATE_FROZEN"
    LOCKBOX_EVALUATED = "LOCKBOX_EVALUATED"
    REPORTED = "REPORTED"
    BLOCKED_DATA = "BLOCKED_DATA"
    BLOCKED_RIGHTS = "BLOCKED_RIGHTS"
    BLOCKED_RESOURCE = "BLOCKED_RESOURCE"
    INVALID_SCHEMA = "INVALID_SCHEMA"
    INVALID_SPLIT = "INVALID_SPLIT"
    FIT_ERROR = "FIT_ERROR"
    PREDICT_ERROR = "PREDICT_ERROR"
    INVALID_METRIC = "INVALID_METRIC"
    CANCELLED = "CANCELLED"
    NOT_RUN = "NOT_RUN"


class EngineKind(str, Enum):
    REAL_MODEL = "REAL_MODEL"
    RULE_BASELINE = "RULE_BASELINE"
    MOCK_TEST = "MOCK_TEST"
    LEGACY_DIAGNOSTIC = "LEGACY_DIAGNOSTIC"


# Columns strictly forbidden from ever entering a model predictor allowlist.
FORBIDDEN_PREDICTOR_COLUMNS: frozenset[str] = frozenset(
    {
        "id",
        "y",
        "y_target",
        "target",
        "weight",
        "sample_weight",
        "target_time",
        "label_available_at",
        "feature_max_source_time",
        "has_valid_label",
        "partition",
        "source_row_index",
        "dataset_namespace",
        "dataset_id",
        "schema_version",
        "content_sha256",
        "scenario_id",
        "regime_id",
        "corruption_tag",
        "true_signal",
        "future_target_proxy",
    }
)

# Forbidden substring patterns indicating leaked label/target metadata.
FORBIDDEN_PREDICTOR_PATTERNS: tuple[str, ...] = (
    "y_target",
    "label_available",
    "target_time",
    "true_signal",
    "future_target",
    "feature_target",
    "sample_weight",
)


class ForecastLabError(Exception):
    """Base error carrying a structured RunStatus code."""

    status: RunStatus = RunStatus.INVALID_SCHEMA

    def __init__(self, message: str, status: RunStatus | None = None) -> None:
        super().__init__(message)
        if status is not None:
            self.status = status


class ConfigContractError(ForecastLabError):
    status = RunStatus.INVALID_SCHEMA


class SchemaContractError(ForecastLabError):
    status = RunStatus.INVALID_SCHEMA


class NamespaceViolationError(ForecastLabError):
    status = RunStatus.BLOCKED_RIGHTS


class DataRightsError(ForecastLabError):
    status = RunStatus.BLOCKED_RIGHTS


class SplitContractError(ForecastLabError):
    status = RunStatus.INVALID_SPLIT


class LeakageViolationError(ForecastLabError):
    status = RunStatus.INVALID_SCHEMA


class ModelFitError(ForecastLabError):
    status = RunStatus.FIT_ERROR


class PredictContractError(ForecastLabError):
    status = RunStatus.PREDICT_ERROR


class MetricContractError(ForecastLabError):
    status = RunStatus.INVALID_METRIC


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_run_id(prefix: str = "run") -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{ts}_{uuid.uuid4().hex[:8]}"


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize to canonical strict JSON (rejects NaN/Inf)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_string_list(items: Iterable[str]) -> str:
    h = hashlib.sha256()
    for item in items:
        h.update(str(item).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def sha256_arrow_table_logical(table: pa.Table, sort_cols: list[str] | None = None) -> str:
    """Compute a deterministic SHA-256 over logical row contents of an Arrow table.

    Independent of Parquet writer timestamps/compression metadata.
    """
    if sort_cols:
        table = table.sort_by([(c, "ascending") for c in sort_cols])
    h = hashlib.sha256()
    schema_sig = [(f.name, str(f.type)) for f in table.schema]
    h.update(canonical_json_bytes(schema_sig))
    h.update(b"\n")
    for col_name in table.column_names:
        col = table[col_name]
        h.update(col_name.encode("utf-8"))
        h.update(b":")
        arr = col.combine_chunks()
        if pa.types.is_floating(arr.type):
            np_arr = arr.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            # Normalize -0.0 to +0.0 and NaN payloads to canonical NaN for cross-run stability.
            norm = np.where(np_arr == 0.0, 0.0, np_arr)
            norm = np.where(np.isnan(norm), np.nan, norm)
            h.update(norm.tobytes())
        elif pa.types.is_boolean(arr.type):
            null_mask = arr.is_null().to_numpy(zero_copy_only=False)
            h.update(null_mask.tobytes())
            filled = arr.fill_null(False).to_numpy(zero_copy_only=False)
            h.update(np.ascontiguousarray(filled).tobytes())
        elif pa.types.is_integer(arr.type):
            null_mask = arr.is_null().to_numpy(zero_copy_only=False)
            h.update(null_mask.tobytes())
            filled = arr.fill_null(0).to_numpy(zero_copy_only=False)
            h.update(np.ascontiguousarray(filled).tobytes())
        else:
            for val in arr.to_pylist():
                h.update(b"\x00" if val is None else str(val).encode("utf-8"))
                h.update(b"\x1f")
        h.update(b"\n")
    return h.hexdigest()


def atomic_write_bytes(path: Path, payload: bytes) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def atomic_write_json(path: Path, obj: Any, indent: int = 2) -> Path:
    text = json.dumps(obj, indent=indent, sort_keys=True, allow_nan=False) + "\n"
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_text(path: Path, text: str) -> Path:
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_parquet(path: Path, table: pa.Table, compression: str = "snappy") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".parquet", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        pq.write_table(table, tmp_path, compression=compression)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def safe_resolve_under(base_dir: Path, relative_path: str | Path) -> Path:
    """Resolve a relative path safely under base_dir, rejecting path traversal."""
    base_resolved = Path(base_dir).resolve()
    rel = Path(relative_path)
    if rel.is_absolute():
        raise SchemaContractError(f"Absolute path not permitted inside bundle/archive: {relative_path}")
    candidate = (base_resolved / rel).resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise SchemaContractError(
            f"Path traversal detected: '{relative_path}' escapes '{base_resolved}'"
        ) from exc
    return candidate


def assert_predictor_allowlist_safe(columns: Iterable[str]) -> None:
    """Fail closed if any forbidden or label-like column enters predictor columns."""
    cols = list(columns)
    seen: set[str] = set()
    for col in cols:
        if col in seen:
            raise SchemaContractError(f"Duplicate feature column in allowlist: '{col}'")
        seen.add(col)
        low = col.lower()
        if col in FORBIDDEN_PREDICTOR_COLUMNS or low in FORBIDDEN_PREDICTOR_COLUMNS:
            raise LeakageViolationError(
                f"Forbidden non-predictor column '{col}' attempted to enter model features."
            )
        for pat in FORBIDDEN_PREDICTOR_PATTERNS:
            if pat in low:
                raise LeakageViolationError(
                    f"Forbidden label/metadata pattern ('{pat}') detected in predictor column '{col}'."
                )


def assert_same_namespace(expected: Namespace | str, actual: Namespace | str, context: str) -> None:
    exp_val = expected.value if isinstance(expected, Namespace) else str(expected)
    act_val = actual.value if isinstance(actual, Namespace) else str(actual)
    if exp_val != act_val:
        raise NamespaceViolationError(
            f"Cross-namespace access blocked in {context}: expected '{exp_val}', got '{act_val}'."
        )


def make_lossless_series_id(code: str, sub_code: str, sub_category: str) -> str:
    """Lossless canonical JSON tuple encoding for multi-part entity keys."""
    return json.dumps([str(code), str(sub_code), str(sub_category)], separators=(",", ":"))


@dataclass(frozen=True)
class DatasetSpec:
    namespace: str
    dataset_id: str
    source_uri: str
    source_revision: str
    license_id_or_terms: str
    license_verified_on: str
    use_allowed: bool
    redistribution_allowed: bool
    download_mode: str
    raw_paths: list[str]
    expected_hashes: dict[str, str]
    timezone: str
    time_unit: str
    schema_map: dict[str, str]
    features: list[str]
    weight_policy: str
    label_availability_policy: str
    known_future_covariates: list[str]
    forbidden_columns: list[str]
    partition_strategy: str
    exposure_status: str
    synthetic_seed: int | None = None
    synthetic_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DatasetManifest:
    schema_version: str
    namespace: str
    dataset_id: str
    created_utc: str
    adapter_version: str
    raw_hashes: dict[str, str]
    raw_bytes: dict[str, int]
    logical_hashes: dict[str, str]
    row_count: int
    valid_label_count: int
    missing_label_count: int
    unique_id_count: int
    unique_series_count: int
    unique_origin_count: int
    origin_min: int
    origin_max: int
    origin_gap_count: int
    horizon_distribution: dict[str, int]
    missing_feature_rates: dict[str, float]
    nonfinite_feature_counts: dict[str, int]
    label_availability_status: str
    exposure_status: str
    rights_record: dict[str, Any]
    input_file_order: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
