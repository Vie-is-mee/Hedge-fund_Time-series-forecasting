"""Fold-local feature preprocessing and separate train-only target ClipPolicy.

Guarantees:
- FoldPreprocessor.fit receives ONLY allowlisted predictor columns on eligible train rows
  (never y, never sample_weight, never validation/lockbox rows).
- Medians, scalers, and sorted categorical vocabularies are strictly train-only.
- Explicit non-negative reserved categorical codes: MISSING_CODE=0, UNK_CODE=1,
  known train values mapped to 2..K+1 (never conflated with LightGBM's negative missing code).
- Float32 exactness guard (max code < 2**24) and int32 range guard.
- Safe JSON-only artifact serialization with SHA-256 verification (zero pickle).
- ClipPolicy is strictly separate from feature preprocessing and fits on finite train targets only.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from forecast_lab.config import FeaturesConfig
from forecast_lab.contracts import (
    LeakageViolationError,
    SchemaContractError,
    assert_predictor_allowlist_safe,
    assert_same_namespace,
    atomic_write_json,
    sha256_json,
)
import math

PREPROCESSOR_VERSION = "2.0.0"
MISSING_CODE = 0
UNK_CODE = 1
KNOWN_CODE_START = 2
MAX_FLOAT32_EXACT_INT = (1 << 24) - 1  # 16,777,215


@dataclass(frozen=True)
class FoldPreprocessorArtifact:
    preprocessor_version: str
    namespace: str
    dataset_manifest_sha: str
    split_sha: str
    train_ids_sha: str
    fit_cutoff: int
    numeric_cols: list[str]
    categorical_cols: list[str]
    include_origin_numeric: bool
    add_missing_indicators: bool
    imputation_policy: str
    feature_order: list[str]
    cat_feature_indices: list[int]
    medians: dict[str, float]
    all_null_columns: list[str]
    nonfinite_replaced_counts: dict[str, int]
    scaler_means: dict[str, float]
    scaler_stds: dict[str, float]
    zero_var_columns: list[str]
    category_maps: dict[str, dict[str, int]]
    category_vocab_sizes: dict[str, int]
    missing_code: int
    unk_code: int
    artifact_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FoldPreprocessorArtifact":
        stored_sha = data.get("artifact_sha256", "")
        check_payload = {k: v for k, v in data.items() if k != "artifact_sha256"}
        computed_sha = sha256_json(check_payload)
        if stored_sha and stored_sha != computed_sha:
            raise SchemaContractError(
                f"Preprocessor artifact SHA-256 mismatch: expected {stored_sha}, computed {computed_sha}."
            )
        obj = cls(**data)
        assert_predictor_allowlist_safe(list(obj.numeric_cols) + list(obj.categorical_cols))
        return obj

    def save_json(self, path: str | Path) -> Path:
        return atomic_write_json(Path(path), self.to_dict())

    @classmethod
    def load_json(cls, path: str | Path) -> "FoldPreprocessorArtifact":
        with Path(path).open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_dict(data)


@dataclass(frozen=True)
class ClipArtifact:
    mode: str
    train_ids_sha: str
    clip_low: float | None
    clip_high: float | None
    raw_low_pctile: float | None
    raw_high_pctile: float | None
    is_constant_target: bool
    n_train_targets: int
    artifact_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ClipArtifact":
        stored_sha = data.get("artifact_sha256", "")
        check_payload = {k: v for k, v in data.items() if k != "artifact_sha256"}
        computed = sha256_json(check_payload)
        if stored_sha and stored_sha != computed:
            raise SchemaContractError("ClipArtifact SHA-256 mismatch.")
        return cls(**data)


class ClipPolicy:
    """Train-only target percentile clipping policy (separate from feature preprocessing)."""

    @staticmethod
    def fit(y_train: np.ndarray, train_ids_sha: str, mode: str) -> ClipArtifact:
        y = np.asarray(y_train, dtype=np.float64)
        if y.ndim != 1 or len(y) == 0:
            raise SchemaContractError("ClipPolicy.fit requires a non-empty 1D y_train array.")
        if not np.all(np.isfinite(y)):
            raise SchemaContractError("ClipPolicy.fit requires finite training targets.")

        if mode == "none":
            body: dict[str, Any] = {
                "mode": "none",
                "train_ids_sha": train_ids_sha,
                "clip_low": None,
                "clip_high": None,
                "raw_low_pctile": None,
                "raw_high_pctile": None,
                "is_constant_target": bool(np.all(y == y[0])),
                "n_train_targets": int(len(y)),
            }
            body["artifact_sha256"] = sha256_json(body)
            return ClipArtifact(**body)

        if mode == "fit_target_percentile_0p1_99p9_buffer10":
            lo_raw = float(np.percentile(y, 0.1, method="linear"))
            hi_raw = float(np.percentile(y, 99.9, method="linear"))
            span = hi_raw - lo_raw
            is_const = span == 0.0
            clip_low = lo_raw - 0.10 * span
            clip_high = hi_raw + 0.10 * span
            body = {
                "mode": mode,
                "train_ids_sha": train_ids_sha,
                "clip_low": float(clip_low),
                "clip_high": float(clip_high),
                "raw_low_pctile": lo_raw,
                "raw_high_pctile": hi_raw,
                "is_constant_target": is_const,
                "n_train_targets": int(len(y)),
            }
            body["artifact_sha256"] = sha256_json(body)
            return ClipArtifact(**body)

        raise SchemaContractError(f"Unsupported clip mode: '{mode}'")

    @staticmethod
    def apply(preds: np.ndarray, artifact: ClipArtifact) -> tuple[np.ndarray, dict[str, Any]]:
        raw = np.asarray(preds, dtype=np.float64)
        if not np.all(np.isfinite(raw)):
            raise SchemaContractError("ClipPolicy.apply received non-finite predictions.")
        if artifact.mode == "none" or artifact.clip_low is None or artifact.clip_high is None:
            return raw.copy(), {
                "clipped_low_count": 0,
                "clipped_high_count": 0,
                "clipped_fraction": 0.0,
                "max_clip_delta": 0.0,
            }
        clipped = np.clip(raw, artifact.clip_low, artifact.clip_high)
        lo_cnt = int(np.sum(raw < artifact.clip_low))
        hi_cnt = int(np.sum(raw > artifact.clip_high))
        delta = float(np.max(np.abs(raw - clipped))) if len(raw) > 0 else 0.0
        return clipped, {
            "clipped_low_count": lo_cnt,
            "clipped_high_count": hi_cnt,
            "clipped_fraction": float((lo_cnt + hi_cnt) / max(1, len(raw))),
            "max_clip_delta": delta,
        }


def _extract_numeric_clean(table: pa.Table, col: str) -> tuple[np.ndarray, int]:
    """Extract numeric column as float64, mapping +/-Inf to NaN and returning Inf count."""
    if col not in table.column_names:
        raise SchemaContractError(f"Expected numeric column '{col}' missing from table.")
    arr = table[col].to_numpy(zero_copy_only=False).astype(np.float64, copy=True)
    inf_mask = np.isinf(arr)
    n_inf = int(np.sum(inf_mask))
    if n_inf > 0:
        arr[inf_mask] = np.nan
    return arr, n_inf


def _extract_cat_strings(table: pa.Table, col: str) -> list[str | None]:
    if col not in table.column_names:
        raise SchemaContractError(f"Expected categorical column '{col}' missing from table.")
    raw = table[col].to_pylist()
    out: list[str | None] = []
    for v in raw:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            out.append(None)
        else:
            s = str(v)
            out.append(None if s == "" else s)
    return out


class FoldPreprocessor:
    """Strict fold-local feature preprocessor with zero access to target or future rows."""

    @staticmethod
    def fit(
        train_table: pa.Table,
        feat_cfg: FeaturesConfig,
        *,
        namespace: str,
        dataset_manifest_sha: str,
        split_sha: str,
        train_ids_sha: str,
        fit_cutoff: int,
    ) -> FoldPreprocessorArtifact:
        if train_table.num_rows == 0:
            raise SchemaContractError("FoldPreprocessor.fit received empty train_table.")

        # Refuse tables containing target/weight/oracle columns to guarantee isolation!
        leaked_cols = set(train_table.column_names) & {
            "y",
            "y_target",
            "sample_weight",
            "weight",
            "true_signal",
            "regime_id",
            "label_available_at",
        }
        if leaked_cols:
            raise LeakageViolationError(
                f"FoldPreprocessor.fit must not receive label/weight/oracle columns: {sorted(leaked_cols)}"
            )

        numeric_cols = list(feat_cfg.allowed_numeric)
        if feat_cfg.include_origin_numeric and "origin_time" not in numeric_cols:
            numeric_cols.append("origin_time")
        categorical_cols = list(feat_cfg.categoricals)
        assert_predictor_allowlist_safe(numeric_cols + categorical_cols)

        medians: dict[str, float] = {}
        all_null_cols: list[str] = []
        nonfinite_counts: dict[str, int] = {}
        scaler_means: dict[str, float] = {}
        scaler_stds: dict[str, float] = {}
        zero_var_cols: list[str] = []

        for col in numeric_cols:
            arr, n_inf = _extract_numeric_clean(train_table, col)
            nonfinite_counts[col] = n_inf
            finite = arr[np.isfinite(arr)]
            if len(finite) == 0:
                med = 0.0
                all_null_cols.append(col)
                filled = np.zeros_like(arr)
            else:
                med = float(np.median(finite))
                filled = np.where(np.isfinite(arr), arr, med)
            medians[col] = med

            mean_v = float(np.mean(filled))
            std_v = float(np.std(filled))
            if not np.isfinite(std_v) or std_v < 1e-12:
                std_v = 1.0
                zero_var_cols.append(col)
            scaler_means[col] = mean_v
            scaler_stds[col] = std_v

        category_maps: dict[str, dict[str, int]] = {}
        category_vocab_sizes: dict[str, int] = {}
        for col in categorical_cols:
            vals = _extract_cat_strings(train_table, col)
            uniques = sorted({v for v in vals if v is not None})
            max_code = KNOWN_CODE_START + len(uniques) - 1
            if max_code > MAX_FLOAT32_EXACT_INT:
                raise SchemaContractError(
                    f"Categorical column '{col}' cardinality ({len(uniques)}) exceeds float32 exact integer guard."
                )
            cmap = {v: KNOWN_CODE_START + i for i, v in enumerate(uniques)}
            category_maps[col] = cmap
            category_vocab_sizes[col] = KNOWN_CODE_START + len(uniques)

        indicator_cols = (
            [f"{c}__isna" for c in numeric_cols] if feat_cfg.add_missing_indicators else []
        )
        feature_order = numeric_cols + indicator_cols + [f"{c}__cat" for c in categorical_cols]
        cat_start = len(numeric_cols) + len(indicator_cols)
        cat_feature_indices = list(range(cat_start, cat_start + len(categorical_cols)))

        body: dict[str, Any] = {
            "preprocessor_version": PREPROCESSOR_VERSION,
            "namespace": namespace,
            "dataset_manifest_sha": dataset_manifest_sha,
            "split_sha": split_sha,
            "train_ids_sha": train_ids_sha,
            "fit_cutoff": int(fit_cutoff),
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
            "include_origin_numeric": bool(feat_cfg.include_origin_numeric),
            "add_missing_indicators": bool(feat_cfg.add_missing_indicators),
            "imputation_policy": feat_cfg.imputation,
            "feature_order": feature_order,
            "cat_feature_indices": cat_feature_indices,
            "medians": medians,
            "all_null_columns": all_null_cols,
            "nonfinite_replaced_counts": nonfinite_counts,
            "scaler_means": scaler_means,
            "scaler_stds": scaler_stds,
            "zero_var_columns": zero_var_cols,
            "category_maps": category_maps,
            "category_vocab_sizes": category_vocab_sizes,
            "missing_code": MISSING_CODE,
            "unk_code": UNK_CODE,
        }
        body["artifact_sha256"] = sha256_json(body)
        return FoldPreprocessorArtifact(**body)

    @staticmethod
    def transform_for_trees(
        table: pa.Table,
        artifact: FoldPreprocessorArtifact,
        *,
        expected_namespace: str | None = None,
    ) -> tuple[np.ndarray, list[int], list[str]]:
        """Transform table into exact-order float32 matrix for LightGBM (never refits)."""
        if expected_namespace is not None:
            assert_same_namespace(expected_namespace, artifact.namespace, "FoldPreprocessor.transform_for_trees")

        n_rows = table.num_rows
        n_cols = len(artifact.feature_order)
        X = np.empty((n_rows, n_cols), dtype=np.float32)

        col_idx = 0
        indicator_arrays: list[np.ndarray] = []
        for col in artifact.numeric_cols:
            arr, _ = _extract_numeric_clean(table, col)
            isna = ~np.isfinite(arr)
            if artifact.add_missing_indicators:
                indicator_arrays.append(isna.astype(np.float32))
            if artifact.imputation_policy == "fold_median":
                arr = np.where(isna, artifact.medians[col], arr)
            elif artifact.imputation_policy == "native_missing":
                pass  # Leave NaN for native GBDT handling
            else:
                raise SchemaContractError(f"Unknown imputation_policy: '{artifact.imputation_policy}'")
            X[:, col_idx] = arr.astype(np.float32)
            col_idx += 1

        for ind in indicator_arrays:
            X[:, col_idx] = ind
            col_idx += 1

        for col in artifact.categorical_cols:
            cmap = artifact.category_maps[col]
            vals = _extract_cat_strings(table, col)
            codes = np.empty(n_rows, dtype=np.int32)
            for i, v in enumerate(vals):
                if v is None:
                    codes[i] = artifact.missing_code
                else:
                    codes[i] = cmap.get(v, artifact.unk_code)
            X[:, col_idx] = codes.astype(np.float32)
            col_idx += 1

        return X, list(artifact.cat_feature_indices), list(artifact.feature_order)

    @staticmethod
    def transform_for_linear(
        table: pa.Table,
        artifact: FoldPreprocessorArtifact,
        *,
        expected_namespace: str | None = None,
    ) -> Any:
        """Transform table into finite standardized numeric + sparse one-hot categorical CSR matrix."""
        from scipy import sparse

        if expected_namespace is not None:
            assert_same_namespace(expected_namespace, artifact.namespace, "FoldPreprocessor.transform_for_linear")

        n_rows = table.num_rows
        num_blocks: list[np.ndarray] = []
        for col in artifact.numeric_cols:
            arr, _ = _extract_numeric_clean(table, col)
            isna = ~np.isfinite(arr)
            filled = np.where(isna, artifact.medians[col], arr)
            scaled = (filled - artifact.scaler_means[col]) / artifact.scaler_stds[col]
            num_blocks.append(scaled.astype(np.float64).reshape(-1, 1))
            if artifact.add_missing_indicators:
                num_blocks.append(isna.astype(np.float64).reshape(-1, 1))

        blocks: list[sparse.spmatrix] = []
        if num_blocks:
            dense_num = np.hstack(num_blocks)
            if not np.all(np.isfinite(dense_num)):
                raise SchemaContractError("Non-finite numeric values after linear preprocessing.")
            blocks.append(sparse.csr_matrix(dense_num))

        row_idx = np.arange(n_rows, dtype=np.int64)
        ones = np.ones(n_rows, dtype=np.float64)
        for col in artifact.categorical_cols:
            cmap = artifact.category_maps[col]
            vocab_size = artifact.category_vocab_sizes[col]
            vals = _extract_cat_strings(table, col)
            codes = np.empty(n_rows, dtype=np.int64)
            for i, v in enumerate(vals):
                if v is None:
                    codes[i] = artifact.missing_code
                else:
                    codes[i] = cmap.get(v, artifact.unk_code)
            ohe = sparse.csr_matrix((ones, (row_idx, codes)), shape=(n_rows, vocab_size), dtype=np.float64)
            blocks.append(ohe)

        if not blocks:
            raise SchemaContractError("No features available for linear transform.")
        return sparse.hstack(blocks, format="csr")
