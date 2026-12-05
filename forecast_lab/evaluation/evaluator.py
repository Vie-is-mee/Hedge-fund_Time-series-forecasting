"""Strict exact-ID prediction ledger writer and scorer-only evaluator.

Guarantees:
- Inference prediction ledgers NEVER include y or sample_weight.
- Scorer joins predictions.parquet with scorer-only labels.parquet strictly on exact unique IDs.
- Fails closed on missing requested IDs, extra unrequested IDs, duplicate IDs, or non-finite predictions.
- Produces overall, per-horizon, and per-series slices with explicit LOW_SUPPORT markers.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from forecast_lab.contracts import (
    LeakageViolationError,
    MetricContractError,
    SchemaContractError,
    atomic_write_parquet,
)
from forecast_lab.evaluation.metrics import compute_competition_metrics, compute_public_metrics

MIN_SLICE_ROWS = 100
MIN_SLICE_ORIGINS = 10


def build_prediction_ledger(
    *,
    run_id: str,
    namespace: str,
    dataset_id: str,
    fold_id: str,
    model_id: str,
    seed: int,
    ids: list[str],
    series_ids: list[str],
    origin_times: np.ndarray,
    horizon_ids: list[str],
    yhat_raw: np.ndarray,
    yhat_final: np.ndarray,
    model_artifact_sha: str,
    pred_status: str = "OK",
) -> pa.Table:
    """Create canonical predictions.parquet table with ZERO target or weight columns."""
    n = len(ids)
    if not (
        len(series_ids) == n
        and len(origin_times) == n
        and len(horizon_ids) == n
        and len(yhat_raw) == n
        and len(yhat_final) == n
    ):
        raise SchemaContractError("Prediction ledger array length mismatch.")

    raw64 = np.asarray(yhat_raw, dtype=np.float64)
    fin64 = np.asarray(yhat_final, dtype=np.float64)
    if not (np.all(np.isfinite(raw64)) and np.all(np.isfinite(fin64))):
        raise MetricContractError("Prediction ledger cannot contain NaN or Inf values.")

    return pa.table(
        {
            "run_id": pa.array([run_id] * n, type=pa.string()),
            "namespace": pa.array([namespace] * n, type=pa.string()),
            "dataset_id": pa.array([dataset_id] * n, type=pa.string()),
            "fold_id": pa.array([fold_id] * n, type=pa.string()),
            "model_id": pa.array([model_id] * n, type=pa.string()),
            "seed": pa.array([int(seed)] * n, type=pa.int32()),
            "id": pa.array(ids, type=pa.string()),
            "series_id": pa.array(series_ids, type=pa.string()),
            "origin_time": pa.array(np.asarray(origin_times, dtype=np.int64), type=pa.int64()),
            "horizon_id": pa.array(horizon_ids, type=pa.string()),
            "yhat_raw": pa.array(raw64, type=pa.float64()),
            "yhat_final": pa.array(fin64, type=pa.float64()),
            "pred_status": pa.array([pred_status] * n, type=pa.string()),
            "model_artifact_sha": pa.array([model_artifact_sha] * n, type=pa.string()),
        }
    )


def score_prediction_ledger(
    predictions_table: pa.Table,
    labels_table: pa.Table,
    expected_ids: list[str],
    *,
    use_clipped: bool = True,
    namespace: str = "SYNTHETIC_LAB",
) -> dict[str, Any]:
    """Join predictions to labels on exact requested IDs and compute overall + sliced metrics."""
    # Ensure prediction table never smuggled target/weight columns
    if set(predictions_table.column_names) & {"y", "y_target", "sample_weight", "weight"}:
        raise LeakageViolationError("Prediction ledger must never contain label or weight columns.")

    pred_ids = [str(x) for x in predictions_table["id"].to_pylist()]
    if len(pred_ids) != len(set(pred_ids)):
        raise MetricContractError("Prediction ledger contains duplicate IDs.")

    exp_set = set(expected_ids)
    if len(expected_ids) != len(exp_set):
        raise MetricContractError("expected_ids contains duplicate IDs.")

    pred_set = set(pred_ids)
    missing = exp_set - pred_set
    extra = pred_set - exp_set
    if missing or extra:
        raise MetricContractError(
            f"Prediction ID coverage mismatch: missing={len(missing)}, extra={len(extra)}, expected={len(expected_ids)}."
        )

    # Index labels strictly by ID
    lbl_ids = [str(x) for x in labels_table["id"].to_pylist()]
    lbl_y = labels_table["y"].to_numpy(zero_copy_only=False).astype(np.float64)
    lbl_w = labels_table["sample_weight"].to_numpy(zero_copy_only=False).astype(np.float64)
    lbl_map = {lid: (float(yv), float(wv)) for lid, yv, wv in zip(lbl_ids, lbl_y, lbl_w)}

    pred_col = "yhat_final" if use_clipped else "yhat_raw"
    pred_vals = predictions_table[pred_col].to_numpy(zero_copy_only=False).astype(np.float64)
    pred_raw_vals = predictions_table["yhat_raw"].to_numpy(zero_copy_only=False).astype(np.float64)
    pred_orig = predictions_table["origin_time"].to_numpy(zero_copy_only=False).astype(np.int64)
    pred_hor = [str(x) for x in predictions_table["horizon_id"].to_pylist()]
    pred_ser = [str(x) for x in predictions_table["series_id"].to_pylist()]

    pred_by_id = {
        pid: (float(pv), float(prv), int(ot), h, s)
        for pid, pv, prv, ot, h, s in zip(pred_ids, pred_vals, pred_raw_vals, pred_orig, pred_hor, pred_ser)
    }

    # Align in deterministic expected_ids order
    y_aligned = np.empty(len(expected_ids), dtype=np.float64)
    w_aligned = np.empty(len(expected_ids), dtype=np.float64)
    p_aligned = np.empty(len(expected_ids), dtype=np.float64)
    p_raw_aligned = np.empty(len(expected_ids), dtype=np.float64)
    orig_aligned = np.empty(len(expected_ids), dtype=np.int64)
    hor_aligned: list[str] = []
    ser_aligned: list[str] = []

    for i, eid in enumerate(expected_ids):
        if eid not in lbl_map:
            raise MetricContractError(f"Requested ID '{eid}' missing from labels.parquet.")
        yv, wv = lbl_map[eid]
        pv, prv, ot, h, s = pred_by_id[eid]
        y_aligned[i] = yv
        w_aligned[i] = wv
        p_aligned[i] = pv
        p_raw_aligned[i] = prv
        orig_aligned[i] = ot
        hor_aligned.append(h)
        ser_aligned.append(s)

    overall_final = compute_competition_metrics(y_aligned, p_aligned, w_aligned)
    overall_raw = compute_competition_metrics(y_aligned, p_raw_aligned, w_aligned)
    public_overall = compute_public_metrics(y_aligned, p_aligned)

    # Per-horizon slices
    by_horizon: dict[str, Any] = {}
    for h in sorted(set(hor_aligned)):
        idx = [i for i, hv in enumerate(hor_aligned) if hv == h]
        m = compute_competition_metrics(y_aligned[idx], p_aligned[idx], w_aligned[idx])
        n_orig = len(set(orig_aligned[idx].tolist()))
        m["unique_origins"] = n_orig
        m["support_flag"] = "OK" if (len(idx) >= MIN_SLICE_ROWS and n_orig >= MIN_SLICE_ORIGINS) else "LOW_SUPPORT"
        by_horizon[h] = m

    # Per-series slices
    by_series: dict[str, Any] = {}
    for s in sorted(set(ser_aligned)):
        idx = [i for i, sv in enumerate(ser_aligned) if sv == s]
        m = compute_competition_metrics(y_aligned[idx], p_aligned[idx], w_aligned[idx])
        n_orig = len(set(orig_aligned[idx].tolist()))
        m["unique_origins"] = n_orig
        m["support_flag"] = "OK" if (len(idx) >= MIN_SLICE_ROWS and n_orig >= MIN_SLICE_ORIGINS) else "LOW_SUPPORT"
        by_series[s] = m

    return {
        "coverage": 1.0,
        "requested_rows": len(expected_ids),
        "scored_rows": len(expected_ids),
        "overall": overall_final,
        "overall_unclipped": overall_raw,
        "public_overall": public_overall,
        "by_horizon": by_horizon,
        "by_series": by_series,
        "namespace": namespace,
    }


def save_prediction_ledger(path: Path, ledger: pa.Table) -> Path:
    return atomic_write_parquet(path, ledger)
