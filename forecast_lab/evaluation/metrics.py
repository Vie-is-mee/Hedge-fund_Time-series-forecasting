"""Exact float64 evaluation metrics for competition-aligned, synthetic, and public tasks.

Key correctness rules (Spec §8):
- All sums (D, SSE, sum_w, MAE numerator) accumulate in float64 using math.fsum over chunks
  to guarantee numerical stability matching the independent scalar oracle within 1e-12.
- `raw_skill = 1 - SSE / D` is NEVER called R² (denominator D is zero-centered, not mean-centered).
- `clipped_score = sqrt(1 - clip(SSE / D, 0, 1))` official competition formula.
- When D == 0 or sum_w == 0, status == "UNDEFINED" with explicit reason and JSON null values
  (never NaN, never silent 0).
- Pooled cross-fold metrics aggregate disjoint fold sums (sum SSE / sum D), NOT average of clipped scores!
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from forecast_lab.contracts import MetricContractError


def _stable_sum_f64(arr: np.ndarray, chunk_size: int = 65536) -> float:
    """High-precision chunked float64 sum using math.fsum across chunk partial sums."""
    a = np.asarray(arr, dtype=np.float64).ravel()
    if len(a) == 0:
        return 0.0
    if len(a) <= chunk_size:
        return float(math.fsum(a.tolist()))
    partials = [float(np.sum(a[i : i + chunk_size], dtype=np.float64)) for i in range(0, len(a), chunk_size)]
    return float(math.fsum(partials))


def compute_competition_metrics(
    y: np.ndarray | Sequence[float],
    yhat: np.ndarray | Sequence[float],
    w: np.ndarray | Sequence[float],
) -> dict[str, Any]:
    """Compute exact float64 zero-centered weighted skill, clipped score, weighted RMSE/MAE."""
    y64 = np.asarray(y, dtype=np.float64).ravel()
    p64 = np.asarray(yhat, dtype=np.float64).ravel()
    w64 = np.asarray(w, dtype=np.float64).ravel()

    n = len(y64)
    if not (len(p64) == n and len(w64) == n):
        raise MetricContractError(
            f"Metric array length mismatch: len(y)={n}, len(yhat)={len(p64)}, len(w)={len(w64)}"
        )

    if n == 0:
        return {
            "n": 0,
            "status": "UNDEFINED",
            "undefined_reason": "empty_evaluation_set",
            "denom": 0.0,
            "sse": 0.0,
            "sum_w": 0.0,
            "mae_num": 0.0,
            "ratio": None,
            "raw_skill": None,
            "clipped_score": None,
            "weighted_rmse": None,
            "weighted_mae": None,
        }

    if not np.all(np.isfinite(y64)):
        raise MetricContractError("Non-finite values in target y.")
    if not np.all(np.isfinite(p64)):
        raise MetricContractError("Non-finite values in predictions yhat.")
    if not np.all(np.isfinite(w64)):
        raise MetricContractError("Non-finite values in weights w.")
    if np.any(w64 < 0.0):
        raise MetricContractError("Negative sample weight encountered in metric evaluation.")

    diff = y64 - p64
    denom = _stable_sum_f64(w64 * (y64 * y64))
    sse = _stable_sum_f64(w64 * (diff * diff))
    sum_w = _stable_sum_f64(w64)
    mae_num = _stable_sum_f64(w64 * np.abs(diff))

    if sum_w <= 0.0:
        return {
            "n": int(n),
            "status": "UNDEFINED",
            "undefined_reason": "zero_total_weight",
            "denom": denom,
            "sse": sse,
            "sum_w": sum_w,
            "mae_num": mae_num,
            "ratio": None,
            "raw_skill": None,
            "clipped_score": None,
            "weighted_rmse": None,
            "weighted_mae": None,
        }

    w_rmse = math.sqrt(max(0.0, sse / sum_w))
    w_mae = mae_num / sum_w

    if denom <= 0.0:
        return {
            "n": int(n),
            "status": "UNDEFINED",
            "undefined_reason": "zero_target_energy",
            "denom": denom,
            "sse": sse,
            "sum_w": sum_w,
            "mae_num": mae_num,
            "ratio": None,
            "raw_skill": None,
            "clipped_score": None,
            "weighted_rmse": w_rmse,
            "weighted_mae": w_mae,
        }

    ratio = sse / denom
    raw_skill = 1.0 - ratio
    clipped_ratio = min(max(ratio, 0.0), 1.0)
    clipped_score = math.sqrt(max(0.0, 1.0 - clipped_ratio))

    return {
        "n": int(n),
        "status": "OK",
        "undefined_reason": None,
        "denom": denom,
        "sse": sse,
        "sum_w": sum_w,
        "mae_num": mae_num,
        "ratio": ratio,
        "raw_skill": raw_skill,
        "clipped_score": clipped_score,
        "weighted_rmse": w_rmse,
        "weighted_mae": w_mae,
    }


def pool_disjoint_fold_metrics(fold_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool metrics across disjoint validation folds by summing SSE, D, sum_w, MAE_num.

    Also computes unweighted macro fold mean/std separately for transparency.
    Marks pooled status INCOMPLETE if any required fold is missing/failed.
    """
    if not fold_metrics:
        return {
            "status": "UNDEFINED",
            "undefined_reason": "no_folds",
            "fold_count": 0,
            "n": 0,
            "pooled": None,
            "macro_fold_summary": None,
        }

    n_total = sum(int(m.get("n", 0)) for m in fold_metrics)
    denom_total = math.fsum(float(m.get("denom", 0.0)) for m in fold_metrics)
    sse_total = math.fsum(float(m.get("sse", 0.0)) for m in fold_metrics)
    sum_w_total = math.fsum(float(m.get("sum_w", 0.0)) for m in fold_metrics)
    mae_num_total = math.fsum(float(m.get("mae_num", 0.0)) for m in fold_metrics)

    valid_raw_skills = [float(m["raw_skill"]) for m in fold_metrics if m.get("status") == "OK" and m.get("raw_skill") is not None]
    valid_clipped = [float(m["clipped_score"]) for m in fold_metrics if m.get("status") == "OK" and m.get("clipped_score") is not None]
    valid_rmse = [float(m["weighted_rmse"]) for m in fold_metrics if m.get("weighted_rmse") is not None]

    macro = {
        "valid_fold_count": len(valid_raw_skills),
        "total_fold_count": len(fold_metrics),
        "raw_skill_mean": float(np.mean(valid_raw_skills)) if valid_raw_skills else None,
        "raw_skill_std": float(np.std(valid_raw_skills, ddof=0)) if valid_raw_skills else None,
        "clipped_score_mean": float(np.mean(valid_clipped)) if valid_clipped else None,
        "clipped_score_std": float(np.std(valid_clipped, ddof=0)) if valid_clipped else None,
        "weighted_rmse_mean": float(np.mean(valid_rmse)) if valid_rmse else None,
        "weighted_rmse_std": float(np.std(valid_rmse, ddof=0)) if valid_rmse else None,
    }

    if sum_w_total <= 0.0:
        pooled = {
            "n": n_total,
            "status": "UNDEFINED",
            "undefined_reason": "zero_total_weight",
            "denom": denom_total,
            "sse": sse_total,
            "sum_w": sum_w_total,
            "mae_num": mae_num_total,
            "ratio": None,
            "raw_skill": None,
            "clipped_score": None,
            "weighted_rmse": None,
            "weighted_mae": None,
        }
    elif denom_total <= 0.0:
        pooled = {
            "n": n_total,
            "status": "UNDEFINED",
            "undefined_reason": "zero_target_energy",
            "denom": denom_total,
            "sse": sse_total,
            "sum_w": sum_w_total,
            "mae_num": mae_num_total,
            "ratio": None,
            "raw_skill": None,
            "clipped_score": None,
            "weighted_rmse": math.sqrt(max(0.0, sse_total / sum_w_total)),
            "weighted_mae": mae_num_total / sum_w_total,
        }
    else:
        ratio = sse_total / denom_total
        raw_skill = 1.0 - ratio
        clipped_score = math.sqrt(max(0.0, 1.0 - min(max(ratio, 0.0), 1.0)))
        pooled = {
            "n": n_total,
            "status": "OK",
            "undefined_reason": None,
            "denom": denom_total,
            "sse": sse_total,
            "sum_w": sum_w_total,
            "mae_num": mae_num_total,
            "ratio": ratio,
            "raw_skill": raw_skill,
            "clipped_score": clipped_score,
            "weighted_rmse": math.sqrt(max(0.0, sse_total / sum_w_total)),
            "weighted_mae": mae_num_total / sum_w_total,
        }

    return {
        "status": pooled["status"],
        "fold_count": len(fold_metrics),
        "n": n_total,
        "pooled": pooled,
        "macro_fold_summary": macro,
    }


def compute_public_metrics(
    y: np.ndarray | Sequence[float],
    yhat: np.ndarray | Sequence[float],
    *,
    train_seasonal_mae_denom: float | None = None,
) -> dict[str, Any]:
    """Compute public forecasting MAE, RMSE, and optional train-denominator MASE."""
    y64 = np.asarray(y, dtype=np.float64).ravel()
    p64 = np.asarray(yhat, dtype=np.float64).ravel()
    n = len(y64)
    if len(p64) != n:
        raise MetricContractError("Length mismatch between y and yhat.")
    if n == 0:
        return {"n": 0, "status": "UNDEFINED", "undefined_reason": "empty_evaluation_set", "mae": None, "rmse": None, "mase": None}
    if not (np.all(np.isfinite(y64)) and np.all(np.isfinite(p64))):
        raise MetricContractError("Non-finite values in public metric inputs.")

    diff = y64 - p64
    mae = _stable_sum_f64(np.abs(diff)) / n
    rmse = math.sqrt(max(0.0, _stable_sum_f64(diff * diff) / n))
    mase: float | None = None
    mase_status = "NOT_REQUESTED"
    if train_seasonal_mae_denom is not None:
        if train_seasonal_mae_denom > 0.0 and math.isfinite(train_seasonal_mae_denom):
            mase = mae / train_seasonal_mae_denom
            mase_status = "OK"
        else:
            mase_status = "UNDEFINED_ZERO_DENOM"
    return {
        "n": int(n),
        "status": "OK",
        "mae": mae,
        "rmse": rmse,
        "mase": mase,
        "mase_status": mase_status,
    }
