"""Independent pure-Python scalar oracle for ChronoShiftBench and evaluation tests.

CRITICAL ISOLATION RULE:
This module must NEVER import from forecast_lab.features, forecast_lab.splits,
forecast_lab.models, or forecast_lab.evaluation. It provides an independent
reference implementation using only the Python standard library.
"""

from __future__ import annotations

import math
from typing import Any, Sequence


def oracle_target_and_availability(
    origin_time: int,
    lead_steps: int,
    label_delay_ticks: int,
) -> tuple[int, int]:
    """Compute exact (target_time, label_available_at) from first principles."""
    if lead_steps <= 0:
        raise ValueError(f"lead_steps must be positive, got {lead_steps}")
    if label_delay_ticks < 0:
        raise ValueError(f"label_delay_ticks must be >= 0, got {label_delay_ticks}")
    target_time = origin_time + lead_steps
    label_available_at = target_time + label_delay_ticks
    return target_time, label_available_at


def oracle_is_train_eligible(
    origin_time: int,
    label_available_at: int | None,
    val_start: int,
    availability_status: str,
    fit_cutoff: int,
    has_valid_label: bool = True,
) -> bool:
    """Independent scalar eligibility check for training rows relative to validation start."""
    if not has_valid_label:
        return False
    if origin_time > fit_cutoff or origin_time >= val_start:
        return False
    if availability_status == "known":
        if label_available_at is None:
            return False
        # Strict causal rule: label must have arrived at or before fit_cutoff (< val_start).
        return label_available_at <= fit_cutoff and label_available_at < val_start
    if availability_status == "unknown":
        # Unknown availability (KAGGLE_TRAIN_ONLY): only origin_time cutoff/gap applies.
        return True
    raise ValueError(f"Unknown availability_status: {availability_status}")


ORACLE_NO_SOURCE_TIME: int = -(1 << 63)


def oracle_asof_features_for_row(
    obs_records_for_series: Sequence[dict[str, Any]],
    origin_time: int,
    lags: Sequence[int],
    roll_window: int,
    include_current: bool = True,
) -> dict[str, float | int]:
    """Independent scalar as-of feature computation scanning raw observation dicts."""
    by_tick: dict[int, tuple[int, float]] = {}
    for rec in obs_records_for_series:
        t = int(rec["time_tick"])
        avail = int(rec["obs_available_at"])
        val = rec["v_obs"]
        val_f = math.nan if val is None else float(val)
        by_tick[t] = (avail, val_f)

    max_src = ORACLE_NO_SOURCE_TIME

    def get_val(q_t: int) -> float:
        nonlocal max_src
        if q_t > origin_time:
            raise AssertionError("Oracle bug: queried future tick")
        entry = by_tick.get(q_t)
        if entry is None:
            return math.nan
        avail_t, val_f = entry
        if avail_t > origin_time:
            return math.nan
        if math.isfinite(val_f):
            if q_t > max_src:
                max_src = q_t
            return val_f
        return math.nan

    res: dict[str, float | int] = {}
    if include_current:
        res["obs_v_current"] = get_val(origin_time)
    for lag in lags:
        res[f"obs_v_lag_{lag}"] = get_val(origin_time - lag)

    win: list[float] = []
    for tau in range(origin_time - roll_window + 1, origin_time + 1):
        v = get_val(tau)
        if math.isfinite(v):
            win.append(v)

    res[f"obs_v_roll_count_{roll_window}"] = float(len(win))
    if win:
        mean_v = math.fsum(win) / len(win)
        res[f"obs_v_roll_mean_{roll_window}"] = mean_v
        if len(win) >= 2:
            var_v = math.fsum((x - mean_v) ** 2 for x in win) / len(win)
            res[f"obs_v_roll_std_{roll_window}"] = math.sqrt(max(0.0, var_v))
        else:
            res[f"obs_v_roll_std_{roll_window}"] = 0.0
    else:
        res[f"obs_v_roll_mean_{roll_window}"] = math.nan
        res[f"obs_v_roll_std_{roll_window}"] = math.nan
    res["feature_max_source_time"] = max_src
    return res


def oracle_competition_metrics(
    y: Sequence[float],
    yhat: Sequence[float],
    w: Sequence[float],
) -> dict[str, Any]:
    """Pure-Python scalar float64 reference implementation of weighted competition metrics."""
    n = len(y)
    if not (len(yhat) == n and len(w) == n):
        raise ValueError("Length mismatch among y, yhat, w")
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

    d_terms: list[float] = []
    sse_terms: list[float] = []
    w_terms: list[float] = []
    mae_terms: list[float] = []
    for yi, pi, wi in zip(y, yhat, w):
        yf, pf, wf = float(yi), float(pi), float(wi)
        if not (math.isfinite(yf) and math.isfinite(pf) and math.isfinite(wf)):
            raise ValueError("Non-finite value encountered in y, yhat, or w")
        if wf < 0.0:
            raise ValueError(f"Negative weight not permitted: {wf}")
        d_terms.append(wf * (yf * yf))
        diff = yf - pf
        sse_terms.append(wf * (diff * diff))
        w_terms.append(wf)
        mae_terms.append(wf * abs(diff))

    denom = math.fsum(d_terms)
    sse = math.fsum(sse_terms)
    sum_w = math.fsum(w_terms)
    mae_num = math.fsum(mae_terms)

    if sum_w <= 0.0:
        return {
            "n": n,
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

    w_rmse = math.sqrt(sse / sum_w)
    w_mae = mae_num / sum_w

    if denom <= 0.0:
        return {
            "n": n,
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
        "n": n,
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


def oracle_linear_teacher(x0: float, x1: float, x2: float) -> float:
    """Exact known noise-free regression signal for LINEAR_TEACHER fixture."""
    return 2.0 * float(x0) - 1.5 * float(x1) + 0.3 * float(x2)
