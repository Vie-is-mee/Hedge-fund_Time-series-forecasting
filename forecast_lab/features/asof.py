"""Strict trailing as-of lag and rolling feature builder for known-time datasets.

Guarantees:
- Lags match exact integer timestamps (origin_time - lag), never row positions across gaps.
- Only observations satisfying obs_available_at <= origin_time AND time_tick <= origin_time are used.
- Rolling windows are strictly trailing over exact ticks [origin_time - window + 1, origin_time]
  subject to availability; never centered, never backward-filled, never future-interpolated.
- Emits feature_max_source_time per row and fails closed if any source time exceeds origin_time.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from forecast_lab.contracts import LeakageViolationError, SchemaContractError

NO_SOURCE_TIME_SENTINEL: int = int(np.iinfo(np.int64).min)


def build_strict_asof_features(
    obs_series: list[str],
    obs_time: np.ndarray,
    obs_available_at: np.ndarray,
    obs_value: np.ndarray,
    req_series: list[str],
    req_origin_time: np.ndarray,
    lags: list[int],
    roll_window: int,
    *,
    include_current: bool = True,
    value_prefix: str = "obs_v",
) -> dict[str, np.ndarray]:
    """Compute strict trailing as-of features for each requested (series_id, origin_time)."""
    if roll_window < 1:
        raise SchemaContractError(f"roll_window must be >= 1, got {roll_window}")
    for lag in lags:
        if lag < 1:
            raise SchemaContractError(f"Each lag must be >= 1, got {lag}")

    n_obs = len(obs_series)
    if not (len(obs_time) == len(obs_available_at) == len(obs_value) == n_obs):
        raise SchemaContractError("Observation arrays must have identical length.")

    n_req = len(req_series)
    if len(req_origin_time) != n_req:
        raise SchemaContractError("Request arrays must have identical length.")

    # Index observations per series by exact integer time_tick, validating uniqueness.
    series_map: dict[str, dict[int, tuple[int, float]]] = {}
    for i in range(n_obs):
        s = obs_series[i]
        t = int(obs_time[i])
        avail = int(obs_available_at[i])
        val = float(obs_value[i])
        if avail < t:
            raise LeakageViolationError(
                f"Illegal observation availability obs_available_at={avail} < time_tick={t} for series={s}"
            )
        bucket = series_map.setdefault(s, {})
        if t in bucket:
            raise SchemaContractError(
                f"Duplicate observation timestamp time_tick={t} for series='{s}'"
            )
        bucket[t] = (avail, val)

    out: dict[str, np.ndarray] = {}
    if include_current:
        out[f"{value_prefix}_current"] = np.full(n_req, np.nan, dtype=np.float32)
    for lag in lags:
        out[f"{value_prefix}_lag_{lag}"] = np.full(n_req, np.nan, dtype=np.float32)
    out[f"{value_prefix}_roll_mean_{roll_window}"] = np.full(n_req, np.nan, dtype=np.float32)
    out[f"{value_prefix}_roll_std_{roll_window}"] = np.full(n_req, np.nan, dtype=np.float32)
    out[f"{value_prefix}_roll_count_{roll_window}"] = np.zeros(n_req, dtype=np.float32)
    max_source_time = np.full(n_req, NO_SOURCE_TIME_SENTINEL, dtype=np.int64)

    for i in range(n_req):
        s = req_series[i]
        t0 = int(req_origin_time[i])
        bucket = series_map.get(s)
        if not bucket:
            continue

        row_max_t = NO_SOURCE_TIME_SENTINEL

        def _lookup_available(query_t: int) -> float:
            nonlocal row_max_t
            if query_t > t0:
                raise LeakageViolationError(
                    f"Attempted future lookup query_t={query_t} > origin_time={t0}"
                )
            rec = bucket.get(query_t)
            if rec is None:
                return math.nan
            avail_t, val = rec
            if avail_t > t0:
                return math.nan
            if math.isfinite(val):
                if query_t > row_max_t:
                    row_max_t = query_t
                return val
            return math.nan

        if include_current:
            out[f"{value_prefix}_current"][i] = np.float32(_lookup_available(t0))

        for lag in lags:
            out[f"{value_prefix}_lag_{lag}"][i] = np.float32(_lookup_available(t0 - lag))

        # Trailing exact-tick rolling window [t0 - roll_window + 1, t0]
        win_vals: list[float] = []
        for tau in range(t0 - roll_window + 1, t0 + 1):
            v = _lookup_available(tau)
            if math.isfinite(v):
                win_vals.append(v)

        cnt = len(win_vals)
        out[f"{value_prefix}_roll_count_{roll_window}"][i] = np.float32(cnt)
        if cnt > 0:
            mean_v = math.fsum(win_vals) / cnt
            out[f"{value_prefix}_roll_mean_{roll_window}"][i] = np.float32(mean_v)
            if cnt >= 2:
                var_v = math.fsum((v - mean_v) ** 2 for v in win_vals) / cnt
                out[f"{value_prefix}_roll_std_{roll_window}"][i] = np.float32(math.sqrt(max(0.0, var_v)))
            else:
                out[f"{value_prefix}_roll_std_{roll_window}"][i] = np.float32(0.0)

        if row_max_t != NO_SOURCE_TIME_SENTINEL and row_max_t > t0:
            raise LeakageViolationError(
                f"feature_max_source_time={row_max_t} exceeds origin_time={t0} for series={s}"
            )
        max_source_time[i] = row_max_t

    out["feature_max_source_time"] = max_source_time
    return out


def assert_asof_monotonic_audit(
    origin_times: np.ndarray,
    feature_max_source_times: np.ndarray,
) -> dict[str, Any]:
    """Verify no row has feature_max_source_time > origin_time."""
    if len(origin_times) != len(feature_max_source_times):
        raise SchemaContractError("origin_times and feature_max_source_times length mismatch.")
    valid_mask = feature_max_source_times != NO_SOURCE_TIME_SENTINEL
    violations = int(np.sum(valid_mask & (feature_max_source_times > origin_times)))
    if violations > 0:
        raise LeakageViolationError(
            f"As-of audit failed: {violations} row(s) have feature_max_source_time > origin_time."
        )
    max_lag_used = (
        int(np.min(origin_times[valid_mask] - feature_max_source_times[valid_mask]))
        if np.any(valid_mask)
        else None
    )
    return {
        "rows_checked": int(len(origin_times)),
        "rows_with_observed_source": int(np.sum(valid_mask)),
        "violations": 0,
        "min_origin_minus_source_time": max_lag_used,
    }
