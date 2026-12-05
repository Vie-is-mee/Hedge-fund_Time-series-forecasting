"""Chronological quantile regression, split-conformal calibration, and delayed-feedback ACI (T11 / RQ5).

Restricted strictly to known-availability datasets (SYNTHETIC_LAB / PUBLIC_FORECAST).
Never assumes finite-sample coverage guarantees under arbitrary distribution shift;
reports empirical coverage, mean width, interval score, pinball loss, crossing rate,
and explicit delayed-label arrival discipline.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import lightgbm as lgb
import numpy as np

from forecast_lab.contracts import LeakageViolationError, SchemaContractError


def pinball_loss(y: np.ndarray, yhat: np.ndarray, tau: float, w: np.ndarray | None = None) -> float:
    y64 = np.asarray(y, dtype=np.float64).ravel()
    p64 = np.asarray(yhat, dtype=np.float64).ravel()
    if len(y64) == 0:
        return math.nan
    e = y64 - p64
    loss = np.maximum(tau * e, (tau - 1.0) * e)
    if w is None:
        return float(np.mean(loss))
    w64 = np.asarray(w, dtype=np.float64).ravel()
    sw = float(np.sum(w64))
    return float(np.sum(w64 * loss) / sw) if sw > 0 else math.nan


def enforce_noncrossing_bounds(
    lo: np.ndarray,
    med: np.ndarray,
    hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    lo64 = np.asarray(lo, dtype=np.float64).ravel()
    m64 = np.asarray(med, dtype=np.float64).ravel()
    hi64 = np.asarray(hi, dtype=np.float64).ravel()
    raw_cross_lh = int(np.sum(lo64 > hi64))
    raw_med_outside = int(np.sum((m64 < np.minimum(lo64, hi64)) | (m64 > np.maximum(lo64, hi64))))
    lo_s = np.minimum(lo64, hi64)
    hi_s = np.maximum(lo64, hi64)
    return lo_s, m64, hi_s, {
        "n": int(len(lo64)),
        "raw_lower_gt_upper_count": raw_cross_lh,
        "raw_lower_gt_upper_rate": round(raw_cross_lh / max(1, len(lo64)), 6),
        "median_outside_raw_interval_rate": round(raw_med_outside / max(1, len(lo64)), 6),
    }


def evaluate_prediction_intervals(
    y: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    alpha: float = 0.10,
    med: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute empirical coverage, mean width, Winkler interval score, and optional pinball losses."""
    y64 = np.asarray(y, dtype=np.float64).ravel()
    l64 = np.asarray(lo, dtype=np.float64).ravel()
    u64 = np.asarray(hi, dtype=np.float64).ravel()
    n = len(y64)
    if n == 0:
        return {"n": 0, "status": "UNDEFINED"}
    if not (np.all(np.isfinite(y64)) and np.all(np.isfinite(l64)) and np.all(np.isfinite(u64))):
        raise SchemaContractError("Non-finite values in interval evaluation.")

    covered = (y64 >= l64) & (y64 <= u64)
    widths = u64 - l64
    below = np.maximum(l64 - y64, 0.0)
    above = np.maximum(y64 - u64, 0.0)
    iscore = widths + (2.0 / alpha) * below + (2.0 / alpha) * above

    out = {
        "n": int(n),
        "status": "OK",
        "nominal_coverage": round(1.0 - alpha, 4),
        "empirical_coverage": round(float(np.mean(covered)), 6),
        "coverage_gap": round(float(np.mean(covered) - (1.0 - alpha)), 6),
        "mean_width": round(float(np.mean(widths)), 6),
        "median_width": round(float(np.median(widths)), 6),
        "mean_interval_score": round(float(np.mean(iscore)), 6),
        "pinball_lo": round(pinball_loss(y64, l64, alpha / 2.0), 6),
        "pinball_hi": round(pinball_loss(y64, u64, 1.0 - alpha / 2.0), 6),
    }
    if med is not None:
        out["pinball_median"] = round(pinball_loss(y64, med, 0.5), 6)
    return out


def fit_split_conformal_q(
    y_cal: np.ndarray,
    lo_cal: np.ndarray,
    hi_cal: np.ndarray,
    *,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Finite-sample conformalized quantile regression residual quantile rank ceil((n+1)*(1-alpha))."""
    y64 = np.asarray(y_cal, dtype=np.float64).ravel()
    l64 = np.asarray(lo_cal, dtype=np.float64).ravel()
    u64 = np.asarray(hi_cal, dtype=np.float64).ravel()
    n = len(y64)
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    if n == 0 or rank > n:
        return {"status": "INSUFFICIENT_CALIBRATION", "n_cal": int(n), "q": None}
    # Exact nonconformity score: max(l_i - y_i, y_i - u_i, 0)
    scores = np.maximum(np.maximum(l64 - y64, y64 - u64), 0.0)
    sorted_scores = np.sort(scores)
    q = float(sorted_scores[rank - 1])
    return {"status": "OK", "n_cal": int(n), "rank_1based": rank, "q": q}


def run_delayed_feedback_aci(
    *,
    origin_times: np.ndarray,
    label_available_at: np.ndarray,
    y: np.ndarray,
    lo_raw: np.ndarray,
    hi_raw: np.ndarray,
    init_cal_scores: np.ndarray,
    alpha_target: float = 0.10,
    gamma: float = 0.02,
    window_size: int = 500,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Adaptive Conformal Inference (ACI-inspired, Gibbs & Candès 2021/2024) with strict delayed label arrival.

    At each origin tick t:
    1. First ingest ONLY prior issued forecasts whose `label_available_at <= t` (zero future label leakage!).
    2. Compute current quantile of rolling residual buffer at effective level `1 - alpha_t`.
    3. Issue intervals `[lo - q_t, hi + q_t]` for all rows at origin t and enqueue them until arrival.
    """
    orig = np.asarray(origin_times, dtype=np.int64).ravel()
    avail = np.asarray(label_available_at, dtype=np.int64).ravel()
    y64 = np.asarray(y, dtype=np.float64).ravel()
    lo64 = np.asarray(lo_raw, dtype=np.float64).ravel()
    hi64 = np.asarray(hi_raw, dtype=np.float64).ravel()
    n = len(orig)
    if np.any(avail < orig):
        raise LeakageViolationError("Illegal label_available_at < origin_time in ACI simulation.")

    # Process in deterministic sorted (origin_time, original_index) order
    order = np.argsort(orig, kind="mergesort")
    lo_out = np.empty(n, dtype=np.float64)
    hi_out = np.empty(n, dtype=np.float64)

    score_buf: list[float] = [float(s) for s in np.asarray(init_cal_scores, dtype=np.float64).ravel().tolist()][-window_size:]
    alpha_t = float(alpha_target)
    pending: list[tuple[int, int, float, float, float, float]] = []  # (avail_t, idx, y, lo_iss, hi_iss, score)
    updates_applied = 0
    alpha_trace: list[float] = []

    # Group ordered indices by origin_time
    pos = 0
    while pos < n:
        t_cur = int(orig[order[pos]])
        end = pos + 1
        while end < n and int(orig[order[end]]) == t_cur:
            end += 1

        # 1. Process strictly arrived feedback: avail_t <= t_cur
        still_pending = []
        arrived = []
        for item in pending:
            if item[0] <= t_cur:
                arrived.append(item)
            else:
                still_pending.append(item)
        pending = still_pending

        if arrived:
            arrived.sort(key=lambda x: (x[0], x[1]))
            errs = []
            for _, _, yi, l_iss, h_iss, sc in arrived:
                err_i = 0.0 if (l_iss <= yi <= h_iss) else 1.0
                errs.append(err_i)
                score_buf.append(sc)
                updates_applied += 1
            if len(score_buf) > window_size:
                score_buf = score_buf[-window_size:]
            mean_err = float(np.mean(errs))
            alpha_t = float(np.clip(alpha_t + gamma * (alpha_target - mean_err), 1e-3, 0.999))

        alpha_trace.append(alpha_t)

        # 2. Compute current q_t from strictly available residual buffer
        if score_buf:
            level = float(np.clip(1.0 - alpha_t, 0.0, 1.0))
            q_t = float(np.quantile(score_buf, level, method="higher"))
        else:
            q_t = 0.0

        # 3. Issue intervals for all rows at tick t_cur and enqueue for future arrival
        for k in range(pos, end):
            i = int(order[k])
            l_iss = float(lo64[i] - q_t)
            h_iss = float(hi64[i] + q_t)
            lo_out[i] = l_iss
            hi_out[i] = h_iss
            raw_sc = max(float(lo64[i] - y64[i]), float(y64[i] - hi64[i]), 0.0)
            pending.append((int(avail[i]), i, float(y64[i]), l_iss, h_iss, raw_sc))

        pos = end

    return lo_out, hi_out, {
        "alpha_target": alpha_target,
        "gamma": gamma,
        "window_size": window_size,
        "updates_applied": updates_applied,
        "unarrived_at_end": len(pending),
        "alpha_t_final": round(alpha_t, 5),
        "alpha_t_min": round(float(min(alpha_trace)), 5) if alpha_trace else alpha_target,
        "alpha_t_max": round(float(max(alpha_trace)), 5) if alpha_trace else alpha_target,
    }


def fit_lgbm_quantile_triplet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    w_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    w_val: np.ndarray,
    *,
    cat_indices: list[int],
    feature_names: list[str],
    alphas: tuple[float, float, float] = (0.05, 0.50, 0.95),
    seed: int = 42,
    threads: int = 4,
    max_rounds: int = 250,
    patience: int = 25,
) -> dict[float, lgb.Booster]:
    """Train three LightGBM quantile regressors with early stopping on inner validation only."""
    models: dict[float, lgb.Booster] = {}
    for idx, tau in enumerate(alphas):
        ds_tr = lgb.Dataset(
            X_train,
            label=y_train,
            weight=w_train,
            feature_name=feature_names,
            categorical_feature=cat_indices if cat_indices else "auto",
            params={"max_bin": 63},
            free_raw_data=True,
        )
        ds_va = lgb.Dataset(
            X_val,
            label=y_val,
            weight=w_val,
            feature_name=feature_names,
            categorical_feature=cat_indices if cat_indices else "auto",
            params={"max_bin": 63},
            reference=ds_tr,
            free_raw_data=True,
        )
        params = {
            "objective": "quantile",
            "alpha": float(tau),
            "metric": "quantile",
            "num_leaves": 31,
            "max_depth": 5,
            "min_data_in_leaf": 40,
            "lambda_l1": 1.0,
            "lambda_l2": 1.0,
            "feature_fraction": 0.80,
            "bagging_fraction": 0.80,
            "bagging_freq": 5,
            "learning_rate": 0.05,
            "deterministic": True,
            "force_col_wise": True,
            "seed": seed + idx * 17,
            "num_threads": threads,
            "verbose": -1,
        }
        models[tau] = lgb.train(
            params,
            ds_tr,
            num_boost_round=max_rounds,
            valid_sets=[ds_va],
            valid_names=["inner_val"],
            callbacks=[lgb.early_stopping(patience, verbose=False)],
        )
    return models
