"""Paired moving-block temporal bootstrap (by origin_time groups) and train-bin PSI drift diagnostics (T10).

Guarantees:
- Moving-block bootstrap resamples whole origin_time blocks (NEVER independent rows!),
  preserving cross-sectional correlation across series and horizons within each tick.
- PSI bins are fit strictly on reference/training features with epsilon smoothing and min-support flags.
- Reports explicit caveats when block count is small; makes no IID p-value or causal drift claims.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from forecast_lab.contracts import MetricContractError, SchemaContractError
from forecast_lab.evaluation.metrics import compute_competition_metrics


def compute_psi_train_binned(
    ref_values: np.ndarray,
    target_values: np.ndarray,
    *,
    n_bins: int = 10,
    eps: float = 1e-6,
    min_support: int = 50,
) -> dict[str, Any]:
    """Compute Population Stability Index using quantile bins defined strictly on ref_values."""
    ref = np.asarray(ref_values, dtype=np.float64).ravel()
    tgt = np.asarray(target_values, dtype=np.float64).ravel()
    ref_fin = ref[np.isfinite(ref)]
    tgt_fin = tgt[np.isfinite(tgt)]

    ref_miss = float(1.0 - len(ref_fin) / max(1, len(ref)))
    tgt_miss = float(1.0 - len(tgt_fin) / max(1, len(tgt)))

    if len(ref_fin) < min_support or len(tgt_fin) < min_support:
        return {
            "status": "LOW_SUPPORT",
            "psi": None,
            "ref_finite_n": int(len(ref_fin)),
            "tgt_finite_n": int(len(tgt_fin)),
            "ref_missing_rate": round(ref_miss, 6),
            "tgt_missing_rate": round(tgt_miss, 6),
        }

    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref_fin, qs))
    if len(edges) < 3:
        return {
            "status": "CONSTANT_OR_LOW_CARDINALITY",
            "psi": 0.0,
            "ref_finite_n": int(len(ref_fin)),
            "tgt_finite_n": int(len(tgt_fin)),
            "ref_missing_rate": round(ref_miss, 6),
            "tgt_missing_rate": round(tgt_miss, 6),
        }

    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_cnt, _ = np.histogram(ref_fin, bins=edges)
    tgt_cnt, _ = np.histogram(tgt_fin, bins=edges)

    p = ref_cnt.astype(np.float64) / len(ref_fin)
    q = tgt_cnt.astype(np.float64) / len(tgt_fin)
    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)
    p /= np.sum(p)
    q /= np.sum(q)

    psi = float(np.sum((q - p) * np.log(q / p)))
    return {
        "status": "OK",
        "psi": round(psi, 6),
        "n_bins_used": int(len(edges) - 1),
        "ref_finite_n": int(len(ref_fin)),
        "tgt_finite_n": int(len(tgt_fin)),
        "ref_missing_rate": round(ref_miss, 6),
        "tgt_missing_rate": round(tgt_miss, 6),
    }


def paired_moving_block_bootstrap(
    origin_times: np.ndarray,
    y: np.ndarray,
    yhat_a: np.ndarray,
    yhat_b: np.ndarray,
    w: np.ndarray,
    *,
    block_length: int = 20,
    n_replicates: int = 1000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Paired moving-block bootstrap over sorted unique origin_time groups for delta_raw_skill = skill(B) - skill(A)."""
    orig = np.asarray(origin_times, dtype=np.int64).ravel()
    y64 = np.asarray(y, dtype=np.float64).ravel()
    pa = np.asarray(yhat_a, dtype=np.float64).ravel()
    pb = np.asarray(yhat_b, dtype=np.float64).ravel()
    w64 = np.asarray(w, dtype=np.float64).ravel()

    n = len(orig)
    if not (len(y64) == len(pa) == len(pb) == len(w64) == n):
        raise MetricContractError("Paired bootstrap input length mismatch.")
    if n == 0:
        raise MetricContractError("Empty paired bootstrap input.")

    # Pre-aggregate sufficient statistics (D, SSE_a, SSE_b, sum_w) per unique origin_time tick!
    uniq_t, inv = np.unique(orig, return_inverse=True)
    T = len(uniq_t)
    d_by_t = np.zeros(T, dtype=np.float64)
    sse_a_by_t = np.zeros(T, dtype=np.float64)
    sse_b_by_t = np.zeros(T, dtype=np.float64)
    w_by_t = np.zeros(T, dtype=np.float64)

    np.add.at(d_by_t, inv, w64 * (y64 ** 2))
    np.add.at(sse_a_by_t, inv, w64 * ((y64 - pa) ** 2))
    np.add.at(sse_b_by_t, inv, w64 * ((y64 - pb) ** 2))
    np.add.at(w_by_t, inv, w64)

    base_a = compute_competition_metrics(y64, pa, w64)
    base_b = compute_competition_metrics(y64, pb, w64)
    if base_a["status"] != "OK" or base_b["status"] != "OK":
        return {"status": "UNDEFINED", "reason": "undefined_base_metric", "unique_origins": int(T)}

    obs_delta_skill = float(base_b["raw_skill"] - base_a["raw_skill"])
    obs_delta_rmse = float(base_b["weighted_rmse"] - base_a["weighted_rmse"])

    L = max(1, min(int(block_length), T))
    n_starts = max(1, T - L + 1)
    n_blocks = int(math.ceil(T / L))
    support_label = "OK" if T >= 30 else "EXPLORATORY_FEW_ORIGINS"

    rng = np.random.default_rng(seed)
    delta_skills = np.empty(n_replicates, dtype=np.float64)
    delta_rmses = np.empty(n_replicates, dtype=np.float64)
    valid_reps = 0

    for b in range(n_replicates):
        starts = rng.integers(0, n_starts, size=n_blocks)
        idx_list = []
        for s in starts.tolist():
            idx_list.extend(range(s, min(s + L, T)))
        idx = np.asarray(idx_list[:T], dtype=np.int64)

        D = float(np.sum(d_by_t[idx]))
        SW = float(np.sum(w_by_t[idx]))
        if D <= 0.0 or SW <= 0.0:
            continue
        sse_a = float(np.sum(sse_a_by_t[idx]))
        sse_b = float(np.sum(sse_b_by_t[idx]))
        delta_skills[valid_reps] = (1.0 - sse_b / D) - (1.0 - sse_a / D)
        delta_rmses[valid_reps] = math.sqrt(max(0.0, sse_b / SW)) - math.sqrt(max(0.0, sse_a / SW))
        valid_reps += 1

    if valid_reps < 50:
        return {"status": "INSUFFICIENT_VALID_REPLICATES", "valid_replicates": valid_reps, "unique_origins": int(T)}

    ds = delta_skills[:valid_reps]
    dr = delta_rmses[:valid_reps]
    return {
        "status": "OK",
        "support_flag": support_label,
        "unique_origins": int(T),
        "block_length": int(L),
        "replicates": int(valid_reps),
        "seed": int(seed),
        "observed_delta_raw_skill_b_minus_a": round(obs_delta_skill, 6),
        "ci95_delta_raw_skill": [round(float(np.percentile(ds, 2.5)), 6), round(float(np.percentile(ds, 97.5)), 6)],
        "prob_b_beats_a_raw_skill": round(float(np.mean(ds > 0.0)), 4),
        "observed_delta_rmse_b_minus_a": round(obs_delta_rmse, 6),
        "ci95_delta_rmse": [round(float(np.percentile(dr, 2.5)), 6), round(float(np.percentile(dr, 97.5)), 6)],
        "caveat": "Moving-block percentile CI over origin_time groups; descriptive uncertainty under temporal dependence, not an IID significance guarantee.",
    }
