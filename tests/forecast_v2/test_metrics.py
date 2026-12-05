"""Tests for T05: Exact float64 competition metrics, oracle parity, pooling, and strict ID scoring."""

from __future__ import annotations

import json
import math

import numpy as np
import pyarrow as pa
import pytest

from forecast_lab.contracts import LeakageViolationError, MetricContractError
from forecast_lab.evaluation.evaluator import build_prediction_ledger, score_prediction_ledger
from forecast_lab.evaluation.metrics import (
    compute_competition_metrics,
    compute_public_metrics,
    pool_disjoint_fold_metrics,
)
from forecast_lab.synthetic.oracle import oracle_competition_metrics


def test_hand_calculated_spec_example() -> None:
    """Spec §8.4 hand example: y=[1,-2], yhat=[0.5,-1], w=[2,1]."""
    y = [1.0, -2.0]
    yhat = [0.5, -1.0]
    w = [2.0, 1.0]

    m = compute_competition_metrics(y, yhat, w)
    orc = oracle_competition_metrics(y, yhat, w)

    assert m["status"] == "OK"
    assert math.isclose(m["denom"], 6.0, abs_tol=1e-12)
    assert math.isclose(m["sse"], 1.5, abs_tol=1e-12)
    assert math.isclose(m["ratio"], 0.25, abs_tol=1e-12)
    assert math.isclose(m["raw_skill"], 0.75, abs_tol=1e-12)
    assert math.isclose(m["clipped_score"], math.sqrt(0.75), abs_tol=1e-12)
    assert math.isclose(m["weighted_rmse"], math.sqrt(0.5), abs_tol=1e-12)

    for k in ["denom", "sse", "sum_w", "mae_num", "ratio", "raw_skill", "clipped_score", "weighted_rmse", "weighted_mae"]:
        assert math.isclose(m[k], orc[k], rel_tol=1e-12, abs_tol=1e-12)


def test_random_vectors_match_independent_scalar_oracle() -> None:
    rng = np.random.default_rng(2026)
    for n in [1, 17, 1000, 15000]:
        y = rng.normal(0.0, 2.5, size=n)
        yhat = 0.3 * y + rng.normal(0.0, 1.5, size=n)
        w = rng.uniform(0.0, 5.0, size=n)
        m = compute_competition_metrics(y, yhat, w)
        orc = oracle_competition_metrics(y.tolist(), yhat.tolist(), w.tolist())
        assert m["status"] == orc["status"] == "OK"
        for k in ["denom", "sse", "sum_w", "ratio", "raw_skill", "clipped_score", "weighted_rmse", "weighted_mae"]:
            assert math.isclose(m[k], orc[k], rel_tol=1e-10, abs_tol=1e-12)


def test_zero_baseline_negative_skill_and_undefined_edges() -> None:
    y = np.array([1.0, -2.0, 0.5], dtype=np.float64)
    w = np.array([1.0, 2.0, 1.0], dtype=np.float64)

    # Zero predictor -> raw_skill == 0, clipped_score == 0
    m0 = compute_competition_metrics(y, np.zeros_like(y), w)
    assert math.isclose(m0["raw_skill"], 0.0, abs_tol=1e-12)
    assert math.isclose(m0["clipped_score"], 0.0, abs_tol=1e-12)

    # Bad predictor -> negative raw_skill preserved, clipped_score floored at 0
    mbad = compute_competition_metrics(y, -3.0 * y, w)
    assert mbad["raw_skill"] < 0.0
    assert mbad["ratio"] > 1.0
    assert mbad["clipped_score"] == 0.0

    # Zero target energy -> UNDEFINED and strict JSON (no NaN)
    m_zero_y = compute_competition_metrics([0.0, 0.0], [0.1, -0.1], [1.0, 1.0])
    assert m_zero_y["status"] == "UNDEFINED"
    assert m_zero_y["undefined_reason"] == "zero_target_energy"
    assert m_zero_y["raw_skill"] is None
    json.dumps(m_zero_y, allow_nan=False)

    # Zero total weight -> UNDEFINED
    m_zero_w = compute_competition_metrics([1.0, 2.0], [1.0, 2.0], [0.0, 0.0])
    assert m_zero_w["status"] == "UNDEFINED"
    assert m_zero_w["undefined_reason"] == "zero_total_weight"
    json.dumps(m_zero_w, allow_nan=False)

    # Negative weight & NaN/Inf fail closed
    with pytest.raises(MetricContractError):
        compute_competition_metrics([1.0], [1.0], [-0.1])
    with pytest.raises(MetricContractError):
        compute_competition_metrics([1.0], [np.nan], [1.0])
    with pytest.raises(MetricContractError):
        compute_competition_metrics([np.inf], [0.0], [1.0])


def test_disjoint_fold_pooling_equals_exact_pooled_not_average_clipped() -> None:
    # Unequal fold sizes where fold 1 is terrible (clipped=0) and fold 2 is good
    y1, p1, w1 = np.array([1.0, 1.0]), np.array([-2.0, -2.0]), np.array([1.0, 1.0])
    y2, p2, w2 = np.array([2.0, -2.0, 3.0, -3.0]), np.array([1.8, -1.8, 2.7, -2.7]), np.array([2.0, 2.0, 2.0, 2.0])

    m1 = compute_competition_metrics(y1, p1, w1)
    m2 = compute_competition_metrics(y2, p2, w2)
    pooled = pool_disjoint_fold_metrics([m1, m2])
    direct = compute_competition_metrics(np.concatenate([y1, y2]), np.concatenate([p1, p2]), np.concatenate([w1, w2]))

    assert math.isclose(pooled["pooled"]["raw_skill"], direct["raw_skill"], rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(pooled["pooled"]["clipped_score"], direct["clipped_score"], rel_tol=1e-12, abs_tol=1e-12)
    # Pooled clipped score must NOT equal naive unweighted mean of clipped fold scores
    assert not math.isclose(pooled["pooled"]["clipped_score"], pooled["macro_fold_summary"]["clipped_score_mean"], abs_tol=1e-3)


def test_public_metrics_and_strict_id_join_scorer() -> None:
    pm = compute_public_metrics([10.0, 20.0], [12.0, 18.0], train_seasonal_mae_denom=4.0)
    assert math.isclose(pm["mae"], 2.0)
    assert math.isclose(pm["mase"], 0.5)

    pm_zero = compute_public_metrics([10.0, 20.0], [12.0, 18.0], train_seasonal_mae_denom=0.0)
    assert pm_zero["mase"] is None
    assert pm_zero["mase_status"] == "UNDEFINED_ZERO_DENOM"

    ledger = build_prediction_ledger(
        run_id="r1",
        namespace="SYNTHETIC_LAB",
        dataset_id="d1",
        fold_id="fold_1",
        model_id="ridge",
        seed=42,
        ids=["a", "b"],
        series_ids=["S0", "S0"],
        origin_times=np.array([1, 2], dtype=np.int64),
        horizon_ids=["h1", "h1"],
        yhat_raw=np.array([0.5, -1.0]),
        yhat_final=np.array([0.5, -1.0]),
        model_artifact_sha="abc",
    )
    labels = pa.table(
        {
            "id": pa.array(["b", "a"], type=pa.string()),  # Intentionally reversed order!
            "y": pa.array([-2.0, 1.0], type=pa.float64()),
            "sample_weight": pa.array([1.0, 2.0], type=pa.float64()),
        }
    )
    scored = score_prediction_ledger(ledger, labels, ["a", "b"])
    assert math.isclose(scored["overall"]["raw_skill"], 0.75, abs_tol=1e-12)

    # Missing requested ID fails closed
    with pytest.raises(MetricContractError, match="coverage mismatch"):
        score_prediction_ledger(ledger, labels, ["a", "b", "c"])

    # Smuggled target column inside predictions fails closed
    bad_ledger = ledger.append_column("y", pa.array([1.0, -2.0], type=pa.float64()))
    with pytest.raises(LeakageViolationError):
        score_prediction_ledger(bad_ledger, labels, ["a", "b"])
