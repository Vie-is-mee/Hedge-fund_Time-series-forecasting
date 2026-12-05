"""Unit & leakage tests for P1/P2 modules: drift PSI, block bootstrap, ACI, CatBoost/XGBoost/Recency, and Causal TCN/PatchTST."""

from __future__ import annotations

import numpy as np
import pytest

from forecast_lab.diagnostics.bootstrap_drift import compute_psi_train_binned, paired_moving_block_bootstrap
from forecast_lab.diagnostics.uncertainty import (
    enforce_noncrossing_bounds,
    evaluate_prediction_intervals,
    fit_split_conformal_q,
    run_delayed_feedback_aci,
)
from forecast_lab.models.p1_adapters import (
    CatBoostRegressorAdapter,
    HorizonSpecialistLGBM,
    XGBoostHistAdapter,
    compute_exponential_recency_weights,
    rolling_window_mask,
)
from forecast_lab.models.sequence_torch import (
    build_causal_sequence_windows,
    fit_sequence_normalizer_train_only,
    train_and_predict_sequence_model,
)


def test_psi_and_paired_block_bootstrap() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, size=500)
    same = rng.normal(0.0, 1.0, size=500)
    shifted = rng.normal(2.5, 1.0, size=500)

    r_same = compute_psi_train_binned(ref, same)
    r_shift = compute_psi_train_binned(ref, shifted)
    assert r_same["status"] == "OK" and r_same["psi"] < 0.1
    assert r_shift["status"] == "OK" and r_shift["psi"] > 1.0

    # Low support guard
    assert compute_psi_train_binned(ref[:10], same[:10], min_support=50)["status"] == "LOW_SUPPORT"

    # Paired moving-block bootstrap over 40 origin ticks
    origins = np.repeat(np.arange(40, dtype=np.int64), 4)
    y = rng.normal(0.0, 2.0, size=160)
    w = np.ones(160, dtype=np.float64)
    yhat_a = np.zeros(160, dtype=np.float64)
    yhat_b = 0.7 * y + rng.normal(0.0, 0.3, size=160)
    boot = paired_moving_block_bootstrap(origins, y, yhat_a, yhat_b, w, block_length=5, n_replicates=300, seed=2026)
    assert boot["status"] == "OK"
    assert boot["observed_delta_raw_skill_b_minus_a"] > 0.5
    assert boot["ci95_delta_raw_skill"][0] > 0.4


def test_conformal_and_delayed_aci_strict_causality() -> None:
    rng = np.random.default_rng(7)
    n_cal = 100
    y_cal = rng.normal(0.0, 1.0, size=n_cal)
    lo_cal = np.full(n_cal, -0.5)
    hi_cal = np.full(n_cal, 0.5)
    cf = fit_split_conformal_q(y_cal, lo_cal, hi_cal, alpha=0.10)
    assert cf["status"] == "OK" and cf["q"] > 0.0

    # Insufficient calibration guard
    assert fit_split_conformal_q(y_cal[:3], lo_cal[:3], hi_cal[:3], alpha=0.10)["status"] == "INSUFFICIENT_CALIBRATION"

    # Non-crossing check
    lo_s, _, hi_s, cstats = enforce_noncrossing_bounds(np.array([2.0, -1.0]), np.array([0.0, 0.0]), np.array([1.0, 1.0]))
    assert cstats["raw_lower_gt_upper_count"] == 1
    assert np.all(lo_s <= hi_s)

    # Delayed-feedback ACI causality invariance: perturbing y AFTER tick 20 MUST NOT alter intervals issued <= tick 20!
    origins = np.arange(40, dtype=np.int64)
    avail = origins + 4  # 4-tick delay!
    y_clean = rng.normal(0.0, 1.5, size=40)
    y_pert = y_clean.copy()
    y_pert[20:] = 1000.0  # Massive future perturbation at ticks >= 20
    lo_raw = np.full(40, -0.5)
    hi_raw = np.full(40, 0.5)
    init_sc = np.abs(y_cal) - 0.5

    l1, h1, info1 = run_delayed_feedback_aci(
        origin_times=origins, label_available_at=avail, y=y_clean, lo_raw=lo_raw, hi_raw=hi_raw, init_cal_scores=init_sc
    )
    l2, h2, _ = run_delayed_feedback_aci(
        origin_times=origins, label_available_at=avail, y=y_pert, lo_raw=lo_raw, hi_raw=hi_raw, init_cal_scores=init_sc
    )
    # Ticks 0..23 cannot have observed y[20] yet because avail[20] = 24!
    np.testing.assert_array_equal(l1[:24], l2[:24])
    np.testing.assert_array_equal(h1[:24], h2[:24])
    assert info1["updates_applied"] > 0
    ev = evaluate_prediction_intervals(y_clean, l1, h1, alpha=0.10)
    assert ev["status"] == "OK" and 0.0 <= ev["empirical_coverage"] <= 1.0


def test_p1_recency_rolling_and_tree_adapters_smoke() -> None:
    rng = np.random.default_rng(42)
    orig = np.repeat(np.arange(20, dtype=np.int64), 10)
    w = np.ones(200, dtype=np.float64)
    w_rec = compute_exponential_recency_weights(orig, w, half_life_fraction=0.5)
    assert w_rec[-1] > w_rec[0]

    rmask = rolling_window_mask(orig, keep_fraction=0.5)
    assert int(np.sum(rmask)) == 100 and int(orig[rmask].min()) == 10

    X = rng.normal(size=(160, 4)).astype(np.float32)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1]).astype(np.float64)
    cats = [["A" if i % 2 == 0 else "B" for i in range(160)]]
    horizons = ["h1" if i % 2 == 0 else "h3" for i in range(160)]

    cb = CatBoostRegressorAdapter(params={"iterations": 25, "depth": 3}, seed=42, threads=2).fit(
        X[:120], [c[:120] for c in cats], y[:120], w[:120], inner_eval=(X[120:140], [c[120:140] for c in cats], y[120:140], w[120:140])
    )
    assert np.all(np.isfinite(cb.predict(X[140:], [c[140:] for c in cats])))

    xg = XGBoostHistAdapter(params={"max_rounds": 25, "max_depth": 3}, seed=42, threads=2).fit(
        X[:120], y[:120], w[:120], inner_eval=(X[120:140], y[120:140], w[120:140])
    )
    assert np.all(np.isfinite(xg.predict(X[140:])))

    hs = HorizonSpecialistLGBM(
        {"num_leaves": 7, "max_depth": 3, "min_data_in_leaf": 10, "max_rounds": 15}, min_train_rows=30, seed=42, threads=2
    ).fit(X[:120], y[:120], w[:120], horizons[:120], cat_indices=[], feature_names=["f0", "f1", "f2", "f3"], pooled_fixed_rounds=15)
    assert np.all(np.isfinite(hs.predict(X[120:], horizons[120:])))


def test_causal_sequence_windows_invariance_and_tcn_patchtst_smoke() -> None:
    rng = np.random.default_rng(123)
    T = 40
    obs_series = ["S0"] * T
    obs_time = np.arange(T, dtype=np.int64)
    obs_avail = obs_time + 1  # 1-tick observation delay!
    obs_mat_clean = rng.normal(size=(T, 3)).astype(np.float32)
    obs_mat_pert = obs_mat_clean.copy()
    obs_mat_pert[25:] = 1e6  # Future corruption at ticks >= 25

    means, stds = fit_sequence_normalizer_train_only(obs_time, obs_avail, obs_mat_clean, fit_cutoff=24)
    means_p, stds_p = fit_sequence_normalizer_train_only(obs_time, obs_avail, obs_mat_pert, fit_cutoff=24)
    np.testing.assert_array_equal(means, means_p)
    np.testing.assert_array_equal(stds, stds_p)

    req_orig = np.arange(10, 26, dtype=np.int64)
    w_clean = build_causal_sequence_windows(
        obs_series=obs_series, obs_time=obs_time, obs_available_at=obs_avail, obs_matrix=obs_mat_clean,
        req_series=["S0"] * len(req_orig), req_origin_time=req_orig, req_horizon_id=["h1"] * len(req_orig),
        seq_len=16, series_vocab={"S0": 1}, horizon_vocab={"h1": 1}, means=means, stds=stds, min_obs_in_window=4,
    )
    w_pert = build_causal_sequence_windows(
        obs_series=obs_series, obs_time=obs_time, obs_available_at=obs_avail, obs_matrix=obs_mat_pert,
        req_series=["S0"] * len(req_orig), req_origin_time=req_orig, req_horizon_id=["h1"] * len(req_orig),
        seq_len=16, series_vocab={"S0": 1}, horizon_vocab={"h1": 1}, means=means, stds=stds, min_obs_in_window=4,
    )
    # Even at origin=25, tick 25 has obs_avail=26 > 25, so ALL windows for origin<=25 MUST be bitwise identical!
    np.testing.assert_array_equal(w_clean.X_seq, w_pert.X_seq)
    assert np.all(w_clean.max_source_time < req_orig)

    # Tiny 2-epoch CPU smoke for BOTH TCN and PatchTST
    y_dummy = rng.normal(size=len(req_orig)).astype(np.float64)
    w_dummy = np.ones(len(req_orig), dtype=np.float64)
    for arch in ["tcn", "patchtst"]:
        preds, meta = train_and_predict_sequence_model(
            arch,
            train_set=w_clean, y_train=y_dummy, w_train=w_dummy,
            inner_val_set=w_clean, y_inner_val=y_dummy, w_inner_val=w_dummy,
            eval_set=w_clean, n_series_vocab=3, n_horizon_vocab=3,
            seed=42, epochs=2, patience=2, batch_size=8, prefer_cuda=False,
        )
        assert len(preds) == len(req_orig) and np.all(np.isfinite(preds))
        assert meta["params"] > 0
