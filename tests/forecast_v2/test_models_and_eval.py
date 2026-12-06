"""Tests for T05/T06: Real CPU models, weights, inner-only early stop, device probe, and lockbox seal."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from forecast_lab.config import validate_config_dict
from forecast_lab.contracts import LeakageViolationError, ModelFitError, NamespaceViolationError, PredictContractError
from forecast_lab.data.registry import validate_dataset_dir
from forecast_lab.evaluation.metrics import compute_competition_metrics
from forecast_lab.evaluation.runner import (
    evaluate_final_once,
    freeze_candidate,
    run_dev_backtest,
    run_legacy_diagnostic_dev_only,
)
from forecast_lab.features.preprocessor import ClipPolicy, FoldPreprocessor
from forecast_lab.inference.bundle import load_model_bundle, save_model_bundle
from forecast_lab.models.adapters import (
    LightGBMAdapter,
    WeightedMeanAdapter,
    WeightedRidgeAdapter,
    ZeroAdapter,
)
from forecast_lab.models.device import is_device_or_oom_error, probe_lgbm_device
from forecast_lab.splits.planner import plan_group_time_splits
from forecast_lab.synthetic.chronoshift import ChronoShiftParams, generate_chronoshift_dataset


def test_device_probe_and_error_classifier() -> None:
    cpu_probe = probe_lgbm_device("cpu", threads=2)
    assert cpu_probe.actual_device == "cpu"
    assert cpu_probe.fallback_used is False

    # On this CPU host without CUDA LightGBM build, requesting cuda cleanly falls back to cpu
    cuda_probe = probe_lgbm_device("cuda", threads=2, allow_cpu_fallback=True)
    assert cuda_probe.actual_device == "cpu"
    assert cuda_probe.fallback_used is True

    assert is_device_or_oom_error(RuntimeError("CUDA Tree Learner was not enabled in this build"))
    assert not is_device_or_oom_error(ValueError("Feature column count mismatch"))


def test_real_models_linear_teacher_accuracy_and_weight_sensitivity(tmp_path: Path) -> None:
    """Actual CPU Ridge and LightGBM must learn noise-free LINEAR_TEACHER and respond to sample weights."""
    d_dir = tmp_path / "teacher"
    generate_chronoshift_dataset(
        ChronoShiftParams(
            scenario="LINEAR_TEACHER",
            seed=42,
            groups=4,
            ticks=90,
            leads=(1,),
            feature_count=5,
            noise_free_teacher=True,
        ),
        d_dir,
    )
    fi = pq.read_table(d_dir / "forecast_inputs.parquet")
    lbl = pq.read_table(d_dir / "labels.parquet")

    n = fi.num_rows
    split_i = int(0.8 * n)
    tr_fi, va_fi = fi.slice(0, split_i), fi.slice(split_i)
    y_tr = lbl["y"].to_numpy()[:split_i].astype(np.float64)
    w_tr = lbl["sample_weight"].to_numpy()[:split_i].astype(np.float64)
    y_va = lbl["y"].to_numpy()[split_i:].astype(np.float64)
    w_va = lbl["sample_weight"].to_numpy()[split_i:].astype(np.float64)

    from forecast_lab.config import FeaturesConfig

    fcfg = FeaturesConfig(allowed_numeric=["x0", "x1", "x2", "x3", "x4"], categoricals=["series_id"])
    prep = FoldPreprocessor.fit(tr_fi, fcfg, namespace="SYNTHETIC_LAB", dataset_manifest_sha="d", split_sha="s", train_ids_sha="t", fit_cutoff=70)

    # Ridge on noise-free linear teacher must achieve near-perfect skill
    X_tr_l = FoldPreprocessor.transform_for_linear(tr_fi, prep)
    X_va_l = FoldPreprocessor.transform_for_linear(va_fi, prep)
    ridge = WeightedRidgeAdapter(params={"alpha": 1e-4}, seed=42).fit(X_tr_l, y_tr, w_tr, feature_names=prep.feature_order)
    p_ridge = ridge.predict(X_va_l)
    m_ridge = compute_competition_metrics(y_va, p_ridge, w_va)
    assert m_ridge["raw_skill"] > 0.999

    # LightGBM on noise-free linear teacher must learn strong positive skill
    X_tr_t, cat_idx, fnames = FoldPreprocessor.transform_for_trees(tr_fi, prep)
    X_va_t, _, _ = FoldPreprocessor.transform_for_trees(va_fi, prep)
    lgbm = LightGBMAdapter(
        params={"num_leaves": 15, "max_depth": 4, "min_data_in_leaf": 5, "learning_rate": 0.1, "max_rounds": 80},
        seed=42,
        threads=2,
    ).fit(X_tr_t, y_tr, w_tr, cat_indices=cat_idx, feature_names=fnames, fixed_rounds=80)
    p_lgbm = lgbm.predict(X_va_t)
    m_lgbm = compute_competition_metrics(y_va, p_lgbm, w_va)
    assert m_lgbm["raw_skill"] > 0.90

    # Verify sample_weight actually affects training!
    w_skew = np.where(y_tr > 0, 100.0, 0.01)
    m_mean_u = WeightedMeanAdapter().fit(X_tr_t, y_tr, np.ones_like(y_tr))
    m_mean_w = WeightedMeanAdapter().fit(X_tr_t, y_tr, w_skew)
    assert m_mean_w.weighted_mean > m_mean_u.weighted_mean + 0.5

    lgbm_w = LightGBMAdapter(
        params={"num_leaves": 15, "max_depth": 4, "min_data_in_leaf": 5, "learning_rate": 0.1, "max_rounds": 40},
        seed=42,
        threads=2,
    ).fit(X_tr_t, y_tr, w_skew, cat_indices=cat_idx, feature_names=fnames, fixed_rounds=40)
    assert not np.allclose(p_lgbm, lgbm_w.predict(X_va_t), atol=1e-3)

    # Verify safe bundle serialization roundtrip parity & tamper/namespace protection
    clip = ClipPolicy.fit(y_tr, "t", "fit_target_percentile_0p1_99p9_buffer10")
    bdir = tmp_path / "bundle_lgbm"
    save_model_bundle(
        bdir,
        model=lgbm,
        preprocessor=prep,
        clip_policy=clip,
        namespace="SYNTHETIC_LAB",
        dataset_id="teacher",
        dataset_manifest_sha="d",
        split_sha="s",
        config_sha="c",
        config_resolved={},
    )
    loaded = load_model_bundle(bdir, expected_namespace="SYNTHETIC_LAB")
    np.testing.assert_allclose(loaded.model.predict(X_va_t), p_lgbm, atol=1e-12, rtol=1e-12)

    # Cross-namespace load fails
    with pytest.raises(NamespaceViolationError):
        load_model_bundle(bdir, expected_namespace="KAGGLE_TRAIN_ONLY")

    # Tampering model.txt fails SHA-256 check
    (bdir / "model.txt").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(PredictContractError, match="integrity check failed"):
        load_model_bundle(bdir, expected_namespace="SYNTHETIC_LAB")


def test_outer_val_label_perturbation_cannot_alter_dev_predictions_and_lockbox_refuses_repeat(tmp_path: Path) -> None:
    """End-to-end test: perturbing outer val labels leaves fold predictions identical; lockbox refuses 2nd eval."""
    d_clean = tmp_path / "data_clean"
    generate_chronoshift_dataset(
        ChronoShiftParams(scenario="STATIONARY", seed=101, groups=4, ticks=90, leads=(1, 3), feature_count=6),
        d_clean,
    )

    cfg_dict = {
        "schema_version": 2,
        "namespace": "SYNTHETIC_LAB",
        "dataset_id": "e2e_iso_test",
        "seed": 42,
        "data": {
            "raw_dir": str(d_clean),
            "label_availability": "known",
            "observation_delay_ticks": 0,
            "label_delay_ticks": 2,
        },
        "splits": {
            "final_fraction": 0.15,
            "dev_folds": [[0.55, 0.70], [0.70, 0.85], [0.85, 1.00]],
            "inner_val_fraction": 0.15,
            "gap_groups": 0,
            "cutoff": "strict_before_val_origin",
            "exposure_status": "synthetic_same_author_locked",
        },
        "features": {
            "policy": "public_asof",
            "allowed_numeric": ["x0", "x1", "x2", "x3", "obs_v_current", "obs_v_lag_1"],
            "categoricals": ["series_id", "category", "horizon_id"],
            "imputation": "fold_median",
            "clip": "fit_target_percentile_0p1_99p9_buffer10",
        },
        "models": {
            "names": ["zero", "mean", "ridge", "lgbm"],
            "ridge": {"alpha": 1.0},
            "lgbm": {"num_leaves": 7, "max_depth": 3, "min_data_in_leaf": 10, "learning_rate": 0.1, "max_rounds": 30, "patience": 10, "max_bin": 31},
            "device": "cpu",
            "threads": 2,
        },
        "selection": {"primary_metric": "raw_skill", "tie_tolerance": 1e-6, "trial_budget": 1},
    }
    cfg = validate_config_dict(cfg_dict)
    validate_dataset_dir(cfg, d_clean)
    s_manifest = plan_group_time_splits(cfg, d_clean, tmp_path / "split")

    # Run dev backtest on clean data
    run_dev_backtest(cfg, tmp_path / "split", tmp_path / "dev_clean", data_dir=d_clean)

    # Perturb Fold 3 outer validation labels AND lockbox labels massively!
    d_pert = tmp_path / "data_pert"
    d_pert.mkdir()
    for fname in ["forecast_inputs.parquet", "availability.parquet"]:
        pq.write_table(pq.read_table(d_clean / fname), d_pert / fname)

    f3_val_ids = set(pq.read_table(tmp_path / "split" / s_manifest["folds"][2]["val_ids_file"])["id"].to_pylist())
    lb_ids = set(pq.read_table(tmp_path / "split" / s_manifest["lockbox"]["sealed_ids_file"])["id"].to_pylist())
    lbl = pq.read_table(d_clean / "labels.parquet")
    y_new = lbl["y"].to_numpy().copy()
    for i, lid in enumerate(lbl["id"].to_pylist()):
        if str(lid) in f3_val_ids or str(lid) in lb_ids:
            y_new[i] = y_new[i] * 500.0 + 1000.0
    import pyarrow as pa

    pq.write_table(
        lbl.set_column(1, "y", pa.array(y_new, type=pa.float64())),
        d_pert / "labels.parquet",
    )

    run_dev_backtest(cfg, tmp_path / "split", tmp_path / "dev_pert", data_dir=d_pert)

    # Fold 3 LightGBM predictions MUST be bitwise identical despite outer-val & lockbox target corruption!
    p_clean = pq.read_table(tmp_path / "dev_clean" / "predictions" / "lgbm_fold_3_predictions.parquet")["yhat_final"].to_numpy()
    p_pert = pq.read_table(tmp_path / "dev_pert" / "predictions" / "lgbm_fold_3_predictions.parquet")["yhat_final"].to_numpy()
    np.testing.assert_array_equal(p_clean, p_pert)

    # Freeze & evaluate final ONCE; second evaluation against same lockbox MUST raise LeakageViolationError!
    freeze_candidate(tmp_path / "dev_clean", tmp_path / "frozen")
    exp_reg = tmp_path / "EXPOSURE_REGISTRY.jsonl"
    evaluate_final_once(tmp_path / "frozen", tmp_path / "final_1", exposure_registry_path=exp_reg)
    with pytest.raises(LeakageViolationError, match="Lockbox already exposed"):
        evaluate_final_once(tmp_path / "frozen", tmp_path / "final_2", exposure_registry_path=exp_reg)

    # Dev-only legacy diagnostic runs cleanly without touching lockbox
    diag = run_legacy_diagnostic_dev_only(cfg, tmp_path / "split", tmp_path / "diag", data_dir=d_clean)
    assert diag["scope"] == "LEGACY_DEVELOPMENT_ONLY_NO_LOCKBOX_NO_EXPORT"
    assert diag["legacy_pooled"]["status"] == "OK"
    assert diag["strict_fold_local_pooled"]["status"] == "OK"

    # RT-01 regression test: tampering labels.parquet on disk after freeze MUST be caught by evaluate_final_once
    lbl_orig = pq.read_table(d_clean / "labels.parquet")
    y_tamp = lbl_orig["y"].to_numpy().copy()
    y_tamp[0] += 123.45
    pq.write_table(lbl_orig.set_column(1, "y", pa.array(y_tamp, type=pa.float64())), d_clean / "labels.parquet")
    with pytest.raises(Exception, match="modified after validation/freeze"):
        evaluate_final_once(tmp_path / "frozen", tmp_path / "final_tampered", exposure_registry_path=tmp_path / "fresh_exp.jsonl")


def test_rt07_ridge_sample_weight_scale_invariance() -> None:
    """RT-07: Scaling training sample_weight by 1e7 must NOT wipe out Ridge L2 regularization."""
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.0, size=(300, 10))
    # Collinear noisy features where unregularized OLS differs materially from Ridge(alpha=50)
    X[:, 1] = X[:, 0] + rng.normal(0.0, 0.01, size=300)
    y = 0.2 * X[:, 0] + rng.normal(0.0, 1.5, size=300)
    w_unit = rng.uniform(0.5, 2.0, size=300)
    w_huge = w_unit * 1e7

    m_unit = WeightedRidgeAdapter(params={"alpha": 50.0}, seed=42).fit(X, y, w_unit)
    m_huge = WeightedRidgeAdapter(params={"alpha": 50.0}, seed=42).fit(X, y, w_huge)
    np.testing.assert_allclose(m_unit.predict(X), m_huge.predict(X), rtol=1e-5, atol=1e-6)

    # Verify raw unnormalized mode WOULD diverge on 1e7 weights (negative control for the bug)
    m_unnorm = WeightedRidgeAdapter(params={"alpha": 50.0, "normalize_weights": False}, seed=42).fit(X, y, w_huge)
    assert float(np.max(np.abs(m_unit.predict(X) - m_unnorm.predict(X)))) > 1e-2
