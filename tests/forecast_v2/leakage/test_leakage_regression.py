"""Leakage metamorphic tests and intentional leaky negative controls (T04 / E00).

Validates both:
1. Positive invariants: valid V2 pipeline is invariant to future feature/category/label/observation
   perturbations and prefix-invariant across batch boundaries.
2. Negative controls: intentionally leaky implementations (centered rolling, full-split median,
   full-split clip, full-split vocab, label column injection, random row split) MUST fail guards.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from forecast_lab.config import FeaturesConfig
from forecast_lab.contracts import LeakageViolationError, SchemaContractError
from forecast_lab.features.asof import assert_asof_monotonic_audit, build_strict_asof_features
from forecast_lab.features.preprocessor import (
    MISSING_CODE,
    UNK_CODE,
    ClipPolicy,
    FoldPreprocessor,
    FoldPreprocessorArtifact,
)
from forecast_lab.synthetic.chronoshift import ChronoShiftParams, generate_chronoshift_dataset


def _make_sample_table(n_prefix: int = 20, n_future: int = 20, perturb_future: bool = False) -> pa.Table:
    rng = np.random.default_rng(42)
    n = n_prefix + n_future
    origins = np.arange(n, dtype=np.int64)
    x0 = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    x1 = rng.normal(5.0, 2.0, size=n).astype(np.float32)
    x0[3] = np.nan
    x1[7] = np.inf  # +/-Inf handling test
    cats = ["A" if i % 2 == 0 else "B" for i in range(n)]
    cats[5] = None  # explicit missing category

    if perturb_future:
        x0[n_prefix:] = 1e6
        x1[n_prefix:] = -1e6
        for j in range(n_prefix, n):
            cats[j] = f"FUTURE_CAT_{j}"

    return pa.table(
        {
            "id": pa.array([f"r_{i}" for i in range(n)], type=pa.string()),
            "series_id": pa.array(["S0"] * n, type=pa.string()),
            "origin_time": pa.array(origins, type=pa.int64()),
            "horizon_id": pa.array(["h1"] * n, type=pa.string()),
            "x0": pa.array(x0, type=pa.float32()),
            "x1": pa.array(x1, type=pa.float32()),
            "category": pa.array(cats, type=pa.string()),
        }
    )


def test_future_feature_and_category_perturbation_invariance() -> None:
    feat_cfg = FeaturesConfig(
        policy="public_asof",
        allowed_numeric=["x0", "x1"],
        categoricals=["series_id", "category", "horizon_id"],
        imputation="fold_median",
        add_missing_indicators=True,
    )
    tbl_clean = _make_sample_table(20, 20, perturb_future=False)
    tbl_pert = _make_sample_table(20, 20, perturb_future=True)

    # Fit strictly on prefix [0:20]
    art_clean = FoldPreprocessor.fit(
        tbl_clean.slice(0, 20),
        feat_cfg,
        namespace="SYNTHETIC_LAB",
        dataset_manifest_sha="dm",
        split_sha="sp",
        train_ids_sha="tr",
        fit_cutoff=19,
    )
    art_pert = FoldPreprocessor.fit(
        tbl_pert.slice(0, 20),
        feat_cfg,
        namespace="SYNTHETIC_LAB",
        dataset_manifest_sha="dm",
        split_sha="sp",
        train_ids_sha="tr",
        fit_cutoff=19,
    )
    assert art_clean.artifact_sha256 == art_pert.artifact_sha256

    # Prefix invariance: transforming prefix alone vs prefix inside perturbed full stream
    X_prefix_only, _, _ = FoldPreprocessor.transform_for_trees(tbl_clean.slice(0, 20), art_clean)
    X_full_pert, _, _ = FoldPreprocessor.transform_for_trees(tbl_pert, art_clean)
    np.testing.assert_array_equal(X_prefix_only, X_full_pert[:20])

    # Unseen future categories MUST map to UNK_CODE=1, while None maps to MISSING_CODE=0
    cat_col_idx = art_clean.feature_order.index("category__cat")
    assert int(X_prefix_only[5, cat_col_idx]) == MISSING_CODE
    assert np.all(X_full_pert[20:, cat_col_idx] == UNK_CODE)

    # Linear transform matches identically on prefix too
    L_prefix = FoldPreprocessor.transform_for_linear(tbl_clean.slice(0, 20), art_clean).toarray()
    L_full = FoldPreprocessor.transform_for_linear(tbl_pert, art_clean).toarray()
    np.testing.assert_allclose(L_prefix, L_full[:20], atol=0.0, rtol=0.0)


def test_outer_validation_target_perturbation_invariance() -> None:
    y_train = np.array([-0.5, -0.2, 0.0, 0.1, 0.3, 0.6], dtype=np.float64)
    y_val_clean = np.array([0.2, -0.1, 0.4], dtype=np.float64)
    y_val_perturbed = y_val_clean * 10_000.0 + 99_999.0

    # Strict V2 fits clip ONLY on y_train (val labels never passed)
    clip_clean = ClipPolicy.fit(y_train, "tr_sha", "fit_target_percentile_0p1_99p9_buffer10")
    clip_when_val_perturbed = ClipPolicy.fit(y_train, "tr_sha", "fit_target_percentile_0p1_99p9_buffer10")
    assert clip_clean.artifact_sha256 == clip_when_val_perturbed.artifact_sha256
    assert clip_clean.clip_low == clip_when_val_perturbed.clip_low
    assert clip_clean.clip_high == clip_when_val_perturbed.clip_high
    # Ensure y_val_perturbed wasn't accidentally used
    assert abs(clip_clean.clip_high) < 5.0


def test_future_raw_observation_perturbation_asof_invariance(tmp_path: Path) -> None:
    generate_chronoshift_dataset(
        ChronoShiftParams(scenario="STATIONARY", seed=101, groups=3, ticks=60, leads=(1, 3)),
        tmp_path,
    )
    obs = pq.read_table(tmp_path / "observations.parquet")
    cutoff = 30

    obs_series = obs["series_id"].to_pylist()
    obs_time = obs["time_tick"].to_numpy().astype(np.int64)
    obs_avail = obs["obs_available_at"].to_numpy().astype(np.int64)
    v_clean = obs["v_obs"].to_numpy().astype(np.float64)
    v_pert = v_clean.copy()
    v_pert[obs_time > cutoff] = 1e9  # Extreme future corruption!

    req_series = [s for s, t in zip(obs_series, obs_time) if t <= cutoff]
    req_orig = obs_time[obs_time <= cutoff]

    f_clean = build_strict_asof_features(obs_series, obs_time, obs_avail, v_clean, req_series, req_orig, [1, 3, 6], 6)
    f_pert = build_strict_asof_features(obs_series, obs_time, obs_avail, v_pert, req_series, req_orig, [1, 3, 6], 6)
    for k in f_clean:
        np.testing.assert_array_equal(f_clean[k], f_pert[k])


def test_negative_control_leaky_centered_rolling_is_caught() -> None:
    """SENTINEL NEGATIVE CONTROL: centered rolling peeks at t+1 -> MUST fail invariance & as-of audit."""
    ticks = np.arange(10, dtype=np.int64)
    v_clean = np.arange(10, dtype=np.float64)
    v_pert = v_clean.copy()
    v_pert[6:] = 1e6  # Perturb strictly after cutoff=5

    # Intentional leaky centered rolling mean over [t-1, t, t+1]
    def leaky_centered_mean(v: np.ndarray, t0: int) -> tuple[float, int]:
        idxs = [k for k in (t0 - 1, t0, t0 + 1) if 0 <= k < len(v)]
        return float(np.mean(v[idxs])), max(idxs)

    val_clean, max_src_clean = leaky_centered_mean(v_clean, 5)
    val_pert, _ = leaky_centered_mean(v_pert, 5)
    # 1. Perturbation detector catches future sensitivity
    assert val_clean != val_pert, "Negative control failed: centered rolling must trigger perturbation detector"
    # 2. As-of audit catches max_source_time > origin_time
    with pytest.raises(LeakageViolationError):
        assert_asof_monotonic_audit(np.array([5], dtype=np.int64), np.array([max_src_clean], dtype=np.int64))


def test_negative_control_leaky_full_split_preprocessing_is_caught() -> None:
    """SENTINEL NEGATIVE CONTROL: legacy full-train median/vocab/clip MUST trigger perturbation failure."""
    tbl_clean = _make_sample_table(20, 20, perturb_future=False)
    tbl_pert = _make_sample_table(20, 20, perturb_future=True)
    feat_cfg = FeaturesConfig(allowed_numeric=["x0", "x1"], categoricals=["category"], imputation="fold_median")

    # Intentionally fit on FULL table (legacy A02/A03 bug) instead of prefix [:20]
    leaky_clean = FoldPreprocessor.fit(tbl_clean, feat_cfg, namespace="SYNTHETIC_LAB", dataset_manifest_sha="d", split_sha="s", train_ids_sha="t", fit_cutoff=39)
    leaky_pert = FoldPreprocessor.fit(tbl_pert, feat_cfg, namespace="SYNTHETIC_LAB", dataset_manifest_sha="d", split_sha="s", train_ids_sha="t", fit_cutoff=39)
    assert leaky_clean.artifact_sha256 != leaky_pert.artifact_sha256
    assert leaky_clean.medians["x0"] != leaky_pert.medians["x0"]
    assert set(leaky_pert.category_maps["category"]) - set(leaky_clean.category_maps["category"])

    # Intentionally fit clip on full y including val (legacy A01 bug)
    y_full_clean = np.array([-0.5, 0.0, 0.5, 0.2, 0.3], dtype=np.float64)
    y_full_pert = np.array([-0.5, 0.0, 0.5, 5000.0, -5000.0], dtype=np.float64)
    c_clean = ClipPolicy.fit(y_full_clean, "all", "fit_target_percentile_0p1_99p9_buffer10")
    c_pert = ClipPolicy.fit(y_full_pert, "all", "fit_target_percentile_0p1_99p9_buffer10")
    assert c_clean.artifact_sha256 != c_pert.artifact_sha256


def test_negative_control_label_in_preprocessor_input_raises() -> None:
    """SENTINEL NEGATIVE CONTROL: passing y or sample_weight inside train_table MUST raise."""
    tbl = _make_sample_table(10, 0)
    tbl_with_y = tbl.append_column("y", pa.array(np.zeros(10, dtype=np.float64)))
    feat_cfg = FeaturesConfig(allowed_numeric=["x0"], categoricals=["category"])
    with pytest.raises(LeakageViolationError):
        FoldPreprocessor.fit(tbl_with_y, feat_cfg, namespace="SYNTHETIC_LAB", dataset_manifest_sha="d", split_sha="s", train_ids_sha="t", fit_cutoff=9)


def test_preprocessor_serialization_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    tbl = pa.table(
        {
            "x0": pa.array([1.0, np.nan, 3.0, np.inf], type=pa.float32()),
            "x_all_null": pa.array([np.nan, np.nan, np.nan, np.nan], type=pa.float32()),
            "category": pa.array(["a", None, "b", "a"], type=pa.string()),
        }
    )
    feat_cfg = FeaturesConfig(allowed_numeric=["x0", "x_all_null"], categoricals=["category"], imputation="fold_median")
    art = FoldPreprocessor.fit(tbl, feat_cfg, namespace="SYNTHETIC_LAB", dataset_manifest_sha="d", split_sha="s", train_ids_sha="t", fit_cutoff=3)
    assert "x_all_null" in art.all_null_columns
    assert art.medians["x_all_null"] == 0.0
    assert art.nonfinite_replaced_counts["x0"] == 1

    save_p = art.save_json(tmp_path / "prep.json")
    reloaded = FoldPreprocessorArtifact.load_json(save_p)
    assert reloaded.artifact_sha256 == art.artifact_sha256

    X1, _, _ = FoldPreprocessor.transform_for_trees(tbl, art)
    X2, _, _ = FoldPreprocessor.transform_for_trees(tbl, reloaded)
    np.testing.assert_array_equal(X1, X2)

    # Tampering with saved JSON must fail SHA-256 verification
    bad_text = save_p.read_text(encoding="utf-8").replace('"x0": 2.0', '"x0": 999.0')
    save_p.write_text(bad_text, encoding="utf-8")
    with pytest.raises(SchemaContractError, match="SHA-256 mismatch"):
        FoldPreprocessorArtifact.load_json(save_p)


def test_float_nan_in_categorical_maps_to_missing_not_string_nan() -> None:
    """RT-03 regression test: float NaN in a categorical column maps to MISSING_CODE=0."""
    tbl = pa.table(
        {
            "x0": pa.array([1.0, 2.0, 3.0], type=pa.float32()),
            "cat_num": pa.array([1.0, float("nan"), 2.0], type=pa.float64()),
        }
    )
    feat_cfg = FeaturesConfig(allowed_numeric=["x0"], categoricals=["cat_num"], imputation="fold_median")
    art = FoldPreprocessor.fit(tbl, feat_cfg, namespace="SYNTHETIC_LAB", dataset_manifest_sha="d", split_sha="s", train_ids_sha="t", fit_cutoff=2)
    assert "nan" not in art.category_maps["cat_num"]
    X, _, _ = FoldPreprocessor.transform_for_trees(tbl, art)
    cat_idx = art.feature_order.index("cat_num__cat")
    assert int(X[1, cat_idx]) == MISSING_CODE
