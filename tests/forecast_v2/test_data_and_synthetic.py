"""Tests for T02: config validation, dataset registry, ChronoShiftBench, oracle, and public adapter."""

from __future__ import annotations

import math
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from forecast_lab.config import load_config, validate_config_dict
from forecast_lab.contracts import (
    ConfigContractError,
    DataRightsError,
    LeakageViolationError,
    NamespaceViolationError,
    SchemaContractError,
)
from forecast_lab.data.public_beijing import (
    build_beijing_canonical_dataset,
    fetch_beijing_pm25,
    safe_extract_zip,
)
from forecast_lab.data.registry import validate_dataset_dir
from forecast_lab.features.asof import build_strict_asof_features
from forecast_lab.synthetic.chronoshift import ChronoShiftParams, generate_chronoshift_dataset
from forecast_lab.synthetic.oracle import oracle_asof_features_for_row, oracle_target_and_availability
from tests.forecast_v2.fixtures.hand_fixtures import write_beijing_fixture_csv


def _base_smoke_dict(raw_dir: Path) -> dict:
    return {
        "schema_version": 2,
        "namespace": "SYNTHETIC_LAB",
        "dataset_id": "test_synth",
        "seed": 42,
        "data": {
            "raw_dir": str(raw_dir),
            "label_availability": "known",
            "observation_delay_ticks": 0,
            "label_delay_ticks": 2,
            "synthetic": {
                "generator_version": "chronoshift-v1",
                "scenario": "STATIONARY",
                "seed": 101,
                "groups": 3,
                "ticks": 60,
                "leads": [1, 3],
                "feature_count": 6,
                "asof_lags": [1, 3],
                "asof_roll_window": 4,
            },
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
            "allowed_numeric": ["x0", "x1", "x2", "x3", "obs_v_current", "obs_v_lag_1", "obs_v_lag_3", "obs_v_roll_mean_4"],
            "categoricals": ["series_id", "category", "horizon_id"],
            "include_origin_numeric": False,
            "imputation": "fold_median",
            "clip": "fit_target_percentile_0p1_99p9_buffer10",
        },
        "models": {"names": ["zero", "mean", "ridge", "lgbm"], "device": "cpu", "threads": 2},
        "selection": {"primary_metric": "raw_skill", "tie_tolerance": 1e-6, "trial_budget": 1},
        "inference": {"batch_sizes": [128, 256], "parity_atol": 1e-6, "parity_rtol": 1e-5},
        "budget": {"max_seconds": 120, "max_rows": 50000, "max_rss_mb": 1024},
    }


def test_config_rejects_unknown_fields_and_forbidden_columns(tmp_path: Path) -> None:
    d = _base_smoke_dict(tmp_path)
    d["unexpected_key"] = 123
    with pytest.raises(ConfigContractError):
        validate_config_dict(d)

    for bad_col in ["y", "y_target", "sample_weight", "id", "true_signal", "feature_target", "label_available_at"]:
        d2 = _base_smoke_dict(tmp_path)
        d2["features"]["allowed_numeric"] = ["x0", bad_col]
        with pytest.raises(LeakageViolationError):
            validate_config_dict(d2)


def test_kaggle_config_enforces_unknown_availability_and_no_leads(tmp_path: Path) -> None:
    base_k = {
        "schema_version": 2,
        "namespace": "KAGGLE_TRAIN_ONLY",
        "dataset_id": "kaggle_train",
        "seed": 42,
        "data": {
            "raw_dir": str(tmp_path),
            "label_availability": "unknown",
            "kaggle": {
                "train_path": str(tmp_path / "train.parquet"),
                "leads": None,
                "allow_external_data": False,
                "allow_submission": False,
                "rights_confirmed": False,
                "historical_exposure": "retrospective",
            },
        },
        "features": {
            "policy": "row_local",
            "allowed_numeric": ["feature_0"],
            "categoricals": ["code", "horizon"],
        },
    }
    cfg = validate_config_dict(base_k)
    assert cfg.label_availability == "unknown"

    # Interpreting K horizon as leads must fail
    bad_leads = _base_smoke_dict(tmp_path)
    bad_leads["namespace"] = "KAGGLE_TRAIN_ONLY"
    bad_leads["data"] = {
        "raw_dir": str(tmp_path),
        "label_availability": "unknown",
        "kaggle": {"leads": [1, 3, 10, 25], "allow_external_data": False, "allow_submission": False},
    }
    bad_leads["features"]["policy"] = "row_local"
    with pytest.raises(ConfigContractError):
        validate_config_dict(bad_leads)

    # Known availability or public_asof policy in Kaggle namespace must fail
    bad_avail = dict(base_k)
    bad_avail["data"] = dict(base_k["data"], label_availability="known")
    with pytest.raises(ConfigContractError):
        validate_config_dict(bad_avail)

    # External data or submission in Kaggle namespace must fail
    bad_ext = dict(base_k)
    bad_ext["data"] = dict(base_k["data"], kaggle=dict(base_k["data"]["kaggle"], allow_external_data=True))
    with pytest.raises(NamespaceViolationError):
        validate_config_dict(bad_ext)


def test_chronoshift_deterministic_repeat_hash(tmp_path: Path) -> None:
    params = ChronoShiftParams(scenario="STATIONARY", seed=101, groups=3, ticks=60, leads=(1, 3), feature_count=6)
    m1 = generate_chronoshift_dataset(params, tmp_path / "run1")
    m2 = generate_chronoshift_dataset(params, tmp_path / "run2")
    assert m1["files"]["forecast_inputs.parquet"]["logical_sha256"] == m2["files"]["forecast_inputs.parquet"]["logical_sha256"]
    assert m1["files"]["labels.parquet"]["logical_sha256"] == m2["files"]["labels.parquet"]["logical_sha256"]
    assert m1["files"]["availability.parquet"]["logical_sha256"] == m2["files"]["availability.parquet"]["logical_sha256"]


@pytest.mark.parametrize(
    "scenario",
    [
        "STATIONARY",
        "ABRUPT_DRIFT",
        "GRADUAL_DRIFT",
        "RECURRING",
        "LOW_SNR",
        "MISSING_OUTAGE",
        "COLD_START",
        "DELAYED_LABEL",
        "IRREGULAR_TIME",
        "LINEAR_TEACHER",
    ],
)
def test_all_chronoshift_scenarios_validate(tmp_path: Path, scenario: str) -> None:
    d_dir = tmp_path / scenario
    params = ChronoShiftParams(
        scenario=scenario,
        seed=101,
        groups=4,
        ticks=80,
        leads=(1, 3),
        feature_count=6,
        asof_lags=(1, 3),
        asof_roll_window=4,
    )
    generate_chronoshift_dataset(params, d_dir)
    cfg = validate_config_dict(_base_smoke_dict(d_dir))
    manifest = validate_dataset_dir(cfg, d_dir)
    assert manifest.row_count > 0
    assert manifest.unique_id_count == manifest.row_count
    assert manifest.namespace == "SYNTHETIC_LAB"


def test_hand_12tick_asof_matches_independent_scalar_oracle() -> None:
    """Verify exact timestamp lags & availability with dropped ticks & observation delay against pure-Python oracle."""
    # Single series with ticks 0..11 EXCEPT tick 5 dropped (gap!) and tick 8 NaN, obs_delay=1
    obs_records = []
    for t in range(12):
        if t == 5:
            continue  # gap!
        v = math.nan if t == 8 else float(10 + 2 * t)
        obs_records.append({"series_id": "S0", "time_tick": t, "obs_available_at": t + 1, "v_obs": v})

    obs_series = [r["series_id"] for r in obs_records]
    obs_time = np.array([r["time_tick"] for r in obs_records], dtype=np.int64)
    obs_avail = np.array([r["obs_available_at"] for r in obs_records], dtype=np.int64)
    obs_val = np.array([r["v_obs"] for r in obs_records], dtype=np.float64)

    req_origins = np.arange(0, 12, dtype=np.int64)
    req_series = ["S0"] * len(req_origins)

    actual = build_strict_asof_features(
        obs_series=obs_series,
        obs_time=obs_time,
        obs_available_at=obs_avail,
        obs_value=obs_val,
        req_series=req_series,
        req_origin_time=req_origins,
        lags=[1, 3],
        roll_window=4,
        include_current=True,
    )

    for i, t0 in enumerate(req_origins.tolist()):
        expected = oracle_asof_features_for_row(obs_records, t0, lags=[1, 3], roll_window=4, include_current=True)
        # Because obs_delay=1, obs_v_current at t0 must be NaN (obs at t0 arrives at t0+1 > t0!)
        assert math.isnan(float(actual["obs_v_current"][i]))
        assert math.isnan(float(expected["obs_v_current"]))
        for key in ["obs_v_lag_1", "obs_v_lag_3", "obs_v_roll_mean_4", "obs_v_roll_std_4", "obs_v_roll_count_4"]:
            a_v = float(actual[key][i])
            e_v = float(expected[key])
            if math.isnan(e_v):
                assert math.isnan(a_v), f"Mismatch at t0={t0}, key={key}: {a_v} vs NaN"
            else:
                assert math.isclose(a_v, e_v, rel_tol=1e-5, abs_tol=1e-5), f"Mismatch at t0={t0}, key={key}: {a_v} vs {e_v}"
        assert int(actual["feature_max_source_time"][i]) == int(expected["feature_max_source_time"])
        assert int(actual["feature_max_source_time"][i]) <= t0

    # Specifically at origin t0=6, lag_1 queries tick 5 (dropped!) -> MUST be NaN, NOT tick 4!
    assert math.isnan(float(actual["obs_v_lag_1"][6]))
    # At origin t0=6, lag_3 queries tick 3 (available at 4 <= 6) -> 10 + 2*3 = 16.0
    assert math.isclose(float(actual["obs_v_lag_3"][6]), 16.0, abs_tol=1e-6)


def test_chronoshift_availability_matches_oracle(tmp_path: Path) -> None:
    params = ChronoShiftParams(scenario="DELAYED_LABEL", seed=77, groups=2, ticks=40, leads=(1, 3, 6), label_delay_ticks=5)
    generate_chronoshift_dataset(params, tmp_path)
    av = pq.read_table(tmp_path / "availability.parquet")
    for orig, lead, tgt, lab in zip(
        av["origin_time"].to_pylist(),
        av["lead_steps"].to_pylist(),
        av["target_time"].to_pylist(),
        av["label_available_at"].to_pylist(),
    ):
        e_tgt, e_lab = oracle_target_and_availability(int(orig), int(lead), 5)
        assert int(tgt) == e_tgt
        assert int(lab) == e_lab


def test_schema_rejects_duplicate_ids_and_negative_weights_and_cross_namespace(tmp_path: Path) -> None:
    d_dir = tmp_path / "base"
    generate_chronoshift_dataset(ChronoShiftParams(groups=2, ticks=30, leads=(1,)), d_dir)
    cfg = validate_config_dict(_base_smoke_dict(d_dir))
    cfg_dict = _base_smoke_dict(d_dir)
    cfg_dict["features"]["allowed_numeric"] = ["x0", "x1", "x2"]
    cfg = validate_config_dict(cfg_dict)

    # 1. Duplicate ID injection
    fi = pq.read_table(d_dir / "forecast_inputs.parquet")
    dup_fi = pa.concat_tables([fi, fi.slice(0, 1)])
    pq.write_table(dup_fi, d_dir / "forecast_inputs.parquet")
    with pytest.raises(SchemaContractError, match="duplicate id"):
        validate_dataset_dir(cfg, d_dir, write_manifest=False)

    # Restore clean and inject negative weight
    generate_chronoshift_dataset(ChronoShiftParams(groups=2, ticks=30, leads=(1,)), d_dir)
    lbl = pq.read_table(d_dir / "labels.parquet")
    w = lbl["sample_weight"].to_numpy().copy()
    w[0] = -1.0
    bad_lbl = pa.table({"id": lbl["id"], "y": lbl["y"], "sample_weight": pa.array(w, type=pa.float64())})
    pq.write_table(bad_lbl, d_dir / "labels.parquet")
    with pytest.raises(SchemaContractError, match="negative sample_weight"):
        validate_dataset_dir(cfg, d_dir, write_manifest=False)

    # Cross-namespace attempt: PUBLIC_FORECAST config pointing at SYNTHETIC_LAB directory
    pub_d = _base_smoke_dict(d_dir)
    pub_d["namespace"] = "PUBLIC_FORECAST"
    pub_d["data"] = {"raw_dir": str(d_dir), "label_availability": "known"}
    pub_d["rights"] = {"license_id": "CC-BY-4.0", "use_allowed": True}
    pub_d["features"]["allowed_numeric"] = ["x0", "x1"]
    pub_cfg = validate_config_dict(pub_d)
    with pytest.raises(NamespaceViolationError):
        validate_dataset_dir(pub_cfg, d_dir, write_manifest=False)


def test_public_beijing_offline_adapter_and_security_guards(tmp_path: Path) -> None:
    # 1. Refuse download without explicit license acceptance or non-allowlisted host
    with pytest.raises(DataRightsError):
        fetch_beijing_pm25(tmp_path / "dl", accept_license=False)
    with pytest.raises(DataRightsError):
        fetch_beijing_pm25(tmp_path / "dl", accept_license=True, url="https://evil.example.com/data.zip")

    # 2. Refuse zip-slip archive traversal
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", "pwned")
    with pytest.raises(SchemaContractError, match="Path traversal"):
        safe_extract_zip(evil_zip, tmp_path / "extract")

    # 3. Valid offline Beijing-schema CSV fixture builds canonical leak-free tables
    csv_path = write_beijing_fixture_csv(tmp_path / "PRSA_Data_Fixture.csv")
    manifest = build_beijing_canonical_dataset(
        [csv_path],
        tmp_path / "canonical",
        leads=(1, 3, 6),
        asof_lags=(1, 3, 6),
        roll_window=6,
    )
    assert manifest["namespace"] == "PUBLIC_FORECAST"
    assert manifest["asof_audit"]["violations"] == 0
    assert manifest["counts"]["missing_label_rows"] > 0
    assert manifest["counts"]["valid_label_rows"] > 0


def test_checked_in_yaml_configs_parse_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    for name in ["synthetic_smoke.yaml", "synthetic_research.yaml", "kaggle_train.yaml", "beijing_pm25.yaml"]:
        cfg = load_config(repo_root / "configs" / "forecast-v2" / name)
        assert cfg.schema_version == 2
        assert len(cfg.config_sha256()) == 64
