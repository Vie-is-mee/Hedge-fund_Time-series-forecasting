"""Tests for T07: Streaming Parquet inference parity, edge cases, fail-closed guards, and CLI smoke."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from forecast_lab.config import FeaturesConfig
from forecast_lab.contracts import LeakageViolationError, NamespaceViolationError, PredictContractError, SchemaContractError
from forecast_lab.features.preprocessor import ClipPolicy, FoldPreprocessor
from forecast_lab.inference.bundle import save_model_bundle
from forecast_lab.inference.streaming import (
    benchmark_inference_parity_and_rss,
    predict_full_matrix_parquet,
    predict_streaming_parquet,
    verify_prediction_parity_by_id,
)
from forecast_lab.models.adapters import LightGBMAdapter
from forecast_lab.synthetic.chronoshift import ChronoShiftParams, generate_chronoshift_dataset


def _build_small_bundle_and_input(tmp_path: Path) -> tuple[Path, Path]:
    d_dir = tmp_path / "data"
    generate_chronoshift_dataset(
        ChronoShiftParams(scenario="STATIONARY", seed=101, groups=3, ticks=40, leads=(1, 3), feature_count=5),
        d_dir,
    )
    fi = pq.read_table(d_dir / "forecast_inputs.parquet")
    lbl = pq.read_table(d_dir / "labels.parquet")
    y = lbl["y"].to_numpy().astype(np.float64)
    w = lbl["sample_weight"].to_numpy().astype(np.float64)

    fcfg = FeaturesConfig(allowed_numeric=["x0", "x1", "x2", "x3", "x4"], categoricals=["series_id", "horizon_id"])
    prep = FoldPreprocessor.fit(fi, fcfg, namespace="SYNTHETIC_LAB", dataset_manifest_sha="d", split_sha="s", train_ids_sha="t", fit_cutoff=39)
    clip = ClipPolicy.fit(y, "t", "fit_target_percentile_0p1_99p9_buffer10")
    X, cats, fnames = FoldPreprocessor.transform_for_trees(fi, prep)
    model = LightGBMAdapter(
        params={"num_leaves": 7, "max_depth": 3, "min_data_in_leaf": 5, "max_rounds": 15},
        seed=42,
        threads=2,
    ).fit(X, y, w, cat_indices=cats, feature_names=fnames, fixed_rounds=15)

    bdir = tmp_path / "bundle"
    save_model_bundle(
        bdir,
        model=model,
        preprocessor=prep,
        clip_policy=clip,
        namespace="SYNTHETIC_LAB",
        dataset_id="stream_test",
        dataset_manifest_sha="d",
        split_sha="s",
        config_sha="c",
        config_resolved={},
    )
    return bdir, d_dir / "forecast_inputs.parquet"


@pytest.mark.parametrize("batch_size", [1, 7, 64, 500])
def test_streaming_matches_full_matrix_by_id_across_batch_boundaries(tmp_path: Path, batch_size: int) -> None:
    bdir, inp = _build_small_bundle_and_input(tmp_path)
    full_out = tmp_path / "full.parquet"
    stream_out = tmp_path / f"stream_{batch_size}.parquet"

    predict_full_matrix_parquet(
        bundle_dir=bdir, input_parquet=inp, output_parquet=full_out, expected_namespace="SYNTHETIC_LAB"
    )
    res = predict_streaming_parquet(
        bundle_dir=bdir,
        input_parquet=inp,
        output_parquet=stream_out,
        expected_namespace="SYNTHETIC_LAB",
        batch_size=batch_size,
        require_monotonic_origin=True,
    )
    assert res["rows"] > 0
    par = verify_prediction_parity_by_id(full_out, stream_out, atol=1e-6, rtol=1e-5)
    assert par["parity_ok"] is True
    assert par["max_abs_error_final"] < 1e-6


def test_streaming_fail_closed_guards_and_cleanup(tmp_path: Path) -> None:
    bdir, inp = _build_small_bundle_and_input(tmp_path)
    fi = pq.read_table(inp)

    # 1. Duplicate ID spanning across separate batches (batch_size=5) MUST fail & leave no partial output
    dup_tbl = pa.concat_tables([fi.slice(0, 12), fi.slice(0, 1)])
    dup_p = tmp_path / "dup.parquet"
    pq.write_table(dup_tbl, dup_p)
    out_dup = tmp_path / "out_dup.parquet"
    with pytest.raises(PredictContractError, match="Duplicate ID"):
        predict_streaming_parquet(
            bundle_dir=bdir, input_parquet=dup_p, output_parquet=out_dup, expected_namespace="SYNTHETIC_LAB", batch_size=5
        )
    assert not out_dup.exists()
    assert not list(tmp_path.glob(".tmp_stream_pred_*"))
    assert not list(tmp_path.glob(".tmp_seen_ids_*"))

    # 2. Empty input Parquet fails closed
    empty_p = tmp_path / "empty.parquet"
    pq.write_table(fi.slice(0, 0), empty_p)
    with pytest.raises(PredictContractError, match="empty"):
        predict_streaming_parquet(
            bundle_dir=bdir, input_parquet=empty_p, output_parquet=tmp_path / "e_out.parquet", expected_namespace="SYNTHETIC_LAB"
        )

    # 3. Input containing label column 'y' fails closed
    y_p = tmp_path / "has_y.parquet"
    pq.write_table(fi.append_column("y", pa.array(np.zeros(fi.num_rows, dtype=np.float64))), y_p)
    with pytest.raises(LeakageViolationError):
        predict_streaming_parquet(
            bundle_dir=bdir, input_parquet=y_p, output_parquet=tmp_path / "y_out.parquet", expected_namespace="SYNTHETIC_LAB"
        )

    # 4. Missing required feature fails closed
    miss_p = tmp_path / "miss.parquet"
    pq.write_table(fi.drop_columns(["x2"]), miss_p)
    with pytest.raises(SchemaContractError, match="missing required columns"):
        predict_streaming_parquet(
            bundle_dir=bdir, input_parquet=miss_p, output_parquet=tmp_path / "m_out.parquet", expected_namespace="SYNTHETIC_LAB"
        )

    # 5. Out-of-order origin_time rejected when require_monotonic_origin=True
    rev_tbl = fi.take(pa.array(list(reversed(range(fi.num_rows))), type=pa.int64()))
    rev_p = tmp_path / "rev.parquet"
    pq.write_table(rev_tbl, rev_p)
    with pytest.raises(PredictContractError, match="Out-of-order"):
        predict_streaming_parquet(
            bundle_dir=bdir,
            input_parquet=rev_p,
            output_parquet=tmp_path / "r_out.parquet",
            expected_namespace="SYNTHETIC_LAB",
            batch_size=10,
            require_monotonic_origin=True,
        )

    # 6. Cross-namespace attempt rejected
    with pytest.raises(NamespaceViolationError):
        predict_streaming_parquet(
            bundle_dir=bdir, input_parquet=inp, output_parquet=tmp_path / "ns_out.parquet", expected_namespace="PUBLIC_FORECAST"
        )


def test_subprocess_rss_benchmark_and_cli_dry_run(tmp_path: Path) -> None:
    bdir, inp = _build_small_bundle_and_input(tmp_path)
    perf = benchmark_inference_parity_and_rss(
        bundle_dir=bdir,
        input_parquet=inp,
        out_dir=tmp_path / "perf",
        expected_namespace="SYNTHETIC_LAB",
        batch_sizes=[32],
        repeats=1,
    )
    assert perf["full_matrix"]["peak_rss_mb_median"] > 0
    assert perf["streaming"]["batch_32"]["parity"]["parity_ok"] is True

    # CLI doctor on synthetic_smoke (exit 0) vs kaggle_train (exit 2 BLOCKED_RIGHTS)
    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{env.get('PYTHONPATH', '')}"

    r_ok = subprocess.run(
        [sys.executable, "-m", "forecast_lab", "doctor", "--config", str(repo_root / "configs/forecast-v2/synthetic_smoke.yaml")],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
    )
    assert r_ok.returncode == 0
    doc = json.loads(r_ok.stdout)
    assert doc["status"] == "OK"

    r_k = subprocess.run(
        [sys.executable, "-m", "forecast_lab", "doctor", "--config", str(repo_root / "configs/forecast-v2/kaggle_train.yaml")],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
    )
    assert r_k.returncode == 2
    doc_k = json.loads(r_k.stdout)
    assert doc_k["rights_status"] == "BLOCKED_RIGHTS"
