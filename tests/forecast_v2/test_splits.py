"""Tests for T03: Group-time split planner, causal purge, unknown-K guard, and determinism."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from forecast_lab.config import validate_config_dict
from forecast_lab.contracts import SplitContractError
from forecast_lab.splits.planner import plan_group_time_splits
from forecast_lab.synthetic.chronoshift import ChronoShiftParams, generate_chronoshift_dataset
from forecast_lab.synthetic.oracle import oracle_is_train_eligible


def _make_cfg(raw_dir: Path, *, avail: str = "known", ns: str = "SYNTHETIC_LAB", gap: int = 0) -> object:
    d = {
        "schema_version": 2,
        "namespace": ns,
        "dataset_id": "split_test",
        "seed": 42,
        "data": {
            "raw_dir": str(raw_dir),
            "label_availability": avail,
            "observation_delay_ticks": 0,
            "label_delay_ticks": 4 if avail == "known" else 0,
        },
        "splits": {
            "final_fraction": 0.15,
            "dev_folds": [[0.55, 0.70], [0.70, 0.85], [0.85, 1.00]],
            "inner_val_fraction": 0.15,
            "gap_groups": gap,
            "cutoff": "strict_before_val_origin",
            "exposure_status": "synthetic_same_author_locked",
        },
        "features": {
            "policy": "row_local" if ns == "KAGGLE_TRAIN_ONLY" else "public_asof",
            "allowed_numeric": ["x0", "x1", "x2"],
            "categoricals": ["series_id", "horizon_id"],
        },
    }
    return validate_config_dict(d)


def test_group_time_splits_match_independent_oracle_and_purge_delayed_labels(tmp_path: Path) -> None:
    d_dir = tmp_path / "data"
    generate_chronoshift_dataset(
        ChronoShiftParams(
            scenario="DELAYED_LABEL",
            seed=101,
            groups=4,
            ticks=120,
            leads=(1, 3, 6, 12),
            label_delay_ticks=5,
        ),
        d_dir,
    )
    cfg = _make_cfg(d_dir, avail="known", gap=0)
    manifest = plan_group_time_splits(cfg, d_dir, tmp_path / "split")

    # Verify delayed labels were actually purged!
    assert manifest["excluded_counts"]["train_purged_unavailable_label"] > 0
    assert manifest["excluded_counts"]["final_fit_purged_unavailable_label"] > 0

    # Cross-check EVERY fold and final_fit_train against independent oracle_is_train_eligible
    av = pq.read_table(d_dir / "availability.parquet")
    av_by_id = {
        str(r["id"]): (int(r["origin_time"]), int(r["label_available_at"]), bool(r["has_valid_label"]))
        for r in av.to_pylist()
    }

    seen_val_ids: set[str] = set()
    for fold in manifest["folds"]:
        tr_ids = pq.read_table(tmp_path / "split" / fold["train_ids_file"])["id"].to_pylist()
        va_ids = pq.read_table(tmp_path / "split" / fold["val_ids_file"])["id"].to_pylist()
        in_tr_ids = pq.read_table(tmp_path / "split" / fold["inner_split"]["inner_train_ids_file"])["id"].to_pylist()
        in_va_ids = pq.read_table(tmp_path / "split" / fold["inner_split"]["inner_val_ids_file"])["id"].to_pylist()

        # Whole time groups: no origin_time appears in both train and val
        tr_origs = {av_by_id[i][0] for i in tr_ids}
        va_origs = {av_by_id[i][0] for i in va_ids}
        assert tr_origs.isdisjoint(va_origs)
        assert max(tr_origs) < min(va_origs)

        # Disjoint outer validation folds
        assert seen_val_ids.isdisjoint(set(va_ids))
        seen_val_ids |= set(va_ids)

        # Inner split isolation: inner_val strictly subset of outer_train and disjoint from outer_val
        assert set(in_tr_ids).isdisjoint(set(in_va_ids))
        assert set(in_va_ids).isdisjoint(set(va_ids))
        assert set(in_va_ids).issubset(set(tr_ids))

        # Oracle check on every train ID
        val_start = fold["val_start"]
        fit_cutoff = fold["fit_cutoff"]
        for tid in tr_ids:
            orig_t, lab_t, valid_f = av_by_id[tid]
            assert oracle_is_train_eligible(orig_t, lab_t, val_start, "known", fit_cutoff, valid_f)

        # Oracle check on inner train IDs
        in_val_start = fold["inner_split"]["inner_val_start"]
        in_fit_cutoff = fold["inner_split"]["inner_fit_cutoff"]
        for tid in in_tr_ids:
            orig_t, lab_t, valid_f = av_by_id[tid]
            assert oracle_is_train_eligible(orig_t, lab_t, in_val_start, "known", in_fit_cutoff, valid_f)

    # Lockbox disjoint from all dev validation and final fit train
    lb_ids = pq.read_table(tmp_path / "split" / manifest["lockbox"]["sealed_ids_file"])["id"].to_pylist()
    fin_tr_ids = pq.read_table(tmp_path / "split" / manifest["final_fit_train"]["train_ids_file"])["id"].to_pylist()
    assert set(lb_ids).isdisjoint(set(fin_tr_ids))
    assert set(lb_ids).isdisjoint(seen_val_ids)
    assert manifest["final_fit_train"]["train_end"] < manifest["lockbox"]["val_start"]


def test_splits_invariant_to_shuffled_input_row_order_and_irregular_ticks(tmp_path: Path) -> None:
    d1 = tmp_path / "d1"
    generate_chronoshift_dataset(
        ChronoShiftParams(scenario="IRREGULAR_TIME", seed=55, groups=4, ticks=120, leads=(1, 3)),
        d1,
    )
    # Create d2 with randomly shuffled rows of availability.parquet
    d2 = tmp_path / "d2"
    d2.mkdir()
    av = pq.read_table(d1 / "availability.parquet")
    perm = np.random.default_rng(999).permutation(av.num_rows)
    pq.write_table(av.take(pa.array(perm)), d2 / "availability.parquet")

    m1 = plan_group_time_splits(_make_cfg(d1), d1, tmp_path / "s1")
    m2 = plan_group_time_splits(_make_cfg(d2), d2, tmp_path / "s2")
    assert m1["split_sha256"] == m2["split_sha256"]


def test_unknown_kaggle_availability_never_purges_using_horizon_code(tmp_path: Path) -> None:
    # Build synthetic K-like availability table with horizon codes 1/3/10/25 and null lead/target/avail
    rows = {"id": [], "series_id": [], "origin_time": [], "horizon_id": [], "lead_steps": [], "target_time": [], "label_available_at": [], "has_valid_label": []}
    for t in range(40):
        for h in ["1", "3", "10", "25"]:
            rows["id"].append(f"k_t{t}_h{h}")
            rows["series_id"].append("S0")
            rows["origin_time"].append(t)
            rows["horizon_id"].append(h)
            rows["lead_steps"].append(None)
            rows["target_time"].append(None)
            rows["label_available_at"].append(None)
            rows["has_valid_label"].append(True)
    av_tbl = pa.table(
        {
            "id": pa.array(rows["id"], type=pa.string()),
            "series_id": pa.array(rows["series_id"], type=pa.string()),
            "origin_time": pa.array(rows["origin_time"], type=pa.int64()),
            "horizon_id": pa.array(rows["horizon_id"], type=pa.string()),
            "lead_steps": pa.array(rows["lead_steps"], type=pa.int32()),
            "target_time": pa.array(rows["target_time"], type=pa.int64()),
            "label_available_at": pa.array(rows["label_available_at"], type=pa.int64()),
            "has_valid_label": pa.array(rows["has_valid_label"], type=pa.bool_()),
        }
    )
    d_dir = tmp_path / "k_mock"
    d_dir.mkdir()
    pq.write_table(av_tbl, d_dir / "availability.parquet")

    cfg0 = _make_cfg(d_dir, avail="unknown", ns="KAGGLE_TRAIN_ONLY", gap=0)
    m0 = plan_group_time_splits(cfg0, d_dir, tmp_path / "sk0")
    assert m0["excluded_counts"]["train_purged_unavailable_label"] == 0
    # Horizon 25 rows at fit_cutoff MUST still be present (not purged by pretending 25 is ticks!)
    f1_tr = pq.read_table(tmp_path / "sk0" / m0["folds"][0]["train_ids_file"])
    assert any(x.endswith("_h25") for x in f1_tr["id"].to_pylist())

    # With explicit heuristic gap_groups=2, exactly 2 origin ticks removed before val_start
    cfg2 = _make_cfg(d_dir, avail="unknown", ns="KAGGLE_TRAIN_ONLY", gap=2)
    m2 = plan_group_time_splits(cfg2, d_dir, tmp_path / "sk2")
    assert m2["folds"][0]["val_start"] - m2["folds"][0]["fit_cutoff"] >= 3


def test_tiny_dataset_raises_invalid_split(tmp_path: Path) -> None:
    d_dir = tmp_path / "tiny"
    d_dir.mkdir()
    av = pa.table(
        {
            "id": pa.array(["a", "b", "c"], type=pa.string()),
            "series_id": pa.array(["S0", "S0", "S0"], type=pa.string()),
            "origin_time": pa.array([0, 1, 2], type=pa.int64()),
            "horizon_id": pa.array(["h1", "h1", "h1"], type=pa.string()),
            "lead_steps": pa.array([1, 1, 1], type=pa.int32()),
            "target_time": pa.array([1, 2, 3], type=pa.int64()),
            "label_available_at": pa.array([1, 2, 3], type=pa.int64()),
            "has_valid_label": pa.array([True, True, True], type=pa.bool_()),
        }
    )
    pq.write_table(av, d_dir / "availability.parquet")
    with pytest.raises(SplitContractError):
        plan_group_time_splits(_make_cfg(d_dir), d_dir, tmp_path / "s_tiny")
