"""Chronological group-time split planner with label-availability purge and freeze manifests.

Guarantees:
- Splits strictly on sorted unique integer origin_time groups (never random, never row fractions).
- Reads ONLY availability.parquet (never labels.parquet or y values).
- Enforces strict causal purge label_available_at <= fit_cutoff < val_start when policy == 'known'.
- Refuses horizon-based purge when policy == 'unknown' (KAGGLE_TRAIN_ONLY).
- Reapplies causal purge identically for inner dev validation inside each outer fold.
- Fails closed (SplitContractError / INVALID_SPLIT) on empty folds, overlap, or insufficient ticks.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from forecast_lab.config import ExperimentConfig
from forecast_lab.contracts import (
    AvailabilityPolicy,
    LeakageViolationError,
    Namespace,
    SplitContractError,
    assert_same_namespace,
    atomic_write_json,
    atomic_write_parquet,
    sha256_json,
    sha256_string_list,
    utc_now_iso,
)

PLANNER_VERSION = "2.0.0"


def _write_id_partition(path: Path, ids: list[str], origins: list[int]) -> str:
    tbl = pa.table(
        {
            "id": pa.array(ids, type=pa.string()),
            "origin_time": pa.array(origins, type=pa.int64()),
        }
    )
    atomic_write_parquet(path, tbl)
    return sha256_string_list(ids)


def _select_eligible_train(
    *,
    canonical_indices: np.ndarray,
    origins: np.ndarray,
    avail_at: list[int | None],
    has_valid: np.ndarray,
    allowed_origins: set[int],
    fit_cutoff: int,
    val_start: int,
    availability_status: str,
) -> tuple[list[int], int, int]:
    """Return (selected_canonical_positions, purged_by_availability_count, excluded_missing_label_count)."""
    selected: list[int] = []
    purged = 0
    missing_lbl = 0

    for pos in canonical_indices.tolist():
        t = int(origins[pos])
        if t not in allowed_origins:
            continue
        if t > fit_cutoff or t >= val_start:
            raise SplitContractError(
                f"Internal split error: origin_time={t} violated fit_cutoff={fit_cutoff} / val_start={val_start}"
            )
        if not bool(has_valid[pos]):
            missing_lbl += 1
            continue
        if availability_status == AvailabilityPolicy.KNOWN.value:
            lab_t = avail_at[pos]
            if lab_t is None or int(lab_t) > fit_cutoff or int(lab_t) >= val_start:
                purged += 1
                continue
        selected.append(pos)

    return selected, purged, missing_lbl


def _select_eligible_val(
    *,
    canonical_indices: np.ndarray,
    origins: np.ndarray,
    has_valid: np.ndarray,
    val_origins: set[int],
) -> tuple[list[int], int]:
    selected: list[int] = []
    missing_lbl = 0
    for pos in canonical_indices.tolist():
        if int(origins[pos]) not in val_origins:
            continue
        if not bool(has_valid[pos]):
            missing_lbl += 1
            continue
        selected.append(pos)
    return selected, missing_lbl


def plan_group_time_splits(
    cfg: ExperimentConfig,
    data_dir: str | Path,
    out_dir: str | Path,
    *,
    dataset_manifest_sha: str | None = None,
) -> dict[str, Any]:
    """Build and persist deterministic group-time outer dev, inner dev, and lockbox splits."""
    data_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    av_path = data_path / "availability.parquet"
    if not av_path.exists():
        raise SplitContractError(f"availability.parquet not found in {data_path}")

    # Verify namespace from manifest if present
    dm_path = data_path / "dataset_manifest.json"
    if dm_path.exists():
        with dm_path.open("r", encoding="utf-8") as fh:
            dm = json.load(fh)
        assert_same_namespace(cfg.namespace, dm["namespace"], "dataset_manifest.json")
        if dataset_manifest_sha is None:
            dataset_manifest_sha = sha256_json(dm)
    else:
        dataset_manifest_sha = dataset_manifest_sha or "UNMANIFESTED"

    av = pq.read_table(av_path)
    # Explicitly verify availability.parquet never carries y or sample_weight
    if "y" in av.column_names or "y_target" in av.column_names or "sample_weight" in av.column_names:
        raise LeakageViolationError("availability.parquet must never contain label or weight columns.")

    # Canonical deterministic ordering: (origin_time, series_id, horizon_id, id)
    av_sorted = av.sort_by(
        [
            ("origin_time", "ascending"),
            ("series_id", "ascending"),
            ("horizon_id", "ascending"),
            ("id", "ascending"),
        ]
    )
    ids = [str(x) for x in av_sorted["id"].to_pylist()]
    origins = av_sorted["origin_time"].to_numpy(zero_copy_only=False).astype(np.int64)
    avail_at: list[int | None] = [
        None if x is None else int(x) for x in av_sorted["label_available_at"].to_pylist()
    ]
    has_valid = av_sorted["has_valid_label"].to_numpy(zero_copy_only=False).astype(bool)
    canonical_indices = np.arange(len(ids), dtype=np.int64)

    avail_status = cfg.label_availability
    if cfg.namespace == Namespace.KAGGLE_TRAIN_ONLY.value and avail_status != AvailabilityPolicy.UNKNOWN.value:
        raise LeakageViolationError("KAGGLE_TRAIN_ONLY must use unknown availability status.")

    uniq_origins = sorted(set(origins.tolist()))
    n_times = len(uniq_origins)
    if n_times < 8:
        raise SplitContractError(
            f"Insufficient distinct origin_time groups ({n_times}); need at least 8 for dev + lockbox splits."
        )

    # Outer dev vs locked final split on unique origin_time groups
    i_final = int(math.floor((1.0 - cfg.splits.final_fraction) * n_times))
    if i_final <= 3 or i_final >= n_times:
        raise SplitContractError(
            f"Invalid final split index i_final={i_final} for n_times={n_times}, final_fraction={cfg.splits.final_fraction}"
        )

    dev_origins = uniq_origins[:i_final]
    lockbox_origins = uniq_origins[i_final:]
    lockbox_start = int(lockbox_origins[0])
    n_dev = len(dev_origins)

    gap = int(cfg.splits.gap_groups)
    folds_meta: list[dict[str, Any]] = []
    all_val_origins_seen: set[int] = set()
    excluded_totals = {
        "train_purged_unavailable_label": 0,
        "train_missing_label": 0,
        "val_missing_label": 0,
        "lockbox_missing_label": 0,
        "final_fit_purged_unavailable_label": 0,
        "final_fit_missing_label": 0,
    }

    for fold_idx, (tr_frac, va_end_frac) in enumerate(cfg.splits.dev_folds, start=1):
        i_tr_end = int(math.floor(tr_frac * n_dev))
        i_va_end = n_dev if math.isclose(va_end_frac, 1.0, abs_tol=1e-12) else int(math.floor(va_end_frac * n_dev))

        raw_tr_origins = dev_origins[:i_tr_end]
        va_origins_list = dev_origins[i_tr_end:i_va_end]
        if not va_origins_list:
            raise SplitContractError(
                f"Fold {fold_idx} produced an empty validation time range (n_dev={n_dev}, fracs=[{tr_frac}, {va_end_frac}])."
            )
        if gap > 0:
            if len(raw_tr_origins) <= gap:
                raise SplitContractError(
                    f"Fold {fold_idx} has only {len(raw_tr_origins)} train time groups; gap_groups={gap} leaves none."
                )
            elig_tr_origins_list = raw_tr_origins[:-gap]
        else:
            elig_tr_origins_list = raw_tr_origins

        if not elig_tr_origins_list:
            raise SplitContractError(f"Fold {fold_idx} produced an empty training time range.")

        val_start = int(va_origins_list[0])
        fit_cutoff = int(elig_tr_origins_list[-1])
        if not (fit_cutoff < val_start):
            raise SplitContractError(
                f"Fold {fold_idx} temporal violation: fit_cutoff={fit_cutoff} >= val_start={val_start}"
            )

        va_origin_set = set(va_origins_list)
        overlap_prev = all_val_origins_seen & va_origin_set
        if overlap_prev:
            raise SplitContractError(
                f"Fold {fold_idx} validation origins overlap previous fold(s): {len(overlap_prev)} shared ticks."
            )
        all_val_origins_seen |= va_origin_set

        tr_pos, purged_cnt, tr_miss = _select_eligible_train(
            canonical_indices=canonical_indices,
            origins=origins,
            avail_at=avail_at,
            has_valid=has_valid,
            allowed_origins=set(elig_tr_origins_list),
            fit_cutoff=fit_cutoff,
            val_start=val_start,
            availability_status=avail_status,
        )
        va_pos, va_miss = _select_eligible_val(
            canonical_indices=canonical_indices,
            origins=origins,
            has_valid=has_valid,
            val_origins=va_origin_set,
        )
        if not tr_pos:
            raise SplitContractError(
                f"Fold {fold_idx} has 0 eligible training rows after availability purge (purged={purged_cnt})."
            )
        if not va_pos:
            raise SplitContractError(
                f"Fold {fold_idx} has 0 eligible validation rows after missing-label exclusion."
            )

        tr_ids = [ids[p] for p in tr_pos]
        tr_origs = [int(origins[p]) for p in tr_pos]
        va_ids = [ids[p] for p in va_pos]
        va_origs = [int(origins[p]) for p in va_pos]

        # Strict assertions
        if set(tr_ids) & set(va_ids):
            raise SplitContractError(f"Fold {fold_idx} train/val ID intersection is non-empty.")
        if max(tr_origs) >= min(va_origs):
            raise SplitContractError(f"Fold {fold_idx} train max origin >= val min origin.")
        if avail_status == AvailabilityPolicy.KNOWN.value:
            max_tr_avail = max(int(avail_at[p]) for p in tr_pos if avail_at[p] is not None)
            if max_tr_avail > fit_cutoff or max_tr_avail >= val_start:
                raise LeakageViolationError(
                    f"Fold {fold_idx} label availability purge failed: max_avail={max_tr_avail}, fit_cutoff={fit_cutoff}, val_start={val_start}"
                )

        # Inner chronological dev split (earliest 85% / latest 15% of eligible outer train origins)
        inner_meta: dict[str, Any] = {"enabled": False}
        if cfg.splits.inner_val_fraction > 0.0:
            outer_tr_uniq = sorted(set(tr_origs))
            i_in = int(math.floor((1.0 - cfg.splits.inner_val_fraction) * len(outer_tr_uniq)))
            if i_in < 1 or i_in >= len(outer_tr_uniq):
                raise SplitContractError(
                    f"Fold {fold_idx} has too few eligible train time groups ({len(outer_tr_uniq)}) for inner_val_fraction={cfg.splits.inner_val_fraction}."
                )
            in_tr_orig_raw = outer_tr_uniq[:i_in]
            in_va_orig_list = outer_tr_uniq[i_in:]
            if gap > 0:
                if len(in_tr_orig_raw) <= gap:
                    raise SplitContractError(
                        f"Fold {fold_idx} inner train too small for gap_groups={gap}."
                    )
                in_tr_orig_list = in_tr_orig_raw[:-gap]
            else:
                in_tr_orig_list = in_tr_orig_raw

            in_val_start = int(in_va_orig_list[0])
            in_fit_cutoff = int(in_tr_orig_list[-1])

            outer_tr_pos_arr = np.asarray(tr_pos, dtype=np.int64)
            in_tr_pos, in_purged, _ = _select_eligible_train(
                canonical_indices=outer_tr_pos_arr,
                origins=origins,
                avail_at=avail_at,
                has_valid=has_valid,
                allowed_origins=set(in_tr_orig_list),
                fit_cutoff=in_fit_cutoff,
                val_start=in_val_start,
                availability_status=avail_status,
            )
            in_va_pos, _ = _select_eligible_val(
                canonical_indices=outer_tr_pos_arr,
                origins=origins,
                has_valid=has_valid,
                val_origins=set(in_va_orig_list),
            )
            if not in_tr_pos or not in_va_pos:
                raise SplitContractError(
                    f"Fold {fold_idx} inner split produced empty inner_train ({len(in_tr_pos)}) or inner_val ({len(in_va_pos)})."
                )

            in_tr_ids = [ids[p] for p in in_tr_pos]
            in_tr_origs = [int(origins[p]) for p in in_tr_pos]
            in_va_ids = [ids[p] for p in in_va_pos]
            in_va_origs = [int(origins[p]) for p in in_va_pos]
            if set(in_tr_ids) & set(in_va_ids):
                raise SplitContractError(f"Fold {fold_idx} inner train/val ID overlap.")
            if set(in_va_ids) & set(va_ids):
                raise LeakageViolationError(f"Fold {fold_idx} inner val leaked outer val IDs.")

            in_tr_file = f"fold_{fold_idx}_inner_train_ids.parquet"
            in_va_file = f"fold_{fold_idx}_inner_val_ids.parquet"
            in_tr_sha = _write_id_partition(out_path / in_tr_file, in_tr_ids, in_tr_origs)
            in_va_sha = _write_id_partition(out_path / in_va_file, in_va_ids, in_va_origs)
            inner_meta = {
                "enabled": True,
                "inner_train_start": int(min(in_tr_origs)),
                "inner_train_end": int(max(in_tr_origs)),
                "inner_fit_cutoff": in_fit_cutoff,
                "inner_val_start": int(min(in_va_origs)),
                "inner_val_end": int(max(in_va_origs)),
                "inner_train_count": len(in_tr_ids),
                "inner_val_count": len(in_va_ids),
                "inner_purged_count": in_purged,
                "inner_train_ids_file": in_tr_file,
                "inner_val_ids_file": in_va_file,
                "inner_train_ids_sha": in_tr_sha,
                "inner_val_ids_sha": in_va_sha,
                "inner_split_hash": sha256_json(
                    {"in_tr_sha": in_tr_sha, "in_va_sha": in_va_sha, "cutoff": in_fit_cutoff}
                ),
            }

        tr_file = f"fold_{fold_idx}_train_ids.parquet"
        va_file = f"fold_{fold_idx}_val_ids.parquet"
        tr_sha = _write_id_partition(out_path / tr_file, tr_ids, tr_origs)
        va_sha = _write_id_partition(out_path / va_file, va_ids, va_origs)

        excluded_totals["train_purged_unavailable_label"] += purged_cnt
        excluded_totals["train_missing_label"] += tr_miss
        excluded_totals["val_missing_label"] += va_miss

        folds_meta.append(
            {
                "id": f"fold_{fold_idx}",
                "train_start": int(min(tr_origs)),
                "train_end": int(max(tr_origs)),
                "val_start": int(min(va_origs)),
                "val_end": int(max(va_origs)),
                "fit_cutoff": fit_cutoff,
                "train_count": len(tr_ids),
                "val_count": len(va_ids),
                "train_time_count": len(set(tr_origs)),
                "val_time_count": len(set(va_origs)),
                "purged_count": purged_cnt,
                "train_ids_file": tr_file,
                "val_ids_file": va_file,
                "eligible_train_ids_sha": tr_sha,
                "val_ids_sha": va_sha,
                "inner_split": inner_meta,
            }
        )

    # Final refit eligible dev train (purged relative to lockbox_start) + locked final evaluation set
    if gap > 0:
        if len(dev_origins) <= gap:
            raise SplitContractError("Insufficient dev_origins for gap_groups before lockbox.")
        final_fit_origins_list = dev_origins[:-gap]
    else:
        final_fit_origins_list = dev_origins
    final_fit_cutoff = int(final_fit_origins_list[-1])

    final_tr_pos, final_purged, final_tr_miss = _select_eligible_train(
        canonical_indices=canonical_indices,
        origins=origins,
        avail_at=avail_at,
        has_valid=has_valid,
        allowed_origins=set(final_fit_origins_list),
        fit_cutoff=final_fit_cutoff,
        val_start=lockbox_start,
        availability_status=avail_status,
    )
    lockbox_pos, lb_miss = _select_eligible_val(
        canonical_indices=canonical_indices,
        origins=origins,
        has_valid=has_valid,
        val_origins=set(lockbox_origins),
    )
    if not final_tr_pos or not lockbox_pos:
        raise SplitContractError(
            f"Final lockbox split empty: final_fit_train={len(final_tr_pos)}, lockbox={len(lockbox_pos)}."
        )

    final_tr_ids = [ids[p] for p in final_tr_pos]
    final_tr_origs = [int(origins[p]) for p in final_tr_pos]
    lb_ids = [ids[p] for p in lockbox_pos]
    lb_origs = [int(origins[p]) for p in lockbox_pos]

    if set(final_tr_ids) & set(lb_ids):
        raise SplitContractError("Final fit train overlaps lockbox IDs.")
    if max(final_tr_origs) >= min(lb_origs):
        raise SplitContractError("Final fit train max origin >= lockbox min origin.")
    if avail_status == AvailabilityPolicy.KNOWN.value:
        max_fin_avail = max(int(avail_at[p]) for p in final_tr_pos if avail_at[p] is not None)
        if max_fin_avail > final_fit_cutoff or max_fin_avail >= lockbox_start:
            raise LeakageViolationError("Final fit train label availability exceeded lockbox start.")

    final_tr_file = "final_fit_train_ids.parquet"
    lb_file = "lockbox_ids.parquet"
    final_tr_sha = _write_id_partition(out_path / final_tr_file, final_tr_ids, final_tr_origs)
    lb_sha = _write_id_partition(out_path / lb_file, lb_ids, lb_origs)

    excluded_totals["final_fit_purged_unavailable_label"] = final_purged
    excluded_totals["final_fit_missing_label"] = final_tr_miss
    excluded_totals["lockbox_missing_label"] = lb_miss

    manifest_body = {
        "schema_version": "2.0",
        "planner_version": PLANNER_VERSION,
        "created_utc": utc_now_iso(),
        "namespace": cfg.namespace,
        "dataset_id": cfg.dataset_id,
        "dataset_manifest_sha": dataset_manifest_sha,
        "config_sha256": cfg.config_sha256(),
        "origin_unit": "integer_tick",
        "availability_status": avail_status,
        "availability_policy": (
            "strict_label_available_at_le_fit_cutoff_and_lt_val_start"
            if avail_status == AvailabilityPolicy.KNOWN.value
            else "unknown_origin_cutoff_plus_optional_heuristic_gap_only"
        ),
        "gap_groups": gap,
        "label_cutoff_policy": cfg.splits.cutoff,
        "exposure_status": cfg.splits.exposure_status,
        "total_unique_origins": n_times,
        "dev_origin_range": [int(dev_origins[0]), int(dev_origins[-1])],
        "dev_unique_origins": n_dev,
        "folds": folds_meta,
        "final_fit_train": {
            "train_start": int(min(final_tr_origs)),
            "train_end": int(max(final_tr_origs)),
            "fit_cutoff": final_fit_cutoff,
            "train_count": len(final_tr_ids),
            "train_time_count": len(set(final_tr_origs)),
            "purged_count": final_purged,
            "train_ids_file": final_tr_file,
            "train_ids_sha": final_tr_sha,
        },
        "lockbox": {
            "val_start": int(min(lb_origs)),
            "val_end": int(max(lb_origs)),
            "val_count": len(lb_ids),
            "val_time_count": len(set(lb_origs)),
            "sealed_ids_file": lb_file,
            "sealed_ids_sha": lb_sha,
        },
        "excluded_counts": excluded_totals,
    }
    # Deterministic path-independent split_sha256 over split geometry & exact ID partition hashes
    hashable_body = {
        k: v
        for k, v in manifest_body.items()
        if k not in {"created_utc", "config_sha256"}
    }
    manifest_body["split_sha256"] = sha256_json(hashable_body)
    manifest_body["split_id"] = f"split_{manifest_body['split_sha256'][:12]}"

    atomic_write_json(out_path / "split_manifest.json", manifest_body)
    return manifest_body
