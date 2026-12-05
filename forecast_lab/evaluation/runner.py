"""End-to-end leakage-safe dev backtester, candidate freeze, one-time lockbox evaluator,
and isolated dev-only legacy diagnostic comparator.

Guarantees:
- Never reads lockbox labels during dev backtesting or candidate freeze.
- Fits fold-local FoldPreprocessor & ClipPolicy strictly inside each fold's eligible training slice.
- Inner dev validation is used ONLY for early stopping / iteration selection; outer validation
  labels NEVER influence preprocessing, clipping, or early stopping.
- Refuses re-evaluating the same lockbox with a different candidate unless explicitly flagged.
- Logs immutable run_manifest.json, attempts.jsonl, RUN_REGISTRY.jsonl, and EXPOSURE_REGISTRY.jsonl.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn

from forecast_lab.config import ExperimentConfig
from forecast_lab.contracts import (
    EngineKind,
    LeakageViolationError,
    MetricContractError,
    ModelFitError,
    Namespace,
    RunStatus,
    SchemaContractError,
    SplitContractError,
    append_jsonl,
    assert_same_namespace,
    atomic_write_json,
    make_run_id,
    sha256_file,
    sha256_json,
    utc_now_iso,
)
from forecast_lab.evaluation.evaluator import (
    build_prediction_ledger,
    save_prediction_ledger,
    score_prediction_ledger,
)
from forecast_lab.evaluation.metrics import compute_competition_metrics, pool_disjoint_fold_metrics
from forecast_lab.features.preprocessor import ClipPolicy, FoldPreprocessor
from forecast_lab.inference.bundle import load_model_bundle, save_model_bundle
from forecast_lab.models.adapters import BaseModelAdapter, create_model_adapter

MODEL_SIMPLICITY_ORDER = {"zero": 0, "mean": 1, "ridge": 2, "lgbm": 3}


def _git_revision_info(cwd: Path | None = None) -> dict[str, Any]:
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "status", "--short"], cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()
        return {"commit": head, "is_dirty": bool(dirty)}
    except Exception:
        return {"commit": "UNKNOWN", "is_dirty": None}


def _runtime_versions() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pyarrow": pa.__version__,
        "lightgbm": lgb.__version__,
        "scikit_learn": sklearn.__version__,
    }


def _subset_table_by_ordered_ids(table: pa.Table, ordered_ids: list[str]) -> pa.Table:
    """Extract rows in the EXACT order of ordered_ids using an ID-to-row-index map."""
    id_to_pos = {str(v): i for i, v in enumerate(table["id"].to_pylist())}
    idxs: list[int] = []
    for eid in ordered_ids:
        if eid not in id_to_pos:
            raise SchemaContractError(f"Requested split ID '{eid}' missing from table.")
        idxs.append(id_to_pos[eid])
    return table.take(pa.array(idxs, type=pa.int64()))


def _extract_labels_for_ids(labels_table: pa.Table, ordered_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    sub = _subset_table_by_ordered_ids(labels_table, ordered_ids)
    y = sub["y"].to_numpy(zero_copy_only=False).astype(np.float64)
    w = sub["sample_weight"].to_numpy(zero_copy_only=False).astype(np.float64)
    return y, w


def _fit_and_predict_single_split(
    *,
    model_name: str,
    cfg: ExperimentConfig,
    fi_table: pa.Table,
    lbl_table: pa.Table,
    train_ids: list[str],
    val_ids: list[str],
    fit_cutoff: int,
    train_ids_sha: str,
    dataset_manifest_sha: str,
    split_sha: str,
    inner_train_ids: list[str] | None = None,
    inner_val_ids: list[str] | None = None,
    inner_fit_cutoff: int | None = None,
    inner_train_ids_sha: str | None = None,
    fixed_rounds: int | None = None,
) -> tuple[BaseModelAdapter, Any, Any, np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    """Leakage-safe fit on train_ids (using inner split for early stop if LGBM) and predict on val_ids."""
    # Step 1: If LGBM and inner split provided (and no fixed_rounds), determine best_iteration STRICTLY on inner dev!
    selected_rounds = fixed_rounds
    inner_info: dict[str, Any] = {"used": False}

    if model_name == "lgbm" and fixed_rounds is None and inner_train_ids and inner_val_ids:
        in_tr_fi = _subset_table_by_ordered_ids(fi_table, inner_train_ids)
        in_va_fi = _subset_table_by_ordered_ids(fi_table, inner_val_ids)
        y_in_tr, w_in_tr = _extract_labels_for_ids(lbl_table, inner_train_ids)
        y_in_va, w_in_va = _extract_labels_for_ids(lbl_table, inner_val_ids)

        in_prep = FoldPreprocessor.fit(
            in_tr_fi,
            cfg.features,
            namespace=cfg.namespace,
            dataset_manifest_sha=dataset_manifest_sha,
            split_sha=split_sha,
            train_ids_sha=inner_train_ids_sha or "inner",
            fit_cutoff=int(inner_fit_cutoff if inner_fit_cutoff is not None else fit_cutoff),
        )
        X_in_tr, cat_idx_in, feat_names_in = FoldPreprocessor.transform_for_trees(
            in_tr_fi, in_prep, expected_namespace=cfg.namespace
        )
        X_in_va, _, _ = FoldPreprocessor.transform_for_trees(
            in_va_fi, in_prep, expected_namespace=cfg.namespace
        )

        inner_model = create_model_adapter(
            "lgbm",
            lgbm_params=cfg.models.lgbm,
            seed=cfg.seed,
            threads=cfg.models.threads,
            device=cfg.models.device,
        )
        inner_model.fit(
            X_in_tr,
            y_in_tr,
            w_in_tr,
            inner_eval=(X_in_va, y_in_va, w_in_va),
            cat_indices=cat_idx_in,
            feature_names=feat_names_in,
        )
        selected_rounds = max(1, int(inner_model.best_iteration or cfg.models.lgbm.get("max_rounds", 100)))
        inner_info = {
            "used": True,
            "inner_train_rows": len(inner_train_ids),
            "inner_val_rows": len(inner_val_ids),
            "inner_best_iteration": selected_rounds,
            "inner_prep_sha": in_prep.artifact_sha256,
        }

    # Step 2: Fit FRESH fold-local preprocessor & clip policy strictly on eligible outer train_ids
    tr_fi = _subset_table_by_ordered_ids(fi_table, train_ids)
    va_fi = _subset_table_by_ordered_ids(fi_table, val_ids)
    y_tr, w_tr = _extract_labels_for_ids(lbl_table, train_ids)

    prep_art = FoldPreprocessor.fit(
        tr_fi,
        cfg.features,
        namespace=cfg.namespace,
        dataset_manifest_sha=dataset_manifest_sha,
        split_sha=split_sha,
        train_ids_sha=train_ids_sha,
        fit_cutoff=fit_cutoff,
    )
    clip_art = ClipPolicy.fit(y_tr, train_ids_sha, cfg.features.clip)

    adapter = create_model_adapter(
        model_name,
        ridge_params=cfg.models.ridge,
        lgbm_params=cfg.models.lgbm,
        seed=cfg.seed,
        threads=cfg.models.threads,
        device=cfg.models.device,
    )

    if adapter.input_representation == "tree_dense":
        X_tr, cat_idx, feat_names = FoldPreprocessor.transform_for_trees(
            tr_fi, prep_art, expected_namespace=cfg.namespace
        )
        X_va, _, _ = FoldPreprocessor.transform_for_trees(
            va_fi, prep_art, expected_namespace=cfg.namespace
        )
        adapter.fit(
            X_tr,
            y_tr,
            w_tr,
            cat_indices=cat_idx,
            feature_names=feat_names,
            fixed_rounds=selected_rounds,
        )
        yhat_raw = adapter.predict(X_va)
    elif adapter.input_representation == "linear_sparse":
        X_tr_lin = FoldPreprocessor.transform_for_linear(tr_fi, prep_art, expected_namespace=cfg.namespace)
        X_va_lin = FoldPreprocessor.transform_for_linear(va_fi, prep_art, expected_namespace=cfg.namespace)
        adapter.fit(X_tr_lin, y_tr, w_tr, feature_names=prep_art.feature_order)
        yhat_raw = adapter.predict(X_va_lin)
    else:
        # zero / mean baseline: pass lightweight row-count placeholder, never labels!
        adapter.fit(np.empty((len(train_ids), 0), dtype=np.float32), y_tr, w_tr, feature_names=prep_art.feature_order)
        yhat_raw = adapter.predict(np.empty((len(val_ids), 0), dtype=np.float32))

    yhat_final, clip_stats = ClipPolicy.apply(yhat_raw, clip_art)
    return adapter, prep_art, clip_art, yhat_raw, yhat_final, clip_stats, inner_info


def run_dev_backtest(
    cfg: ExperimentConfig,
    split_dir: str | Path,
    out_dir: str | Path,
    *,
    models: list[str] | None = None,
    data_dir: str | Path | None = None,
    registry_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run leakage-safe expanding dev backtest across all outer dev folds (ZERO lockbox access)."""
    t_run_start = time.perf_counter()
    split_path = Path(split_dir)
    out_path = Path(out_dir)
    if (out_path / "run_manifest.json").exists():
        raise SchemaContractError(
            f"Refusing to overwrite existing completed run directory: {out_path}"
        )
    out_path.mkdir(parents=True, exist_ok=True)

    with (split_path / "split_manifest.json").open("r", encoding="utf-8") as fh:
        split_manifest = json.load(fh)
    assert_same_namespace(cfg.namespace, split_manifest["namespace"], "run_dev_backtest")

    d_path = Path(data_dir) if data_dir is not None else Path(cfg.raw_dir)
    fi_table = pq.read_table(d_path / "forecast_inputs.parquet")
    lbl_table = pq.read_table(d_path / "labels.parquet")

    # Enforce ZERO lockbox access: filter lbl_table to strictly exclude lockbox_ids before training!
    lockbox_ids = set(
        pq.read_table(split_path / split_manifest["lockbox"]["sealed_ids_file"])["id"].to_pylist()
    )
    lbl_all_ids = [str(x) for x in lbl_table["id"].to_pylist()]
    dev_lbl_mask = pa.array([i not in lockbox_ids for i in lbl_all_ids], type=pa.bool_())
    dev_lbl_table = lbl_table.filter(dev_lbl_mask)

    run_id = make_run_id("dev")
    model_list = list(models) if models is not None else list(cfg.models.names)
    attempts_path = out_path / "attempts.jsonl"

    model_summaries: dict[str, Any] = {}
    any_failed = False

    for model_name in model_list:
        fold_metrics_list: list[dict[str, Any]] = []
        fold_details: list[dict[str, Any]] = []
        best_iters: list[int] = []
        model_failed = False

        for fold in split_manifest["folds"]:
            fid = fold["id"]
            att_start = utc_now_iso()
            t0 = time.perf_counter()
            tr_ids = [str(x) for x in pq.read_table(split_path / fold["train_ids_file"])["id"].to_pylist()]
            va_ids = [str(x) for x in pq.read_table(split_path / fold["val_ids_file"])["id"].to_pylist()]

            in_meta = fold.get("inner_split", {})
            in_tr_ids = (
                [str(x) for x in pq.read_table(split_path / in_meta["inner_train_ids_file"])["id"].to_pylist()]
                if in_meta.get("enabled")
                else None
            )
            in_va_ids = (
                [str(x) for x in pq.read_table(split_path / in_meta["inner_val_ids_file"])["id"].to_pylist()]
                if in_meta.get("enabled")
                else None
            )

            try:
                adapter, prep_art, clip_art, yhat_raw, yhat_final, clip_stats, inner_info = (
                    _fit_and_predict_single_split(
                        model_name=model_name,
                        cfg=cfg,
                        fi_table=fi_table,
                        lbl_table=dev_lbl_table,
                        train_ids=tr_ids,
                        val_ids=va_ids,
                        fit_cutoff=int(fold["fit_cutoff"]),
                        train_ids_sha=fold["eligible_train_ids_sha"],
                        dataset_manifest_sha=split_manifest["dataset_manifest_sha"],
                        split_sha=split_manifest["split_sha256"],
                        inner_train_ids=in_tr_ids,
                        inner_val_ids=in_va_ids,
                        inner_fit_cutoff=in_meta.get("inner_fit_cutoff"),
                        inner_train_ids_sha=in_meta.get("inner_train_ids_sha"),
                    )
                )

                # Save fold preprocessor & clip artifacts
                fold_art_dir = out_path / "fit_artifacts" / model_name / fid
                fold_art_dir.mkdir(parents=True, exist_ok=True)
                prep_art.save_json(fold_art_dir / "preprocessor.json")
                atomic_write_json(fold_art_dir / "clip_policy.json", clip_art.to_dict())

                va_fi = _subset_table_by_ordered_ids(fi_table, va_ids)
                ledger = build_prediction_ledger(
                    run_id=run_id,
                    namespace=cfg.namespace,
                    dataset_id=cfg.dataset_id,
                    fold_id=fid,
                    model_id=model_name,
                    seed=cfg.seed,
                    ids=va_ids,
                    series_ids=[str(x) for x in va_fi["series_id"].to_pylist()],
                    origin_times=va_fi["origin_time"].to_numpy(zero_copy_only=False).astype(np.int64),
                    horizon_ids=[str(x) for x in va_fi["horizon_id"].to_pylist()],
                    yhat_raw=yhat_raw,
                    yhat_final=yhat_final,
                    model_artifact_sha=prep_art.artifact_sha256,
                )
                pred_rel = f"predictions/{model_name}_{fid}_predictions.parquet"
                save_prediction_ledger(out_path / pred_rel, ledger)

                scored = score_prediction_ledger(
                    ledger, dev_lbl_table, va_ids, use_clipped=True, namespace=cfg.namespace
                )
                fold_metrics_list.append(scored["overall"])
                if adapter.best_iteration is not None:
                    best_iters.append(int(adapter.best_iteration))

                elapsed = round(time.perf_counter() - t0, 4)
                fold_details.append(
                    {
                        "fold_id": fid,
                        "status": "COMPLETED",
                        "train_count": len(tr_ids),
                        "val_count": len(va_ids),
                        "purged_count": fold["purged_count"],
                        "best_iteration": adapter.best_iteration,
                        "inner_selection": inner_info,
                        "prep_artifact_sha": prep_art.artifact_sha256,
                        "clip_artifact_sha": clip_art.artifact_sha256,
                        "clip_stats": clip_stats,
                        "actual_device": adapter.actual_device,
                        "fallback_used": adapter.fallback_used,
                        "elapsed_seconds": elapsed,
                        "predictions_file": pred_rel,
                        "metrics": scored["overall"],
                        "metrics_unclipped": scored["overall_unclipped"],
                        "public_metrics": scored["public_overall"],
                        "by_horizon": scored["by_horizon"],
                    }
                )
                append_jsonl(
                    attempts_path,
                    {
                        "run_id": run_id,
                        "stage": "dev_backtest",
                        "model_id": model_name,
                        "fold_id": fid,
                        "seed": cfg.seed,
                        "started_utc": att_start,
                        "ended_utc": utc_now_iso(),
                        "status": "COMPLETED",
                        "actual_device": adapter.actual_device,
                        "fallback_used": adapter.fallback_used,
                        "elapsed_seconds": elapsed,
                    },
                )
            except Exception as exc:
                model_failed = True
                any_failed = True
                append_jsonl(
                    attempts_path,
                    {
                        "run_id": run_id,
                        "stage": "dev_backtest",
                        "model_id": model_name,
                        "fold_id": fid,
                        "seed": cfg.seed,
                        "started_utc": att_start,
                        "ended_utc": utc_now_iso(),
                        "status": "FAILED",
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    },
                )
                fold_details.append({"fold_id": fid, "status": "FAILED", "error": str(exc)})

        if model_failed or len(fold_metrics_list) != len(split_manifest["folds"]):
            pooled_summary = {
                "status": "INCOMPLETE",
                "fold_count": len(fold_metrics_list),
                "required_folds": len(split_manifest["folds"]),
                "pooled": None,
                "macro_fold_summary": None,
            }
        else:
            pooled_summary = pool_disjoint_fold_metrics(fold_metrics_list)

        median_iter = int(np.median(best_iters)) if best_iters else None
        model_summaries[model_name] = {
            "model_id": model_name,
            "engine_kind": EngineKind.RULE_BASELINE.value if model_name in {"zero", "mean"} else EngineKind.REAL_MODEL.value,
            "data_kind": cfg.namespace,
            "status": "FAILED" if model_failed else pooled_summary["status"],
            "median_best_iteration": median_iter,
            "fold_best_iterations": best_iters,
            "pooled_summary": pooled_summary,
            "folds": fold_details,
        }

    # Select dev winner strictly by pre-registered primary metric & tie-breaker
    winner_id = _select_dev_winner(model_summaries, cfg.selection.primary_metric, cfg.selection.tie_tolerance)

    metrics_payload = {
        "schema_version": "2.0",
        "run_id": run_id,
        "stage": "DEV_EVALUATED",
        "namespace": cfg.namespace,
        "dataset_id": cfg.dataset_id,
        "split_sha256": split_manifest["split_sha256"],
        "primary_metric": cfg.selection.primary_metric,
        "tie_tolerance": cfg.selection.tie_tolerance,
        "selected_dev_candidate": winner_id,
        "models": model_summaries,
    }
    metrics_path = atomic_write_json(out_path / "metrics.json", metrics_payload)

    manifest = {
        "schema_version": "2.0",
        "run_id": run_id,
        "created_utc": utc_now_iso(),
        "elapsed_seconds": round(time.perf_counter() - t_run_start, 4),
        "status": RunStatus.FIT_ERROR.value if any_failed else RunStatus.DEV_EVALUATED.value,
        "namespace": cfg.namespace,
        "dataset_id": cfg.dataset_id,
        "data_dir": str(d_path),
        "split_dir": str(split_path),
        "dataset_manifest_sha": split_manifest["dataset_manifest_sha"],
        "split_sha256": split_manifest["split_sha256"],
        "config_sha256": cfg.config_sha256(),
        "config_resolved": cfg.to_dict(),
        "exposure_role": "DEV_ONLY_NO_LOCKBOX_ACCESS",
        "selected_dev_candidate": winner_id,
        "metrics_file": metrics_path.name,
        "metrics_sha256": sha256_file(metrics_path),
        "git": _git_revision_info(),
        "runtime": _runtime_versions(),
    }
    atomic_write_json(out_path / "run_manifest.json", manifest)

    if registry_path is not None:
        append_jsonl(
            Path(registry_path),
            {
                "run_id": run_id,
                "timestamp_utc": utc_now_iso(),
                "stage": "DEV_BACKTEST",
                "status": manifest["status"],
                "namespace": cfg.namespace,
                "dataset_id": cfg.dataset_id,
                "split_sha256": split_manifest["split_sha256"],
                "config_sha256": cfg.config_sha256(),
                "selected_dev_candidate": winner_id,
                "run_dir": str(out_path),
                "metrics_sha256": manifest["metrics_sha256"],
            },
        )
    return manifest


def _extract_selection_score(model_summary: dict[str, Any], primary_metric: str) -> float | None:
    if model_summary.get("status") != "OK":
        return None
    pooled = (model_summary.get("pooled_summary") or {}).get("pooled")
    if not pooled or pooled.get("status") != "OK":
        return None
    if primary_metric == "raw_skill":
        return float(pooled["raw_skill"])
    if primary_metric == "weighted_rmse":
        return -float(pooled["weighted_rmse"])  # Higher is better after negation
    if primary_metric == "mae":
        return -float(pooled["weighted_mae"])
    return float(pooled["raw_skill"])


def _select_dev_winner(
    model_summaries: dict[str, Any],
    primary_metric: str,
    tie_tolerance: float,
) -> str | None:
    candidates: list[tuple[str, float]] = []
    for mid, summary in model_summaries.items():
        sc = _extract_selection_score(summary, primary_metric)
        if sc is not None:
            candidates.append((mid, sc))
    if not candidates:
        return None
    best_score = max(sc for _, sc in candidates)
    within_tol = [mid for mid, sc in candidates if (best_score - sc) <= tie_tolerance]
    within_tol.sort(key=lambda m: (MODEL_SIMPLICITY_ORDER.get(m, 99), m))
    return within_tol[0]


def freeze_candidate(
    dev_run_dir: str | Path,
    out_dir: str | Path,
    *,
    registry_path: str | Path | None = None,
) -> dict[str, Any]:
    """Freeze selected dev candidate + pre-registered comparators onto eligible dev data (NO lockbox labels)."""
    dev_path = Path(dev_run_dir)
    out_path = Path(out_dir)
    if (out_path / "candidate_seal.json").exists():
        raise SchemaContractError(f"Refusing to overwrite existing frozen candidate at {out_path}")
    out_path.mkdir(parents=True, exist_ok=True)

    with (dev_path / "run_manifest.json").open("r", encoding="utf-8") as fh:
        dev_manifest = json.load(fh)
    with (dev_path / "metrics.json").open("r", encoding="utf-8") as fh:
        dev_metrics = json.load(fh)

    if dev_manifest["status"] != RunStatus.DEV_EVALUATED.value:
        raise ModelFitError(f"Cannot freeze candidate from incomplete/failed dev run (status={dev_manifest['status']}).")

    winner_id = dev_manifest["selected_dev_candidate"]
    if not winner_id:
        raise ModelFitError("No valid dev candidate available to freeze.")

    from forecast_lab.config import validate_config_dict

    cfg = validate_config_dict(dev_manifest["config_resolved"])
    split_path = Path(dev_manifest["split_dir"])
    data_path = Path(dev_manifest["data_dir"])
    with (split_path / "split_manifest.json").open("r", encoding="utf-8") as fh:
        split_manifest = json.load(fh)

    fi_table = pq.read_table(data_path / "forecast_inputs.parquet")
    lbl_table = pq.read_table(data_path / "labels.parquet")

    # Exclude lockbox labels physically before fitting final candidate bundles!
    lockbox_ids = set(
        pq.read_table(split_path / split_manifest["lockbox"]["sealed_ids_file"])["id"].to_pylist()
    )
    lbl_all_ids = [str(x) for x in lbl_table["id"].to_pylist()]
    dev_lbl_table = lbl_table.filter(pa.array([i not in lockbox_ids for i in lbl_all_ids], type=pa.bool_()))

    fin_meta = split_manifest["final_fit_train"]
    fin_train_ids = [str(x) for x in pq.read_table(split_path / fin_meta["train_ids_file"])["id"].to_pylist()]

    # Fit & bundle ALL pre-registered models (winner + reference comparators) on eligible dev data
    # using fixed hyperparams / median inner best_iteration from dev CV!
    bundles_index: dict[str, Any] = {}
    for mid, m_summary in dev_metrics["models"].items():
        if m_summary["status"] != "OK":
            continue
        fixed_rounds = m_summary.get("median_best_iteration") if mid == "lgbm" else None
        tr_fi = _subset_table_by_ordered_ids(fi_table, fin_train_ids)
        y_tr, w_tr = _extract_labels_for_ids(dev_lbl_table, fin_train_ids)

        prep_art = FoldPreprocessor.fit(
            tr_fi,
            cfg.features,
            namespace=cfg.namespace,
            dataset_manifest_sha=split_manifest["dataset_manifest_sha"],
            split_sha=split_manifest["split_sha256"],
            train_ids_sha=fin_meta["train_ids_sha"],
            fit_cutoff=int(fin_meta["fit_cutoff"]),
        )
        clip_art = ClipPolicy.fit(y_tr, fin_meta["train_ids_sha"], cfg.features.clip)
        adapter = create_model_adapter(
            mid,
            ridge_params=cfg.models.ridge,
            lgbm_params=cfg.models.lgbm,
            seed=cfg.seed,
            threads=cfg.models.threads,
            device=cfg.models.device,
        )
        if adapter.input_representation == "tree_dense":
            X_tr, cat_idx, feat_names = FoldPreprocessor.transform_for_trees(tr_fi, prep_art, expected_namespace=cfg.namespace)
            adapter.fit(X_tr, y_tr, w_tr, cat_indices=cat_idx, feature_names=feat_names, fixed_rounds=fixed_rounds)
        elif adapter.input_representation == "linear_sparse":
            X_tr_lin = FoldPreprocessor.transform_for_linear(tr_fi, prep_art, expected_namespace=cfg.namespace)
            adapter.fit(X_tr_lin, y_tr, w_tr, feature_names=prep_art.feature_order)
        else:
            adapter.fit(np.empty((len(fin_train_ids), 0), dtype=np.float32), y_tr, w_tr, feature_names=prep_art.feature_order)

        b_rel = f"bundles/{mid}"
        b_manifest = save_model_bundle(
            out_path / b_rel,
            model=adapter,
            preprocessor=prep_art,
            clip_policy=clip_art,
            namespace=cfg.namespace,
            dataset_id=cfg.dataset_id,
            dataset_manifest_sha=split_manifest["dataset_manifest_sha"],
            split_sha=split_manifest["split_sha256"],
            config_sha=cfg.config_sha256(),
            config_resolved=cfg.to_dict(),
            metrics_ref={"dev_pooled": m_summary["pooled_summary"]["pooled"]},
        )
        bundles_index[mid] = {
            "bundle_rel_dir": b_rel,
            "bundle_sha256": b_manifest["bundle_sha256"],
            "fixed_rounds": fixed_rounds,
            "fit_seconds": adapter.fit_seconds,
            "actual_device": adapter.actual_device,
            "is_selected_candidate": mid == winner_id,
        }

    seal_body = {
        "schema_version": "2.0",
        "created_utc": utc_now_iso(),
        "status": RunStatus.CANDIDATE_FROZEN.value,
        "namespace": cfg.namespace,
        "dataset_id": cfg.dataset_id,
        "data_dir": str(data_path),
        "split_dir": str(split_path),
        "dev_run_dir": str(dev_path),
        "dev_run_id": dev_manifest["run_id"],
        "dataset_manifest_sha": split_manifest["dataset_manifest_sha"],
        "split_sha256": split_manifest["split_sha256"],
        "config_sha256": cfg.config_sha256(),
        "final_fit_train_ids_sha": fin_meta["train_ids_sha"],
        "final_fit_train_count": fin_meta["train_count"],
        "final_fit_purged_count": fin_meta["purged_count"],
        "lockbox_sealed_ids_sha": split_manifest["lockbox"]["sealed_ids_sha"],
        "selected_candidate_id": winner_id,
        "primary_metric": cfg.selection.primary_metric,
        "bundles": bundles_index,
    }
    seal_body["candidate_seal_sha256"] = sha256_json(
        {k: v for k, v in seal_body.items() if k != "created_utc"}
    )
    atomic_write_json(out_path / "candidate_seal.json", seal_body)

    if registry_path is not None:
        append_jsonl(
            Path(registry_path),
            {
                "run_id": f"freeze_{seal_body['candidate_seal_sha256'][:10]}",
                "timestamp_utc": utc_now_iso(),
                "stage": "CANDIDATE_FROZEN",
                "status": RunStatus.CANDIDATE_FROZEN.value,
                "namespace": cfg.namespace,
                "dataset_id": cfg.dataset_id,
                "split_sha256": split_manifest["split_sha256"],
                "selected_candidate_id": winner_id,
                "candidate_seal_sha256": seal_body["candidate_seal_sha256"],
                "run_dir": str(out_path),
            },
        )
    return seal_body


def evaluate_final_once(
    frozen_dir: str | Path,
    out_dir: str | Path,
    *,
    exposure_registry_path: str | Path | None = None,
    registry_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate frozen candidate & pre-registered comparators ONCE on locked final IDs."""
    t_start = time.perf_counter()
    f_path = Path(frozen_dir)
    out_path = Path(out_dir)
    if (out_path / "run_manifest.json").exists():
        raise SchemaContractError(f"Refusing to overwrite existing final evaluation at {out_path}")
    out_path.mkdir(parents=True, exist_ok=True)

    with (f_path / "candidate_seal.json").open("r", encoding="utf-8") as fh:
        seal = json.load(fh)

    # Verify candidate seal integrity
    expected_seal_sha = sha256_json(
        {k: v for k, v in seal.items() if k not in {"created_utc", "candidate_seal_sha256"}}
    )
    if seal.get("candidate_seal_sha256") != expected_seal_sha:
        raise SchemaContractError("candidate_seal.json SHA-256 verification failed.")

    # Check Exposure Registry to prevent repeated lockbox tuning/evaluation
    exp_path = (
        Path(exposure_registry_path)
        if exposure_registry_path is not None
        else f_path.parent / "EXPOSURE_REGISTRY.jsonl"
    )
    if exp_path.exists():
        with exp_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if (
                    rec.get("dataset_manifest_sha") == seal["dataset_manifest_sha"]
                    and rec.get("split_sha256") == seal["split_sha256"]
                    and rec.get("lockbox_sealed_ids_sha") == seal["lockbox_sealed_ids_sha"]
                ):
                    raise LeakageViolationError(
                        f"Lockbox already exposed by prior evaluation run_id='{rec.get('run_id')}' "
                        f"(seal='{rec.get('candidate_seal_sha256')}'). Refusing repeated lockbox evaluation."
                    )

    split_path = Path(seal["split_dir"])
    data_path = Path(seal["data_dir"])
    with (split_path / "split_manifest.json").open("r", encoding="utf-8") as fh:
        split_manifest = json.load(fh)
    assert_same_namespace(seal["namespace"], split_manifest["namespace"], "evaluate_final_once")
    if split_manifest["split_sha256"] != seal["split_sha256"]:
        raise SchemaContractError("Split manifest SHA-256 changed since candidate freeze!")

    # RT-01: Verify dataset_manifest.json and underlying Parquet file hashes match frozen seal!
    dm_path = data_path / "dataset_manifest.json"
    if dm_path.exists() and seal.get("dataset_manifest_sha") not in {None, "UNMANIFESTED"}:
        with dm_path.open("r", encoding="utf-8") as fh:
            dm = json.load(fh)
        if sha256_json(dm) != seal["dataset_manifest_sha"]:
            raise SchemaContractError("Dataset manifest SHA-256 changed since candidate freeze!")
        for fname in ("forecast_inputs.parquet", "labels.parquet"):
            expected_fsha = dm.get("raw_hashes", {}).get(fname)
            if expected_fsha and sha256_file(data_path / fname) != expected_fsha:
                raise SchemaContractError(f"Dataset file '{fname}' was modified after validation/freeze!")

    lb_ids = [str(x) for x in pq.read_table(split_path / split_manifest["lockbox"]["sealed_ids_file"])["id"].to_pylist()]
    fi_table = pq.read_table(data_path / "forecast_inputs.parquet")
    lbl_table = pq.read_table(data_path / "labels.parquet")
    lb_fi = _subset_table_by_ordered_ids(fi_table, lb_ids)

    run_id = make_run_id("final")
    final_models: dict[str, Any] = {}

    for mid, b_info in seal["bundles"].items():
        loaded = load_model_bundle(f_path / b_info["bundle_rel_dir"], expected_namespace=seal["namespace"])
        if loaded.bundle_sha256 != b_info["bundle_sha256"]:
            raise SchemaContractError(f"Frozen bundle SHA mismatch for model '{mid}'.")

        if loaded.model.input_representation == "tree_dense":
            X_lb, _, _ = FoldPreprocessor.transform_for_trees(lb_fi, loaded.preprocessor, expected_namespace=seal["namespace"])
            yhat_raw = loaded.model.predict(X_lb)
        elif loaded.model.input_representation == "linear_sparse":
            X_lb_lin = FoldPreprocessor.transform_for_linear(lb_fi, loaded.preprocessor, expected_namespace=seal["namespace"])
            yhat_raw = loaded.model.predict(X_lb_lin)
        else:
            yhat_raw = loaded.model.predict(np.empty((len(lb_ids), 0), dtype=np.float32))

        yhat_final, clip_stats = ClipPolicy.apply(yhat_raw, loaded.clip_policy)
        ledger = build_prediction_ledger(
            run_id=run_id,
            namespace=seal["namespace"],
            dataset_id=seal["dataset_id"],
            fold_id="lockbox",
            model_id=mid,
            seed=loaded.model.seed,
            ids=lb_ids,
            series_ids=[str(x) for x in lb_fi["series_id"].to_pylist()],
            origin_times=lb_fi["origin_time"].to_numpy(zero_copy_only=False).astype(np.int64),
            horizon_ids=[str(x) for x in lb_fi["horizon_id"].to_pylist()],
            yhat_raw=yhat_raw,
            yhat_final=yhat_final,
            model_artifact_sha=loaded.bundle_sha256,
        )
        pred_rel = f"predictions/{mid}_lockbox_predictions.parquet"
        save_prediction_ledger(out_path / pred_rel, ledger)
        scored = score_prediction_ledger(ledger, lbl_table, lb_ids, use_clipped=True, namespace=seal["namespace"])
        final_models[mid] = {
            "model_id": mid,
            "is_selected_candidate": bool(b_info["is_selected_candidate"]),
            "engine_kind": loaded.model.engine_kind.value,
            "bundle_sha256": loaded.bundle_sha256,
            "clip_stats": clip_stats,
            "predictions_file": pred_rel,
            "metrics": scored["overall"],
            "metrics_unclipped": scored["overall_unclipped"],
            "public_metrics": scored["public_overall"],
            "by_horizon": scored["by_horizon"],
            "by_series": scored["by_series"],
        }

    metrics_payload = {
        "schema_version": "2.0",
        "run_id": run_id,
        "stage": "LOCKBOX_EVALUATED",
        "namespace": seal["namespace"],
        "dataset_id": seal["dataset_id"],
        "split_sha256": seal["split_sha256"],
        "candidate_seal_sha256": seal["candidate_seal_sha256"],
        "selected_candidate_id": seal["selected_candidate_id"],
        "exposure_status": split_manifest["exposure_status"],
        "lockbox_rows": len(lb_ids),
        "lockbox_origin_range": [split_manifest["lockbox"]["val_start"], split_manifest["lockbox"]["val_end"]],
        "models": final_models,
    }
    metrics_path = atomic_write_json(out_path / "metrics.json", metrics_payload)

    manifest = {
        "schema_version": "2.0",
        "run_id": run_id,
        "created_utc": utc_now_iso(),
        "elapsed_seconds": round(time.perf_counter() - t_start, 4),
        "status": RunStatus.LOCKBOX_EVALUATED.value,
        "namespace": seal["namespace"],
        "dataset_id": seal["dataset_id"],
        "frozen_dir": str(f_path),
        "dev_run_dir": seal["dev_run_dir"],
        "split_dir": str(split_path),
        "dataset_manifest_sha": seal["dataset_manifest_sha"],
        "split_sha256": seal["split_sha256"],
        "candidate_seal_sha256": seal["candidate_seal_sha256"],
        "selected_candidate_id": seal["selected_candidate_id"],
        "exposure_status": split_manifest["exposure_status"],
        "metrics_file": metrics_path.name,
        "metrics_sha256": sha256_file(metrics_path),
        "git": _git_revision_info(),
        "runtime": _runtime_versions(),
    }
    atomic_write_json(out_path / "run_manifest.json", manifest)

    # Record irreversible exposure in EXPOSURE_REGISTRY.jsonl
    append_jsonl(
        exp_path,
        {
            "run_id": run_id,
            "exposed_utc": utc_now_iso(),
            "namespace": seal["namespace"],
            "dataset_id": seal["dataset_id"],
            "dataset_manifest_sha": seal["dataset_manifest_sha"],
            "split_sha256": seal["split_sha256"],
            "lockbox_sealed_ids_sha": seal["lockbox_sealed_ids_sha"],
            "candidate_seal_sha256": seal["candidate_seal_sha256"],
            "selected_candidate_id": seal["selected_candidate_id"],
            "out_dir": str(out_path),
        },
    )

    if registry_path is not None:
        append_jsonl(
            Path(registry_path),
            {
                "run_id": run_id,
                "timestamp_utc": utc_now_iso(),
                "stage": "LOCKBOX_EVALUATED",
                "status": manifest["status"],
                "namespace": seal["namespace"],
                "dataset_id": seal["dataset_id"],
                "split_sha256": seal["split_sha256"],
                "selected_candidate_id": seal["selected_candidate_id"],
                "run_dir": str(out_path),
                "metrics_sha256": manifest["metrics_sha256"],
            },
        )
    return manifest


def run_legacy_diagnostic_dev_only(
    cfg: ExperimentConfig,
    split_dir: str | Path,
    out_dir: str | Path,
    *,
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compare LEGACY_DIAGNOSTIC (full-dev global median/vocab/clip + outer-val early stop)
    vs STRICT fold-local preprocessing on identical DEV folds ONLY (zero lockbox access, no model export).
    """
    split_path = Path(split_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    with (split_path / "split_manifest.json").open("r", encoding="utf-8") as fh:
        split_manifest = json.load(fh)
    assert_same_namespace(cfg.namespace, split_manifest["namespace"], "run_legacy_diagnostic_dev_only")

    d_path = Path(data_dir) if data_dir is not None else Path(cfg.raw_dir)
    fi_table = pq.read_table(d_path / "forecast_inputs.parquet")
    lbl_table = pq.read_table(d_path / "labels.parquet")

    # Exclude lockbox strictly!
    lockbox_ids = set(
        pq.read_table(split_path / split_manifest["lockbox"]["sealed_ids_file"])["id"].to_pylist()
    )
    dev_all_ids = [str(x) for x in fi_table["id"].to_pylist() if str(x) not in lockbox_ids]
    dev_fi = _subset_table_by_ordered_ids(fi_table, dev_all_ids)
    dev_lbl = _subset_table_by_ordered_ids(lbl_table, dev_all_ids)

    # Filter finite y in dev for legacy global clip
    y_dev_all = dev_lbl["y"].to_numpy(zero_copy_only=False).astype(np.float64)
    y_dev_finite = y_dev_all[np.isfinite(y_dev_all)]

    # LEGACY_DIAGNOSTIC: fit ONE global preprocessor and ONE global clip on ALL dev rows before folds
    legacy_prep = FoldPreprocessor.fit(
        dev_fi,
        cfg.features,
        namespace=cfg.namespace,
        dataset_manifest_sha=split_manifest["dataset_manifest_sha"],
        split_sha=split_manifest["split_sha256"],
        train_ids_sha="LEGACY_FULL_DEV_CONTAMINATED",
        fit_cutoff=int(split_manifest["dev_origin_range"][1]),
    )
    legacy_clip = ClipPolicy.fit(y_dev_finite, "LEGACY_FULL_DEV_CONTAMINATED", cfg.features.clip)

    legacy_folds: list[dict[str, Any]] = []
    strict_folds: list[dict[str, Any]] = []

    for fold in split_manifest["folds"]:
        fid = fold["id"]
        tr_ids = [str(x) for x in pq.read_table(split_path / fold["train_ids_file"])["id"].to_pylist()]
        va_ids = [str(x) for x in pq.read_table(split_path / fold["val_ids_file"])["id"].to_pylist()]
        if (set(tr_ids) & lockbox_ids) or (set(va_ids) & lockbox_ids):
            raise LeakageViolationError(
                f"legacy-diagnostic refused: fold '{fid}' overlaps sealed lockbox IDs."
            )

        # 1. LEGACY_DIAGNOSTIC fold (full-dev prep/clip + early stop directly on outer val!)
        tr_fi = _subset_table_by_ordered_ids(fi_table, tr_ids)
        va_fi = _subset_table_by_ordered_ids(fi_table, va_ids)
        y_tr, w_tr = _extract_labels_for_ids(dev_lbl, tr_ids)
        y_va, w_va = _extract_labels_for_ids(dev_lbl, va_ids)

        X_tr_leg, cat_idx, feat_names = FoldPreprocessor.transform_for_trees(tr_fi, legacy_prep)
        X_va_leg, _, _ = FoldPreprocessor.transform_for_trees(va_fi, legacy_prep)
        leg_model = create_model_adapter(
            "lgbm",
            lgbm_params=cfg.models.lgbm,
            seed=cfg.seed,
            threads=cfg.models.threads,
            device=cfg.models.device,
        )
        # Intentionally pass outer val as early stopping set (legacy A05 reproduction)
        leg_model.fit(
            X_tr_leg,
            y_tr,
            w_tr,
            inner_eval=(X_va_leg, y_va, w_va),
            cat_indices=cat_idx,
            feature_names=feat_names,
        )
        leg_raw = leg_model.predict(X_va_leg)
        leg_fin, _ = ClipPolicy.apply(leg_raw, legacy_clip)
        leg_m = compute_competition_metrics(y_va, leg_fin, w_va)
        legacy_folds.append(leg_m)

        # 2. STRICT fold-local V2 fold (same outer train/val IDs, inner-dev early stop)
        in_meta = fold.get("inner_split", {})
        in_tr_ids = [str(x) for x in pq.read_table(split_path / in_meta["inner_train_ids_file"])["id"].to_pylist()] if in_meta.get("enabled") else None
        in_va_ids = [str(x) for x in pq.read_table(split_path / in_meta["inner_val_ids_file"])["id"].to_pylist()] if in_meta.get("enabled") else None
        _, strict_prep, strict_clip, _, strict_fin, _, _ = _fit_and_predict_single_split(
            model_name="lgbm",
            cfg=cfg,
            fi_table=fi_table,
            lbl_table=dev_lbl,
            train_ids=tr_ids,
            val_ids=va_ids,
            fit_cutoff=int(fold["fit_cutoff"]),
            train_ids_sha=fold["eligible_train_ids_sha"],
            dataset_manifest_sha=split_manifest["dataset_manifest_sha"],
            split_sha=split_manifest["split_sha256"],
            inner_train_ids=in_tr_ids,
            inner_val_ids=in_va_ids,
            inner_fit_cutoff=in_meta.get("inner_fit_cutoff"),
            inner_train_ids_sha=in_meta.get("inner_train_ids_sha"),
        )
        strict_m = compute_competition_metrics(y_va, strict_fin, w_va)
        strict_folds.append(strict_m)

    leg_pooled = pool_disjoint_fold_metrics(legacy_folds)
    str_pooled = pool_disjoint_fold_metrics(strict_folds)

    report = {
        "schema_version": "2.0",
        "engine_kind": EngineKind.LEGACY_DIAGNOSTIC.value,
        "scope": "LEGACY_DEVELOPMENT_ONLY_NO_LOCKBOX_NO_EXPORT",
        "namespace": cfg.namespace,
        "dataset_id": cfg.dataset_id,
        "split_sha256": split_manifest["split_sha256"],
        "legacy_full_dev_prep_sha": legacy_prep.artifact_sha256,
        "legacy_full_dev_clip_sha": legacy_clip.artifact_sha256,
        "legacy_pooled": leg_pooled,
        "strict_fold_local_pooled": str_pooled,
        "delta_strict_minus_legacy_raw_skill": (
            round(str_pooled["pooled"]["raw_skill"] - leg_pooled["pooled"]["raw_skill"], 8)
            if str_pooled["pooled"] and leg_pooled["pooled"] and str_pooled["pooled"]["raw_skill"] is not None and leg_pooled["pooled"]["raw_skill"] is not None
            else None
        ),
        "note": (
            "Measures methodological difference between full-dev preprocessing + outer-val early stopping "
            "vs strict fold-local preprocessing + inner-dev early stopping on identical dev folds. "
            "Not a hidden-test claim and never exported."
        ),
    }
    atomic_write_json(out_path / "legacy_diagnostic.json", report)
    return report
