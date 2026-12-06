"""Kaggle Kernel K5 — P2 T12 Genuine Temporal Sequence Neural Baselines (T4 GPU, E12).

Namespace: SYNTHETIC_LAB (enable_gpu=True, enable_internet=False).
- Builds strictly causal `[B, L=48, 2*F]` observation windows (`obs_available_at <= origin_time`).
- NEVER reshapes anonymized static features into fake timesteps and NEVER touches KAGGLE_TRAIN_ONLY.
- Restricts ALL compared models (Zero, Ridge, LightGBM, CausalDilatedTCN, PatchTSTEncoder) to the
  EXACT SAME valid-window eligible IDs across STATIONARY, ABRUPT_DRIFT, and MISSING_OUTAGE (2 seeds).
- Reports honest neural vs tree comparison, parameter counts, training wallclock, peak VRAM, and
  paired moving-block temporal bootstrap CIs.
"""

from __future__ import annotations

import gc
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from forecast_lab.config import validate_config_dict
from forecast_lab.contracts import atomic_write_json, utc_now_iso
from forecast_lab.diagnostics.bootstrap_drift import paired_moving_block_bootstrap
from forecast_lab.evaluation.metrics import compute_competition_metrics
from forecast_lab.features.preprocessor import ClipPolicy, FoldPreprocessor
from forecast_lab.models.adapters import LightGBMAdapter, WeightedRidgeAdapter
from forecast_lab.models.sequence_torch import (
    build_causal_sequence_windows,
    fit_sequence_normalizer_train_only,
    train_and_predict_sequence_model,
)
from forecast_lab.splits.planner import plan_group_time_splits
from forecast_lab.synthetic.chronoshift import ChronoShiftParams, generate_chronoshift_dataset

SCENARIOS = ["STATIONARY", "ABRUPT_DRIFT", "MISSING_OUTAGE"]
SEEDS = [42, 2026]
SEQ_LEN = 48
GROUPS = 12
TICKS = 600
LEADS = (1, 3, 6, 12)
FEAT_COUNT = 8
THREADS = min(4, os.cpu_count() or 4)


def _take_by_ids(table: pa.Table, ordered_ids: list[str]) -> pa.Table:
    id_pos = {str(v): i for i, v in enumerate(table["id"].to_pylist())}
    return table.take(pa.array([id_pos[i] for i in ordered_ids], type=pa.int64()))


def run_one_scenario(scen: str, work: Path) -> dict[str, Any]:
    d_dir = work / f"d_{scen}"
    s_dir = work / f"s_{scen}"
    generate_chronoshift_dataset(
        ChronoShiftParams(
            scenario=scen, seed=501, groups=GROUPS, ticks=TICKS, leads=LEADS, feature_count=FEAT_COUNT,
            observation_delay_ticks=0, label_delay_ticks=2, asof_lags=(1, 3, 6), asof_roll_window=6,
            dataset_id=f"t12_{scen.lower()}",
        ),
        d_dir,
    )
    allowed_num = [f"x{i}" for i in range(FEAT_COUNT)] + ["obs_v_current", "obs_v_lag_1", "obs_v_lag_3", "obs_v_lag_6", "obs_v_roll_mean_6", "obs_v_roll_std_6"]
    cfg = validate_config_dict({
        "schema_version": 2, "namespace": "SYNTHETIC_LAB", "dataset_id": f"t12_{scen.lower()}", "seed": 42,
        "data": {"raw_dir": str(d_dir), "label_availability": "known", "observation_delay_ticks": 0, "label_delay_ticks": 2},
        "splits": {"final_fraction": 0.15, "dev_folds": [[0.55, 0.70], [0.70, 0.85], [0.85, 1.00]], "inner_val_fraction": 0.15, "gap_groups": 0, "cutoff": "strict_before_val_origin", "exposure_status": "synthetic_same_author_locked"},
        "features": {"policy": "public_asof", "allowed_numeric": allowed_num, "categoricals": ["series_id", "category", "horizon_id"]},
    })
    sm = plan_group_time_splits(cfg, d_dir, s_dir)

    obs = pq.read_table(d_dir / "observations.parquet")
    fi = pq.read_table(d_dir / "forecast_inputs.parquet")
    av = pq.read_table(d_dir / "availability.parquet")
    lbl = pq.read_table(d_dir / "labels.parquet")

    fin_ids = [str(x) for x in pq.read_table(s_dir / sm["final_fit_train"]["train_ids_file"])["id"].to_pylist()]
    lb_ids = [str(x) for x in pq.read_table(s_dir / sm["lockbox"]["sealed_ids_file"])["id"].to_pylist()]
    fin_cutoff = int(sm["final_fit_train"]["fit_cutoff"])

    # Inner chronological split inside fin_ids (85% train / 15% inner val, strictly purged!)
    fin_av = _take_by_ids(av, fin_ids)
    fin_origs = fin_av["origin_time"].to_numpy().astype(np.int64)
    fin_avail = fin_av["label_available_at"].to_numpy().astype(np.int64)
    uniq_fin = np.sort(np.unique(fin_origs))
    iv_start = int(uniq_fin[int(0.85 * len(uniq_fin))])
    iv_cutoff = int(uniq_fin[int(0.85 * len(uniq_fin)) - 1])

    in_tr_ids = [i for i, o, a in zip(fin_ids, fin_origs.tolist(), fin_avail.tolist()) if o <= iv_cutoff and a <= iv_cutoff and a < iv_start]
    in_va_ids = [i for i, o in zip(fin_ids, fin_origs.tolist()) if o >= iv_start]

    # Build strictly causal [N, L=48, 2*F] observation windows using train-only normalization
    obs_series = [str(x) for x in obs["series_id"].to_pylist()]
    obs_time = obs["time_tick"].to_numpy().astype(np.int64)
    obs_avail = obs["obs_available_at"].to_numpy().astype(np.int64)
    obs_cols = ["v_obs"] + [f"x{i}" for i in range(FEAT_COUNT)]
    obs_mat = np.column_stack([obs[c].to_numpy(zero_copy_only=False).astype(np.float32) for c in obs_cols])

    means, stds = fit_sequence_normalizer_train_only(obs_time, obs_avail, obs_mat, fit_cutoff=iv_cutoff)
    tr_fi_raw = _take_by_ids(fi, in_tr_ids)
    va_fi_raw = _take_by_ids(fi, in_va_ids)
    lb_fi_raw = _take_by_ids(fi, lb_ids)

    series_vocab = {s: i + 1 for i, s in enumerate(sorted(set(str(x) for x in tr_fi_raw["series_id"].to_pylist())))}
    horizon_vocab = {h: i + 1 for i, h in enumerate(sorted(set(str(x) for x in tr_fi_raw["horizon_id"].to_pylist())))}

    def _build_win(tbl: pa.Table) -> Any:
        return build_causal_sequence_windows(
            obs_series=obs_series, obs_time=obs_time, obs_available_at=obs_avail, obs_matrix=obs_mat,
            req_series=[str(x) for x in tbl["series_id"].to_pylist()],
            req_origin_time=tbl["origin_time"].to_numpy().astype(np.int64),
            req_horizon_id=[str(x) for x in tbl["horizon_id"].to_pylist()],
            seq_len=SEQ_LEN, series_vocab=series_vocab, horizon_vocab=horizon_vocab,
            means=means, stds=stds, min_obs_in_window=6,
        )

    w_tr = _build_win(tr_fi_raw)
    w_va = _build_win(va_fi_raw)
    w_lb = _build_win(lb_fi_raw)

    # Restrict ALL models to the EXACT SAME valid-window eligible IDs!
    tr_keep = w_tr.valid_window_mask
    va_keep = w_va.valid_window_mask
    lb_keep = w_lb.valid_window_mask

    tr_ids_m = [i for i, k in zip(in_tr_ids, tr_keep.tolist()) if k]
    va_ids_m = [i for i, k in zip(in_va_ids, va_keep.tolist()) if k]
    lb_ids_m = [i for i, k in zip(lb_ids, lb_keep.tolist()) if k]

    from forecast_lab.models.sequence_torch import CausalSequenceTensorSet
    def _slice_set(ts: CausalSequenceTensorSet, mask: np.ndarray) -> CausalSequenceTensorSet:
        return CausalSequenceTensorSet(
            X_seq=ts.X_seq[mask], series_idx=ts.series_idx[mask], horizon_idx=ts.horizon_idx[mask],
            valid_window_mask=ts.valid_window_mask[mask], max_source_time=ts.max_source_time[mask],
        )

    w_tr_m, w_va_m, w_lb_m = _slice_set(w_tr, tr_keep), _slice_set(w_va, va_keep), _slice_set(w_lb, lb_keep)
    tr_fi, va_fi, lb_fi = _take_by_ids(fi, tr_ids_m), _take_by_ids(fi, va_ids_m), _take_by_ids(fi, lb_ids_m)
    tr_l, va_l, lb_l = _take_by_ids(lbl, tr_ids_m), _take_by_ids(lbl, va_ids_m), _take_by_ids(lbl, lb_ids_m)

    y_tr, w_tr_w = tr_l["y"].to_numpy().astype(np.float64), tr_l["sample_weight"].to_numpy().astype(np.float64)
    y_va, w_va_w = va_l["y"].to_numpy().astype(np.float64), va_l["sample_weight"].to_numpy().astype(np.float64)
    y_lb, w_lb_w = lb_l["y"].to_numpy().astype(np.float64), lb_l["sample_weight"].to_numpy().astype(np.float64)
    orig_lb = lb_fi["origin_time"].to_numpy().astype(np.int64)
    hor_lb = [str(x) for x in lb_fi["horizon_id"].to_pylist()]

    # Matched tabular baselines on EXACT same tr_ids_m / va_ids_m / lb_ids_m
    prep = FoldPreprocessor.fit(tr_fi, cfg.features, namespace="SYNTHETIC_LAB", dataset_manifest_sha="t12", split_sha="t12", train_ids_sha="tr", fit_cutoff=iv_cutoff)
    clip = ClipPolicy.fit(y_tr, "tr", "fit_target_percentile_0p1_99p9_buffer10")

    p_zero = np.zeros(len(y_lb))
    p_ridge, _ = ClipPolicy.apply(
        WeightedRidgeAdapter({"alpha": 1.0}, seed=42).fit(FoldPreprocessor.transform_for_linear(tr_fi, prep), y_tr, w_tr_w).predict(FoldPreprocessor.transform_for_linear(lb_fi, prep)),
        clip,
    )

    Xtr_t, c_idx, fnames = FoldPreprocessor.transform_for_trees(tr_fi, prep)
    Xva_t, _, _ = FoldPreprocessor.transform_for_trees(va_fi, prep)
    Xlb_t, _, _ = FoldPreprocessor.transform_for_trees(lb_fi, prep)
    lgb_m = LightGBMAdapter(
        {"num_leaves": 31, "max_depth": 5, "min_data_in_leaf": 40, "learning_rate": 0.05, "max_rounds": 300, "patience": 30, "max_bin": 63},
        seed=42, threads=THREADS,
    ).fit(Xtr_t, y_tr, w_tr_w, inner_eval=(Xva_t, y_va, w_va_w), cat_indices=c_idx, feature_names=fnames)
    p_lgb, _ = ClipPolicy.apply(lgb_m.predict(Xlb_t), clip)

    models_out: dict[str, Any] = {
        "zero": compute_competition_metrics(y_lb, p_zero, w_lb_w),
        "ridge": compute_competition_metrics(y_lb, p_ridge, w_lb_w),
        "lgbm": {**compute_competition_metrics(y_lb, p_lgb, w_lb_w), "best_iteration": lgb_m.best_iteration, "fit_seconds": lgb_m.fit_seconds},
    }

    # Genuine sequence neural baselines (CausalDilatedTCN & PatchTSTEncoder) across 2 seeds
    for arch in ["tcn", "patchtst"]:
        seed_runs = []
        preds_seed0 = None
        for sd in SEEDS:
            p_raw, meta = train_and_predict_sequence_model(
                arch,
                train_set=w_tr_m, y_train=y_tr, w_train=w_tr_w,
                inner_val_set=w_va_m, y_inner_val=y_va, w_inner_val=w_va_w,
                eval_set=w_lb_m,
                n_series_vocab=len(series_vocab) + 2, n_horizon_vocab=len(horizon_vocab) + 2,
                seed=sd, epochs=20, patience=5, batch_size=128, lr=1.5e-3, prefer_cuda=True,
            )
            p_fin, _ = ClipPolicy.apply(p_raw, clip)
            if preds_seed0 is None:
                preds_seed0 = p_fin
            m_s = compute_competition_metrics(y_lb, p_fin, w_lb_w)
            by_h = {}
            for h in sorted(set(hor_lb)):
                hm = np.asarray([x == h for x in hor_lb])
                by_h[h] = compute_competition_metrics(y_lb[hm], p_fin[hm], w_lb_w[hm])
            seed_runs.append({"seed": sd, "metrics": m_s, "by_horizon": by_h, "telemetry": meta})

        boot_vs_lgb = paired_moving_block_bootstrap(orig_lb, y_lb, p_lgb, preds_seed0, w_lb_w, block_length=20, n_replicates=1000, seed=2026)
        models_out[arch] = {
            "raw_skill_mean_2seed": round(float(np.mean([r["metrics"]["raw_skill"] for r in seed_runs])), 5),
            "raw_skill_std_2seed": round(float(np.std([r["metrics"]["raw_skill"] for r in seed_runs])), 5),
            "weighted_rmse_mean_2seed": round(float(np.mean([r["metrics"]["weighted_rmse"] for r in seed_runs])), 5),
            "paired_bootstrap_seed42_vs_lgbm": boot_vs_lgb,
            "seeds": seed_runs,
        }
        print(
            f"  [{scen:14s} {arch:8s}] 2seed raw_skill={models_out[arch]['raw_skill_mean_2seed']:+.5f} "
            f"(lgbm={models_out['lgbm']['raw_skill']:+.5f}, ridge={models_out['ridge']['raw_skill']:+.5f}) "
            f"dev={seed_runs[0]['telemetry']['device']} params={seed_runs[0]['telemetry']['params']} "
            f"vram={seed_runs[0]['telemetry']['peak_gpu_vram_mb']}MB",
            flush=True,
        )

    shutil.rmtree(d_dir, ignore_errors=True)
    shutil.rmtree(s_dir, ignore_errors=True)
    gc.collect()
    return {
        "scenario": scen,
        "seq_len": SEQ_LEN,
        "original_lockbox_rows": len(lb_ids),
        "matched_valid_window_lockbox_rows": len(lb_ids_m),
        "coverage_after_warmup_mask": round(len(lb_ids_m) / max(1, len(lb_ids)), 4),
        "models": models_out,
    }


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("/kaggle/working")
    work = Path(tempfile.mkdtemp(prefix="k5_work_"))
    gpu_info = {
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
        "bf16_assumed": False,
        "dtype_used": "float32",
    }
    print(f"K5 T12 Sequence Benchmark starting; GPU probe={gpu_info}", flush=True)

    scen_results = {}
    for scen in SCENARIOS:
        scen_results[scen] = run_one_scenario(scen, work)

    shutil.rmtree(work, ignore_errors=True)
    report = {
        "schema_version": "2.0",
        "status": "PASS",
        "created_utc": utc_now_iso(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "namespace": "SYNTHETIC_LAB",
        "experiment_id": "E12_SEQUENCE_MODELS",
        "gpu_probe": gpu_info,
        "environment": {"platform": platform.platform(), "python": sys.version.split()[0]},
        "scenarios": scen_results,
        "non_claim": "Evaluated strictly on genuine causal synthetic observation windows; never reshapes anonymized Kaggle features as timesteps.",
    }
    atomic_write_json(out_dir / "k5_t12_sequence_results.json", report)
    print(f"K5 COMPLETE in {report['elapsed_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
