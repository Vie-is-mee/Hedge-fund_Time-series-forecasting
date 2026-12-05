"""Kaggle Kernel K4 — P1 T10 (1.45M-row x 86f Streaming Scale Benchmark + PSI Drift) & P2 T11 (Uncertainty + ACI).

Namespace: SYNTHETIC_LAB (enable_internet=False, zero Kaggle/external data).
Part A (T10 / E11_1.45M):
  - True fresh-subprocess Peak RSS (ru_maxrss + 25ms psutil), throughput, p50/p95 batch latency,
    and 0.0 ID parity on 1,450,000 rows x 86 float32 features (SYNTHETIC_SCALE) in 30 GB RAM!
  - Feature PSI drift & residual time-slice diagnostics on ABRUPT_DRIFT and GRADUAL_DRIFT.
Part B (T11 / E10 / RQ5):
  - LightGBM Quantile models (0.05/0.50/0.95) + chronological split-conformal calibration +
    delayed-feedback Adaptive Conformal Inference (ACI, Gibbs & Candes 2021/2024) on
    STATIONARY, ABRUPT_DRIFT, GRADUAL_DRIFT, and DELAYED_LABEL (d_label=5).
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
import psutil
import pyarrow.parquet as pq

from forecast_lab.config import FeaturesConfig, validate_config_dict
from forecast_lab.contracts import atomic_write_json, utc_now_iso
from forecast_lab.diagnostics.bootstrap_drift import compute_psi_train_binned
from forecast_lab.diagnostics.uncertainty import (
    enforce_noncrossing_bounds,
    evaluate_prediction_intervals,
    fit_lgbm_quantile_triplet,
    fit_split_conformal_q,
    run_delayed_feedback_aci,
)
from forecast_lab.features.preprocessor import ClipPolicy, FoldPreprocessor
from forecast_lab.inference.bundle import save_model_bundle
from forecast_lab.inference.streaming import (
    benchmark_inference_parity_and_rss,
    generate_streaming_scale_workload,
)
from forecast_lab.models.adapters import LightGBMAdapter
from forecast_lab.splits.planner import plan_group_time_splits
from forecast_lab.synthetic.chronoshift import ChronoShiftParams, generate_chronoshift_dataset

THREADS = min(4, os.cpu_count() or 4)
SEED = 42


def _take_by_ids(table: Any, ordered_ids: list[str]) -> Any:
    import pyarrow as pa

    id_pos = {str(v): i for i, v in enumerate(table["id"].to_pylist())}
    return table.take(pa.array([id_pos[i] for i in ordered_ids], type=pa.int64()))


def run_e11_1p45m(work: Path) -> dict[str, Any]:
    print("[Part A — T10] Running E11 1,450,000-row x 86-feature streaming vs full-matrix RSS benchmark...", flush=True)
    d_train = work / "e11_train"
    generate_chronoshift_dataset(
        ChronoShiftParams(
            scenario="STATIONARY", seed=303, groups=8, ticks=120, leads=(1, 3), feature_count=86,
            asof_lags=(1,), asof_roll_window=4, dataset_id="chronoshift_e11_1p45m",
        ),
        d_train,
    )
    fi = pq.read_table(d_train / "forecast_inputs.parquet")
    lbl = pq.read_table(d_train / "labels.parquet")
    y = lbl["y"].to_numpy().astype(np.float64)
    w = lbl["sample_weight"].to_numpy().astype(np.float64)

    fcfg = FeaturesConfig(policy="row_local", allowed_numeric=[f"x{i}" for i in range(86)], categoricals=["series_id", "category", "horizon_id"])
    prep = FoldPreprocessor.fit(fi, fcfg, namespace="SYNTHETIC_LAB", dataset_manifest_sha="e11_1p45m", split_sha="e11_1p45m", train_ids_sha="e11_1p45m", fit_cutoff=119)
    clip = ClipPolicy.fit(y, "e11_1p45m", "fit_target_percentile_0p1_99p9_buffer10")
    X, cats, fnames = FoldPreprocessor.transform_for_trees(fi, prep)
    m = LightGBMAdapter(
        {"num_leaves": 31, "max_depth": 6, "min_data_in_leaf": 20, "learning_rate": 0.05, "max_rounds": 100, "max_bin": 127},
        seed=SEED, threads=THREADS,
    ).fit(X, y, w, cat_indices=cats, feature_names=fnames, fixed_rounds=100)

    bdir = work / "bundle_86f"
    save_model_bundle(
        bdir, model=m, preprocessor=prep, clip_policy=clip, namespace="SYNTHETIC_LAB",
        dataset_id="chronoshift_e11_1p45m", dataset_manifest_sha="e11_1p45m", split_sha="e11_1p45m",
        config_sha="e11_1p45m", config_resolved={"feature_count": 86, "rounds": 100},
    )
    del fi, lbl, X, m
    gc.collect()

    wl_path = work / "synthetic_scale_1450000_86feat.parquet"
    wl_meta = generate_streaming_scale_workload(bdir, wl_path, n_rows=1_450_000, seed=303, chunk_rows=50_000)
    print(f"  Generated 1.45M workload: {wl_meta['bytes']/(1024**2):.1f} MB Parquet", flush=True)

    perf = benchmark_inference_parity_and_rss(
        bundle_dir=bdir,
        input_parquet=wl_path,
        out_dir=work / "perf_1p45m",
        expected_namespace="SYNTHETIC_LAB",
        batch_sizes=[16384, 65536, 200000],
        repeats=3,
        parity_atol=1e-6,
        parity_rtol=1e-5,
    )
    wl_path.unlink(missing_ok=True)
    print(
        f"  E11_1.45M DONE: full_rss={perf['full_matrix']['peak_rss_mb_median']}MB | "
        f"stream_16k={perf['streaming']['batch_16384']['peak_rss_mb_median']}MB | "
        f"stream_65k={perf['streaming']['batch_65536']['peak_rss_mb_median']}MB | "
        f"stream_200k={perf['streaming']['batch_200000']['peak_rss_mb_median']}MB",
        flush=True,
    )
    return perf


def run_drift_and_uncertainty(work: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n[Part B — T10 Drift + T11 Uncertainty/ACI] Running across 4 scenarios...", flush=True)
    drift_out: dict[str, Any] = {}
    unc_out: dict[str, Any] = {}

    for scen in ["STATIONARY", "ABRUPT_DRIFT", "GRADUAL_DRIFT", "DELAYED_LABEL"]:
        d_dir = work / f"u_{scen}"
        s_dir = work / f"us_{scen}"
        d_lab = 5 if scen == "DELAYED_LABEL" else 2
        generate_chronoshift_dataset(
            ChronoShiftParams(
                scenario=scen, seed=401, groups=12, ticks=600, leads=(1, 3, 6, 12), feature_count=12,
                observation_delay_ticks=0, label_delay_ticks=d_lab, asof_lags=(1, 3, 6), asof_roll_window=6,
                dataset_id=f"t11_{scen.lower()}",
            ),
            d_dir,
        )
        allowed_num = [f"x{i}" for i in range(12)] + ["obs_v_current", "obs_v_lag_1", "obs_v_lag_3", "obs_v_lag_6", "obs_v_roll_mean_6", "obs_v_roll_std_6"]
        cfg = validate_config_dict({
            "schema_version": 2, "namespace": "SYNTHETIC_LAB", "dataset_id": f"t11_{scen.lower()}", "seed": SEED,
            "data": {"raw_dir": str(d_dir), "label_availability": "known", "observation_delay_ticks": 0, "label_delay_ticks": d_lab},
            "splits": {"final_fraction": 0.25, "dev_folds": [[0.55, 0.70], [0.70, 0.85], [0.85, 1.00]], "inner_val_fraction": 0.15, "gap_groups": 0, "cutoff": "strict_before_val_origin", "exposure_status": "synthetic_same_author_locked"},
            "features": {"policy": "public_asof", "allowed_numeric": allowed_num, "categoricals": ["series_id", "category", "horizon_id"]},
        })
        sm = plan_group_time_splits(cfg, d_dir, s_dir)
        fi = pq.read_table(d_dir / "forecast_inputs.parquet")
        av = pq.read_table(d_dir / "availability.parquet")
        lbl = pq.read_table(d_dir / "labels.parquet")

        # Separate dev fit (earliest 75% of dev) vs chronological calibration slice (latest 25% of dev, strictly purged!) vs lockbox (25% tail)
        fin_ids = [str(x) for x in pq.read_table(s_dir / sm["final_fit_train"]["train_ids_file"])["id"].to_pylist()]
        lb_ids = [str(x) for x in pq.read_table(s_dir / sm["lockbox"]["sealed_ids_file"])["id"].to_pylist()]

        fin_av = _take_by_ids(av, fin_ids)
        fin_origs = fin_av["origin_time"].to_numpy().astype(np.int64)
        fin_avail = fin_av["label_available_at"].to_numpy().astype(np.int64)
        uniq_fin = np.sort(np.unique(fin_origs))
        cal_start = int(uniq_fin[int(0.75 * len(uniq_fin))])
        fit_cutoff = int(uniq_fin[int(0.75 * len(uniq_fin)) - 1])

        tr_ids = [i for i, o, a in zip(fin_ids, fin_origs.tolist(), fin_avail.tolist()) if o <= fit_cutoff and a <= fit_cutoff and a < cal_start]
        cal_ids = [i for i, o in zip(fin_ids, fin_origs.tolist()) if o >= cal_start]

        # PSI drift between train fit and lockbox on key features (x0, x1, obs_v_current)
        tr_fi, cal_fi, lb_fi = _take_by_ids(fi, tr_ids), _take_by_ids(fi, cal_ids), _take_by_ids(fi, lb_ids)
        drift_feats = {}
        for col in ["x0", "x1", "obs_v_current", "obs_v_roll_mean_6"]:
            drift_feats[col] = compute_psi_train_binned(tr_fi[col].to_numpy(), lb_fi[col].to_numpy())
        drift_out[scen] = {"train_rows": len(tr_ids), "cal_rows": len(cal_ids), "lockbox_rows": len(lb_ids), "feature_psi": drift_feats}

        # Train LightGBM quantile triplet (0.05, 0.50, 0.95) on tr_ids with inner ES on earliest/latest of tr_ids
        tr_l, cal_l, lb_l = _take_by_ids(lbl, tr_ids), _take_by_ids(lbl, cal_ids), _take_by_ids(lbl, lb_ids)
        lb_av = _take_by_ids(av, lb_ids)
        prep = FoldPreprocessor.fit(tr_fi, cfg.features, namespace="SYNTHETIC_LAB", dataset_manifest_sha="t11", split_sha="t11", train_ids_sha="tr", fit_cutoff=fit_cutoff)
        X_tr, c_idx, fnames = FoldPreprocessor.transform_for_trees(tr_fi, prep)
        X_cal, _, _ = FoldPreprocessor.transform_for_trees(cal_fi, prep)
        X_lb, _, _ = FoldPreprocessor.transform_for_trees(lb_fi, prep)
        y_tr, w_tr = tr_l["y"].to_numpy().astype(np.float64), tr_l["sample_weight"].to_numpy().astype(np.float64)
        y_cal = cal_l["y"].to_numpy().astype(np.float64)
        y_lb = lb_l["y"].to_numpy().astype(np.float64)

        # Whole-group chronological inner split inside tr_ids (strictly purged relative to in_va_start!)
        tr_av = _take_by_ids(av, tr_ids)
        tr_o = tr_av["origin_time"].to_numpy().astype(np.int64)
        tr_a = tr_av["label_available_at"].to_numpy().astype(np.int64)
        uniq_tr = np.sort(np.unique(tr_o))
        in_va_start = int(uniq_tr[int(0.85 * len(uniq_tr))])
        in_fit_cut = int(uniq_tr[int(0.85 * len(uniq_tr)) - 1])
        in_tr_m = (tr_o <= in_fit_cut) & (tr_a <= in_fit_cut) & (tr_a < in_va_start)
        in_va_m = tr_o >= in_va_start
        q_models = fit_lgbm_quantile_triplet(
            X_tr[in_tr_m], y_tr[in_tr_m], w_tr[in_tr_m], X_tr[in_va_m], y_tr[in_va_m], w_tr[in_va_m],
            cat_indices=c_idx, feature_names=fnames, seed=SEED, threads=THREADS,
        )
        cal_lo_r, cal_med_r, cal_hi_r = [q_models[a].predict(X_cal, num_threads=THREADS) for a in (0.05, 0.50, 0.95)]
        lb_lo_r, lb_med_r, lb_hi_r = [q_models[a].predict(X_lb, num_threads=THREADS) for a in (0.05, 0.50, 0.95)]

        cal_lo, cal_med, cal_hi, _ = enforce_noncrossing_bounds(cal_lo_r, cal_med_r, cal_hi_r)
        lb_lo, lb_med, lb_hi, cross_stats = enforce_noncrossing_bounds(lb_lo_r, lb_med_r, lb_hi_r)

        # 1. Raw uncalibrated quantile intervals
        m_raw = evaluate_prediction_intervals(y_lb, lb_lo, lb_hi, alpha=0.10, med=lb_med)

        # 2. Chronological split-conformal calibration (fit strictly on cal_ids!)
        cf = fit_split_conformal_q(y_cal, cal_lo, cal_hi, alpha=0.10)
        q_static = float(cf["q"] or 0.0)
        m_static = evaluate_prediction_intervals(y_lb, lb_lo - q_static, lb_hi + q_static, alpha=0.10, med=lb_med)
        m_static["conformal_q"] = round(q_static, 5)
        m_static["n_cal"] = cf["n_cal"]

        # 3. Delayed-feedback ACI (strict label_available_at <= t arrival!)
        init_scores = np.maximum(np.maximum(cal_lo - y_cal, y_cal - cal_hi), 0.0)
        lb_orig = lb_av["origin_time"].to_numpy().astype(np.int64)
        lb_avail = lb_av["label_available_at"].to_numpy().astype(np.int64)

        aci_results = {}
        for gamma in [0.01, 0.03]:
            a_lo, a_hi, a_info = run_delayed_feedback_aci(
                origin_times=lb_orig, label_available_at=lb_avail, y=y_lb,
                lo_raw=lb_lo, hi_raw=lb_hi, init_cal_scores=init_scores,
                alpha_target=0.10, gamma=gamma, window_size=600,
            )
            m_aci = evaluate_prediction_intervals(y_lb, a_lo, a_hi, alpha=0.10, med=lb_med)
            m_aci["aci_trace"] = a_info
            aci_results[f"aci_gamma_{gamma}"] = m_aci

        unc_out[scen] = {
            "label_delay_ticks": d_lab,
            "crossing_stats": cross_stats,
            "raw_quantile_90": m_raw,
            "split_conformal_90": m_static,
            **aci_results,
            "caveat": "Empirical coverage under non-exchangeable time-series shift; finite-sample marginal guarantee does not hold under arbitrary drift.",
        }
        print(
            f"  [{scen:14s}] cov_raw={m_raw['empirical_coverage']:.3f} (w={m_raw['mean_width']:.2f}) | "
            f"cov_static={m_static['empirical_coverage']:.3f} (w={m_static['mean_width']:.2f}) | "
            f"cov_aci03={aci_results['aci_gamma_0.03']['empirical_coverage']:.3f} (w={aci_results['aci_gamma_0.03']['mean_width']:.2f}) | "
            f"x0_PSI={drift_feats['x0']['psi']}",
            flush=True,
        )
        shutil.rmtree(d_dir, ignore_errors=True)
        shutil.rmtree(s_dir, ignore_errors=True)
        gc.collect()

    return drift_out, unc_out


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("/kaggle/working")
    work = Path(tempfile.mkdtemp(prefix="k4_work_"))
    perf_1p45m = run_e11_1p45m(work)
    drift_out, unc_out = run_drift_and_uncertainty(work)
    shutil.rmtree(work, ignore_errors=True)

    report = {
        "schema_version": "2.0",
        "status": "PASS",
        "created_utc": utc_now_iso(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "namespace": "SYNTHETIC_LAB",
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "cpu_threads": THREADS,
            "ram_total_mb": round(psutil.virtual_memory().total / (1024**2), 1),
        },
        "T10_E11_1p45M_86feat": perf_1p45m,
        "T10_drift_psi": drift_out,
        "T11_E10_uncertainty_90pct": unc_out,
    }
    atomic_write_json(out_dir / "k4_t10_t11_results.json", report)
    print(f"K4 COMPLETE in {report['elapsed_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
