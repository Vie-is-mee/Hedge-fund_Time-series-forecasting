"""Kaggle Kernel K2 — P1 T08 Expanded ChronoShiftBench Ablations (E03-E07, E09 + Paired Bootstrap).

Namespace: SYNTHETIC_LAB (enable_internet=False, zero Kaggle/external data).
Evaluates 8 ChronoShiftBench scenario families x 3 seeds (24 controlled datasets) across:
- zero, mean, ridge
- lgbm_median (baseline), lgbm_native_missing (E03), lgbm_no_clip (E04), lgbm_no_meta (E05)
- lgbm_rolling_50, lgbm_rolling_75, lgbm_recency_hl25, lgbm_recency_hl50 (E06 / RQ3)
- lgbm_horizon_specialist (E07)
- catboost, xgboost (E09)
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

from forecast_lab.config import validate_config_dict
from forecast_lab.contracts import atomic_write_json, utc_now_iso
from forecast_lab.diagnostics.bootstrap_drift import paired_moving_block_bootstrap
from forecast_lab.evaluation.metrics import compute_competition_metrics, pool_disjoint_fold_metrics
from forecast_lab.features.preprocessor import ClipPolicy, FoldPreprocessor
from forecast_lab.models.adapters import LightGBMAdapter, WeightedMeanAdapter, WeightedRidgeAdapter, ZeroAdapter
from forecast_lab.models.p1_adapters import (
    CatBoostRegressorAdapter,
    HorizonSpecialistLGBM,
    XGBoostHistAdapter,
    compute_exponential_recency_weights,
    rolling_window_mask,
)
from forecast_lab.splits.planner import plan_group_time_splits
from forecast_lab.synthetic.chronoshift import ChronoShiftParams, generate_chronoshift_dataset

SCENARIOS = [
    "STATIONARY",
    "ABRUPT_DRIFT",
    "GRADUAL_DRIFT",
    "RECURRING",
    "LOW_SNR",
    "MISSING_OUTAGE",
    "COLD_START",
    "DELAYED_LABEL",
]
SEEDS = [301, 302, 303]
GROUPS = 12
TICKS = 480
LEADS = (1, 3, 6, 12)
FEAT_COUNT = 16
THREADS = min(4, os.cpu_count() or 4)
LGBM_PARAMS = {
    "num_leaves": 31,
    "max_depth": 5,
    "min_data_in_leaf": 40,
    "learning_rate": 0.05,
    "max_rounds": 250,
    "patience": 25,
    "max_bin": 63,
    "lambda_l1": 1.0,
    "lambda_l2": 1.0,
    "feature_fraction": 0.75,
    "bagging_fraction": 0.80,
    "bagging_freq": 5,
}


def _take_by_ids(table: Any, ordered_ids: list[str]) -> Any:
    import pyarrow as pa

    id_pos = {str(v): i for i, v in enumerate(table["id"].to_pylist())}
    return table.take(pa.array([id_pos[i] for i in ordered_ids], type=pa.int64()))


def _run_scenario_seed(scenario: str, data_seed: int, work_root: Path) -> dict[str, Any]:
    d_dir = work_root / f"{scenario}_{data_seed}"
    s_dir = work_root / f"split_{scenario}_{data_seed}"
    label_delay = 5 if scenario == "DELAYED_LABEL" else 2

    generate_chronoshift_dataset(
        ChronoShiftParams(
            scenario=scenario,
            seed=data_seed,
            groups=GROUPS,
            ticks=TICKS,
            leads=LEADS,
            feature_count=FEAT_COUNT,
            observation_delay_ticks=0,
            label_delay_ticks=label_delay,
            asof_lags=(1, 3, 6),
            asof_roll_window=6,
            dataset_id=f"t08_{scenario.lower()}_{data_seed}",
        ),
        d_dir,
    )
    allowed_num = [f"x{i}" for i in range(FEAT_COUNT)] + [
        "obs_v_current", "obs_v_lag_1", "obs_v_lag_3", "obs_v_lag_6", "obs_v_roll_mean_6", "obs_v_roll_std_6"
    ]
    base_cfg_dict = {
        "schema_version": 2,
        "namespace": "SYNTHETIC_LAB",
        "dataset_id": f"t08_{scenario.lower()}_{data_seed}",
        "seed": 42,
        "data": {"raw_dir": str(d_dir), "label_availability": "known", "observation_delay_ticks": 0, "label_delay_ticks": label_delay},
        "splits": {"final_fraction": 0.15, "dev_folds": [[0.55, 0.70], [0.70, 0.85], [0.85, 1.00]], "inner_val_fraction": 0.15, "gap_groups": 0, "cutoff": "strict_before_val_origin", "exposure_status": "synthetic_same_author_locked"},
        "features": {"policy": "public_asof", "allowed_numeric": allowed_num, "categoricals": ["series_id", "category", "horizon_id"], "imputation": "fold_median", "clip": "fit_target_percentile_0p1_99p9_buffer10"},
        "models": {"names": ["zero", "mean", "ridge", "lgbm"], "ridge": {"alpha": 1.0}, "lgbm": LGBM_PARAMS, "device": "cpu", "threads": THREADS},
    }
    cfg = validate_config_dict(base_cfg_dict)
    s_manifest = plan_group_time_splits(cfg, d_dir, s_dir)

    fi = pq.read_table(d_dir / "forecast_inputs.parquet")
    lbl = pq.read_table(d_dir / "labels.parquet")

    # Pre-load fold IDs + final fit + lockbox IDs
    folds = []
    for f in s_manifest["folds"]:
        folds.append({
            "id": f["id"],
            "fit_cutoff": int(f["fit_cutoff"]),
            "tr_ids": [str(x) for x in pq.read_table(s_dir / f["train_ids_file"])["id"].to_pylist()],
            "va_ids": [str(x) for x in pq.read_table(s_dir / f["val_ids_file"])["id"].to_pylist()],
            "in_tr_ids": [str(x) for x in pq.read_table(s_dir / f["inner_split"]["inner_train_ids_file"])["id"].to_pylist()],
            "in_va_ids": [str(x) for x in pq.read_table(s_dir / f["inner_split"]["inner_val_ids_file"])["id"].to_pylist()],
        })
    fin_tr_ids = [str(x) for x in pq.read_table(s_dir / s_manifest["final_fit_train"]["train_ids_file"])["id"].to_pylist()]
    lb_ids = [str(x) for x in pq.read_table(s_dir / s_manifest["lockbox"]["sealed_ids_file"])["id"].to_pylist()]
    fin_cutoff = int(s_manifest["final_fit_train"]["fit_cutoff"])

    # Helper to run a variant across dev folds (inner ES -> outer refit) and lockbox (fixed median iter)
    def eval_variant(vname: str) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
        imputation = "native_missing" if vname == "lgbm_native_missing" else "fold_median"
        clip_mode = "none" if vname == "lgbm_no_clip" else "fit_target_percentile_0p1_99p9_buffer10"
        cats = ["horizon_id"] if vname == "lgbm_no_meta" else ["series_id", "category", "horizon_id"]
        fcfg = validate_config_dict({**base_cfg_dict, "features": {**base_cfg_dict["features"], "imputation": imputation, "clip": clip_mode, "categoricals": cats}}).features

        fold_ms = []
        best_iters = []
        for f in folds:
            tr_fi = _take_by_ids(fi, f["tr_ids"])
            va_fi = _take_by_ids(fi, f["va_ids"])
            tr_lbl = _take_by_ids(lbl, f["tr_ids"])
            va_lbl = _take_by_ids(lbl, f["va_ids"])
            y_tr, w_tr = tr_lbl["y"].to_numpy().astype(np.float64), tr_lbl["sample_weight"].to_numpy().astype(np.float64)
            y_va, w_va = va_lbl["y"].to_numpy().astype(np.float64), va_lbl["sample_weight"].to_numpy().astype(np.float64)
            orig_tr = tr_fi["origin_time"].to_numpy().astype(np.int64)

            # Optional rolling window or recency weight (TRAINING ONLY — eval uses original w_va!)
            fit_mask = np.ones(len(y_tr), dtype=bool)
            w_fit = w_tr.copy()
            if vname == "lgbm_rolling_50":
                fit_mask = rolling_window_mask(orig_tr, 0.50)
            elif vname == "lgbm_rolling_75":
                fit_mask = rolling_window_mask(orig_tr, 0.75)
            elif vname == "lgbm_recency_hl25":
                w_fit = compute_exponential_recency_weights(orig_tr, w_tr, half_life_fraction=0.25)
            elif vname == "lgbm_recency_hl50":
                w_fit = compute_exponential_recency_weights(orig_tr, w_tr, half_life_fraction=0.50)

            import pyarrow as pa
            tr_fi_eff = tr_fi.filter(pa.array(fit_mask))
            y_fit, w_fit = y_tr[fit_mask], w_fit[fit_mask]

            prep = FoldPreprocessor.fit(tr_fi_eff, fcfg, namespace="SYNTHETIC_LAB", dataset_manifest_sha="t08", split_sha="t08", train_ids_sha=f["id"], fit_cutoff=f["fit_cutoff"])
            clip = ClipPolicy.fit(y_fit, f["id"], clip_mode)

            if vname == "zero":
                p_raw = np.zeros(len(y_va))
            elif vname == "mean":
                p_raw = WeightedMeanAdapter().fit(None, y_fit, w_fit).predict(np.empty((len(y_va), 0)))
            elif vname == "ridge":
                Xtr = FoldPreprocessor.transform_for_linear(tr_fi_eff, prep)
                Xva = FoldPreprocessor.transform_for_linear(va_fi, prep)
                p_raw = WeightedRidgeAdapter({"alpha": 1.0}, seed=42).fit(Xtr, y_fit, w_fit).predict(Xva)
            elif vname == "catboost":
                # Inner ES
                in_tr_fi, in_va_fi = _take_by_ids(fi, f["in_tr_ids"]), _take_by_ids(fi, f["in_va_ids"])
                in_tr_l, in_va_l = _take_by_ids(lbl, f["in_tr_ids"]), _take_by_ids(lbl, f["in_va_ids"])
                prep_in = FoldPreprocessor.fit(in_tr_fi, fcfg, namespace="SYNTHETIC_LAB", dataset_manifest_sha="t08", split_sha="t08", train_ids_sha="in", fit_cutoff=f["fit_cutoff"])
                X_in_tr, _, _ = FoldPreprocessor.transform_for_trees(in_tr_fi, prep_in)
                X_in_va, _, _ = FoldPreprocessor.transform_for_trees(in_va_fi, prep_in)
                n_num = len(fcfg.allowed_numeric)
                cb_in = CatBoostRegressorAdapter({"iterations": 250, "depth": 5, "patience": 25}, seed=42, threads=THREADS).fit(
                    X_in_tr[:, :n_num], [[str(v) for v in in_tr_fi[c].to_pylist()] for c in cats],
                    in_tr_l["y"].to_numpy().astype(np.float64), in_tr_l["sample_weight"].to_numpy().astype(np.float64),
                    inner_eval=(X_in_va[:, :n_num], [[str(v) for v in in_va_fi[c].to_pylist()] for c in cats],
                                in_va_l["y"].to_numpy().astype(np.float64), in_va_l["sample_weight"].to_numpy().astype(np.float64)),
                )
                bi = int(cb_in.best_iteration or 100)
                best_iters.append(bi)
                Xtr_t, _, _ = FoldPreprocessor.transform_for_trees(tr_fi_eff, prep)
                Xva_t, _, _ = FoldPreprocessor.transform_for_trees(va_fi, prep)
                cb = CatBoostRegressorAdapter({"iterations": bi, "depth": 5}, seed=42, threads=THREADS).fit(
                    Xtr_t[:, :n_num], [[str(v) for v in tr_fi_eff[c].to_pylist()] for c in cats], y_fit, w_fit, fixed_rounds=bi
                )
                p_raw = cb.predict(Xva_t[:, :n_num], [[str(v) for v in va_fi[c].to_pylist()] for c in cats])
            elif vname == "xgboost":
                in_tr_fi, in_va_fi = _take_by_ids(fi, f["in_tr_ids"]), _take_by_ids(fi, f["in_va_ids"])
                in_tr_l, in_va_l = _take_by_ids(lbl, f["in_tr_ids"]), _take_by_ids(lbl, f["in_va_ids"])
                prep_in = FoldPreprocessor.fit(in_tr_fi, fcfg, namespace="SYNTHETIC_LAB", dataset_manifest_sha="t08", split_sha="t08", train_ids_sha="in", fit_cutoff=f["fit_cutoff"])
                X_in_tr, _, _ = FoldPreprocessor.transform_for_trees(in_tr_fi, prep_in)
                X_in_va, _, _ = FoldPreprocessor.transform_for_trees(in_va_fi, prep_in)
                xg_in = XGBoostHistAdapter({"max_rounds": 250, "max_depth": 5, "patience": 25}, seed=42, threads=THREADS).fit(
                    X_in_tr, in_tr_l["y"].to_numpy().astype(np.float64), in_tr_l["sample_weight"].to_numpy().astype(np.float64),
                    inner_eval=(X_in_va, in_va_l["y"].to_numpy().astype(np.float64), in_va_l["sample_weight"].to_numpy().astype(np.float64)),
                )
                bi = int(xg_in.best_iteration or 100)
                best_iters.append(bi)
                Xtr_t, _, _ = FoldPreprocessor.transform_for_trees(tr_fi_eff, prep)
                Xva_t, _, _ = FoldPreprocessor.transform_for_trees(va_fi, prep)
                xg = XGBoostHistAdapter({"max_rounds": bi, "max_depth": 5}, seed=42, threads=THREADS).fit(Xtr_t, y_fit, w_fit, fixed_rounds=bi)
                p_raw = xg.predict(Xva_t)
            else:
                # LightGBM family: inner ES -> fixed refit on outer train
                in_tr_fi, in_va_fi = _take_by_ids(fi, f["in_tr_ids"]), _take_by_ids(fi, f["in_va_ids"])
                in_tr_l, in_va_l = _take_by_ids(lbl, f["in_tr_ids"]), _take_by_ids(lbl, f["in_va_ids"])
                prep_in = FoldPreprocessor.fit(in_tr_fi, fcfg, namespace="SYNTHETIC_LAB", dataset_manifest_sha="t08", split_sha="t08", train_ids_sha="in", fit_cutoff=f["fit_cutoff"])
                X_in_tr, c_in, fn_in = FoldPreprocessor.transform_for_trees(in_tr_fi, prep_in)
                X_in_va, _, _ = FoldPreprocessor.transform_for_trees(in_va_fi, prep_in)
                y_in_tr, w_in_tr = in_tr_l["y"].to_numpy().astype(np.float64), in_tr_l["sample_weight"].to_numpy().astype(np.float64)
                y_in_va, w_in_va = in_va_l["y"].to_numpy().astype(np.float64), in_va_l["sample_weight"].to_numpy().astype(np.float64)
                m_in = LightGBMAdapter(LGBM_PARAMS, seed=42, threads=THREADS).fit(
                    X_in_tr, y_in_tr, w_in_tr, inner_eval=(X_in_va, y_in_va, w_in_va), cat_indices=c_in, feature_names=fn_in
                )
                bi = int(m_in.best_iteration or 100)
                best_iters.append(bi)

                Xtr_t, c_idx, fnames = FoldPreprocessor.transform_for_trees(tr_fi_eff, prep)
                Xva_t, _, _ = FoldPreprocessor.transform_for_trees(va_fi, prep)
                if vname == "lgbm_horizon_specialist":
                    hs = HorizonSpecialistLGBM(LGBM_PARAMS, min_train_rows=100, seed=42, threads=THREADS).fit(
                        Xtr_t, y_fit, w_fit, [str(x) for x in tr_fi_eff["horizon_id"].to_pylist()],
                        cat_indices=c_idx, feature_names=fnames, pooled_fixed_rounds=bi,
                    )
                    p_raw = hs.predict(Xva_t, [str(x) for x in va_fi["horizon_id"].to_pylist()])
                else:
                    m_out = LightGBMAdapter(LGBM_PARAMS, seed=42, threads=THREADS).fit(
                        Xtr_t, y_fit, w_fit, cat_indices=c_idx, feature_names=fnames, fixed_rounds=bi
                    )
                    p_raw = m_out.predict(Xva_t)

            p_fin, _ = ClipPolicy.apply(p_raw, clip)
            fold_ms.append(compute_competition_metrics(y_va, p_fin, w_va))

        dev_pooled = pool_disjoint_fold_metrics(fold_ms)
        med_bi = int(np.median(best_iters)) if best_iters else None

        # Fit ONCE on final_fit_train and evaluate ONCE on lockbox
        import pyarrow as pa
        ftr_fi = _take_by_ids(fi, fin_tr_ids)
        lb_fi = _take_by_ids(fi, lb_ids)
        ftr_l = _take_by_ids(lbl, fin_tr_ids)
        lb_l = _take_by_ids(lbl, lb_ids)
        y_ft, w_ft = ftr_l["y"].to_numpy().astype(np.float64), ftr_l["sample_weight"].to_numpy().astype(np.float64)
        y_lb, w_lb = lb_l["y"].to_numpy().astype(np.float64), lb_l["sample_weight"].to_numpy().astype(np.float64)
        orig_ft = ftr_fi["origin_time"].to_numpy().astype(np.int64)

        fit_mask = np.ones(len(y_ft), dtype=bool)
        w_fit = w_ft.copy()
        if vname == "lgbm_rolling_50":
            fit_mask = rolling_window_mask(orig_ft, 0.50)
        elif vname == "lgbm_rolling_75":
            fit_mask = rolling_window_mask(orig_ft, 0.75)
        elif vname == "lgbm_recency_hl25":
            w_fit = compute_exponential_recency_weights(orig_ft, w_ft, half_life_fraction=0.25)
        elif vname == "lgbm_recency_hl50":
            w_fit = compute_exponential_recency_weights(orig_ft, w_ft, half_life_fraction=0.50)

        ftr_eff = ftr_fi.filter(pa.array(fit_mask))
        y_fit, w_fit = y_ft[fit_mask], w_fit[fit_mask]
        prep_f = FoldPreprocessor.fit(ftr_eff, fcfg, namespace="SYNTHETIC_LAB", dataset_manifest_sha="t08", split_sha="t08", train_ids_sha="fin", fit_cutoff=fin_cutoff)
        clip_f = ClipPolicy.fit(y_fit, "fin", clip_mode)

        if vname == "zero":
            plb_raw = np.zeros(len(y_lb))
        elif vname == "mean":
            plb_raw = WeightedMeanAdapter().fit(None, y_fit, w_fit).predict(np.empty((len(y_lb), 0)))
        elif vname == "ridge":
            plb_raw = WeightedRidgeAdapter({"alpha": 1.0}, seed=42).fit(FoldPreprocessor.transform_for_linear(ftr_eff, prep_f), y_fit, w_fit).predict(FoldPreprocessor.transform_for_linear(lb_fi, prep_f))
        elif vname == "catboost":
            Xft_t, _, _ = FoldPreprocessor.transform_for_trees(ftr_eff, prep_f)
            Xlb_t, _, _ = FoldPreprocessor.transform_for_trees(lb_fi, prep_f)
            n_num = len(fcfg.allowed_numeric)
            cb = CatBoostRegressorAdapter({"iterations": med_bi, "depth": 5}, seed=42, threads=THREADS).fit(
                Xft_t[:, :n_num], [[str(v) for v in ftr_eff[c].to_pylist()] for c in cats], y_fit, w_fit, fixed_rounds=med_bi
            )
            plb_raw = cb.predict(Xlb_t[:, :n_num], [[str(v) for v in lb_fi[c].to_pylist()] for c in cats])
        elif vname == "xgboost":
            Xft_t, _, _ = FoldPreprocessor.transform_for_trees(ftr_eff, prep_f)
            Xlb_t, _, _ = FoldPreprocessor.transform_for_trees(lb_fi, prep_f)
            xg = XGBoostHistAdapter({"max_rounds": med_bi, "max_depth": 5}, seed=42, threads=THREADS).fit(Xft_t, y_fit, w_fit, fixed_rounds=med_bi)
            plb_raw = xg.predict(Xlb_t)
        elif vname == "lgbm_horizon_specialist":
            Xft_t, c_idx, fnames = FoldPreprocessor.transform_for_trees(ftr_eff, prep_f)
            Xlb_t, _, _ = FoldPreprocessor.transform_for_trees(lb_fi, prep_f)
            hs = HorizonSpecialistLGBM(LGBM_PARAMS, min_train_rows=100, seed=42, threads=THREADS).fit(
                Xft_t, y_fit, w_fit, [str(x) for x in ftr_eff["horizon_id"].to_pylist()], cat_indices=c_idx, feature_names=fnames, pooled_fixed_rounds=med_bi
            )
            plb_raw = hs.predict(Xlb_t, [str(x) for x in lb_fi["horizon_id"].to_pylist()])
        else:
            Xft_t, c_idx, fnames = FoldPreprocessor.transform_for_trees(ftr_eff, prep_f)
            Xlb_t, _, _ = FoldPreprocessor.transform_for_trees(lb_fi, prep_f)
            m_f = LightGBMAdapter(LGBM_PARAMS, seed=42, threads=THREADS).fit(Xft_t, y_fit, w_fit, cat_indices=c_idx, feature_names=fnames, fixed_rounds=med_bi)
            plb_raw = m_f.predict(Xlb_t)

        plb_fin, _ = ClipPolicy.apply(plb_raw, clip_f)
        lb_m = compute_competition_metrics(y_lb, plb_fin, w_lb)
        lb_m["median_best_iteration"] = med_bi
        return dev_pooled["pooled"], lb_m, plb_fin

    variants = [
        "zero", "mean", "ridge",
        "lgbm_median", "lgbm_native_missing", "lgbm_no_clip", "lgbm_no_meta",
        "lgbm_rolling_50", "lgbm_rolling_75", "lgbm_recency_hl25", "lgbm_recency_hl50",
        "lgbm_horizon_specialist", "catboost", "xgboost",
    ]
    dev_res, lb_res, lb_preds = {}, {}, {}
    for vn in variants:
        dm, lm, pr = eval_variant(vn)
        dev_res[vn] = dm
        lb_res[vn] = lm
        lb_preds[vn] = pr

    # Paired moving-block bootstrap on lockbox (origin_time groups) vs lgbm_median
    lb_fi = _take_by_ids(fi, lb_ids)
    lb_l = _take_by_ids(lbl, lb_ids)
    orig_lb = lb_fi["origin_time"].to_numpy().astype(np.int64)
    y_lb = lb_l["y"].to_numpy().astype(np.float64)
    w_lb = lb_l["sample_weight"].to_numpy().astype(np.float64)
    bootstraps = {}
    for comp in ["ridge", "lgbm_native_missing", "lgbm_rolling_50", "lgbm_recency_hl25", "lgbm_horizon_specialist", "catboost", "xgboost"]:
        bootstraps[f"{comp}_vs_lgbm_median"] = paired_moving_block_bootstrap(
            orig_lb, y_lb, lb_preds["lgbm_median"], lb_preds[comp], w_lb, block_length=20, n_replicates=1000, seed=2026
        )

    shutil.rmtree(d_dir, ignore_errors=True)
    shutil.rmtree(s_dir, ignore_errors=True)
    gc.collect()
    return {"scenario": scenario, "seed": data_seed, "lockbox_rows": len(lb_ids), "dev": dev_res, "lockbox": lb_res, "paired_bootstrap": bootstraps}


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("/kaggle/working")
    work_root = Path(tempfile.mkdtemp(prefix="t08_work_"))
    per_run = []
    by_scenario_agg: dict[str, Any] = {}

    for scen in SCENARIOS:
        scen_runs = []
        for s in SEEDS:
            ts = time.perf_counter()
            r = _run_scenario_seed(scen, s, work_root)
            scen_runs.append(r)
            per_run.append(r)
            print(
                f"[{scen} seed={s}] ({time.perf_counter()-ts:.1f}s) "
                f"lgbm={r['lockbox']['lgbm_median']['raw_skill']:+.4f} "
                f"roll50={r['lockbox']['lgbm_rolling_50']['raw_skill']:+.4f} "
                f"rec25={r['lockbox']['lgbm_recency_hl25']['raw_skill']:+.4f} "
                f"cb={r['lockbox']['catboost']['raw_skill']:+.4f} "
                f"xgb={r['lockbox']['xgboost']['raw_skill']:+.4f}",
                flush=True,
            )
        # Aggregate mean/std across 3 seeds per scenario
        variants = list(scen_runs[0]["lockbox"].keys())
        agg = {}
        for v in variants:
            dev_vals = [x["dev"][v]["raw_skill"] for x in scen_runs if x["dev"][v]["raw_skill"] is not None]
            lb_vals = [x["lockbox"][v]["raw_skill"] for x in scen_runs if x["lockbox"][v]["raw_skill"] is not None]
            rmse_vals = [x["lockbox"][v]["weighted_rmse"] for x in scen_runs if x["lockbox"][v]["weighted_rmse"] is not None]
            agg[v] = {
                "dev_raw_skill_mean": round(float(np.mean(dev_vals)), 5),
                "dev_raw_skill_std": round(float(np.std(dev_vals)), 5),
                "lockbox_raw_skill_mean": round(float(np.mean(lb_vals)), 5),
                "lockbox_raw_skill_std": round(float(np.std(lb_vals)), 5),
                "lockbox_rmse_mean": round(float(np.mean(rmse_vals)), 5),
            }
        by_scenario_agg[scen] = agg

    shutil.rmtree(work_root, ignore_errors=True)
    report = {
        "schema_version": "2.0",
        "status": "PASS",
        "created_utc": utc_now_iso(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "namespace": "SYNTHETIC_LAB",
        "experiment_ids": ["E03", "E04", "E05", "E06", "E07", "E09"],
        "scenarios": SCENARIOS,
        "seeds": SEEDS,
        "groups": GROUPS,
        "ticks": TICKS,
        "leads": list(LEADS),
        "environment": {"platform": platform.platform(), "python": sys.version.split()[0], "threads": THREADS},
        "summary_by_scenario_3seed_mean_std": by_scenario_agg,
        "per_run_details": per_run,
    }
    atomic_write_json(out_dir / "k2_t08_ablations_results.json", report)
    print(f"K2 COMPLETE in {report['elapsed_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
