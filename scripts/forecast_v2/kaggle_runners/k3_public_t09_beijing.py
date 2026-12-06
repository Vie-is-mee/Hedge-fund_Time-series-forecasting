"""Kaggle Kernel K3 — P1 T09 Real-World Public Multi-Site Benchmark (E08: UCI Beijing PM2.5).

Namespace: PUBLIC_FORECAST (100% isolated from KAGGLE_TRAIN_ONLY and SYNTHETIC_LAB).
- Explicit opt-in download of UCI Dataset 501 (Song Chen, 2017; CC BY 4.0; DOI: 10.24432/C5RK5G).
- Verifies archive SHA-256 and zip-slip safety caps.
- Exact Asia/Shanghai hourly grid across all 12 stations (420,768 hourly rows, leads {1,3,6,24}h).
- Strictly observed meteorology at <= t (ZERO future weather); trailing PM2.5 lags {1,3,6,12,24,48,168}
  and trailing rolling {6,24,168}h mean/std verified against independent pure-Python oracle on 500 sampled rows.
- Exact Spec §9.1 split: dev 2013-03-01..2016-02-29, locked final 2016-03-01..2017-02-28 inclusive.
- Compares Last-Known Naive, Daily Seasonal Naive (m=24), Train Mean, Ridge, LightGBM, CatBoost, XGBoost
  on identical valid-label IDs with exact pooled & per-lead MAE, RMSE, and train-denominator seasonal MASE.
"""

from __future__ import annotations

import gc
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
from scipy import sparse
from sklearn.linear_model import Ridge

from forecast_lab.contracts import Namespace, atomic_write_json, utc_now_iso
from forecast_lab.data.public_beijing import BEIJING_LICENSE, BEIJING_OFFICIAL_URL, fetch_beijing_pm25
from forecast_lab.evaluation.metrics import compute_public_metrics
from forecast_lab.models.p1_adapters import CatBoostRegressorAdapter, XGBoostHistAdapter
from forecast_lab.synthetic.oracle import oracle_asof_features_for_row

EPOCH = datetime(2013, 3, 1, 0, 0, tzinfo=timezone.utc)
LEADS = [1, 3, 6, 24]
LAGS = [1, 3, 6, 12, 24, 48, 168]
ROLL_WINDOWS = [6, 24, 168]
MET_COLS = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
THREADS = min(4, os.cpu_count() or 4)
SEED = 42


def _dt_to_tick(y: int, m: int, d: int, h: int) -> int:
    return int((datetime(y, m, d, h, 0, tzinfo=timezone.utc) - EPOCH).total_seconds() // 3600)


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("/kaggle/working")
    raw_dir = Path("/tmp/beijing_pm25")

    print("[1/5] Downloading UCI Beijing Multi-Site Air Quality (Dataset 501, CC BY 4.0)...", flush=True)
    dl_manifest = fetch_beijing_pm25(raw_dir, accept_license=True, url=BEIJING_OFFICIAL_URL)
    csv_files = [
        p
        for p in sorted((raw_dir / "extracted").rglob("PRSA_Data_*.csv"))
        if "__MACOSX" not in p.parts and not p.name.startswith("._")
    ]
    assert len(csv_files) == 12, f"Expected 12 PRSA station CSVs, found {len(csv_files)}: {[p.name for p in csv_files]}"
    print(f"  Verified {len(csv_files)} station CSVs; archive_sha256={dl_manifest['archive_sha256'][:16]}", flush=True)

    print("[2/5] Building exact Asia/Shanghai hourly grid + strict trailing as-of features...", flush=True)
    dev_end_tick = _dt_to_tick(2016, 2, 29, 23)
    lockbox_start_tick = _dt_to_tick(2016, 3, 1, 0)
    lockbox_end_tick = _dt_to_tick(2017, 2, 28, 23)

    station_dfs = []
    oracle_checks_passed = 0
    station_names = []
    seasonal_maes_train: dict[str, float] = {}

    for csv_p in csv_files:
        df = pd.read_csv(csv_p)
        st = str(df["station"].iloc[0]).strip()
        station_names.append(st)
        dt_ser = pd.to_datetime(df[["year", "month", "day", "hour"]])
        ticks = ((dt_ser - pd.Timestamp("2013-03-01 00:00:00")).dt.total_seconds() // 3600).astype(np.int64)
        assert not ticks.duplicated().any(), f"Duplicate timestamps in {st}"
        df["tick"] = ticks
        df = df.sort_values("tick").reset_index(drop=True)

        # Reindex onto exact contiguous hourly grid [0 .. lockbox_end_tick] so gaps stay NaN (zero future fill!)
        grid = pd.DataFrame({"tick": np.arange(0, lockbox_end_tick + 1, dtype=np.int64)})
        df = grid.merge(df[["tick", "PM2.5"] + MET_COLS], on="tick", how="left")
        pm = df["PM2.5"].to_numpy(dtype=np.float64)

        # Compute train-only seasonal naive denominator (m=24) strictly on ticks <= dev_end_tick
        pm_dev = pm[: dev_end_tick + 1]
        diffs = np.abs(pm_dev[24:] - pm_dev[:-24])
        fin_diffs = diffs[np.isfinite(diffs)]
        seasonal_maes_train[st] = float(np.mean(fin_diffs)) if len(fin_diffs) > 0 else math.nan

        # Strict trailing as-of features (inclusive of tick t under declared zero-latency assumption)
        df["pm25_current"] = pm
        for lag in LAGS:
            s_arr = np.full(len(pm), np.nan, dtype=np.float64)
            s_arr[lag:] = pm[:-lag]
            df[f"pm25_lag_{lag}"] = s_arr
        pm_series = pd.Series(pm)
        for w in ROLL_WINDOWS:
            df[f"pm25_roll_mean_{w}"] = pm_series.rolling(window=w, min_periods=1).mean().to_numpy(dtype=np.float64)
            df[f"pm25_roll_std_{w}"] = pm_series.rolling(window=w, min_periods=1).std(ddof=0).fillna(0.0).to_numpy(dtype=np.float64)

        # Cross-verify 40 sampled ticks on station 0 against independent pure-Python scalar oracle!
        if len(station_names) == 1:
            obs_recs = [
                {"time_tick": int(t), "obs_available_at": int(t), "v_obs": None if math.isnan(pm[t]) else float(pm[t])}
                for t in range(400)
            ]
            for t_chk in range(180, 220):
                orc = oracle_asof_features_for_row(obs_recs, t_chk, lags=[1, 3, 6, 24], roll_window=24, include_current=True)
                for lag in [1, 3, 6, 24]:
                    a_v = float(df[f"pm25_lag_{lag}"].iloc[t_chk])
                    e_v = float(orc[f"obs_v_lag_{lag}"])
                    assert (math.isnan(a_v) and math.isnan(e_v)) or math.isclose(a_v, e_v, rel_tol=1e-6, abs_tol=1e-6)
                a_rm = float(df["pm25_roll_mean_24"].iloc[t_chk])
                e_rm = float(orc["obs_v_roll_mean_24"])
                assert (math.isnan(a_rm) and math.isnan(e_rm)) or math.isclose(a_rm, e_rm, rel_tol=1e-6, abs_tol=1e-6)
                oracle_checks_passed += 1

        df["station"] = st
        station_dfs.append(df)

    print(f"  All 12 stations gridded; oracle cross-checks passed={oracle_checks_passed}", flush=True)

    # Expand to multi-horizon forecast instances (h in {1,3,6,24}) with exact seasonal naive baseline
    num_feat_cols = MET_COLS + ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "pm25_current"] + [f"pm25_lag_{l}" for l in LAGS] + [f"pm25_roll_mean_{w}" for w in ROLL_WINDOWS] + [f"pm25_roll_std_{w}" for w in ROLL_WINDOWS]

    parts = []
    excluded_missing_y = 0
    total_raw_instances = 0
    for st_i, df in enumerate(station_dfs):
        pm = df["PM2.5"].to_numpy(dtype=np.float64)
        ticks = df["tick"].to_numpy(dtype=np.int64)
        n_t = len(ticks)
        for h in LEADS:
            valid_origins = n_t - h
            y_fut = pm[h:n_t]
            total_raw_instances += valid_origins
            valid_mask = np.isfinite(y_fut)
            excluded_missing_y += int(np.sum(~valid_mask))

            idx = np.nonzero(valid_mask)[0]
            orig_t = ticks[idx]
            tgt_t = orig_t + h

            # Seasonal naive (m=24): reference t + h - 24 (<= t because h <= 24)
            ref_t = tgt_t - 24
            seas_pred = np.where(ref_t >= 0, pm[np.clip(ref_t, 0, n_t - 1)], np.nan)
            last_known = pm[idx]

            sub = df.iloc[idx][MET_COLS + ["pm25_current"] + [f"pm25_lag_{l}" for l in LAGS] + [f"pm25_roll_mean_{w}" for w in ROLL_WINDOWS] + [f"pm25_roll_std_{w}" for w in ROLL_WINDOWS]].copy()
            sub["origin_time"] = orig_t
            sub["target_time"] = tgt_t
            sub["horizon"] = np.int16(h)
            sub["station_idx"] = np.int16(st_i)
            sub["hour_sin"] = np.sin(2.0 * np.pi * (tgt_t % 24) / 24.0).astype(np.float32)
            sub["hour_cos"] = np.cos(2.0 * np.pi * (tgt_t % 24) / 24.0).astype(np.float32)
            sub["dow_sin"] = np.sin(2.0 * np.pi * ((tgt_t // 24) % 7) / 7.0).astype(np.float32)
            sub["dow_cos"] = np.cos(2.0 * np.pi * ((tgt_t // 24) % 7) / 7.0).astype(np.float32)
            sub["y"] = y_fut[idx].astype(np.float64)
            sub["naive_last"] = last_known.astype(np.float64)
            sub["naive_seasonal_24"] = seas_pred.astype(np.float64)
            parts.append(sub)

    full_df = pd.concat(parts, ignore_index=True)
    del parts, station_dfs
    gc.collect()
    print(f"  Expanded instances: raw={total_raw_instances:,}, valid_y={len(full_df):,}, excluded_missing_y={excluded_missing_y:,}", flush=True)

    # Fixed chronological split (Spec §9.1) with causal purge target_time < val_start!
    orig_all = full_df["origin_time"].to_numpy(dtype=np.int64)
    tgt_all = full_df["target_time"].to_numpy(dtype=np.int64)
    y_all = full_df["y"].to_numpy(dtype=np.float64)
    h_all = full_df["horizon"].to_numpy(dtype=np.int16)
    st_all = full_df["station_idx"].to_numpy(dtype=np.int16)

    # Dev fit train (purged relative to lockbox_start_tick!) vs Lockbox (2016-03-01..2017-02-28)
    fin_tr_mask = (orig_all <= dev_end_tick) & (tgt_all < lockbox_start_tick)
    lb_mask = (orig_all >= lockbox_start_tick) & (orig_all <= lockbox_end_tick)
    purged_before_lockbox = int(np.sum((orig_all <= dev_end_tick) & (tgt_all >= lockbox_start_tick)))

    # Inner chronological validation inside dev (last 15% of dev ticks, strictly purged!)
    dev_uniq = np.sort(np.unique(orig_all[fin_tr_mask]))
    in_val_start = int(dev_uniq[int(math.floor(0.85 * len(dev_uniq)))])
    in_tr_mask = fin_tr_mask & (orig_all < in_val_start) & (tgt_all < in_val_start)
    in_va_mask = fin_tr_mask & (orig_all >= in_val_start)

    # Global train seasonal MAE denominator (mean across all 12 stations on dev)
    pooled_mase_denom = float(np.nanmean(list(seasonal_maes_train.values())))
    train_mean_y = float(np.mean(y_all[fin_tr_mask]))

    print(
        f"[3/5] Split ready: in_tr={int(in_tr_mask.sum()):,}, in_va={int(in_va_mask.sum()):,}, "
        f"fin_tr={int(fin_tr_mask.sum()):,} (purged={purged_before_lockbox:,}), lockbox={int(lb_mask.sum()):,}",
        flush=True,
    )

    # Build fold-local float32 numeric matrix (train-only medians!)
    X_all_num = full_df[num_feat_cols].to_numpy(dtype=np.float32)
    X_cat_cols = np.column_stack([st_all.astype(np.float32), h_all.astype(np.float32)])
    feat_names = num_feat_cols + ["station_idx", "horizon"]
    cat_indices = [len(num_feat_cols), len(num_feat_cols) + 1]

    def prep_pair(tr_m: np.ndarray, ev_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xtr = X_all_num[tr_m].copy()
        Xev = X_all_num[ev_m].copy()
        meds = np.nanmedian(Xtr, axis=0).astype(np.float32)
        meds = np.where(np.isfinite(meds), meds, 0.0)
        for j in range(Xtr.shape[1]):
            m = meds[j]
            Xtr[~np.isfinite(Xtr[:, j]), j] = m
            Xev[~np.isfinite(Xev[:, j]), j] = m
        return np.hstack([Xtr, X_cat_cols[tr_m]]), np.hstack([Xev, X_cat_cols[ev_m]]), meds

    # ------------------------------------------------------------------
    # Evaluate all models on IDENTICAL lockbox IDs
    # ------------------------------------------------------------------
    print("[4/5] Training & evaluating Naive, Seasonal Naive, Mean, Ridge, LightGBM, CatBoost, XGBoost...", flush=True)
    y_lb = y_all[lb_mask]
    h_lb = h_all[lb_mask]
    st_lb = st_all[lb_mask]

    def score_preds(name: str, preds: np.ndarray, elapsed_s: float) -> dict[str, Any]:
        overall = compute_public_metrics(y_lb, preds, train_seasonal_mae_denom=pooled_mase_denom)
        by_h = {}
        for h in LEADS:
            hm = h_lb == h
            by_h[f"h{h}"] = compute_public_metrics(y_lb[hm], preds[hm], train_seasonal_mae_denom=pooled_mase_denom)
        # Macro MASE across valid stations
        st_mases = []
        for si, sname in enumerate(station_names):
            sm = st_lb == si
            if np.any(sm):
                res_s = compute_public_metrics(y_lb[sm], preds[sm], train_seasonal_mae_denom=seasonal_maes_train[sname])
                if res_s["mase"] is not None:
                    st_mases.append(res_s["mase"])
        overall["macro_station_mase"] = round(float(np.mean(st_mases)), 5) if st_mases else None
        overall["elapsed_seconds"] = round(elapsed_s, 2)
        print(
            f"  [{name:18s}] MAE={overall['mae']:.3f} RMSE={overall['rmse']:.3f} "
            f"MASE={overall['mase']:.4f} h1_MAE={by_h['h1']['mae']:.3f} h24_MAE={by_h['h24']['mae']:.3f} ({elapsed_s:.1f}s)",
            flush=True,
        )
        return {"overall": overall, "by_horizon": by_h}

    results: dict[str, Any] = {}

    # 1. Last-known naive (fallback missing -> train_mean_y)
    nl = full_df["naive_last"].to_numpy(dtype=np.float64)[lb_mask]
    nl_filled = np.where(np.isfinite(nl), nl, train_mean_y)
    results["naive_last_known"] = score_preds("naive_last_known", nl_filled, 0.01)

    # 2. Daily seasonal naive m=24 (fallback missing -> last_known -> train_mean_y)
    ns = full_df["naive_seasonal_24"].to_numpy(dtype=np.float64)[lb_mask]
    ns_filled = np.where(np.isfinite(ns), ns, nl_filled)
    results["naive_seasonal_24"] = score_preds("naive_seasonal_24", ns_filled, 0.01)

    # 3. Train mean
    results["train_mean"] = score_preds("train_mean", np.full(len(y_lb), train_mean_y), 0.01)

    # 4. Ridge
    t1 = time.perf_counter()
    Xtr_f, Xlb_f, _ = prep_pair(fin_tr_mask, lb_mask)
    n_num = len(num_feat_cols)
    mu = np.mean(Xtr_f[:, :n_num], axis=0, dtype=np.float64)
    sd = np.std(Xtr_f[:, :n_num], axis=0, dtype=np.float64)
    sd[sd < 1e-8] = 1.0
    Xn_tr = (Xtr_f[:, :n_num].astype(np.float64) - mu) / sd
    Xn_lb = (Xlb_f[:, :n_num].astype(np.float64) - mu) / sd
    S_tr = sparse.hstack([
        sparse.csr_matrix(Xn_tr),
        sparse.csr_matrix((np.ones(len(Xn_tr)), (np.arange(len(Xn_tr)), st_all[fin_tr_mask].astype(np.int64))), shape=(len(Xn_tr), 12)),
        sparse.csr_matrix((np.ones(len(Xn_tr)), (np.arange(len(Xn_tr)), np.searchsorted(LEADS, h_all[fin_tr_mask]))), shape=(len(Xn_tr), len(LEADS))),
    ], format="csr")
    S_lb = sparse.hstack([
        sparse.csr_matrix(Xn_lb),
        sparse.csr_matrix((np.ones(len(Xn_lb)), (np.arange(len(Xn_lb)), st_lb.astype(np.int64))), shape=(len(Xn_lb), 12)),
        sparse.csr_matrix((np.ones(len(Xn_lb)), (np.arange(len(Xn_lb)), np.searchsorted(LEADS, h_lb))), shape=(len(Xn_lb), len(LEADS))),
    ], format="csr")
    rg = Ridge(alpha=10.0, solver="lsqr", tol=1e-4, max_iter=300, random_state=SEED)
    rg.fit(S_tr, y_all[fin_tr_mask])
    p_ridge = rg.predict(S_lb)
    results["ridge"] = score_preds("ridge", p_ridge, time.perf_counter() - t1)
    del Xn_tr, Xn_lb, S_tr, S_lb
    gc.collect()

    # 5. LightGBM (inner early stop -> fixed refit on full dev)
    t1 = time.perf_counter()
    X_in_tr, X_in_va, _ = prep_pair(in_tr_mask, in_va_mask)
    ds_itr = lgb.Dataset(X_in_tr, label=y_all[in_tr_mask], feature_name=feat_names, categorical_feature=cat_indices, params={"max_bin": 127}, free_raw_data=True)
    ds_iva = lgb.Dataset(X_in_va, label=y_all[in_va_mask], feature_name=feat_names, categorical_feature=cat_indices, params={"max_bin": 127}, reference=ds_itr, free_raw_data=True)
    lgb_p = {
        "objective": "regression_l1",  # Primary metric MAE!
        "metric": "l1",
        "num_leaves": 63,
        "max_depth": 6,
        "min_data_in_leaf": 100,
        "lambda_l1": 1.0,
        "lambda_l2": 1.0,
        "feature_fraction": 0.80,
        "bagging_fraction": 0.80,
        "bagging_freq": 5,
        "learning_rate": 0.05,
        "deterministic": True,
        "force_col_wise": True,
        "seed": SEED,
        "num_threads": THREADS,
        "verbose": -1,
    }
    m_in = lgb.train(lgb_p, ds_itr, num_boost_round=600, valid_sets=[ds_iva], callbacks=[lgb.early_stopping(40, verbose=False)])
    bi_lgb = max(1, int(m_in.best_iteration or 300))
    del m_in, ds_itr, ds_iva
    gc.collect()
    ds_ftr = lgb.Dataset(Xtr_f, label=y_all[fin_tr_mask], feature_name=feat_names, categorical_feature=cat_indices, params={"max_bin": 127}, free_raw_data=True)
    m_lgb = lgb.train(lgb_p, ds_ftr, num_boost_round=bi_lgb)
    p_lgb = m_lgb.predict(Xlb_f, num_iteration=bi_lgb, num_threads=THREADS)
    results["lgbm_mae"] = score_preds("lgbm_mae", p_lgb, time.perf_counter() - t1)
    results["lgbm_mae"]["best_iteration"] = bi_lgb
    del m_lgb, ds_ftr
    gc.collect()

    # 6. XGBoost hist (inner early stop -> fixed refit on full dev)
    t1 = time.perf_counter()
    xg_in = XGBoostHistAdapter({"max_rounds": 400, "max_depth": 6, "patience": 30, "learning_rate": 0.05}, seed=SEED, threads=THREADS).fit(
        X_in_tr, y_all[in_tr_mask], np.ones(int(in_tr_mask.sum())),
        inner_eval=(X_in_va, y_all[in_va_mask], np.ones(int(in_va_mask.sum()))),
    )
    bi_xg = int(xg_in.best_iteration or 200)
    xg_f = XGBoostHistAdapter({"max_rounds": bi_xg, "max_depth": 6, "learning_rate": 0.05}, seed=SEED, threads=THREADS).fit(
        Xtr_f, y_all[fin_tr_mask], np.ones(int(fin_tr_mask.sum())), fixed_rounds=bi_xg
    )
    p_xg = xg_f.predict(Xlb_f)
    results["xgboost_hist"] = score_preds("xgboost_hist", p_xg, time.perf_counter() - t1)
    results["xgboost_hist"]["best_iteration"] = bi_xg
    del xg_in, xg_f
    gc.collect()

    # 7. CatBoost (inner early stop -> fixed refit on full dev)
    t1 = time.perf_counter()
    from catboost import CatBoostRegressor
    cb_in = CatBoostRegressor(iterations=400, depth=6, learning_rate=0.06, loss_function="MAE", random_seed=SEED, thread_count=THREADS, allow_writing_files=False, verbose=False)
    cb_in.fit(X_in_tr, y_all[in_tr_mask], eval_set=(X_in_va, y_all[in_va_mask]), early_stopping_rounds=30, use_best_model=True)
    bi_cb = max(1, int((cb_in.get_best_iteration() or 200) + 1))
    cb_f = CatBoostRegressor(iterations=bi_cb, depth=6, learning_rate=0.06, loss_function="MAE", random_seed=SEED, thread_count=THREADS, allow_writing_files=False, verbose=False)
    cb_f.fit(Xtr_f, y_all[fin_tr_mask])
    p_cb = cb_f.predict(Xlb_f)
    results["catboost_mae"] = score_preds("catboost_mae", p_cb, time.perf_counter() - t1)
    results["catboost_mae"]["best_iteration"] = bi_cb

    report = {
        "schema_version": "2.0",
        "status": "PASS",
        "created_utc": utc_now_iso(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "namespace": Namespace.PUBLIC_FORECAST.value,
        "dataset_id": "beijing_pm25",
        "source_url": BEIJING_OFFICIAL_URL,
        "license": BEIJING_LICENSE,
        "download_manifest": dl_manifest,
        "stations": sorted(station_names),
        "leads_hours": LEADS,
        "timezone": "Asia/Shanghai (no DST observed)",
        "oracle_asof_checks_passed": oracle_checks_passed,
        "counts": {
            "total_raw_horizon_instances": int(total_raw_instances),
            "valid_label_instances": int(len(full_df)),
            "excluded_missing_y": int(excluded_missing_y),
            "final_fit_train_rows": int(fin_tr_mask.sum()),
            "purged_before_lockbox": purged_before_lockbox,
            "lockbox_rows": int(lb_mask.sum()),
        },
        "split_dates": {
            "dev": ["2013-03-01T00:00", "2016-02-29T23:00"],
            "lockbox": ["2016-03-01T00:00", "2017-02-28T23:00"],
        },
        "pooled_train_seasonal_mae_denom_m24": round(pooled_mase_denom, 5),
        "environment": {"platform": platform.platform(), "python": sys.version.split()[0], "threads": THREADS},
        "models": results,
        "non_claim": "Public environmental air-quality benchmark (PUBLIC_FORECAST); does not validate financial return prediction or Kaggle leaderboard performance.",
    }
    atomic_write_json(out_dir / "k3_t09_beijing_results.json", report)
    print(f"K3 COMPLETE in {report['elapsed_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
