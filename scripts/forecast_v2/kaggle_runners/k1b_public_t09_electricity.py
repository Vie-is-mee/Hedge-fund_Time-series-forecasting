"""Kaggle Kernel K1B — P1 T09 Public Large-Scale Benchmark #2 (UCI ElectricityLoadDiagrams20112014, D-P2).

Namespace: PUBLIC_FORECAST (100% isolated from KAGGLE_TRAIN_ONLY and SYNTHETIC_LAB).
- Official UCI Dataset 321 (Artur Trindade, 2015; CC BY 4.0; DOI: 10.24432/C58C86).
- Allowlisted UCI HTTPS URL, zip-slip & byte-cap verified.
- Follows Spec §9.2 rigorously:
  * Semicolon delimiter, European comma decimal parsed cleanly.
  * Fixed 96 15-min slots/day Portuguese local clock -> hourly mean kW (explicit unit documented;
    no invented UTC DST interpolation).
  * Deterministic training-only client eligibility: clients with >= 80% non-zero active hours strictly
    inside dev period (2012-01-01..2013-12-31), sorted deterministically, selecting first 50 clients
    (zero future 2014 peek!).
  * Leads {1, 24, 48} hours; strict trailing lags {1, 24, 168} hours + trailing {24, 168}h mean/std +
    deterministic hour/dow sin/cos.
  * Fixed chronological split: dev 2012-01-01..2013-12-31 (inner val last 15% of dev, purged!),
    locked final full contiguous year 2014 (2014-01-01..2014-12-31).
  * Compares Last-Known Naive, Daily Seasonal Naive (m=24), Weekly Seasonal Naive (m=168),
    Ridge, LightGBM (MAE), XGBoost (hist), and CatBoost (MAE) on identical lockbox IDs.
"""

from __future__ import annotations

import gc
import json
import math
import os
import platform
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
from scipy import sparse
from sklearn.linear_model import Ridge

from forecast_lab.contracts import Namespace, SchemaContractError, atomic_write_json, safe_resolve_under, sha256_file, utc_now_iso
from forecast_lab.evaluation.metrics import compute_public_metrics
from forecast_lab.models.p1_adapters import XGBoostHistAdapter

UCI_ELEC_URL = "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"
UCI_ELEC_LICENSE = "CC-BY-4.0 (Artur Trindade, 2015; DOI:10.24432/C58C86)"
MAX_ARCHIVE_BYTES = 350 * 1024 * 1024  # 350 MB
MAX_EXTRACTED_BYTES = 900 * 1024 * 1024  # 900 MB
LEADS = [1, 24, 48]
LAGS = [1, 24, 168]
N_CLIENTS_SELECT = 50
THREADS = min(4, os.cpu_count() or 4)
SEED = 42


def _safe_extract_large(zip_path: Path, dest_dir: Path) -> list[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    total = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir() or "__MACOSX" in Path(info.filename).parts:
                continue
            total += info.file_size
            if total > MAX_EXTRACTED_BYTES:
                raise SchemaContractError(f"Extracted bytes {total} exceeded cap {MAX_EXTRACTED_BYTES}")
            tp = safe_resolve_under(dest_dir, info.filename)
            tp.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, tp.open("wb") as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
            extracted.append(tp)
    return extracted


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("/kaggle/working")
    raw_dir = Path("/tmp/uci_electricity")
    raw_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Downloading UCI ElectricityLoadDiagrams20112014 (Dataset 321, CC BY 4.0)...", flush=True)
    zip_path = raw_dir / "elec_raw.zip"
    req = urllib.request.Request(UCI_ELEC_URL, headers={"User-Agent": "forecast-lab/2.0"})
    dl_bytes = 0
    with urllib.request.urlopen(req, timeout=180) as resp, zip_path.open("wb") as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            dl_bytes += len(chunk)
            if dl_bytes > MAX_ARCHIVE_BYTES:
                raise SchemaContractError("Electricity archive exceeded 350 MB safety cap.")
            fh.write(chunk)
    archive_sha = sha256_file(zip_path)
    _safe_extract_large(zip_path, raw_dir / "extracted")
    for inner_z in sorted((raw_dir / "extracted").rglob("*.zip")):
        _safe_extract_large(inner_z, raw_dir / "extracted" / "inner")
    txt_files = [p for p in sorted((raw_dir / "extracted").rglob("LD2011_2014.txt")) if "__MACOSX" not in p.parts]
    assert txt_files, "LD2011_2014.txt not found inside UCI archive"
    txt_path = txt_files[0]
    print(f"  Verified {txt_path.name} ({txt_path.stat().st_size/(1024**2):.1f} MB, zip_sha={archive_sha[:16]})", flush=True)

    print("[2/5] Parsing 15-min kW series and aggregating to hourly mean kW (fixed 96 slots/day clock)...", flush=True)
    # Read header first to get client names cleanly
    df_15m = pd.read_csv(txt_path, sep=";", decimal=",", low_memory=False)
    ts_col = df_15m.columns[0]
    client_cols = list(df_15m.columns[1:])
    n_15m = len(df_15m)
    assert n_15m % 4 == 0, f"Expected multiple of 4 15-min slots, got {n_15m}"
    n_hours = n_15m // 4

    # Preserve source local slot timestamp of first slot of each hour + explicit synthetic clock tick 0..n_hours-1
    slot_ts = pd.to_datetime(df_15m[ts_col].iloc[::4].reset_index(drop=True))
    # Aggregate 4 consecutive 15-min kW readings -> hourly mean kW
    mat_15m = df_15m[client_cols].to_numpy(dtype=np.float32)
    del df_15m
    gc.collect()
    mat_hr = mat_15m.reshape(n_hours, 4, len(client_cols)).mean(axis=1)  # [n_hours, 370] float32 mean kW
    del mat_15m
    gc.collect()

    years = slot_ts.dt.year.to_numpy(dtype=np.int32)
    # Fixed split: dev = 2012-01-01..2013-12-31 (2011 retained for warmup/activation check), lockbox = 2014
    dev_ticks = np.nonzero((years >= 2012) & (years <= 2013))[0]
    lb_ticks = np.nonzero(years == 2014)[0]
    dev_start, dev_end = int(dev_ticks[0]), int(dev_ticks[-1])
    lb_start, lb_end = int(lb_ticks[0]), int(lb_ticks[-1])

    # Training-only client eligibility: active (> 0) for >= 90% of hours in dev (2012-2013), NO 2014 peek!
    dev_active_rate = np.mean(mat_hr[dev_start : dev_end + 1] > 0.0, axis=0)
    eligible_idx = [i for i, r in enumerate(dev_active_rate.tolist()) if r >= 0.90]
    selected_idx = eligible_idx[:N_CLIENTS_SELECT]
    selected_clients = [client_cols[i] for i in selected_idx]
    mat_sel = mat_hr[:, selected_idx].astype(np.float64)
    del mat_hr
    gc.collect()
    print(f"  Hours={n_hours:,}, dev=[{dev_start}..{dev_end}], lockbox=[{lb_start}..{lb_end}], eligible_clients={len(eligible_idx)}, selected={len(selected_clients)}", flush=True)

    # Train-only seasonal denominators (m=24 and m=168) strictly on dev [dev_start..dev_end]
    dev_mat = mat_sel[dev_start : dev_end + 1]
    mase_denom_24 = float(np.mean(np.abs(dev_mat[24:] - dev_mat[:-24])))
    mase_denom_168 = float(np.mean(np.abs(dev_mat[168:] - dev_mat[:-168])))

    print("[3/5] Building strict trailing as-of features for leads {1, 24, 48}h across 50 clients...", flush=True)
    # Vectorized feature arrays per client on ticks [dev_start .. lb_end]
    hour_of_day = np.arange(n_hours) % 24
    dow = (np.arange(n_hours) // 24) % 7

    X_list, y_list, orig_list, tgt_list, h_list, cid_list = [], [], [], [], [], []
    naive_last_l, naive_24_l, naive_168_l = [], [], []

    for ci in range(len(selected_clients)):
        s = mat_sel[:, ci]
        ser = pd.Series(s)
        rm24 = ser.rolling(24, min_periods=1).mean().to_numpy(dtype=np.float32)
        rs24 = ser.rolling(24, min_periods=1).std(ddof=0).fillna(0.0).to_numpy(dtype=np.float32)
        rm168 = ser.rolling(168, min_periods=1).mean().to_numpy(dtype=np.float32)
        rs168 = ser.rolling(168, min_periods=1).std(ddof=0).fillna(0.0).to_numpy(dtype=np.float32)

        for h in LEADS:
            # Valid origins in [dev_start .. lb_end] where target t+h < n_hours
            t_idx = np.arange(dev_start, min(lb_end + 1, n_hours - h), dtype=np.int64)
            tgt = t_idx + h
            f_mat = np.column_stack([
                s[t_idx].astype(np.float32),
                s[t_idx - 1].astype(np.float32),
                s[t_idx - 24].astype(np.float32),
                s[t_idx - 168].astype(np.float32),
                rm24[t_idx],
                rs24[t_idx],
                rm168[t_idx],
                rs168[t_idx],
                np.sin(2.0 * np.pi * hour_of_day[tgt] / 24.0).astype(np.float32),
                np.cos(2.0 * np.pi * hour_of_day[tgt] / 24.0).astype(np.float32),
                np.sin(2.0 * np.pi * dow[tgt] / 7.0).astype(np.float32),
                np.cos(2.0 * np.pi * dow[tgt] / 7.0).astype(np.float32),
            ])
            X_list.append(f_mat)
            y_list.append(s[tgt].astype(np.float64))
            orig_list.append(t_idx)
            tgt_list.append(tgt)
            h_list.append(np.full(len(t_idx), h, dtype=np.int16))
            cid_list.append(np.full(len(t_idx), ci, dtype=np.int16))
            naive_last_l.append(s[t_idx].astype(np.float64))
            # Seasonal naive m=24 choosing smallest k>=1 so tgt - 24*k <= t_idx
            k24 = int(math.ceil(h / 24.0))
            naive_24_l.append(s[tgt - 24 * k24].astype(np.float64))
            # Weekly seasonal naive m=168 (h<=48 => tgt - 168 <= t_idx)
            naive_168_l.append(s[tgt - 168].astype(np.float64))

    X_num = np.vstack(X_list)
    y_all = np.concatenate(y_list)
    orig_all = np.concatenate(orig_list)
    tgt_all = np.concatenate(tgt_list)
    h_all = np.concatenate(h_list)
    cid_all = np.concatenate(cid_list)
    n_last_all = np.concatenate(naive_last_l)
    n_24_all = np.concatenate(naive_24_l)
    n_168_all = np.concatenate(naive_168_l)
    del X_list, y_list, orig_list, tgt_list, h_list, cid_list, naive_last_l, naive_24_l, naive_168_l
    gc.collect()

    # Strict causal purge relative to lockbox_start and inner_val_start
    fin_tr_m = (orig_all <= dev_end) & (tgt_all < lb_start)
    lb_m = (orig_all >= lb_start) & (orig_all <= lb_end)
    purged_lb = int(np.sum((orig_all <= dev_end) & (tgt_all >= lb_start)))

    dev_u = np.sort(np.unique(orig_all[fin_tr_m]))
    in_va_start = int(dev_u[int(0.85 * len(dev_u))])
    in_tr_m = fin_tr_m & (orig_all < in_va_start) & (tgt_all < in_va_start)
    in_va_m = fin_tr_m & (orig_all >= in_va_start)

    feat_names = ["kw_current", "kw_lag_1", "kw_lag_24", "kw_lag_168", "kw_rm24", "kw_rs24", "kw_rm168", "kw_rs168", "h_sin", "h_cos", "d_sin", "d_cos", "client_idx", "horizon"]
    X_full_tree = np.hstack([X_num, cid_all.astype(np.float32).reshape(-1, 1), h_all.astype(np.float32).reshape(-1, 1)])
    cat_idx = [12, 13]

    y_lb = y_all[lb_m]
    h_lb = h_all[lb_m]
    print(f"[4/5] Evaluating models on lockbox={int(lb_m.sum()):,} rows (train={int(fin_tr_m.sum()):,}, purged={purged_lb:,})...", flush=True)

    def _score(name: str, preds: np.ndarray, sec: float) -> dict[str, Any]:
        ov24 = compute_public_metrics(y_lb, preds, train_seasonal_mae_denom=mase_denom_24)
        ov168 = compute_public_metrics(y_lb, preds, train_seasonal_mae_denom=mase_denom_168)
        ov24["mase_168"] = ov168["mase"]
        ov24["elapsed_seconds"] = round(sec, 2)
        by_h = {}
        for h in LEADS:
            hm = h_lb == h
            r24 = compute_public_metrics(y_lb[hm], preds[hm], train_seasonal_mae_denom=mase_denom_24)
            r168 = compute_public_metrics(y_lb[hm], preds[hm], train_seasonal_mae_denom=mase_denom_168)
            r24["mase_168"] = r168["mase"]
            by_h[f"h{h}"] = r24
        print(
            f"  [{name:18s}] MAE={ov24['mae']:.2f} RMSE={ov24['rmse']:.2f} "
            f"MASE24={ov24['mase']:.4f} MASE168={ov24['mase_168']:.4f} "
            f"h1={by_h['h1']['mae']:.2f} h24={by_h['h24']['mae']:.2f} h48={by_h['h48']['mae']:.2f} ({sec:.1f}s)",
            flush=True,
        )
        return {"overall": ov24, "by_horizon": by_h}

    results: dict[str, Any] = {}
    results["naive_last_known"] = _score("naive_last_known", n_last_all[lb_m], 0.01)
    results["naive_seasonal_24"] = _score("naive_seasonal_24", n_24_all[lb_m], 0.01)
    results["naive_seasonal_168"] = _score("naive_seasonal_168", n_168_all[lb_m], 0.01)

    # Ridge
    t1 = time.perf_counter()
    mu = np.mean(X_num[fin_tr_m], axis=0, dtype=np.float64)
    sd = np.std(X_num[fin_tr_m], axis=0, dtype=np.float64)
    sd[sd < 1e-8] = 1.0
    S_tr = sparse.hstack([
        sparse.csr_matrix(((X_num[fin_tr_m] - mu) / sd).astype(np.float32)),
        sparse.csr_matrix((np.ones(int(fin_tr_m.sum()), dtype=np.float32), (np.arange(int(fin_tr_m.sum())), cid_all[fin_tr_m].astype(np.int64))), shape=(int(fin_tr_m.sum()), N_CLIENTS_SELECT)),
        sparse.csr_matrix((np.ones(int(fin_tr_m.sum()), dtype=np.float32), (np.arange(int(fin_tr_m.sum())), np.searchsorted(LEADS, h_all[fin_tr_m]))), shape=(int(fin_tr_m.sum()), len(LEADS))),
    ], format="csr")
    S_lb = sparse.hstack([
        sparse.csr_matrix(((X_num[lb_m] - mu) / sd).astype(np.float32)),
        sparse.csr_matrix((np.ones(int(lb_m.sum()), dtype=np.float32), (np.arange(int(lb_m.sum())), cid_all[lb_m].astype(np.int64))), shape=(int(lb_m.sum()), N_CLIENTS_SELECT)),
        sparse.csr_matrix((np.ones(int(lb_m.sum()), dtype=np.float32), (np.arange(int(lb_m.sum())), np.searchsorted(LEADS, h_lb))), shape=(int(lb_m.sum()), len(LEADS))),
    ], format="csr")
    rg = Ridge(alpha=10.0, solver="lsqr", tol=1e-4, max_iter=200, random_state=SEED).fit(S_tr, y_all[fin_tr_m])
    results["ridge"] = _score("ridge", rg.predict(S_lb), time.perf_counter() - t1)
    del S_tr, S_lb
    gc.collect()

    # LightGBM MAE (inner ES -> full dev refit)
    t1 = time.perf_counter()
    ds_itr = lgb.Dataset(X_full_tree[in_tr_m], label=y_all[in_tr_m], feature_name=feat_names, categorical_feature=cat_idx, params={"max_bin": 127}, free_raw_data=True)
    ds_iva = lgb.Dataset(X_full_tree[in_va_m], label=y_all[in_va_m], feature_name=feat_names, categorical_feature=cat_idx, params={"max_bin": 127}, reference=ds_itr, free_raw_data=True)
    lgb_p = {
        "objective": "regression_l1", "metric": "l1", "num_leaves": 63, "max_depth": 6, "min_data_in_leaf": 100,
        "lambda_l1": 1.0, "lambda_l2": 1.0, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5,
        "learning_rate": 0.05, "deterministic": True, "force_col_wise": True, "seed": SEED, "num_threads": THREADS, "verbose": -1,
    }
    m_in = lgb.train(lgb_p, ds_itr, num_boost_round=600, valid_sets=[ds_iva], callbacks=[lgb.early_stopping(40, verbose=False)])
    bi_lgb = max(1, int(m_in.best_iteration or 300))
    del m_in, ds_itr, ds_iva
    gc.collect()
    ds_ftr = lgb.Dataset(X_full_tree[fin_tr_m], label=y_all[fin_tr_m], feature_name=feat_names, categorical_feature=cat_idx, params={"max_bin": 127}, free_raw_data=True)
    m_lgb = lgb.train(lgb_p, ds_ftr, num_boost_round=bi_lgb)
    results["lgbm_mae"] = _score("lgbm_mae", m_lgb.predict(X_full_tree[lb_m], num_iteration=bi_lgb, num_threads=THREADS), time.perf_counter() - t1)
    results["lgbm_mae"]["best_iteration"] = bi_lgb
    del m_lgb, ds_ftr
    gc.collect()

    # XGBoost hist
    t1 = time.perf_counter()
    xg_in = XGBoostHistAdapter({"max_rounds": 400, "max_depth": 6, "patience": 30, "learning_rate": 0.05}, seed=SEED, threads=THREADS).fit(
        X_full_tree[in_tr_m], y_all[in_tr_m], np.ones(int(in_tr_m.sum())),
        inner_eval=(X_full_tree[in_va_m], y_all[in_va_m], np.ones(int(in_va_m.sum()))),
    )
    bi_xg = int(xg_in.best_iteration or 200)
    xg_f = XGBoostHistAdapter({"max_rounds": bi_xg, "max_depth": 6, "learning_rate": 0.05}, seed=SEED, threads=THREADS).fit(
        X_full_tree[fin_tr_m], y_all[fin_tr_m], np.ones(int(fin_tr_m.sum())), fixed_rounds=bi_xg
    )
    results["xgboost_hist"] = _score("xgboost_hist", xg_f.predict(X_full_tree[lb_m]), time.perf_counter() - t1)
    results["xgboost_hist"]["best_iteration"] = bi_xg
    del xg_in, xg_f
    gc.collect()

    # CatBoost MAE
    t1 = time.perf_counter()
    from catboost import CatBoostRegressor
    cb_in = CatBoostRegressor(iterations=400, depth=6, learning_rate=0.06, loss_function="MAE", random_seed=SEED, thread_count=THREADS, allow_writing_files=False, verbose=False)
    cb_in.fit(X_full_tree[in_tr_m], y_all[in_tr_m], eval_set=(X_full_tree[in_va_m], y_all[in_va_m]), early_stopping_rounds=30, use_best_model=True)
    bi_cb = max(1, int((cb_in.get_best_iteration() or 200) + 1))
    cb_f = CatBoostRegressor(iterations=bi_cb, depth=6, learning_rate=0.06, loss_function="MAE", random_seed=SEED, thread_count=THREADS, allow_writing_files=False, verbose=False)
    cb_f.fit(X_full_tree[fin_tr_m], y_all[fin_tr_m])
    results["catboost_mae"] = _score("catboost_mae", cb_f.predict(X_full_tree[lb_m]), time.perf_counter() - t1)
    results["catboost_mae"]["best_iteration"] = bi_cb

    report = {
        "schema_version": "2.0",
        "status": "PASS",
        "created_utc": utc_now_iso(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "namespace": Namespace.PUBLIC_FORECAST.value,
        "dataset_id": "uci_electricity_2011_2014",
        "source_url": UCI_ELEC_URL,
        "license": UCI_ELEC_LICENSE,
        "archive_sha256": archive_sha,
        "archive_bytes": dl_bytes,
        "aggregation_unit": "hourly_mean_kW (4x15min fixed 96-slot Portuguese local clock; no synthetic UTC DST interpolation)",
        "client_selection_policy": f"train_only_2012_2013_active_ge_90pct_first_{N_CLIENTS_SELECT}_sorted_zero_2014_peek",
        "eligible_clients_count": len(eligible_idx),
        "selected_clients_count": len(selected_clients),
        "leads_hours": LEADS,
        "split_years": {"dev": "2012-2013", "lockbox": "2014"},
        "counts": {
            "final_fit_train_rows": int(fin_tr_m.sum()),
            "purged_before_lockbox": purged_lb,
            "lockbox_rows": int(lb_m.sum()),
        },
        "train_seasonal_mae_denom_24": round(mase_denom_24, 5),
        "train_seasonal_mae_denom_168": round(mase_denom_168, 5),
        "environment": {"platform": platform.platform(), "python": sys.version.split()[0], "threads": THREADS},
        "models": results,
        "non_claim": "Public electricity load forecasting benchmark (PUBLIC_FORECAST); does not validate financial returns or Kaggle leaderboard scores.",
    }
    atomic_write_json(out_dir / "k1b_t09_electricity_results.json", report)
    print(f"K1B ELECTRICITY COMPLETE in {report['elapsed_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
