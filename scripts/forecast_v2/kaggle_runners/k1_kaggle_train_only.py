"""Kaggle Kernel K1 — KAGGLE_TRAIN_ONLY Retrospective Research (E02, E03, E04, E05 + Lockbox).

STRICT OFFICIAL CONSTRAINTS ENFORCED:
- Namespace: KAGGLE_TRAIN_ONLY (enable_internet=False, zero external data).
- Reads ONLY train.parquet. NEVER opens test.parquet. NEVER generates submission*.csv.
- horizon codes (1/3/10/25) are treated strictly as categories, NEVER ts_index lead steps.
- label_availability = 'unknown'; features policy = 'row_local' (ZERO target lags).
- NEVER prints raw private rows; logs aggregate statistics, counts, hashes, and metrics only.
- Lockbox (last 15% unique ts_index) is explicitly labeled RETROSPECTIVE_HISTORICALLY_EXPOSED.
"""

from __future__ import annotations

import gc
import json
import math
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import psutil
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.linear_model import Ridge

from forecast_lab.contracts import atomic_write_json, sha256_file, utc_now_iso
from forecast_lab.diagnostics.bootstrap_drift import paired_moving_block_bootstrap
from forecast_lab.evaluation.metrics import compute_competition_metrics, pool_disjoint_fold_metrics
from forecast_lab.features.preprocessor import KNOWN_CODE_START, MISSING_CODE, UNK_CODE, ClipPolicy

EXPECTED_FEATURE_COLS = [f"feature_{i}" for i in range(86)]
CAT_COLS = ["code", "sub_code", "sub_category"]
META_COLS = ["id", "code", "sub_code", "sub_category", "horizon", "ts_index"]
TARGET_COL = "y_target"
WEIGHT_COL = "weight"

SEED = 42
THREADS = min(4, os.cpu_count() or 4)
MAX_ROUNDS = 1200
PATIENCE = 80


def _find_train_parquet() -> Path | None:
    for cand in [
        Path("/kaggle/input/ts-forecasting/train.parquet"),
        Path("/kaggle/input/competitions/ts-forecasting/train.parquet"),
        Path("/kaggle/input/hedge-fund-time-series-forecasting/train.parquet"),
    ]:
        if cand.exists():
            return cand
    # Fallback scan strictly for train.parquet ONLY (never test.parquet!)
    kinput = Path("/kaggle/input")
    if kinput.exists():
        for p in kinput.rglob("train.parquet"):
            return p
    return None


def _ram_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)


def _fit_encode_cats_train_only(
    cat_arrays: dict[str, np.ndarray],
    train_mask: np.ndarray,
    cols: list[str],
) -> tuple[dict[str, dict[str, int]], dict[str, np.ndarray]]:
    maps: dict[str, dict[str, int]] = {}
    encoded: dict[str, np.ndarray] = {}
    for c in cols:
        raw = cat_arrays[c]
        tr_vals = raw[train_mask]
        uniques = sorted({str(v) for v in tr_vals.tolist() if v is not None and str(v) != ""})
        cmap = {v: KNOWN_CODE_START + i for i, v in enumerate(uniques)}
        maps[c] = cmap
        out = np.empty(len(raw), dtype=np.int32)
        for i, v in enumerate(raw.tolist()):
            if v is None or str(v) == "":
                out[i] = MISSING_CODE
            else:
                out[i] = cmap.get(str(v), UNK_CODE)
        encoded[c] = out
    return maps, encoded


def _fit_encode_cats_fast(
    cat_arrays: dict[str, np.ndarray],
    train_idx: np.ndarray,
    target_idx: np.ndarray,
    cols: list[str],
) -> tuple[dict[str, dict[str, int]], np.ndarray, np.ndarray]:
    """Fast numpy/dict train-only categorical encoding returning float32 matrices [n_tr, C] and [n_tg, C]."""
    maps: dict[str, dict[str, int]] = {}
    tr_mat = np.empty((len(train_idx), len(cols)), dtype=np.float32)
    tg_mat = np.empty((len(target_idx), len(cols)), dtype=np.float32)
    for j, c in enumerate(cols):
        raw = cat_arrays[c]
        tr_slice = raw[train_idx]
        tg_slice = raw[target_idx]
        uniq_tr = sorted({v for v in set(tr_slice.tolist()) if v is not None and v != ""})
        cmap = {v: KNOWN_CODE_START + i for i, v in enumerate(uniq_tr)}
        maps[c] = cmap
        tr_mat[:, j] = np.fromiter(
            (MISSING_CODE if (v is None or v == "") else cmap.get(v, UNK_CODE) for v in tr_slice.tolist()),
            dtype=np.float32,
            count=len(train_idx),
        )
        tg_mat[:, j] = np.fromiter(
            (MISSING_CODE if (v is None or v == "") else cmap.get(v, UNK_CODE) for v in tg_slice.tolist()),
            dtype=np.float32,
            count=len(target_idx),
        )
    return maps, tr_mat, tg_mat


def _build_fold_matrices(
    X_num_all: np.ndarray,
    cat_arrays: dict[str, np.ndarray],
    horizon_num: np.ndarray,
    ts_all: np.ndarray,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    *,
    imputation: str = "fold_median",
    include_meta: bool = True,
    include_time: bool = True,
    horizon_as_cat: bool = False,
    add_missing_indicators: bool = False,
    precomputed_medians: np.ndarray | None = None,
    precomputed_cat_maps: dict[str, dict[str, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int], list[str], np.ndarray]:
    """Assemble fold-local float32 train & eval matrices with strict train-only stats."""
    X_tr_num = X_num_all[train_idx].copy()
    X_ev_num = X_num_all[eval_idx].copy()
    n_num = X_tr_num.shape[1]

    # Map +/-Inf to NaN
    X_tr_num[~np.isfinite(X_tr_num)] = np.nan
    X_ev_num[~np.isfinite(X_ev_num)] = np.nan

    if precomputed_medians is not None:
        medians = precomputed_medians
    else:
        medians = np.zeros(n_num, dtype=np.float32)
        for j in range(n_num):
            col = X_tr_num[:, j]
            fin = col[np.isfinite(col)]
            medians[j] = np.float32(np.median(fin)) if len(fin) > 0 else np.float32(0.0)

    tr_ind = None
    ev_ind = None
    if add_missing_indicators:
        tr_ind = np.isnan(X_tr_num).astype(np.float32)
        ev_ind = np.isnan(X_ev_num).astype(np.float32)

    if imputation == "fold_median":
        for j in range(n_num):
            m = medians[j]
            mask_tr = np.isnan(X_tr_num[:, j])
            if np.any(mask_tr):
                X_tr_num[mask_tr, j] = m
            mask_ev = np.isnan(X_ev_num[:, j])
            if np.any(mask_ev):
                X_ev_num[mask_ev, j] = m

    tr_blocks = [X_tr_num]
    ev_blocks = [X_ev_num]
    feat_names = list(EXPECTED_FEATURE_COLS)
    if add_missing_indicators and tr_ind is not None and ev_ind is not None:
        tr_blocks.append(tr_ind)
        ev_blocks.append(ev_ind)
        feat_names.extend([f"{c}__isna" for c in EXPECTED_FEATURE_COLS])

    cat_cols_used: list[str] = []
    if include_meta:
        cat_cols_used.extend(CAT_COLS)
    if horizon_as_cat:
        cat_cols_used.append("horizon")

    cat_indices: list[int] = []
    if cat_cols_used:
        if precomputed_cat_maps is not None:
            tr_c = np.empty((len(train_idx), len(cat_cols_used)), dtype=np.float32)
            ev_c = np.empty((len(eval_idx), len(cat_cols_used)), dtype=np.float32)
            for j, c in enumerate(cat_cols_used):
                cmap = precomputed_cat_maps[c]
                raw = cat_arrays[c]
                tr_c[:, j] = np.fromiter(
                    (MISSING_CODE if (v is None or v == "") else cmap.get(v, UNK_CODE) for v in raw[train_idx].tolist()),
                    dtype=np.float32,
                    count=len(train_idx),
                )
                ev_c[:, j] = np.fromiter(
                    (MISSING_CODE if (v is None or v == "") else cmap.get(v, UNK_CODE) for v in raw[eval_idx].tolist()),
                    dtype=np.float32,
                    count=len(eval_idx),
                )
        else:
            _, tr_c, ev_c = _fit_encode_cats_fast(cat_arrays, train_idx, eval_idx, cat_cols_used)
        start_idx = len(feat_names)
        tr_blocks.append(tr_c)
        ev_blocks.append(ev_c)
        for k, c in enumerate(cat_cols_used):
            feat_names.append(f"{c}__cat")
            cat_indices.append(start_idx + k)

    if not horizon_as_cat:
        tr_blocks.append(horizon_num[train_idx].astype(np.float32).reshape(-1, 1))
        ev_blocks.append(horizon_num[eval_idx].astype(np.float32).reshape(-1, 1))
        feat_names.append("horizon")

    if include_time:
        tr_blocks.append(ts_all[train_idx].astype(np.float32).reshape(-1, 1))
        ev_blocks.append(ts_all[eval_idx].astype(np.float32).reshape(-1, 1))
        feat_names.append("ts_index")

    X_tr = np.hstack(tr_blocks).astype(np.float32, copy=False)
    X_ev = np.hstack(ev_blocks).astype(np.float32, copy=False)
    return X_tr, X_ev, cat_indices, feat_names, medians


def _train_lgbm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    cat_indices: list[int],
    feat_names: list[str],
    *,
    X_iv: np.ndarray | None = None,
    y_iv: np.ndarray | None = None,
    w_iv: np.ndarray | None = None,
    fixed_rounds: int | None = None,
) -> tuple[lgb.Booster, int]:
    ds_params = {"max_bin": 127, "histogram_pool_size": 512}
    params = {
        "objective": "regression",
        "metric": "rmse",
        "boosting_type": "gbdt",
        "num_leaves": 63,
        "max_depth": 6,
        "min_data_in_leaf": 500,
        "min_sum_hessian_in_leaf": 10.0,
        "min_gain_to_split": 0.01,
        "lambda_l1": 1.0,
        "lambda_l2": 1.0,
        "feature_fraction": 0.70,
        "bagging_fraction": 0.80,
        "bagging_freq": 5,
        "learning_rate": 0.05,
        "max_cat_threshold": 256,
        "device_type": "cpu",
        "deterministic": True,
        "force_col_wise": True,
        "seed": SEED,
        "num_threads": THREADS,
        "verbose": -1,
    }
    ds_tr = lgb.Dataset(
        X_tr,
        label=y_tr,
        weight=w_tr,
        feature_name=feat_names,
        categorical_feature=cat_indices if cat_indices else "auto",
        params=ds_params,
        free_raw_data=True,
    )
    if fixed_rounds is not None:
        m = lgb.train(params, ds_tr, num_boost_round=max(1, int(fixed_rounds)))
        return m, max(1, int(fixed_rounds))
    assert X_iv is not None and y_iv is not None and w_iv is not None
    ds_iv = lgb.Dataset(
        X_iv,
        label=y_iv,
        weight=w_iv,
        feature_name=feat_names,
        categorical_feature=cat_indices if cat_indices else "auto",
        params=ds_params,
        reference=ds_tr,
        free_raw_data=True,
    )
    m = lgb.train(
        params,
        ds_tr,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[ds_iv],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(PATIENCE, verbose=False)],
    )
    return m, max(1, int(m.best_iteration or MAX_ROUNDS))


def _run_lgbm_dev_variant(
    name: str,
    folds: list[dict[str, Any]],
    X_num_all: np.ndarray,
    cat_arrays: dict[str, np.ndarray],
    horizon_num: np.ndarray,
    ts_all: np.ndarray,
    y_all: np.ndarray,
    w_all: np.ndarray,
    *,
    imputation: str = "fold_median",
    clip_mode: str = "fit_target_percentile_0p1_99p9_buffer10",
    include_meta: bool = True,
    include_time: bool = True,
    horizon_as_cat: bool = False,
    add_missing_indicators: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    fold_metrics = []
    fold_raw_metrics = []
    best_iters = []
    clip_fracs = []

    for f in folds:
        # 1. Inner early stop STRICTLY on inner_train -> inner_val
        X_itr, X_iva, c_idx, fnames, _ = _build_fold_matrices(
            X_num_all, cat_arrays, horizon_num, ts_all, f["in_tr_idx"], f["in_va_idx"],
            imputation=imputation, include_meta=include_meta, include_time=include_time,
            horizon_as_cat=horizon_as_cat, add_missing_indicators=add_missing_indicators,
        )
        m_in, bi = _train_lgbm(
            X_itr, y_all[f["in_tr_idx"]], w_all[f["in_tr_idx"]], c_idx, fnames,
            X_iv=X_iva, y_iv=y_all[f["in_va_idx"]], w_iv=w_all[f["in_va_idx"]],
        )
        del m_in, X_itr, X_iva
        gc.collect()
        best_iters.append(bi)

        # 2. Refit fresh fold-local prep & clip on FULL eligible outer train with fixed bi
        X_tr, X_va, c_idx2, fnames2, _ = _build_fold_matrices(
            X_num_all, cat_arrays, horizon_num, ts_all, f["tr_idx"], f["va_idx"],
            imputation=imputation, include_meta=include_meta, include_time=include_time,
            horizon_as_cat=horizon_as_cat, add_missing_indicators=add_missing_indicators,
        )
        clip_art = ClipPolicy.fit(y_all[f["tr_idx"]], f["id"], clip_mode)
        m_out, _ = _train_lgbm(X_tr, y_all[f["tr_idx"]], w_all[f["tr_idx"]], c_idx2, fnames2, fixed_rounds=bi)
        p_raw = m_out.predict(X_va, num_iteration=bi, num_threads=THREADS).astype(np.float64)
        p_fin, cstats = ClipPolicy.apply(p_raw, clip_art)
        clip_fracs.append(cstats["clipped_fraction"])

        fold_metrics.append(compute_competition_metrics(y_all[f["va_idx"]], p_fin, w_all[f["va_idx"]]))
        fold_raw_metrics.append(compute_competition_metrics(y_all[f["va_idx"]], p_raw, w_all[f["va_idx"]]))
        del m_out, X_tr, X_va
        gc.collect()

    pooled = pool_disjoint_fold_metrics(fold_metrics)
    pooled_raw = pool_disjoint_fold_metrics(fold_raw_metrics)
    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"  [{name}] dev pooled raw_skill={pooled['pooled']['raw_skill']:+.5f} "
        f"clipped={pooled['pooled']['clipped_score']:.5f} rmse={pooled['pooled']['weighted_rmse']:.5f} "
        f"med_iter={int(np.median(best_iters))} elapsed={elapsed}s ram={_ram_mb()}MB",
        flush=True,
    )
    return {
        "variant": name,
        "imputation": imputation,
        "clip_mode": clip_mode,
        "include_meta": include_meta,
        "include_time": include_time,
        "horizon_as_cat": horizon_as_cat,
        "add_missing_indicators": add_missing_indicators,
        "best_iterations": best_iters,
        "median_best_iteration": int(np.median(best_iters)),
        "mean_clipped_fraction": round(float(np.mean(clip_fracs)), 6),
        "elapsed_seconds": elapsed,
        "pooled": pooled,
        "pooled_unclipped": pooled_raw,
        "per_fold": fold_metrics,
    }


def main() -> None:
    out_dir = Path("/kaggle/working")
    t_all = time.perf_counter()
    train_path = _find_train_parquet()
    if train_path is None:
        atomic_write_json(
            out_dir / "k1_kaggle_train_only_results.json",
            {
                "status": "BLOCKED_DATA",
                "namespace": "KAGGLE_TRAIN_ONLY",
                "reason": "train.parquet not mounted in /kaggle/input (account may lack competition rules acceptance).",
                "created_utc": utc_now_iso(),
            },
        )
        print("BLOCKED_DATA: train.parquet not found.")
        return

    print(f"Found authorized train.parquet at {train_path} (NEVER touching test.parquet). RAM={_ram_mb()}MB", flush=True)
    pf = pq.ParquetFile(train_path)
    schema_cols = pf.schema_arrow.names
    missing_expected = [c for c in META_COLS + EXPECTED_FEATURE_COLS + [TARGET_COL, WEIGHT_COL] if c not in schema_cols]
    extra_feature_like = [c for c in schema_cols if c.startswith("feature_") and c not in set(EXPECTED_FEATURE_COLS)]
    if missing_expected or extra_feature_like:
        raise RuntimeError(f"Schema mismatch: missing={missing_expected}, unexpected_feature_cols={extra_feature_like}")

    needed = META_COLS + EXPECTED_FEATURE_COLS + [TARGET_COL, WEIGHT_COL]
    tbl = pq.read_table(train_path, columns=needed)
    n_rows = int(tbl.num_rows)
    print(f"Loaded train.parquet: rows={n_rows:,}, cols={len(needed)}, RAM={_ram_mb()}MB", flush=True)

    # Extract arrays cleanly (NO raw rows ever logged!)
    ts_all = tbl["ts_index"].to_numpy(zero_copy_only=False).astype(np.int64)
    y_all = tbl[TARGET_COL].to_numpy(zero_copy_only=False).astype(np.float64)
    w_all = tbl[WEIGHT_COL].to_numpy(zero_copy_only=False).astype(np.float64)
    horizon_num = tbl["horizon"].to_numpy(zero_copy_only=False).astype(np.int32)
    cat_arrays = {
        c: np.asarray([None if v is None else str(v) for v in tbl[c].to_pylist()], dtype=object)
        for c in CAT_COLS
    }
    cat_arrays["horizon"] = np.asarray([str(int(h)) for h in horizon_num.tolist()], dtype=object)

    # Validate finite y and non-negative finite weights
    assert np.all(np.isfinite(y_all)), "Non-finite y_target in train.parquet"
    assert np.all(np.isfinite(w_all)) and np.all(w_all >= 0.0), "Invalid weights in train.parquet"

    X_num_all = np.empty((n_rows, len(EXPECTED_FEATURE_COLS)), dtype=np.float32)
    missing_rates = {}
    for j, c in enumerate(EXPECTED_FEATURE_COLS):
        arr = tbl[c].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        X_num_all[:, j] = arr
        missing_rates[c] = round(float(np.mean(~np.isfinite(arr))), 6)

    del tbl
    gc.collect()
    print(f"Materialized X_num_all {X_num_all.shape} float32. RAM={_ram_mb()}MB", flush=True)

    # Audit unique ts_index groups & horizon distribution
    uniq_ts = np.sort(np.unique(ts_all))
    n_times = int(len(uniq_ts))
    ts_min, ts_max = int(uniq_ts[0]), int(uniq_ts[-1])
    horizon_dist = {str(k): int(v) for k, v in sorted(Counter(horizon_num.tolist()).items())}
    cat_cardinalities = {c: int(len(set(cat_arrays[c].tolist()))) for c in CAT_COLS}

    # Strict group-time split: earliest 85% unique ts_index = dev, last 15% = retrospective lockbox
    i_final = int(math.floor(0.85 * n_times))
    dev_ts = uniq_ts[:i_final]
    lb_ts = uniq_ts[i_final:]
    lb_start = int(lb_ts[0])
    n_dev = len(dev_ts)

    dev_mask_all = ts_all < lb_start
    lb_mask = ts_all >= lb_start
    dev_idx_all = np.nonzero(dev_mask_all)[0]
    lb_idx = np.nonzero(lb_mask)[0]

    # Build 3 expanding group-time outer dev folds + 15% inner dev splits (unknown availability: no horizon purge!)
    folds: list[dict[str, Any]] = []
    for k, (tr_f, va_f) in enumerate([(0.55, 0.70), (0.70, 0.85), (0.85, 1.00)], start=1):
        i_tr = int(math.floor(tr_f * n_dev))
        i_va = n_dev if math.isclose(va_f, 1.0) else int(math.floor(va_f * n_dev))
        tr_end_t = int(dev_ts[i_tr - 1])
        va_start_t = int(dev_ts[i_tr])
        va_end_t = int(dev_ts[i_va - 1])
        tr_idx = np.nonzero(ts_all <= tr_end_t)[0]
        va_idx = np.nonzero((ts_all >= va_start_t) & (ts_all <= va_end_t))[0]

        # Inner 85/15 chronological split inside outer train
        outer_tr_ts = dev_ts[:i_tr]
        i_in = int(math.floor(0.85 * len(outer_tr_ts)))
        in_tr_end_t = int(outer_tr_ts[i_in - 1])
        in_va_start_t = int(outer_tr_ts[i_in])
        in_tr_idx = np.nonzero(ts_all <= in_tr_end_t)[0]
        in_va_idx = np.nonzero((ts_all >= in_va_start_t) & (ts_all <= tr_end_t))[0]
        assert int(ts_all[tr_idx].max()) < int(ts_all[va_idx].min())
        assert int(ts_all[in_tr_idx].max()) < int(ts_all[in_va_idx].min())
        assert int(ts_all[in_va_idx].max()) < int(ts_all[va_idx].min())

        folds.append({
            "id": f"fold_{k}",
            "tr_idx": tr_idx,
            "va_idx": va_idx,
            "in_tr_idx": in_tr_idx,
            "in_va_idx": in_va_idx,
            "train_range": [ts_min, tr_end_t],
            "val_range": [va_start_t, va_end_t],
            "train_count": int(len(tr_idx)),
            "val_count": int(len(va_idx)),
        })

    print(f"Split ready: unique_ts={n_times}, dev_rows={len(dev_idx_all):,}, lockbox_rows={len(lb_idx):,}", flush=True)

    # ------------------------------------------------------------------
    # 1. Baselines on DEV folds: M0 zero, M1 weighted mean, M2 weighted Ridge
    # ------------------------------------------------------------------
    print("\n[1/4] Evaluating zero, mean, and Ridge on dev folds...", flush=True)
    zero_f, mean_f, ridge_f = [], [], []
    for f in folds:
        tr, va = f["tr_idx"], f["va_idx"]
        zero_f.append(compute_competition_metrics(y_all[va], np.zeros(len(va)), w_all[va]))
        wmean = float(np.sum(w_all[tr] * y_all[tr]) / np.sum(w_all[tr]))
        mean_f.append(compute_competition_metrics(y_all[va], np.full(len(va), wmean), w_all[va]))

        # Weighted Ridge on fold-local standardized numeric + horizon + ts_index + sparse OHE cats
        X_tr_r, X_va_r, c_idx_r, _, _ = _build_fold_matrices(
            X_num_all, cat_arrays, horizon_num, ts_all, tr, va, imputation="fold_median"
        )
        # Separate numeric cols vs cat cols
        cat_set = set(c_idx_r)
        num_cols_i = [i for i in range(X_tr_r.shape[1]) if i not in cat_set]
        Xn_tr = X_tr_r[:, num_cols_i].astype(np.float32)
        Xn_va = X_va_r[:, num_cols_i].astype(np.float32)
        mu = np.mean(Xn_tr, axis=0, dtype=np.float64).astype(np.float32)
        sd = np.std(Xn_tr, axis=0, dtype=np.float64).astype(np.float32)
        sd[sd < 1e-8] = 1.0
        Xn_tr = (Xn_tr - mu) / sd
        Xn_va = (Xn_va - mu) / sd
        tr_sp = [sparse.csr_matrix(Xn_tr)]
        va_sp = [sparse.csr_matrix(Xn_va)]
        for ci in c_idx_r:
            tr_codes = X_tr_r[:, ci].astype(np.int64)
            va_codes = X_va_r[:, ci].astype(np.int64)
            vsz = int(max(tr_codes.max(), va_codes.max())) + 1
            tr_sp.append(sparse.csr_matrix((np.ones(len(tr), dtype=np.float32), (np.arange(len(tr)), tr_codes)), shape=(len(tr), vsz)))
            va_sp.append(sparse.csr_matrix((np.ones(len(va), dtype=np.float32), (np.arange(len(va)), va_codes)), shape=(len(va), vsz)))
        S_tr = sparse.hstack(tr_sp, format="csr")
        S_va = sparse.hstack(va_sp, format="csr")
        rg = Ridge(alpha=10.0, fit_intercept=True, solver="lsqr", tol=1e-3, max_iter=150, random_state=SEED)
        rg.fit(S_tr, y_all[tr], sample_weight=w_all[tr])
        clip_r = ClipPolicy.fit(y_all[tr], f["id"], "fit_target_percentile_0p1_99p9_buffer10")
        pr_fin, _ = ClipPolicy.apply(rg.predict(S_va), clip_r)
        ridge_f.append(compute_competition_metrics(y_all[va], pr_fin, w_all[va]))
        del X_tr_r, X_va_r, Xn_tr, Xn_va, S_tr, S_va
        gc.collect()

    dev_baselines = {
        "zero": pool_disjoint_fold_metrics(zero_f),
        "mean": pool_disjoint_fold_metrics(mean_f),
        "ridge": pool_disjoint_fold_metrics(ridge_f),
    }
    for k, v in dev_baselines.items():
        print(f"  [{k}] dev pooled raw_skill={v['pooled']['raw_skill']:+.5f} clipped={v['pooled']['clipped_score']:.5f}", flush=True)

    # ------------------------------------------------------------------
    # 2. E02_KAGGLE: LEGACY_DIAGNOSTIC (full-dev prep/clip + outer-val early stop) on DEV ONLY
    # ------------------------------------------------------------------
    print("\n[2/4] Running E02_KAGGLE LEGACY_DIAGNOSTIC (DEV ONLY)...", flush=True)
    dev_medians = np.zeros(len(EXPECTED_FEATURE_COLS), dtype=np.float32)
    for j in range(len(EXPECTED_FEATURE_COLS)):
        col = X_num_all[dev_idx_all, j]
        fin = col[np.isfinite(col)]
        dev_medians[j] = np.float32(np.median(fin)) if len(fin) > 0 else np.float32(0.0)
    dev_cat_maps = {}
    for c in CAT_COLS:
        uniq = sorted({v for v in set(cat_arrays[c][dev_idx_all].tolist()) if v is not None and v != ""})
        dev_cat_maps[c] = {v: KNOWN_CODE_START + i for i, v in enumerate(uniq)}
    legacy_dev_clip = ClipPolicy.fit(y_all[dev_idx_all], "LEGACY_FULL_DEV", "fit_target_percentile_0p1_99p9_buffer10")

    leg_folds = []
    leg_iters = []
    for f in folds:
        X_tr_l, X_va_l, c_idx_l, fnames_l, _ = _build_fold_matrices(
            X_num_all, cat_arrays, horizon_num, ts_all, f["tr_idx"], f["va_idx"],
            imputation="fold_median", precomputed_medians=dev_medians, precomputed_cat_maps=dev_cat_maps,
        )
        m_leg, bi_leg = _train_lgbm(
            X_tr_l, y_all[f["tr_idx"]], w_all[f["tr_idx"]], c_idx_l, fnames_l,
            X_iv=X_va_l, y_iv=y_all[f["va_idx"]], w_iv=w_all[f["va_idx"]],
        )
        p_leg, _ = ClipPolicy.apply(m_leg.predict(X_va_l, num_iteration=bi_leg, num_threads=THREADS), legacy_dev_clip)
        leg_folds.append(compute_competition_metrics(y_all[f["va_idx"]], p_leg, w_all[f["va_idx"]]))
        leg_iters.append(bi_leg)
        del m_leg, X_tr_l, X_va_l
        gc.collect()
    legacy_diag_pooled = pool_disjoint_fold_metrics(leg_folds)
    print(
        f"  [E02_LEGACY_DEV_DIAGNOSTIC] pooled raw_skill={legacy_diag_pooled['pooled']['raw_skill']:+.5f} "
        f"clipped={legacy_diag_pooled['pooled']['clipped_score']:.5f} iters={leg_iters}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. Strict V2 LightGBM Variants on DEV folds (E02 strict, E03, E04, E05)
    # ------------------------------------------------------------------
    print("\n[3/4] Running strict V2 LightGBM ablations (E02/E03/E04/E05) on dev folds...", flush=True)
    dev_variants: dict[str, Any] = {}
    variant_specs = [
        ("F0_lgbm_strict_median_clip", dict(imputation="fold_median", clip_mode="fit_target_percentile_0p1_99p9_buffer10", include_meta=True, include_time=True, horizon_as_cat=False, add_missing_indicators=False)),
        ("E03_lgbm_native_missing", dict(imputation="native_missing", clip_mode="fit_target_percentile_0p1_99p9_buffer10", include_meta=True, include_time=True, horizon_as_cat=False, add_missing_indicators=False)),
        ("E04_lgbm_no_clip", dict(imputation="fold_median", clip_mode="none", include_meta=True, include_time=True, horizon_as_cat=False, add_missing_indicators=False)),
        ("E05_lgbm_no_meta", dict(imputation="fold_median", clip_mode="fit_target_percentile_0p1_99p9_buffer10", include_meta=False, include_time=True, horizon_as_cat=False, add_missing_indicators=False)),
        ("E05_lgbm_no_time", dict(imputation="fold_median", clip_mode="fit_target_percentile_0p1_99p9_buffer10", include_meta=True, include_time=False, horizon_as_cat=False, add_missing_indicators=False)),
        ("E05_lgbm_horizon_cat", dict(imputation="fold_median", clip_mode="fit_target_percentile_0p1_99p9_buffer10", include_meta=True, include_time=True, horizon_as_cat=True, add_missing_indicators=False)),
    ]
    for vname, kw in variant_specs:
        dev_variants[vname] = _run_lgbm_dev_variant(
            vname, folds, X_num_all, cat_arrays, horizon_num, ts_all, y_all, w_all, **kw
        )

    # Select best LGBM variant strictly on dev pooled raw_skill
    best_lgbm_name = max(dev_variants.keys(), key=lambda k: dev_variants[k]["pooled"]["pooled"]["raw_skill"])
    all_dev_scores = {
        "zero": dev_baselines["zero"]["pooled"]["raw_skill"],
        "mean": dev_baselines["mean"]["pooled"]["raw_skill"],
        "ridge": dev_baselines["ridge"]["pooled"]["raw_skill"],
        best_lgbm_name: dev_variants[best_lgbm_name]["pooled"]["pooled"]["raw_skill"],
    }
    selected_candidate = max(all_dev_scores.keys(), key=lambda k: all_dev_scores[k])
    print(f"\n  DEV-ONLY SELECTION WINNER: {selected_candidate} (best LGBM variant: {best_lgbm_name})", flush=True)

    # ------------------------------------------------------------------
    # 4. Freeze & Evaluate ONCE on Retrospective Lockbox (last 15% ts_index)
    # ------------------------------------------------------------------
    print("\n[4/4] Freezing dev candidate + pre-registered comparators and evaluating ONCE on retrospective lockbox...", flush=True)
    lb_results: dict[str, Any] = {}
    lb_preds_store: dict[str, np.ndarray] = {}

    # Zero & Mean
    p_zero = np.zeros(len(lb_idx), dtype=np.float64)
    lb_preds_store["zero"] = p_zero
    lb_results["zero"] = compute_competition_metrics(y_all[lb_idx], p_zero, w_all[lb_idx])

    wmean_dev = float(np.sum(w_all[dev_idx_all] * y_all[dev_idx_all]) / np.sum(w_all[dev_idx_all]))
    p_mean = np.full(len(lb_idx), wmean_dev, dtype=np.float64)
    lb_preds_store["mean"] = p_mean
    lb_results["mean"] = compute_competition_metrics(y_all[lb_idx], p_mean, w_all[lb_idx])

    # Fit Ridge on full dev
    X_tr_r, X_lb_r, c_idx_r, _, _ = _build_fold_matrices(
        X_num_all, cat_arrays, horizon_num, ts_all, dev_idx_all, lb_idx, imputation="fold_median"
    )
    cat_set = set(c_idx_r)
    num_cols_i = [i for i in range(X_tr_r.shape[1]) if i not in cat_set]
    Xn_tr = X_tr_r[:, num_cols_i].astype(np.float32)
    Xn_lb = X_lb_r[:, num_cols_i].astype(np.float32)
    mu = np.mean(Xn_tr, axis=0, dtype=np.float64).astype(np.float32)
    sd = np.std(Xn_tr, axis=0, dtype=np.float64).astype(np.float32)
    sd[sd < 1e-8] = 1.0
    Xn_tr = (Xn_tr - mu) / sd
    Xn_lb = (Xn_lb - mu) / sd
    tr_sp = [sparse.csr_matrix(Xn_tr)]
    lb_sp = [sparse.csr_matrix(Xn_lb)]
    for ci in c_idx_r:
        tr_codes = X_tr_r[:, ci].astype(np.int64)
        lb_codes = X_lb_r[:, ci].astype(np.int64)
        vsz = int(max(tr_codes.max(), lb_codes.max())) + 1
        tr_sp.append(sparse.csr_matrix((np.ones(len(dev_idx_all), dtype=np.float32), (np.arange(len(dev_idx_all)), tr_codes)), shape=(len(dev_idx_all), vsz)))
        lb_sp.append(sparse.csr_matrix((np.ones(len(lb_idx), dtype=np.float32), (np.arange(len(lb_idx)), lb_codes)), shape=(len(lb_idx), vsz)))
    rg_f = Ridge(alpha=10.0, fit_intercept=True, solver="lsqr", tol=1e-3, max_iter=150, random_state=SEED)
    rg_f.fit(sparse.hstack(tr_sp, format="csr"), y_all[dev_idx_all], sample_weight=w_all[dev_idx_all])
    clip_dev = ClipPolicy.fit(y_all[dev_idx_all], "dev_final_fit", "fit_target_percentile_0p1_99p9_buffer10")
    p_ridge, _ = ClipPolicy.apply(rg_f.predict(sparse.hstack(lb_sp, format="csr")), clip_dev)
    lb_preds_store["ridge"] = p_ridge
    lb_results["ridge"] = compute_competition_metrics(y_all[lb_idx], p_ridge, w_all[lb_idx])
    del X_tr_r, X_lb_r, Xn_tr, Xn_lb, tr_sp, lb_sp
    gc.collect()

    # Evaluate F0 baseline LGBM + best dev-selected LGBM variant (if different) on lockbox
    eval_lgb_names = ["F0_lgbm_strict_median_clip"]
    if best_lgbm_name not in eval_lgb_names:
        eval_lgb_names.append(best_lgbm_name)

    spec_map = dict(variant_specs)
    by_horizon_lockbox: dict[str, dict[str, Any]] = {}
    for lname in eval_lgb_names:
        kw = spec_map[lname]
        fixed_r = dev_variants[lname]["median_best_iteration"]
        X_tr_l, X_lb_l, c_idx_l, fnames_l, _ = _build_fold_matrices(
            X_num_all, cat_arrays, horizon_num, ts_all, dev_idx_all, lb_idx,
            imputation=kw["imputation"], include_meta=kw["include_meta"],
            include_time=kw["include_time"], horizon_as_cat=kw["horizon_as_cat"],
            add_missing_indicators=kw["add_missing_indicators"],
        )
        clip_l = ClipPolicy.fit(y_all[dev_idx_all], f"dev_fit_{lname}", kw["clip_mode"])
        m_fin, _ = _train_lgbm(X_tr_l, y_all[dev_idx_all], w_all[dev_idx_all], c_idx_l, fnames_l, fixed_rounds=fixed_r)
        p_raw = m_fin.predict(X_lb_l, num_iteration=fixed_r, num_threads=THREADS).astype(np.float64)
        p_fin, cstats = ClipPolicy.apply(p_raw, clip_l)
        lb_preds_store[lname] = p_fin
        res_m = compute_competition_metrics(y_all[lb_idx], p_fin, w_all[lb_idx])
        res_m["fixed_rounds"] = fixed_r
        res_m["clip_stats"] = cstats
        lb_results[lname] = res_m

        # Per-horizon lockbox metrics
        h_lb = horizon_num[lb_idx]
        h_slices = {}
        for hv in sorted(set(h_lb.tolist())):
            hm = h_lb == hv
            h_slices[str(hv)] = compute_competition_metrics(y_all[lb_idx][hm], p_fin[hm], w_all[lb_idx][hm])
        by_horizon_lockbox[lname] = h_slices
        print(
            f"  [LOCKBOX {lname}] raw_skill={res_m['raw_skill']:+.5f} clipped={res_m['clipped_score']:.5f} "
            f"rmse={res_m['weighted_rmse']:.5f} rounds={fixed_r}",
            flush=True,
        )
        del m_fin, X_tr_l, X_lb_l
        gc.collect()

    # Paired moving-block temporal bootstrap (B=1000, block=20 ts_index groups)
    boot_lgbm_vs_ridge = paired_moving_block_bootstrap(
        ts_all[lb_idx], y_all[lb_idx], lb_preds_store["ridge"], lb_preds_store[best_lgbm_name], w_all[lb_idx],
        block_length=20, n_replicates=1000, seed=2026,
    )
    boot_lgbm_vs_zero = paired_moving_block_bootstrap(
        ts_all[lb_idx], y_all[lb_idx], lb_preds_store["zero"], lb_preds_store[best_lgbm_name], w_all[lb_idx],
        block_length=20, n_replicates=1000, seed=2026,
    )

    final_report = {
        "schema_version": "2.0",
        "status": "PASS",
        "created_utc": utc_now_iso(),
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "namespace": "KAGGLE_TRAIN_ONLY",
        "exposure_status": "RETROSPECTIVE_HISTORICALLY_EXPOSED",
        "official_constraints_verified": {
            "read_test_parquet": False,
            "generated_submission": False,
            "external_data_used": False,
            "label_availability": "unknown",
            "feature_policy": "row_local_no_target_lags",
            "horizon_interpreted_as_steps": False,
        },
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "lightgbm": lgb.__version__,
            "cpu_threads": THREADS,
            "ram_total_mb": round(psutil.virtual_memory().total / (1024**2), 1),
        },
        "train_schema_audit": {
            "rows": n_rows,
            "feature_count": len(EXPECTED_FEATURE_COLS),
            "unique_ts_index": n_times,
            "ts_index_range": [ts_min, ts_max],
            "ts_index_gaps": int((ts_max - ts_min + 1) - n_times),
            "horizon_distribution": horizon_dist,
            "categorical_cardinalities": cat_cardinalities,
            "mean_feature_missing_rate": round(float(np.mean(list(missing_rates.values()))), 6),
            "max_feature_missing_rate": round(float(np.max(list(missing_rates.values()))), 6),
            "dev_rows": int(len(dev_idx_all)),
            "lockbox_rows": int(len(lb_idx)),
            "dev_ts_range": [int(dev_ts[0]), int(dev_ts[-1])],
            "lockbox_ts_range": [int(lb_ts[0]), int(lb_ts[-1])],
        },
        "dev_baselines": dev_baselines,
        "E02_legacy_diagnostic_dev_only": {
            "scope": "LEGACY_DEVELOPMENT_ONLY_NO_LOCKBOX_NO_EXPORT",
            "best_iterations": leg_iters,
            "pooled": legacy_diag_pooled,
            "delta_strict_F0_minus_legacy_raw_skill": round(
                dev_variants["F0_lgbm_strict_median_clip"]["pooled"]["pooled"]["raw_skill"]
                - legacy_diag_pooled["pooled"]["raw_skill"],
                8,
            ),
        },
        "dev_lgbm_ablations": dev_variants,
        "selected_dev_candidate": selected_candidate,
        "selected_best_lgbm_variant": best_lgbm_name,
        "retrospective_lockbox": lb_results,
        "retrospective_lockbox_by_horizon": by_horizon_lockbox,
        "paired_block_bootstrap": {
            f"{best_lgbm_name}_vs_ridge": boot_lgbm_vs_ridge,
            f"{best_lgbm_name}_vs_zero": boot_lgbm_vs_zero,
        },
    }
    atomic_write_json(out_dir / "k1_kaggle_train_only_results.json", final_report)
    print(f"K1 COMPLETE in {final_report['elapsed_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
