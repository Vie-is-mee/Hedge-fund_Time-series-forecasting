"""Kaggle Kernel K1C — RT-07 Cold-Eyed Audit Addendum on KAGGLE_TRAIN_ONLY (train.parquet ONLY).

Addresses two cold-eyed audit findings discovered in K1 v1:
1. RT-07 (HIGH): In ts-forecasting train.parquet, mean(weight) ~ 1.5e7 (sum_w ~ 3.5e13),
   which made unnormalized sklearn Ridge(alpha in [1, 10, 100]) degenerate to unregularized OLS.
   Here we normalize training weights to mean 1.0 (w_fit = w_tr / mean(w_tr)) and tune
   scale-invariant L2 strength alpha = n_tr * lam on Fold 1 inner-dev across 7 log-spaced lambdas,
   then evaluate on identical 3 dev folds and identical retrospective lockbox + paired block bootstrap vs F0.
2. Per-column unseen-category churn audit: breaks down the ~74–77% unseen category rate
   across code, sub_code, and sub_category individually (aggregate counts only, zero raw values).
3. Weight-normalized LightGBM sensitivity (DEV ONLY): tests mean-1 normalized training weights
   so legacy lambda_l1=1.0, lambda_l2=1.0, min_sum_hessian_in_leaf=10.0 operate at nominal scale.

STRICT OFFICIAL CONSTRAINTS:
- enable_internet=False, is_private=True, reads ONLY train.parquet, NEVER test.parquet, ZERO submissions.
"""

from __future__ import annotations

import gc
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import psutil
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.linear_model import Ridge

from forecast_lab.contracts import (
    assert_predictor_allowlist_safe,
    atomic_write_json,
    sha256_file,
    utc_now_iso,
)
from forecast_lab.diagnostics.bootstrap_drift import paired_moving_block_bootstrap
from forecast_lab.evaluation.metrics import compute_competition_metrics, pool_disjoint_fold_metrics
from forecast_lab.features.preprocessor import KNOWN_CODE_START, MISSING_CODE, UNK_CODE, ClipPolicy

CAT_COLS = ["code", "sub_code", "sub_category"]
META_COLS = ["id", "code", "sub_code", "sub_category", "horizon", "ts_index"]
TARGET_COL = "y_target"
WEIGHT_COL = "weight"

SEED = 42
THREADS = min(4, os.cpu_count() or 4)
MAX_ROUNDS = 1500
PATIENCE = 80
MIN_DATA_IN_LEAF = 500
BOOTSTRAP_REPS = 1000


def _find_train_parquet() -> Path | None:
    for cand in [
        Path("/kaggle/input/ts-forecasting/train.parquet"),
        Path("/kaggle/input/competitions/ts-forecasting/train.parquet"),
        Path("/kaggle/input/hedge-fund-time-series-forecasting/train.parquet"),
    ]:
        if cand.exists():
            return cand
    kinput = Path("/kaggle/input")
    if kinput.exists():
        for p in sorted(kinput.rglob("train.parquet")):
            return p
    return None


def _ram_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)


def _compact_string_column(col: pa.ChunkedArray) -> tuple[list[str], np.ndarray]:
    arr = pc.cast(col, pa.string()).combine_chunks()
    is_empty = pc.equal(arr, "")
    arr_clean = pc.if_else(is_empty, pa.scalar(None, type=pa.string()), arr)
    dict_arr = pc.dictionary_encode(arr_clean)
    vocab = [str(v) for v in dict_arr.dictionary.to_pylist()]
    idx_np = dict_arr.indices.to_numpy(zero_copy_only=False)
    if dict_arr.null_count > 0:
        valid_mask = pc.is_valid(dict_arr).to_numpy(zero_copy_only=False).astype(bool)
        codes = np.full(len(arr), -1, dtype=np.int32)
        codes[valid_mask] = idx_np[valid_mask].astype(np.int32, copy=False)
    else:
        codes = idx_np.astype(np.int32, copy=True)
    return vocab, codes


def _build_train_only_cat_lut(vocab: list[str], raw_codes: np.ndarray, train_idx: np.ndarray) -> tuple[np.ndarray, int]:
    u_tr = np.unique(raw_codes[train_idx])
    u_tr_valid = [int(u) for u in u_tr.tolist() if u >= 0]
    u_tr_sorted = sorted(u_tr_valid, key=lambda u: vocab[u])
    lut = np.full(len(vocab) + 1, float(UNK_CODE), dtype=np.float32)
    lut[0] = float(MISSING_CODE)
    for rank, u in enumerate(u_tr_sorted):
        lut[u + 1] = float(KNOWN_CODE_START + rank)
    return lut, len(u_tr_sorted)


def _build_fold_matrices(
    X_num_all: np.ndarray,
    feature_cols: list[str],
    cat_store: dict[str, tuple[list[str], np.ndarray]],
    horizon_num: np.ndarray,
    ts_all: np.ndarray,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    *,
    horizon_as_cat: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[int], list[str]]:
    X_tr_num = X_num_all[train_idx].copy()
    X_ev_num = X_num_all[eval_idx].copy()
    n_num = X_tr_num.shape[1]
    X_tr_num[~np.isfinite(X_tr_num)] = np.nan
    X_ev_num[~np.isfinite(X_ev_num)] = np.nan

    for j in range(n_num):
        col = X_tr_num[:, j]
        fin = col[np.isfinite(col)]
        m = np.float32(np.median(fin)) if len(fin) > 0 else np.float32(0.0)
        mtr = np.isnan(col)
        if np.any(mtr):
            X_tr_num[mtr, j] = m
        mev = np.isnan(X_ev_num[:, j])
        if np.any(mev):
            X_ev_num[mev, j] = m

    tr_blocks: list[np.ndarray] = [X_tr_num]
    ev_blocks: list[np.ndarray] = [X_ev_num]
    feat_names = list(feature_cols)

    cat_cols_used = list(CAT_COLS) + (["horizon"] if horizon_as_cat else [])
    tr_c = np.empty((len(train_idx), len(cat_cols_used)), dtype=np.float32)
    ev_c = np.empty((len(eval_idx), len(cat_cols_used)), dtype=np.float32)
    for j, c in enumerate(cat_cols_used):
        vocab, raw_codes = cat_store[c]
        lut, _ = _build_train_only_cat_lut(vocab, raw_codes, train_idx)
        tr_c[:, j] = lut[raw_codes[train_idx] + 1]
        ev_c[:, j] = lut[raw_codes[eval_idx] + 1]
    start_idx = len(feat_names)
    tr_blocks.append(tr_c)
    ev_blocks.append(ev_c)
    cat_indices = [start_idx + k for k in range(len(cat_cols_used))]
    feat_names.extend([f"{c}__cat" for c in cat_cols_used])

    if not horizon_as_cat:
        tr_blocks.append(horizon_num[train_idx].astype(np.float32).reshape(-1, 1))
        ev_blocks.append(horizon_num[eval_idx].astype(np.float32).reshape(-1, 1))
        feat_names.append("horizon")

    tr_blocks.append(ts_all[train_idx].astype(np.float32).reshape(-1, 1))
    ev_blocks.append(ts_all[eval_idx].astype(np.float32).reshape(-1, 1))
    feat_names.append("ts_index")

    X_tr = np.hstack(tr_blocks).astype(np.float32, copy=False)
    X_ev = np.hstack(ev_blocks).astype(np.float32, copy=False)
    del X_tr_num, X_ev_num, tr_blocks, ev_blocks
    return X_tr, X_ev, cat_indices, feat_names


def _fit_predict_ridge_normalized(
    X_tr_r: np.ndarray,
    X_ev_r: np.ndarray,
    c_idx_r: list[int],
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    lam_per_sample: float,
) -> tuple[np.ndarray, float]:
    """Scale-invariant weighted Ridge: w_fit = w_tr / mean(w_tr), alpha = n_tr * lam_per_sample."""
    cat_set = set(c_idx_r)
    num_cols_i = [i for i in range(X_tr_r.shape[1]) if i not in cat_set]
    Xn_tr = X_tr_r[:, num_cols_i].astype(np.float32, copy=True)
    Xn_ev = X_ev_r[:, num_cols_i].astype(np.float32, copy=True)
    mu = np.mean(Xn_tr, axis=0, dtype=np.float64).astype(np.float32)
    sd = np.std(Xn_tr, axis=0, dtype=np.float64).astype(np.float32)
    sd[sd < 1e-8] = 1.0
    Xn_tr -= mu
    Xn_tr /= sd
    Xn_ev -= mu
    Xn_ev /= sd

    n_tr = len(y_tr)
    n_ev = X_ev_r.shape[0]
    tr_sp = [sparse.csr_matrix(Xn_tr)]
    ev_sp = [sparse.csr_matrix(Xn_ev)]
    for ci in c_idx_r:
        tr_codes = X_tr_r[:, ci].astype(np.int64)
        ev_codes = X_ev_r[:, ci].astype(np.int64)
        vsz = max(KNOWN_CODE_START, int(tr_codes.max()) + 1)
        assert int(ev_codes.max()) < vsz
        tr_sp.append(sparse.csr_matrix((np.ones(n_tr, dtype=np.float32), (np.arange(n_tr), tr_codes)), shape=(n_tr, vsz)))
        ev_sp.append(sparse.csr_matrix((np.ones(n_ev, dtype=np.float32), (np.arange(n_ev), ev_codes)), shape=(n_ev, vsz)))
    S_tr = sparse.hstack(tr_sp, format="csr")
    S_ev = sparse.hstack(ev_sp, format="csr")
    del Xn_tr, Xn_ev, tr_sp, ev_sp

    w_norm = (w_tr / float(np.mean(w_tr))).astype(np.float64)
    eff_alpha = float(n_tr) * float(lam_per_sample)
    rg = Ridge(alpha=eff_alpha, fit_intercept=True, solver="lsqr", tol=1e-4, max_iter=200, random_state=SEED)
    rg.fit(S_tr, y_tr, sample_weight=w_norm)
    preds = rg.predict(S_ev).astype(np.float64)
    coef_l2 = float(np.linalg.norm(rg.coef_))
    del S_tr, S_ev, rg
    return preds, coef_l2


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
        "min_data_in_leaf": MIN_DATA_IN_LEAF,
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
        X_tr, label=y_tr, weight=w_tr, feature_name=feat_names,
        categorical_feature=cat_indices if cat_indices else "auto",
        params=ds_params, free_raw_data=True,
    )
    if fixed_rounds is not None:
        m = lgb.train(params, ds_tr, num_boost_round=max(1, int(fixed_rounds)))
        del ds_tr
        return m, max(1, int(fixed_rounds))
    assert X_iv is not None and y_iv is not None and w_iv is not None
    ds_iv = lgb.Dataset(
        X_iv, label=y_iv, weight=w_iv, feature_name=feat_names,
        categorical_feature=cat_indices if cat_indices else "auto",
        params=ds_params, reference=ds_tr, free_raw_data=True,
    )
    m = lgb.train(
        params, ds_tr, num_boost_round=MAX_ROUNDS,
        valid_sets=[ds_iv], valid_names=["val"],
        callbacks=[lgb.early_stopping(PATIENCE, verbose=False)],
    )
    bi = max(1, int(m.best_iteration or MAX_ROUNDS))
    del ds_iv, ds_tr
    return m, bi


def main() -> None:
    out_dir = Path("/kaggle/working")
    t_all = time.perf_counter()
    train_path = _find_train_parquet()
    if train_path is None:
        raise RuntimeError("train.parquet not mounted")
    assert train_path.name == "train.parquet"
    train_sha16 = sha256_file(train_path)[:16]

    pf = pq.ParquetFile(train_path)
    schema_cols = list(pf.schema_arrow.names)
    del pf
    feature_cols = [c for c in schema_cols if c.startswith("feature_")]
    assert_predictor_allowlist_safe(feature_cols)

    tbl = pq.read_table(train_path, columns=META_COLS + feature_cols + [TARGET_COL, WEIGHT_COL])
    n_rows = int(tbl.num_rows)
    ts_all = pc.cast(tbl["ts_index"], pa.int64()).to_numpy(zero_copy_only=False).astype(np.int64, copy=True)
    y_all = pc.cast(tbl[TARGET_COL], pa.float64()).to_numpy(zero_copy_only=False).astype(np.float64, copy=True)
    w_all = pc.cast(tbl[WEIGHT_COL], pa.float64()).to_numpy(zero_copy_only=False).astype(np.float64, copy=True)
    horizon_num = pc.cast(tbl["horizon"], pa.int32()).to_numpy(zero_copy_only=False).astype(np.int32, copy=True)

    cat_store: dict[str, tuple[list[str], np.ndarray]] = {}
    for c in CAT_COLS:
        cat_store[c] = _compact_string_column(tbl[c])
    cat_store["horizon"] = _compact_string_column(pc.cast(tbl["horizon"], pa.string()))

    X_num_all = np.empty((n_rows, len(feature_cols)), dtype=np.float32)
    for j, c in enumerate(feature_cols):
        X_num_all[:, j] = pc.cast(tbl[c], pa.float32()).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    del tbl
    gc.collect()
    print(f"Loaded train.parquet rows={n_rows:,} sha16={train_sha16} RAM={_ram_mb()}MB", flush=True)

    # Identical split to K1 v1
    uniq_ts = np.sort(np.unique(ts_all))
    n_times = int(len(uniq_ts))
    i_final = int(math.floor(0.85 * n_times))
    dev_ts = uniq_ts[:i_final]
    lb_ts = uniq_ts[i_final:]
    lb_start = int(lb_ts[0])
    n_dev = len(dev_ts)
    dev_idx_all = np.nonzero(ts_all < lb_start)[0]
    lb_idx = np.nonzero(ts_all >= lb_start)[0]

    folds: list[dict[str, Any]] = []
    for k, (tr_f, va_f) in enumerate([(0.55, 0.70), (0.70, 0.85), (0.85, 1.00)], start=1):
        i_tr = int(math.floor(tr_f * n_dev))
        i_va = n_dev if math.isclose(va_f, 1.0) else int(math.floor(va_f * n_dev))
        tr_end_t = int(dev_ts[i_tr - 1])
        va_start_t = int(dev_ts[i_tr])
        va_end_t = int(dev_ts[i_va - 1])
        tr_idx = np.nonzero(ts_all <= tr_end_t)[0]
        va_idx = np.nonzero((ts_all >= va_start_t) & (ts_all <= va_end_t))[0]
        outer_tr_ts = dev_ts[:i_tr]
        i_in = int(math.floor(0.85 * len(outer_tr_ts)))
        in_tr_idx = np.nonzero(ts_all <= int(outer_tr_ts[i_in - 1]))[0]
        in_va_idx = np.nonzero((ts_all >= int(outer_tr_ts[i_in])) & (ts_all <= tr_end_t))[0]
        folds.append({"id": f"fold_{k}", "tr_idx": tr_idx, "va_idx": va_idx, "in_tr_idx": in_tr_idx, "in_va_idx": in_va_idx})

    # 1. Per-column unseen category churn audit (aggregate counts ONLY, zero raw values!)
    print("\n[1/4] Per-column categorical churn audit (code / sub_code / sub_category)...", flush=True)
    cat_churn_audit: dict[str, Any] = {}
    for split_name, tr_i, ev_i in [(f["id"], f["tr_idx"], f["va_idx"]) for f in folds] + [("lockbox", dev_idx_all, lb_idx)]:
        per_col = {}
        any_unseen = np.zeros(len(ev_i), dtype=bool)
        for c in CAT_COLS:
            vocab, raw_codes = cat_store[c]
            lut, n_known_tr = _build_train_only_cat_lut(vocab, raw_codes, tr_i)
            ev_enc = lut[raw_codes[ev_i] + 1]
            unseen_mask = ev_enc < float(KNOWN_CODE_START)
            any_unseen |= unseen_mask
            n_ev_distinct = int(len(np.unique(raw_codes[ev_i])))
            n_ev_unseen_distinct = int(len(np.unique(raw_codes[ev_i][unseen_mask]))) if np.any(unseen_mask) else 0
            per_col[c] = {
                "train_distinct": n_known_tr,
                "eval_distinct": n_ev_distinct,
                "eval_unseen_distinct": n_ev_unseen_distinct,
                "eval_unseen_rows": int(np.sum(unseen_mask)),
                "eval_unseen_row_rate": round(float(np.mean(unseen_mask)), 6),
            }
        per_col["any_cat_unseen_rows"] = int(np.sum(any_unseen))
        per_col["any_cat_unseen_row_rate"] = round(float(np.mean(any_unseen)), 6)
        cat_churn_audit[split_name] = per_col
        print(
            f"  [{split_name:7s}] code_unseen={per_col['code']['eval_unseen_row_rate']:.4f} "
            f"sub_code_unseen={per_col['sub_code']['eval_unseen_row_rate']:.4f} "
            f"sub_cat_unseen={per_col['sub_category']['eval_unseen_row_rate']:.4f} "
            f"any={per_col['any_cat_unseen_row_rate']:.4f}",
            flush=True,
        )

    # 2. Weight distribution audit (aggregate quantiles only)
    w_audit = {
        "mean_all": float(np.mean(w_all)),
        "std_all": float(np.std(w_all)),
        "p50": float(np.percentile(w_all, 50)),
        "p95": float(np.percentile(w_all, 95)),
        "p99": float(np.percentile(w_all, 99)),
        "max": float(np.max(w_all)),
        "zero_count": int(np.sum(w_all == 0.0)),
    }
    print(f"  Weight scale audit: mean={w_audit['mean_all']:.3e}, p50={w_audit['p50']:.3e}, max={w_audit['max']:.3e}", flush=True)

    # 3. RT-07 Fix: Scale-invariant weight-normalized Ridge
    print("\n[2/4] Tuning & evaluating scale-invariant weight-normalized Ridge (RT-07 fix)...", flush=True)
    X_itr_r, X_iva_r, c_idx_ri, _ = _build_fold_matrices(
        X_num_all, feature_cols, cat_store, horizon_num, ts_all,
        folds[0]["in_tr_idx"], folds[0]["in_va_idx"], horizon_as_cat=True,
    )
    lam_grid = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
    lam_scores: dict[str, dict[str, float]] = {}
    clip_ri = ClipPolicy.fit(y_all[folds[0]["in_tr_idx"]], "fold_1_inner", "fit_target_percentile_0p1_99p9_buffer10")
    for lam in lam_grid:
        pr_in, c_l2 = _fit_predict_ridge_normalized(
            X_itr_r, X_iva_r, c_idx_ri, y_all[folds[0]["in_tr_idx"]], w_all[folds[0]["in_tr_idx"]], lam_per_sample=lam
        )
        pr_c, _ = ClipPolicy.apply(pr_in, clip_ri)
        sc = compute_competition_metrics(y_all[folds[0]["in_va_idx"]], pr_c, w_all[folds[0]["in_va_idx"]])
        lam_scores[str(lam)] = {"raw_skill": round(float(sc["raw_skill"]), 8), "coef_l2": round(c_l2, 8)}
        print(f"    lam={lam:<6g} -> inner_raw_skill={sc['raw_skill']:+.6f}, ||coef||_2={c_l2:.6f}", flush=True)
    best_lam = max(lam_grid, key=lambda l: lam_scores[str(l)]["raw_skill"])
    del X_itr_r, X_iva_r
    gc.collect()
    print(f"  Selected scale-invariant lam_per_sample={best_lam}", flush=True)

    ridge_dev_folds = []
    for f in folds:
        X_tr_r, X_va_r, c_idx_r, _ = _build_fold_matrices(
            X_num_all, feature_cols, cat_store, horizon_num, ts_all, f["tr_idx"], f["va_idx"], horizon_as_cat=True
        )
        pr_raw, _ = _fit_predict_ridge_normalized(X_tr_r, X_va_r, c_idx_r, y_all[f["tr_idx"]], w_all[f["tr_idx"]], lam_per_sample=best_lam)
        clip_r = ClipPolicy.fit(y_all[f["tr_idx"]], f["id"], "fit_target_percentile_0p1_99p9_buffer10")
        pr_fin, _ = ClipPolicy.apply(pr_raw, clip_r)
        ridge_dev_folds.append(compute_competition_metrics(y_all[f["va_idx"]], pr_fin, w_all[f["va_idx"]]))
        del X_tr_r, X_va_r
        gc.collect()
    ridge_dev_pooled = pool_disjoint_fold_metrics(ridge_dev_folds)
    print(
        f"  [FIXED Ridge] dev pooled raw_skill={ridge_dev_pooled['pooled']['raw_skill']:+.6f} "
        f"clipped={ridge_dev_pooled['pooled']['clipped_score']:.6f} "
        f"per_fold={[round(m['raw_skill'], 5) for m in ridge_dev_folds]}",
        flush=True,
    )

    # Lockbox evaluation for fixed Ridge + F0 exact verification + bootstrap
    X_tr_r, X_lb_r, c_idx_r, _ = _build_fold_matrices(
        X_num_all, feature_cols, cat_store, horizon_num, ts_all, dev_idx_all, lb_idx, horizon_as_cat=True
    )
    p_ridge_lb_raw, lb_coef_l2 = _fit_predict_ridge_normalized(
        X_tr_r, X_lb_r, c_idx_r, y_all[dev_idx_all], w_all[dev_idx_all], lam_per_sample=best_lam
    )
    clip_dev = ClipPolicy.fit(y_all[dev_idx_all], "dev_final_fit", "fit_target_percentile_0p1_99p9_buffer10")
    p_ridge_lb, _ = ClipPolicy.apply(p_ridge_lb_raw, clip_dev)
    ridge_lb_metrics = compute_competition_metrics(y_all[lb_idx], p_ridge_lb, w_all[lb_idx])
    del X_tr_r, X_lb_r
    gc.collect()
    print(
        f"  [LOCKBOX FIXED Ridge] raw_skill={ridge_lb_metrics['raw_skill']:+.6f} "
        f"clipped={ridge_lb_metrics['clipped_score']:.6f} rmse={ridge_lb_metrics['weighted_rmse']:.6f} ||coef||_2={lb_coef_l2:.6f}",
        flush=True,
    )

    # Verify exact F0 lockbox reproduction (fixed rounds=31 from K1 dev median)
    print("\n[3/4] Re-verifying F0 lockbox (rounds=31) & paired block bootstrap vs FIXED Ridge...", flush=True)
    X_tr_f0, X_lb_f0, c_idx_f0, fnames_f0 = _build_fold_matrices(
        X_num_all, feature_cols, cat_store, horizon_num, ts_all, dev_idx_all, lb_idx, horizon_as_cat=False
    )
    m_f0, _ = _train_lgbm(X_tr_f0, y_all[dev_idx_all], w_all[dev_idx_all], c_idx_f0, fnames_f0, fixed_rounds=31)
    p_f0_lb, _ = ClipPolicy.apply(m_f0.predict(X_lb_f0, num_iteration=31, num_threads=THREADS).astype(np.float64), clip_dev)
    f0_lb_metrics = compute_competition_metrics(y_all[lb_idx], p_f0_lb, w_all[lb_idx])
    del m_f0, X_tr_f0, X_lb_f0
    gc.collect()
    print(
        f"  [LOCKBOX F0 check] raw_skill={f0_lb_metrics['raw_skill']:+.6f} clipped={f0_lb_metrics['clipped_score']:.6f}",
        flush=True,
    )

    boot_f0_vs_fixed_ridge = paired_moving_block_bootstrap(
        ts_all[lb_idx], y_all[lb_idx], p_ridge_lb, p_f0_lb, w_all[lb_idx],
        block_length=20, n_replicates=BOOTSTRAP_REPS, seed=2026,
    )
    boot_fixed_ridge_vs_zero = paired_moving_block_bootstrap(
        ts_all[lb_idx], y_all[lb_idx], np.zeros(len(lb_idx)), p_ridge_lb, w_all[lb_idx],
        block_length=20, n_replicates=BOOTSTRAP_REPS, seed=2026,
    )
    print(f"  Bootstrap F0 vs FIXED Ridge: {boot_f0_vs_fixed_ridge}", flush=True)
    print(f"  Bootstrap FIXED Ridge vs zero: {boot_fixed_ridge_vs_zero}", flush=True)

    # 4. Sensitivity (DEV ONLY): LightGBM with mean-1 normalized training weights (nominal L1/L2/hessian active)
    print("\n[4/4] Running DEV-ONLY sensitivity: E08_lgbm_norm_weights (mean-1 normalized training weights)...", flush=True)
    norm_lgb_folds = []
    norm_lgb_iters = []
    for f in folds:
        X_itr, X_iva, c_idx, fnames = _build_fold_matrices(
            X_num_all, feature_cols, cat_store, horizon_num, ts_all, f["in_tr_idx"], f["in_va_idx"], horizon_as_cat=False
        )
        w_itr_n = w_all[f["in_tr_idx"]] / float(np.mean(w_all[f["in_tr_idx"]]))
        w_iva_n = w_all[f["in_va_idx"]] / float(np.mean(w_all[f["in_va_idx"]]))
        m_in, bi = _train_lgbm(X_itr, y_all[f["in_tr_idx"]], w_itr_n, c_idx, fnames, X_iv=X_iva, y_iv=y_all[f["in_va_idx"]], w_iv=w_iva_n)
        del m_in, X_itr, X_iva
        gc.collect()
        norm_lgb_iters.append(bi)

        X_tr, X_va, c_idx2, fnames2 = _build_fold_matrices(
            X_num_all, feature_cols, cat_store, horizon_num, ts_all, f["tr_idx"], f["va_idx"], horizon_as_cat=False
        )
        w_tr_n = w_all[f["tr_idx"]] / float(np.mean(w_all[f["tr_idx"]]))
        m_out, _ = _train_lgbm(X_tr, y_all[f["tr_idx"]], w_tr_n, c_idx2, fnames2, fixed_rounds=bi)
        clip_l = ClipPolicy.fit(y_all[f["tr_idx"]], f["id"], "fit_target_percentile_0p1_99p9_buffer10")
        p_fin, _ = ClipPolicy.apply(m_out.predict(X_va, num_iteration=bi, num_threads=THREADS).astype(np.float64), clip_l)
        # Evaluate strictly on ORIGINAL unmodified weights w_all[va]
        norm_lgb_folds.append(compute_competition_metrics(y_all[f["va_idx"]], p_fin, w_all[f["va_idx"]]))
        del m_out, X_tr, X_va
        gc.collect()
    norm_lgb_pooled = pool_disjoint_fold_metrics(norm_lgb_folds)
    print(
        f"  [E08_lgbm_norm_weights DEV] raw_skill={norm_lgb_pooled['pooled']['raw_skill']:+.6f} "
        f"clipped={norm_lgb_pooled['pooled']['clipped_score']:.6f} iters={norm_lgb_iters} "
        f"per_fold={[round(m['raw_skill'], 5) for m in norm_lgb_folds]}",
        flush=True,
    )

    assert len(list(out_dir.glob("submission*.csv"))) == 0
    report = {
        "schema_version": "2.0",
        "status": "PASS",
        "created_utc": utc_now_iso(),
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "namespace": "KAGGLE_TRAIN_ONLY",
        "exposure_status": "RETROSPECTIVE_HISTORICALLY_EXPOSED",
        "train_parquet_sha256_prefix": train_sha16,
        "official_constraints_verified": {
            "read_test_parquet": False,
            "generated_submission": False,
            "external_data_used": False,
            "horizon_interpreted_as_steps": False,
        },
        "weight_scale_audit": w_audit,
        "per_column_category_churn_audit": cat_churn_audit,
        "rt07_ridge_normalized_fix": {
            "inner_dev_lam_grid": lam_scores,
            "selected_lam_per_sample": best_lam,
            "dev_pooled": ridge_dev_pooled,
            "dev_per_fold": ridge_dev_folds,
            "lockbox_metrics": ridge_lb_metrics,
            "lockbox_coef_l2": round(lb_coef_l2, 8),
        },
        "f0_lockbox_reproduction_check": f0_lb_metrics,
        "paired_block_bootstrap": {
            "F0_vs_fixed_ridge": boot_f0_vs_fixed_ridge,
            "fixed_ridge_vs_zero": boot_fixed_ridge_vs_zero,
        },
        "e08_lgbm_norm_weights_dev_sensitivity": {
            "scope": "DEV_ONLY_SENSITIVITY",
            "best_iterations": norm_lgb_iters,
            "pooled": norm_lgb_pooled,
            "per_fold": norm_lgb_folds,
        },
    }
    atomic_write_json(out_dir / "k1c_ridge_fix_and_audit_results.json", report)
    print(f"K1C COMPLETE in {report['elapsed_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
