"""Kaggle Kernel K1 — KAGGLE_TRAIN_ONLY Retrospective Research (E02, E03, E04, E05, E06, E07 + Lockbox).

STRICT OFFICIAL CONSTRAINTS ENFORCED:
- Namespace: KAGGLE_TRAIN_ONLY (enable_internet=False, zero external data).
- Reads ONLY train.parquet. NEVER opens test.parquet. NEVER generates submission*.csv.
- horizon codes (e.g. 1/3/10/25) are treated strictly as categories, NEVER ts_index lead steps.
- label_availability = 'unknown'; features policy = 'row_local' (ZERO target lags, ZERO horizon purging).
- NEVER prints raw private rows; logs aggregate statistics, counts, hashes, and metrics only.
- Lockbox (last 15% unique ts_index) is explicitly labeled RETROSPECTIVE_HISTORICALLY_EXPOSED.
"""

from __future__ import annotations

import gc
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
MAX_ROUNDS = int(os.environ.get("K1_MAX_ROUNDS", "1500"))
PATIENCE = int(os.environ.get("K1_PATIENCE", "80"))
MIN_DATA_IN_LEAF = int(os.environ.get("K1_MIN_DATA_IN_LEAF", "500"))
HISTOGRAM_POOL_MB = int(os.environ.get("K1_HIST_POOL_MB", "512"))
BOOTSTRAP_REPS = int(os.environ.get("K1_BOOTSTRAP_REPS", "1000"))
MIN_SLICE_SUPPORT = 100


def _find_train_parquet() -> Path | None:
    override = os.environ.get("K1_TRAIN_PARQUET_OVERRIDE")
    if override:
        p = Path(override)
        if p.exists() and p.name == "train.parquet":
            return p
        return None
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
    """Store a string/categorical Arrow column compactly as (vocab, int32 raw_codes).

    Nulls and empty strings "" are encoded as -1. Non-empty strings map to indices [0..len(vocab)-1].
    IMPORTANT: This is purely a lossless storage compression! Inside every fold, train-only
    encoding builds a fresh lookup table ONLY from raw_codes present in train_idx, sorted by
    their actual string value, mapping any unseen eval code to UNK_CODE (1) and -1 to MISSING_CODE (0).
    This is bit-for-bit identical to fitting on raw strings inside each fold, while using 20x less RAM.
    """
    arr = pc.cast(col, pa.string()).combine_chunks()
    # Replace empty string "" with null so both map cleanly to -1
    is_empty = pc.equal(arr, "")
    arr_clean = pc.if_else(is_empty, pa.scalar(None, type=pa.string()), arr)
    dict_arr = pc.dictionary_encode(arr_clean)
    vocab = [str(v) for v in dict_arr.dictionary.to_pylist()]
    idx_np = dict_arr.indices.to_numpy(zero_copy_only=False)
    # PyArrow DictionaryArray uses null mask for missing values
    if dict_arr.null_count > 0:
        valid_mask = pc.is_valid(dict_arr).to_numpy(zero_copy_only=False).astype(bool)
        codes = np.full(len(arr), -1, dtype=np.int32)
        codes[valid_mask] = idx_np[valid_mask].astype(np.int32, copy=False)
    else:
        codes = idx_np.astype(np.int32, copy=True)
    return vocab, codes


def _build_train_only_cat_lut(
    vocab: list[str],
    raw_codes: np.ndarray,
    train_idx: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Build a train-only lookup table mapping (raw_code + 1) -> float32 categorical code.

    - raw_code == -1 (null/empty) -> index 0 -> MISSING_CODE (0)
    - raw_code seen in train_idx  -> KNOWN_CODE_START + alphabetical_rank_of_string
    - raw_code NOT in train_idx   -> UNK_CODE (1)
    """
    u_tr = np.unique(raw_codes[train_idx])
    u_tr_valid = [int(u) for u in u_tr.tolist() if u >= 0]
    # Sort strictly by actual string value for deterministic equivalence to string vocab sort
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
    imputation: str = "fold_median",
    include_meta: bool = True,
    include_time: bool = True,
    include_horizon: bool = True,
    horizon_as_cat: bool = False,
    add_missing_indicators: bool = False,
    precomputed_medians: np.ndarray | None = None,
    precomputed_luts: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int], list[str], np.ndarray, np.ndarray]:
    """Assemble fold-local float32 train & eval matrices with strict train-only stats.

    Also returns `ev_has_unseen_or_missing_cat` boolean mask over `eval_idx` for slice diagnostics.
    """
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
    ind_names: list[str] = []
    if add_missing_indicators:
        # Select columns with >0 missing values strictly on train_idx to avoid zero-variance bloat
        miss_col_idx = [j for j in range(n_num) if bool(np.any(np.isnan(X_tr_num[:, j])))]
        if miss_col_idx:
            tr_ind = np.isnan(X_tr_num[:, miss_col_idx]).astype(np.float32)
            ev_ind = np.isnan(X_ev_num[:, miss_col_idx]).astype(np.float32)
            ind_names = [f"{feature_cols[j]}__isna" for j in miss_col_idx]

    if imputation == "fold_median":
        for j in range(n_num):
            m = medians[j]
            mask_tr = np.isnan(X_tr_num[:, j])
            if np.any(mask_tr):
                X_tr_num[mask_tr, j] = m
            mask_ev = np.isnan(X_ev_num[:, j])
            if np.any(mask_ev):
                X_ev_num[mask_ev, j] = m

    tr_blocks: list[np.ndarray] = [X_tr_num]
    ev_blocks: list[np.ndarray] = [X_ev_num]
    feat_names = list(feature_cols)
    if tr_ind is not None and ev_ind is not None:
        tr_blocks.append(tr_ind)
        ev_blocks.append(ev_ind)
        feat_names.extend(ind_names)

    cat_cols_used: list[str] = []
    if include_meta:
        cat_cols_used.extend(CAT_COLS)
    if include_horizon and horizon_as_cat:
        cat_cols_used.append("horizon")

    cat_indices: list[int] = []
    ev_unseen_or_missing_cat = np.zeros(len(eval_idx), dtype=bool)
    if cat_cols_used:
        tr_c = np.empty((len(train_idx), len(cat_cols_used)), dtype=np.float32)
        ev_c = np.empty((len(eval_idx), len(cat_cols_used)), dtype=np.float32)
        for j, c in enumerate(cat_cols_used):
            vocab, raw_codes = cat_store[c]
            if precomputed_luts is not None and c in precomputed_luts:
                lut = precomputed_luts[c]
            else:
                lut, _ = _build_train_only_cat_lut(vocab, raw_codes, train_idx)
            tr_c[:, j] = lut[raw_codes[train_idx] + 1]
            ev_encoded = lut[raw_codes[eval_idx] + 1]
            ev_c[:, j] = ev_encoded
            if c in CAT_COLS:
                ev_unseen_or_missing_cat |= ev_encoded < float(KNOWN_CODE_START)
        start_idx = len(feat_names)
        tr_blocks.append(tr_c)
        ev_blocks.append(ev_c)
        for k, c in enumerate(cat_cols_used):
            feat_names.append(f"{c}__cat")
            cat_indices.append(start_idx + k)

    if include_horizon and not horizon_as_cat:
        tr_blocks.append(horizon_num[train_idx].astype(np.float32).reshape(-1, 1))
        ev_blocks.append(horizon_num[eval_idx].astype(np.float32).reshape(-1, 1))
        feat_names.append("horizon")

    if include_time:
        tr_blocks.append(ts_all[train_idx].astype(np.float32).reshape(-1, 1))
        ev_blocks.append(ts_all[eval_idx].astype(np.float32).reshape(-1, 1))
        feat_names.append("ts_index")

    X_tr = np.hstack(tr_blocks).astype(np.float32, copy=False)
    X_ev = np.hstack(ev_blocks).astype(np.float32, copy=False)
    del X_tr_num, X_ev_num, tr_blocks, ev_blocks, tr_ind, ev_ind
    return X_tr, X_ev, cat_indices, feat_names, medians, ev_unseen_or_missing_cat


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
    ds_params = {"max_bin": 127, "histogram_pool_size": HISTOGRAM_POOL_MB}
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
        del ds_tr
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
    best_it = max(1, int(m.best_iteration or MAX_ROUNDS))
    del ds_iv, ds_tr
    return m, best_it


def _recency_weights(ts_slice: np.ndarray, w_slice: np.ndarray, half_life_frac: float) -> np.ndarray:
    t = ts_slice.astype(np.float64)
    t_max = float(t.max())
    span = max(1.0, t_max - float(t.min()))
    hl = max(1.0, half_life_frac * span)
    decay = np.power(0.5, (t_max - t) / hl)
    return (w_slice * decay).astype(np.float64, copy=False)


def _compute_slice_summary(
    y: np.ndarray,
    yhat: np.ndarray,
    w: np.ndarray,
    horizon: np.ndarray,
    row_has_missing: np.ndarray,
    abs_y_tail_threshold: float,
    unseen_or_missing_cat: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute aggregate slice metrics (horizon, missingness, target tail, unseen category)."""
    def _eval_mask(mask: np.ndarray) -> dict[str, Any]:
        n = int(np.sum(mask))
        if n == 0:
            return {"n": 0, "status": "EMPTY"}
        m = compute_competition_metrics(y[mask], yhat[mask], w[mask])
        if n < MIN_SLICE_SUPPORT:
            m["support_flag"] = "LOW_SUPPORT"
        return m

    by_h: dict[str, Any] = {}
    for hv in sorted(set(horizon.tolist())):
        by_h[str(int(hv))] = _eval_mask(horizon == hv)

    by_missing = {
        "no_missing_features": _eval_mask(~row_has_missing),
        "has_missing_features": _eval_mask(row_has_missing),
    }
    tail_mask = np.abs(y) >= abs_y_tail_threshold
    by_tail = {
        "body_lt_train_abs_p99": _eval_mask(~tail_mask),
        "tail_ge_train_abs_p99": _eval_mask(tail_mask),
        "train_abs_p99_threshold": round(float(abs_y_tail_threshold), 8),
    }
    out: dict[str, Any] = {
        "by_horizon": by_h,
        "by_missingness": by_missing,
        "by_target_tail": by_tail,
    }
    if unseen_or_missing_cat is not None:
        out["by_category_novelty"] = {
            "all_known_cats": _eval_mask(~unseen_or_missing_cat),
            "unseen_or_missing_cat": _eval_mask(unseen_or_missing_cat),
        }
    return out


def _fit_predict_ridge(
    X_tr_r: np.ndarray,
    X_ev_r: np.ndarray,
    c_idx_r: list[int],
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    alpha: float,
) -> np.ndarray:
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

    tr_sp = [sparse.csr_matrix(Xn_tr)]
    ev_sp = [sparse.csr_matrix(Xn_ev)]
    n_tr = len(y_tr)
    n_ev = X_ev_r.shape[0]
    for ci in c_idx_r:
        tr_codes = X_tr_r[:, ci].astype(np.int64)
        ev_codes = X_ev_r[:, ci].astype(np.int64)
        # Strictly fit vocab width from train only; unseen eval codes are UNK_CODE=1 < vsz
        vsz = max(KNOWN_CODE_START, int(tr_codes.max()) + 1)
        assert int(ev_codes.max()) < vsz, "Eval categorical code exceeded train-fitted vocab width"
        tr_sp.append(
            sparse.csr_matrix(
                (np.ones(n_tr, dtype=np.float32), (np.arange(n_tr), tr_codes)),
                shape=(n_tr, vsz),
            )
        )
        ev_sp.append(
            sparse.csr_matrix(
                (np.ones(n_ev, dtype=np.float32), (np.arange(n_ev), ev_codes)),
                shape=(n_ev, vsz),
            )
        )
    S_tr = sparse.hstack(tr_sp, format="csr")
    S_ev = sparse.hstack(ev_sp, format="csr")
    del Xn_tr, Xn_ev, tr_sp, ev_sp
    # RT-07 fix: normalize training weights to mean 1.0 and scale alpha proportionally to n_tr
    w_norm = (w_tr / float(np.mean(w_tr))).astype(np.float64)
    eff_alpha = float(n_tr) * float(alpha)
    rg = Ridge(alpha=eff_alpha, fit_intercept=True, solver="lsqr", tol=1e-4, max_iter=200, random_state=SEED)
    rg.fit(S_tr, y_tr, sample_weight=w_norm)
    preds = rg.predict(S_ev).astype(np.float64)
    del S_tr, S_ev, rg
    return preds


def _run_lgbm_dev_variant(
    name: str,
    folds: list[dict[str, Any]],
    X_num_all: np.ndarray,
    feature_cols: list[str],
    cat_store: dict[str, tuple[list[str], np.ndarray]],
    horizon_num: np.ndarray,
    ts_all: np.ndarray,
    y_all: np.ndarray,
    w_all: np.ndarray,
    row_has_missing_all: np.ndarray,
    *,
    imputation: str = "fold_median",
    clip_mode: str = "fit_target_percentile_0p1_99p9_buffer10",
    include_meta: bool = True,
    include_time: bool = True,
    horizon_as_cat: bool = False,
    add_missing_indicators: bool = False,
    recency_half_life_frac: float | None = None,
    precomputed_medians: np.ndarray | None = None,
    precomputed_luts: dict[str, np.ndarray] | None = None,
    precomputed_clip: Any | None = None,
    outer_early_stop_leaky: bool = False,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    t0 = time.perf_counter()
    fold_metrics = []
    fold_raw_metrics = []
    best_iters = []
    clip_fracs = []
    clip_low_fracs = []
    clip_high_fracs = []
    oof_preds_clipped: list[np.ndarray] = []
    oof_preds_raw: list[np.ndarray] = []
    oof_unseen_cat: list[np.ndarray] = []

    for f in folds:
        if outer_early_stop_leaky:
            # INTENTIONALLY LEAKY LEGACY DIAGNOSTIC ONLY (early stops on outer validation fold)
            X_tr, X_va, c_idx, fnames, _, ev_unseen = _build_fold_matrices(
                X_num_all, feature_cols, cat_store, horizon_num, ts_all, f["tr_idx"], f["va_idx"],
                imputation=imputation, include_meta=include_meta, include_time=include_time,
                horizon_as_cat=horizon_as_cat, add_missing_indicators=add_missing_indicators,
                precomputed_medians=precomputed_medians, precomputed_luts=precomputed_luts,
            )
            w_tr_fit = (
                _recency_weights(ts_all[f["tr_idx"]], w_all[f["tr_idx"]], recency_half_life_frac)
                if recency_half_life_frac is not None
                else w_all[f["tr_idx"]]
            )
            m_out, bi = _train_lgbm(
                X_tr, y_all[f["tr_idx"]], w_tr_fit, c_idx, fnames,
                X_iv=X_va, y_iv=y_all[f["va_idx"]], w_iv=w_all[f["va_idx"]],
            )
            best_iters.append(bi)
            clip_art = (
                precomputed_clip
                if precomputed_clip is not None
                else ClipPolicy.fit(y_all[f["tr_idx"]], f["id"], clip_mode)
            )
            p_raw = m_out.predict(X_va, num_iteration=bi, num_threads=THREADS).astype(np.float64)
            del m_out, X_tr, X_va
            gc.collect()
        else:
            # 1. Strict inner early stop on inner_train -> inner_val
            X_itr, X_iva, c_idx, fnames, _, _ = _build_fold_matrices(
                X_num_all, feature_cols, cat_store, horizon_num, ts_all, f["in_tr_idx"], f["in_va_idx"],
                imputation=imputation, include_meta=include_meta, include_time=include_time,
                horizon_as_cat=horizon_as_cat, add_missing_indicators=add_missing_indicators,
                precomputed_medians=precomputed_medians, precomputed_luts=precomputed_luts,
            )
            w_itr_fit = (
                _recency_weights(ts_all[f["in_tr_idx"]], w_all[f["in_tr_idx"]], recency_half_life_frac)
                if recency_half_life_frac is not None
                else w_all[f["in_tr_idx"]]
            )
            m_in, bi = _train_lgbm(
                X_itr, y_all[f["in_tr_idx"]], w_itr_fit, c_idx, fnames,
                X_iv=X_iva, y_iv=y_all[f["in_va_idx"]], w_iv=w_all[f["in_va_idx"]],
            )
            del m_in, X_itr, X_iva
            gc.collect()
            best_iters.append(bi)

            # 2. Refit fresh fold-local prep & clip on FULL eligible outer train with fixed bi
            X_tr, X_va, c_idx2, fnames2, _, ev_unseen = _build_fold_matrices(
                X_num_all, feature_cols, cat_store, horizon_num, ts_all, f["tr_idx"], f["va_idx"],
                imputation=imputation, include_meta=include_meta, include_time=include_time,
                horizon_as_cat=horizon_as_cat, add_missing_indicators=add_missing_indicators,
                precomputed_medians=precomputed_medians, precomputed_luts=precomputed_luts,
            )
            w_tr_fit = (
                _recency_weights(ts_all[f["tr_idx"]], w_all[f["tr_idx"]], recency_half_life_frac)
                if recency_half_life_frac is not None
                else w_all[f["tr_idx"]]
            )
            clip_art = (
                precomputed_clip
                if precomputed_clip is not None
                else ClipPolicy.fit(y_all[f["tr_idx"]], f["id"], clip_mode)
            )
            m_out, _ = _train_lgbm(X_tr, y_all[f["tr_idx"]], w_tr_fit, c_idx2, fnames2, fixed_rounds=bi)
            p_raw = m_out.predict(X_va, num_iteration=bi, num_threads=THREADS).astype(np.float64)
            del m_out, X_tr, X_va
            gc.collect()

        p_fin, cstats = ClipPolicy.apply(p_raw, clip_art)
        clip_fracs.append(float(cstats["clipped_fraction"]))
        clip_low_fracs.append(float(cstats.get("clipped_low_fraction", 0.0)))
        clip_high_fracs.append(float(cstats.get("clipped_high_fraction", 0.0)))

        fold_metrics.append(compute_competition_metrics(y_all[f["va_idx"]], p_fin, w_all[f["va_idx"]]))
        fold_raw_metrics.append(compute_competition_metrics(y_all[f["va_idx"]], p_raw, w_all[f["va_idx"]]))
        oof_preds_clipped.append(p_fin)
        oof_preds_raw.append(p_raw)
        oof_unseen_cat.append(ev_unseen)

    pooled = pool_disjoint_fold_metrics(fold_metrics)
    pooled_raw = pool_disjoint_fold_metrics(fold_raw_metrics)

    # Pooled dev slice diagnostics (tail threshold fitted strictly on fold-1 train = earliest 55% dev)
    all_va_idx = np.concatenate([f["va_idx"] for f in folds])
    p_fin_concat = np.concatenate(oof_preds_clipped)
    p_raw_concat = np.concatenate(oof_preds_raw)
    unseen_concat = np.concatenate(oof_unseen_cat) if include_meta else None
    tail_thr = float(np.percentile(np.abs(y_all[folds[0]["tr_idx"]]), 99.0))
    dev_slices = _compute_slice_summary(
        y_all[all_va_idx], p_fin_concat, w_all[all_va_idx],
        horizon_num[all_va_idx], row_has_missing_all[all_va_idx], tail_thr, unseen_concat,
    )
    dev_slices_unclipped = _compute_slice_summary(
        y_all[all_va_idx], p_raw_concat, w_all[all_va_idx],
        horizon_num[all_va_idx], row_has_missing_all[all_va_idx], tail_thr, unseen_concat,
    )

    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"  [{name}] dev pooled raw_skill={pooled['pooled']['raw_skill']:+.5f} "
        f"(unclipped={pooled_raw['pooled']['raw_skill']:+.5f}) "
        f"clipped={pooled['pooled']['clipped_score']:.5f} rmse={pooled['pooled']['weighted_rmse']:.5f} "
        f"iters={best_iters} elapsed={elapsed}s ram={_ram_mb()}MB",
        flush=True,
    )
    summary = {
        "variant": name,
        "imputation": imputation,
        "clip_mode": clip_mode,
        "include_meta": include_meta,
        "include_time": include_time,
        "horizon_as_cat": horizon_as_cat,
        "add_missing_indicators": add_missing_indicators,
        "recency_half_life_frac": recency_half_life_frac,
        "best_iterations": best_iters,
        "median_best_iteration": int(np.median(best_iters)),
        "hit_max_rounds": any(b >= MAX_ROUNDS for b in best_iters),
        "mean_clipped_fraction": round(float(np.mean(clip_fracs)), 6),
        "mean_clipped_low_fraction": round(float(np.mean(clip_low_fracs)), 6),
        "mean_clipped_high_fraction": round(float(np.mean(clip_high_fracs)), 6),
        "elapsed_seconds": elapsed,
        "pooled": pooled,
        "pooled_unclipped": pooled_raw,
        "per_fold": fold_metrics,
        "per_fold_unclipped": fold_raw_metrics,
        "dev_slices": dev_slices,
        "dev_slices_unclipped": dev_slices_unclipped,
    }
    return summary, oof_preds_clipped


def _run_horizon_specialists_dev(
    folds: list[dict[str, Any]],
    X_num_all: np.ndarray,
    feature_cols: list[str],
    cat_store: dict[str, tuple[list[str], np.ndarray]],
    horizon_num: np.ndarray,
    ts_all: np.ndarray,
    y_all: np.ndarray,
    w_all: np.ndarray,
    row_has_missing_all: np.ndarray,
    fallback_oof_preds: list[np.ndarray],
) -> dict[str, Any]:
    """E07: One strict fold-local LightGBM per horizon group code vs pooled F0."""
    t0 = time.perf_counter()
    fold_metrics = []
    fold_raw_metrics = []
    best_iters_by_h: dict[str, list[int]] = {}
    fallback_events = 0
    clip_fracs = []
    oof_fin_list = []

    for fi, f in enumerate(folds):
        va_idx = f["va_idx"]
        tr_idx = f["tr_idx"]
        in_tr_idx = f["in_tr_idx"]
        in_va_idx = f["in_va_idx"]
        p_raw_fold = np.full(len(va_idx), np.nan, dtype=np.float64)
        p_fin_fold = np.full(len(va_idx), np.nan, dtype=np.float64)

        train_horizons = sorted(set(horizon_num[tr_idx].tolist()))
        h_va = horizon_num[va_idx]
        for hv in train_horizons:
            hkey = str(int(hv))
            va_rel = np.nonzero(h_va == hv)[0]
            if len(va_rel) == 0:
                continue
            va_h = va_idx[va_rel]
            tr_h = tr_idx[horizon_num[tr_idx] == hv]
            in_tr_h = in_tr_idx[horizon_num[in_tr_idx] == hv]
            in_va_h = in_va_idx[horizon_num[in_va_idx] == hv]
            if len(in_tr_h) < max(50, MIN_DATA_IN_LEAF * 2) or len(in_va_h) < 20 or len(tr_h) < max(100, MIN_DATA_IN_LEAF * 2):
                p_fin_fold[va_rel] = fallback_oof_preds[fi][va_rel]
                p_raw_fold[va_rel] = fallback_oof_preds[fi][va_rel]
                fallback_events += int(len(va_rel))
                continue

            X_itr, X_iva, c_idx, fnames, _, _ = _build_fold_matrices(
                X_num_all, feature_cols, cat_store, horizon_num, ts_all, in_tr_h, in_va_h,
                imputation="fold_median", include_meta=True, include_time=True, include_horizon=False,
            )
            m_in, bi = _train_lgbm(
                X_itr, y_all[in_tr_h], w_all[in_tr_h], c_idx, fnames,
                X_iv=X_iva, y_iv=y_all[in_va_h], w_iv=w_all[in_va_h],
            )
            del m_in, X_itr, X_iva
            gc.collect()
            best_iters_by_h.setdefault(hkey, []).append(bi)

            X_tr, X_va, c_idx2, fnames2, _, _ = _build_fold_matrices(
                X_num_all, feature_cols, cat_store, horizon_num, ts_all, tr_h, va_h,
                imputation="fold_median", include_meta=True, include_time=True, include_horizon=False,
            )
            clip_art = ClipPolicy.fit(y_all[tr_h], f"{f['id']}_h{hkey}", "fit_target_percentile_0p1_99p9_buffer10")
            m_out, _ = _train_lgbm(X_tr, y_all[tr_h], w_all[tr_h], c_idx2, fnames2, fixed_rounds=bi)
            pr = m_out.predict(X_va, num_iteration=bi, num_threads=THREADS).astype(np.float64)
            pf, cstats = ClipPolicy.apply(pr, clip_art)
            p_raw_fold[va_rel] = pr
            p_fin_fold[va_rel] = pf
            clip_fracs.append(float(cstats["clipped_fraction"]))
            del m_out, X_tr, X_va
            gc.collect()

        # Fallback for any unseen horizon code in validation fold
        missing_pred_mask = ~np.isfinite(p_fin_fold)
        if np.any(missing_pred_mask):
            p_fin_fold[missing_pred_mask] = fallback_oof_preds[fi][missing_pred_mask]
            p_raw_fold[missing_pred_mask] = fallback_oof_preds[fi][missing_pred_mask]
            fallback_events += int(np.sum(missing_pred_mask))

        fold_metrics.append(compute_competition_metrics(y_all[va_idx], p_fin_fold, w_all[va_idx]))
        fold_raw_metrics.append(compute_competition_metrics(y_all[va_idx], p_raw_fold, w_all[va_idx]))
        oof_fin_list.append(p_fin_fold)

    pooled = pool_disjoint_fold_metrics(fold_metrics)
    pooled_raw = pool_disjoint_fold_metrics(fold_raw_metrics)
    all_va_idx = np.concatenate([f["va_idx"] for f in folds])
    tail_thr = float(np.percentile(np.abs(y_all[folds[0]["tr_idx"]]), 99.0))
    dev_slices = _compute_slice_summary(
        y_all[all_va_idx], np.concatenate(oof_fin_list), w_all[all_va_idx],
        horizon_num[all_va_idx], row_has_missing_all[all_va_idx], tail_thr, None,
    )
    med_by_h = {k: int(np.median(v)) for k, v in best_iters_by_h.items()}
    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"  [E07_lgbm_horizon_specialists] dev pooled raw_skill={pooled['pooled']['raw_skill']:+.5f} "
        f"clipped={pooled['pooled']['clipped_score']:.5f} med_iters={med_by_h} "
        f"fallbacks={fallback_events} elapsed={elapsed}s ram={_ram_mb()}MB",
        flush=True,
    )
    return {
        "variant": "E07_lgbm_horizon_specialists",
        "imputation": "fold_median",
        "clip_mode": "fit_target_percentile_0p1_99p9_buffer10",
        "include_meta": True,
        "include_time": True,
        "horizon_as_cat": False,
        "add_missing_indicators": False,
        "recency_half_life_frac": None,
        "best_iterations_by_horizon": best_iters_by_h,
        "median_best_iteration_by_horizon": med_by_h,
        "median_best_iteration": int(np.median(list(med_by_h.values()))) if med_by_h else 100,
        "fallback_rows": fallback_events,
        "mean_clipped_fraction": round(float(np.mean(clip_fracs)), 6) if clip_fracs else 0.0,
        "elapsed_seconds": elapsed,
        "pooled": pooled,
        "pooled_unclipped": pooled_raw,
        "per_fold": fold_metrics,
        "per_fold_unclipped": fold_raw_metrics,
        "dev_slices": dev_slices,
    }


def main() -> None:
    out_dir = Path(os.environ.get("K1_OUT_DIR", "/kaggle/working"))
    out_dir.mkdir(parents=True, exist_ok=True)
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

    assert train_path.name == "train.parquet", f"Refusing non-train file: {train_path}"
    train_bytes = int(train_path.stat().st_size)
    train_sha16 = sha256_file(train_path)[:16]
    print(
        f"Found authorized train.parquet at {train_path} (bytes={train_bytes:,}, sha16={train_sha16}; "
        f"NEVER touching test.parquet). RAM={_ram_mb()}MB",
        flush=True,
    )

    pf = pq.ParquetFile(train_path)
    schema_cols = list(pf.schema_arrow.names)
    del pf
    missing_meta = [c for c in META_COLS + [TARGET_COL, WEIGHT_COL] if c not in schema_cols]
    if missing_meta:
        raise RuntimeError(f"Schema mismatch: missing required columns={missing_meta}")

    # Dynamic feature discovery matching legacy convention, guarded by strict allowlist check
    feature_cols = [c for c in schema_cols if c.startswith("feature_")]
    if not feature_cols:
        raise RuntimeError("Schema mismatch: zero feature_* columns discovered in train.parquet")
    assert_predictor_allowlist_safe(feature_cols)

    needed = META_COLS + feature_cols + [TARGET_COL, WEIGHT_COL]
    tbl = pq.read_table(train_path, columns=needed)
    n_rows = int(tbl.num_rows)
    unique_id_count = int(pc.count_distinct(tbl["id"]).as_py())
    if unique_id_count != n_rows:
        raise RuntimeError(f"Duplicate IDs detected in train.parquet: rows={n_rows}, unique_ids={unique_id_count}")
    print(
        f"Loaded train.parquet: rows={n_rows:,}, unique_ids={unique_id_count:,}, "
        f"features={len(feature_cols)} ({feature_cols[:2]}..{feature_cols[-2:]}), RAM={_ram_mb()}MB",
        flush=True,
    )

    # Extract arrays cleanly (NO raw rows ever logged!)
    ts_all = pc.cast(tbl["ts_index"], pa.int64()).to_numpy(zero_copy_only=False).astype(np.int64, copy=True)
    y_all = pc.cast(tbl[TARGET_COL], pa.float64()).to_numpy(zero_copy_only=False).astype(np.float64, copy=True)
    w_all = pc.cast(tbl[WEIGHT_COL], pa.float64()).to_numpy(zero_copy_only=False).astype(np.float64, copy=True)
    horizon_num = pc.cast(tbl["horizon"], pa.int32()).to_numpy(zero_copy_only=False).astype(np.int32, copy=True)

    # Validate finite y and non-negative finite weights
    assert np.all(np.isfinite(y_all)), "Non-finite y_target in train.parquet"
    assert np.all(np.isfinite(w_all)) and np.all(w_all >= 0.0), "Invalid weights in train.parquet"
    zero_weight_rows = int(np.sum(w_all == 0.0))

    # Compact lossless dictionary storage for categoricals (fold-local LUT built per fold!)
    cat_store: dict[str, tuple[list[str], np.ndarray]] = {}
    cat_cardinalities: dict[str, int] = {}
    cat_null_counts: dict[str, int] = {}
    for c in CAT_COLS:
        vocab, codes = _compact_string_column(tbl[c])
        cat_store[c] = (vocab, codes)
        cat_cardinalities[c] = len(vocab)
        cat_null_counts[c] = int(np.sum(codes < 0))
    cat_store["horizon"] = _compact_string_column(pc.cast(tbl["horizon"], pa.string()))

    # Materialize float32 numeric features & compute missingness audit
    X_num_all = np.empty((n_rows, len(feature_cols)), dtype=np.float32)
    row_has_missing_all = np.zeros(n_rows, dtype=bool)
    missing_rates: dict[str, float] = {}
    nonfinite_nonnull_counts = 0
    for j, c in enumerate(feature_cols):
        col_arr = pc.cast(tbl[c], pa.float32()).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        X_num_all[:, j] = col_arr
        nonfin = ~np.isfinite(col_arr)
        row_has_missing_all |= nonfin
        missing_rates[c] = round(float(np.mean(nonfin)), 6)
        nonfinite_nonnull_counts += int(np.sum(np.isinf(col_arr)))

    del tbl
    gc.collect()
    print(
        f"Materialized X_num_all {X_num_all.shape} float32, rows_with_any_missing={int(np.sum(row_has_missing_all)):,} "
        f"({100.0 * float(np.mean(row_has_missing_all)):.2f}%). RAM={_ram_mb()}MB",
        flush=True,
    )

    # Audit unique ts_index groups & horizon distribution
    uniq_ts = np.sort(np.unique(ts_all))
    n_times = int(len(uniq_ts))
    ts_min, ts_max = int(uniq_ts[0]), int(uniq_ts[-1])
    horizon_dist = {str(k): int(v) for k, v in sorted(Counter(horizon_num.tolist()).items())}

    # Strict group-time split: earliest 85% unique ts_index = dev, last 15% = retrospective lockbox
    i_final = int(math.floor(0.85 * n_times))
    dev_ts = uniq_ts[:i_final]
    lb_ts = uniq_ts[i_final:]
    lb_start = int(lb_ts[0])
    n_dev = len(dev_ts)

    dev_idx_all = np.nonzero(ts_all < lb_start)[0]
    lb_idx = np.nonzero(ts_all >= lb_start)[0]
    assert int(ts_all[dev_idx_all].max()) < int(ts_all[lb_idx].min())

    # 3 expanding group-time outer dev folds + 15% inner dev splits (unknown availability: no horizon purge!)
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

    print(
        f"Split ready: unique_ts={n_times}, dev_rows={len(dev_idx_all):,}, lockbox_rows={len(lb_idx):,}, "
        f"fold_val_counts={[f['val_count'] for f in folds]}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 1. Baselines on DEV folds: M0 zero, M1 weighted mean, M2 weighted Ridge (alpha chosen on fold-1 inner dev)
    # ------------------------------------------------------------------
    print("\n[1/4] Evaluating M0 zero, M1 weighted mean, and M2 weighted Ridge on dev folds...", flush=True)
    # Tune Ridge alpha strictly on fold_1 inner dev
    X_itr_r, X_iva_r, c_idx_ri, _, _, _ = _build_fold_matrices(
        X_num_all, feature_cols, cat_store, horizon_num, ts_all,
        folds[0]["in_tr_idx"], folds[0]["in_va_idx"],
        imputation="fold_median", horizon_as_cat=True,
    )
    ridge_alpha_grid = [1.0, 10.0, 100.0]
    ridge_alpha_scores: dict[str, float] = {}
    clip_ri = ClipPolicy.fit(y_all[folds[0]["in_tr_idx"]], "fold_1_inner", "fit_target_percentile_0p1_99p9_buffer10")
    for alpha in ridge_alpha_grid:
        pr_in = _fit_predict_ridge(
            X_itr_r, X_iva_r, c_idx_ri, y_all[folds[0]["in_tr_idx"]], w_all[folds[0]["in_tr_idx"]], alpha=alpha
        )
        pr_in_c, _ = ClipPolicy.apply(pr_in, clip_ri)
        sc = compute_competition_metrics(y_all[folds[0]["in_va_idx"]], pr_in_c, w_all[folds[0]["in_va_idx"]])
        ridge_alpha_scores[str(alpha)] = round(float(sc["raw_skill"]), 8)
    best_ridge_alpha = max(ridge_alpha_grid, key=lambda a: ridge_alpha_scores[str(a)])
    del X_itr_r, X_iva_r
    gc.collect()
    print(f"  Ridge inner-dev alpha selection: {ridge_alpha_scores} -> selected alpha={best_ridge_alpha}", flush=True)

    zero_f, mean_f, ridge_f = [], [], []
    for f in folds:
        tr, va = f["tr_idx"], f["va_idx"]
        zero_f.append(compute_competition_metrics(y_all[va], np.zeros(len(va)), w_all[va]))
        wmean = float(np.sum(w_all[tr] * y_all[tr]) / np.sum(w_all[tr]))
        mean_f.append(compute_competition_metrics(y_all[va], np.full(len(va), wmean), w_all[va]))

        X_tr_r, X_va_r, c_idx_r, _, _, _ = _build_fold_matrices(
            X_num_all, feature_cols, cat_store, horizon_num, ts_all, tr, va,
            imputation="fold_median", horizon_as_cat=True,
        )
        pr_raw = _fit_predict_ridge(X_tr_r, X_va_r, c_idx_r, y_all[tr], w_all[tr], alpha=best_ridge_alpha)
        clip_r = ClipPolicy.fit(y_all[tr], f["id"], "fit_target_percentile_0p1_99p9_buffer10")
        pr_fin, _ = ClipPolicy.apply(pr_raw, clip_r)
        ridge_f.append(compute_competition_metrics(y_all[va], pr_fin, w_all[va]))
        del X_tr_r, X_va_r
        gc.collect()

    dev_baselines = {
        "zero": pool_disjoint_fold_metrics(zero_f),
        "mean": pool_disjoint_fold_metrics(mean_f),
        "ridge": {
            **pool_disjoint_fold_metrics(ridge_f),
            "selected_alpha": best_ridge_alpha,
            "inner_dev_alpha_scores": ridge_alpha_scores,
        },
    }
    for k in ("zero", "mean", "ridge"):
        v = dev_baselines[k]
        print(f"  [{k}] dev pooled raw_skill={v['pooled']['raw_skill']:+.5f} clipped={v['pooled']['clipped_score']:.5f}", flush=True)

    # ------------------------------------------------------------------
    # 2. E02_KAGGLE: Single-Variable + Combined LEGACY_DIAGNOSTIC (DEV ONLY — NEVER LOCKBOX!)
    # ------------------------------------------------------------------
    print("\n[2/4] Running E02_KAGGLE LEGACY_DIAGNOSTIC decomposition (DEV ONLY, NO LOCKBOX)...", flush=True)
    dev_medians = np.zeros(len(feature_cols), dtype=np.float32)
    for j in range(len(feature_cols)):
        col = X_num_all[dev_idx_all, j]
        fin = col[np.isfinite(col)]
        dev_medians[j] = np.float32(np.median(fin)) if len(fin) > 0 else np.float32(0.0)
    dev_luts = {
        c: _build_train_only_cat_lut(cat_store[c][0], cat_store[c][1], dev_idx_all)[0]
        for c in CAT_COLS
    }
    legacy_dev_clip = ClipPolicy.fit(y_all[dev_idx_all], "LEGACY_FULL_DEV", "fit_target_percentile_0p1_99p9_buffer10")

    e02a_prep_only, _ = _run_lgbm_dev_variant(
        "E02a_legacy_full_dev_prep_clip_only", folds, X_num_all, feature_cols, cat_store,
        horizon_num, ts_all, y_all, w_all, row_has_missing_all,
        precomputed_medians=dev_medians, precomputed_luts=dev_luts, precomputed_clip=legacy_dev_clip,
        outer_early_stop_leaky=False,
    )
    e02b_early_stop_only, _ = _run_lgbm_dev_variant(
        "E02b_legacy_outer_early_stop_only", folds, X_num_all, feature_cols, cat_store,
        horizon_num, ts_all, y_all, w_all, row_has_missing_all,
        outer_early_stop_leaky=True,
    )
    e02c_combined, _ = _run_lgbm_dev_variant(
        "E02c_legacy_full_combined", folds, X_num_all, feature_cols, cat_store,
        horizon_num, ts_all, y_all, w_all, row_has_missing_all,
        precomputed_medians=dev_medians, precomputed_luts=dev_luts, precomputed_clip=legacy_dev_clip,
        outer_early_stop_leaky=True,
    )

    # ------------------------------------------------------------------
    # 3. Strict V2 LightGBM Ablations on DEV folds (F0, E03, E04, E05, E06, E07)
    # ------------------------------------------------------------------
    print("\n[3/4] Running strict V2 LightGBM ablations (F0, E03, E04, E05, E06, E07) on dev folds...", flush=True)
    dev_variants: dict[str, Any] = {}
    variant_specs: list[tuple[str, dict[str, Any]]] = [
        ("F0_lgbm_strict_median_clip", dict(imputation="fold_median", clip_mode="fit_target_percentile_0p1_99p9_buffer10", include_meta=True, include_time=True, horizon_as_cat=False, add_missing_indicators=False, recency_half_life_frac=None)),
        ("E03_lgbm_native_missing", dict(imputation="native_missing", clip_mode="fit_target_percentile_0p1_99p9_buffer10", include_meta=True, include_time=True, horizon_as_cat=False, add_missing_indicators=False, recency_half_life_frac=None)),
        ("E03_lgbm_median_plus_isna", dict(imputation="fold_median", clip_mode="fit_target_percentile_0p1_99p9_buffer10", include_meta=True, include_time=True, horizon_as_cat=False, add_missing_indicators=True, recency_half_life_frac=None)),
        ("E05_lgbm_no_meta", dict(imputation="fold_median", clip_mode="fit_target_percentile_0p1_99p9_buffer10", include_meta=False, include_time=True, horizon_as_cat=False, add_missing_indicators=False, recency_half_life_frac=None)),
        ("E05_lgbm_no_time", dict(imputation="fold_median", clip_mode="fit_target_percentile_0p1_99p9_buffer10", include_meta=True, include_time=False, horizon_as_cat=False, add_missing_indicators=False, recency_half_life_frac=None)),
        ("E05_lgbm_horizon_cat", dict(imputation="fold_median", clip_mode="fit_target_percentile_0p1_99p9_buffer10", include_meta=True, include_time=True, horizon_as_cat=True, add_missing_indicators=False, recency_half_life_frac=None)),
        ("E06_lgbm_recency_hl50", dict(imputation="fold_median", clip_mode="fit_target_percentile_0p1_99p9_buffer10", include_meta=True, include_time=True, horizon_as_cat=False, add_missing_indicators=False, recency_half_life_frac=0.50)),
    ]

    f0_oof_preds: list[np.ndarray] = []
    for vname, kw in variant_specs:
        summary, oof_preds = _run_lgbm_dev_variant(
            vname, folds, X_num_all, feature_cols, cat_store,
            horizon_num, ts_all, y_all, w_all, row_has_missing_all, **kw
        )
        dev_variants[vname] = summary
        if vname == "F0_lgbm_strict_median_clip":
            f0_oof_preds = oof_preds
            # E04_lgbm_no_clip uses exact identical trees & predictions as F0 prior to post-hoc ClipPolicy.apply
            dev_variants["E04_lgbm_no_clip"] = {
                "variant": "E04_lgbm_no_clip",
                "imputation": "fold_median",
                "clip_mode": "none",
                "include_meta": True,
                "include_time": True,
                "horizon_as_cat": False,
                "add_missing_indicators": False,
                "recency_half_life_frac": None,
                "best_iterations": summary["best_iterations"],
                "median_best_iteration": summary["median_best_iteration"],
                "hit_max_rounds": summary["hit_max_rounds"],
                "mean_clipped_fraction": 0.0,
                "elapsed_seconds": 0.0,
                "paired_identical_trees_with": "F0_lgbm_strict_median_clip",
                "pooled": summary["pooled_unclipped"],
                "pooled_unclipped": summary["pooled_unclipped"],
                "per_fold": summary["per_fold_unclipped"],
                "dev_slices": summary["dev_slices_unclipped"],
            }
            print(
                f"  [E04_lgbm_no_clip] (exact unclipped F0 trees) dev pooled "
                f"raw_skill={summary['pooled_unclipped']['pooled']['raw_skill']:+.5f} "
                f"clipped={summary['pooled_unclipped']['pooled']['clipped_score']:.5f}",
                flush=True,
            )

    # E07: Horizon specialists
    dev_variants["E07_lgbm_horizon_specialists"] = _run_horizon_specialists_dev(
        folds, X_num_all, feature_cols, cat_store, horizon_num, ts_all, y_all, w_all,
        row_has_missing_all, f0_oof_preds,
    )

    # Strict dev-only selection by dev pooled raw_skill (NEVER using E02 legacy variants!)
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
    lb_slices_store: dict[str, Any] = {}
    dev_tail_thr = float(np.percentile(np.abs(y_all[dev_idx_all]), 99.0))

    # M0 zero & M1 weighted mean
    p_zero = np.zeros(len(lb_idx), dtype=np.float64)
    lb_preds_store["zero"] = p_zero
    lb_results["zero"] = compute_competition_metrics(y_all[lb_idx], p_zero, w_all[lb_idx])
    lb_slices_store["zero"] = _compute_slice_summary(
        y_all[lb_idx], p_zero, w_all[lb_idx], horizon_num[lb_idx], row_has_missing_all[lb_idx], dev_tail_thr
    )

    wmean_dev = float(np.sum(w_all[dev_idx_all] * y_all[dev_idx_all]) / np.sum(w_all[dev_idx_all]))
    p_mean = np.full(len(lb_idx), wmean_dev, dtype=np.float64)
    lb_preds_store["mean"] = p_mean
    lb_results["mean"] = compute_competition_metrics(y_all[lb_idx], p_mean, w_all[lb_idx])
    lb_slices_store["mean"] = _compute_slice_summary(
        y_all[lb_idx], p_mean, w_all[lb_idx], horizon_num[lb_idx], row_has_missing_all[lb_idx], dev_tail_thr
    )

    # M2 Weighted Ridge on full dev
    X_tr_r, X_lb_r, c_idx_r, _, _, ev_unseen_r = _build_fold_matrices(
        X_num_all, feature_cols, cat_store, horizon_num, ts_all, dev_idx_all, lb_idx,
        imputation="fold_median", horizon_as_cat=True,
    )
    p_ridge_raw = _fit_predict_ridge(X_tr_r, X_lb_r, c_idx_r, y_all[dev_idx_all], w_all[dev_idx_all], alpha=best_ridge_alpha)
    clip_dev = ClipPolicy.fit(y_all[dev_idx_all], "dev_final_fit", "fit_target_percentile_0p1_99p9_buffer10")
    p_ridge, cstats_r = ClipPolicy.apply(p_ridge_raw, clip_dev)
    lb_preds_store["ridge"] = p_ridge
    lb_results["ridge"] = {
        **compute_competition_metrics(y_all[lb_idx], p_ridge, w_all[lb_idx]),
        "selected_alpha": best_ridge_alpha,
        "clip_stats": cstats_r,
    }
    lb_slices_store["ridge"] = _compute_slice_summary(
        y_all[lb_idx], p_ridge, w_all[lb_idx], horizon_num[lb_idx], row_has_missing_all[lb_idx], dev_tail_thr, ev_unseen_r
    )
    del X_tr_r, X_lb_r
    gc.collect()
    print(
        f"  [LOCKBOX ridge] raw_skill={lb_results['ridge']['raw_skill']:+.5f} "
        f"clipped={lb_results['ridge']['clipped_score']:.5f} rmse={lb_results['ridge']['weighted_rmse']:.5f}",
        flush=True,
    )

    # Evaluate pre-registered F0 baseline LGBM + best dev-selected LGBM variant (if different) on lockbox
    eval_lgb_names = ["F0_lgbm_strict_median_clip"]
    if best_lgbm_name not in eval_lgb_names and best_lgbm_name != "E04_lgbm_no_clip":
        eval_lgb_names.append(best_lgbm_name)

    spec_map = dict(variant_specs)
    for lname in eval_lgb_names:
        if lname == "E07_lgbm_horizon_specialists":
            med_by_h = dev_variants[lname]["median_best_iteration_by_horizon"]
            p_raw = np.full(len(lb_idx), np.nan, dtype=np.float64)
            p_fin = np.full(len(lb_idx), np.nan, dtype=np.float64)
            h_lb = horizon_num[lb_idx]
            for hv in sorted(set(horizon_num[dev_idx_all].tolist())):
                hkey = str(int(hv))
                lb_rel = np.nonzero(h_lb == hv)[0]
                if len(lb_rel) == 0:
                    continue
                lb_h = lb_idx[lb_rel]
                tr_h = dev_idx_all[horizon_num[dev_idx_all] == hv]
                if hkey not in med_by_h or len(tr_h) < max(100, MIN_DATA_IN_LEAF * 2):
                    p_fin[lb_rel] = lb_preds_store["F0_lgbm_strict_median_clip"][lb_rel]
                    p_raw[lb_rel] = lb_preds_store["F0_lgbm_strict_median_clip"][lb_rel]
                    continue
                fr = med_by_h[hkey]
                X_tr_l, X_lb_l, c_idx_l, fnames_l, _, _ = _build_fold_matrices(
                    X_num_all, feature_cols, cat_store, horizon_num, ts_all, tr_h, lb_h,
                    imputation="fold_median", include_meta=True, include_time=True, include_horizon=False,
                )
                clip_l = ClipPolicy.fit(y_all[tr_h], f"dev_fit_E07_h{hkey}", "fit_target_percentile_0p1_99p9_buffer10")
                m_fin, _ = _train_lgbm(X_tr_l, y_all[tr_h], w_all[tr_h], c_idx_l, fnames_l, fixed_rounds=fr)
                pr = m_fin.predict(X_lb_l, num_iteration=fr, num_threads=THREADS).astype(np.float64)
                pf_h, _ = ClipPolicy.apply(pr, clip_l)
                p_raw[lb_rel] = pr
                p_fin[lb_rel] = pf_h
                del m_fin, X_tr_l, X_lb_l
                gc.collect()
            miss_m = ~np.isfinite(p_fin)
            if np.any(miss_m):
                p_fin[miss_m] = lb_preds_store["F0_lgbm_strict_median_clip"][miss_m]
                p_raw[miss_m] = lb_preds_store["F0_lgbm_strict_median_clip"][miss_m]
            lb_preds_store[lname] = p_fin
            res_m = compute_competition_metrics(y_all[lb_idx], p_fin, w_all[lb_idx])
            res_m["fixed_rounds_by_horizon"] = med_by_h
            lb_results[lname] = res_m
            lb_slices_store[lname] = _compute_slice_summary(
                y_all[lb_idx], p_fin, w_all[lb_idx], horizon_num[lb_idx], row_has_missing_all[lb_idx], dev_tail_thr
            )
            print(
                f"  [LOCKBOX {lname}] raw_skill={res_m['raw_skill']:+.5f} clipped={res_m['clipped_score']:.5f} "
                f"rmse={res_m['weighted_rmse']:.5f} rounds={med_by_h}",
                flush=True,
            )
            continue

        kw = spec_map[lname]
        fixed_r = dev_variants[lname]["median_best_iteration"]
        X_tr_l, X_lb_l, c_idx_l, fnames_l, _, ev_unseen_l = _build_fold_matrices(
            X_num_all, feature_cols, cat_store, horizon_num, ts_all, dev_idx_all, lb_idx,
            imputation=kw["imputation"], include_meta=kw["include_meta"],
            include_time=kw["include_time"], horizon_as_cat=kw["horizon_as_cat"],
            add_missing_indicators=kw["add_missing_indicators"],
        )
        w_tr_fin = (
            _recency_weights(ts_all[dev_idx_all], w_all[dev_idx_all], kw["recency_half_life_frac"])
            if kw["recency_half_life_frac"] is not None
            else w_all[dev_idx_all]
        )
        clip_l = ClipPolicy.fit(y_all[dev_idx_all], f"dev_fit_{lname}", kw["clip_mode"])
        m_fin, _ = _train_lgbm(X_tr_l, y_all[dev_idx_all], w_tr_fin, c_idx_l, fnames_l, fixed_rounds=fixed_r)
        p_raw = m_fin.predict(X_lb_l, num_iteration=fixed_r, num_threads=THREADS).astype(np.float64)
        p_fin, cstats = ClipPolicy.apply(p_raw, clip_l)
        lb_preds_store[lname] = p_fin
        res_m = compute_competition_metrics(y_all[lb_idx], p_fin, w_all[lb_idx])
        res_m["fixed_rounds"] = fixed_r
        res_m["clip_stats"] = cstats
        res_m["unclipped_raw_skill"] = compute_competition_metrics(y_all[lb_idx], p_raw, w_all[lb_idx])["raw_skill"]
        lb_results[lname] = res_m
        lb_slices_store[lname] = _compute_slice_summary(
            y_all[lb_idx], p_fin, w_all[lb_idx], horizon_num[lb_idx], row_has_missing_all[lb_idx],
            dev_tail_thr, ev_unseen_l if kw["include_meta"] else None,
        )
        if lname == "F0_lgbm_strict_median_clip" and best_lgbm_name == "E04_lgbm_no_clip":
            lb_preds_store["E04_lgbm_no_clip"] = p_raw
            res_u = compute_competition_metrics(y_all[lb_idx], p_raw, w_all[lb_idx])
            res_u["fixed_rounds"] = fixed_r
            lb_results["E04_lgbm_no_clip"] = res_u
            lb_slices_store["E04_lgbm_no_clip"] = _compute_slice_summary(
                y_all[lb_idx], p_raw, w_all[lb_idx], horizon_num[lb_idx], row_has_missing_all[lb_idx],
                dev_tail_thr, ev_unseen_l,
            )
        print(
            f"  [LOCKBOX {lname}] raw_skill={res_m['raw_skill']:+.5f} (unclipped={res_m['unclipped_raw_skill']:+.5f}) "
            f"clipped={res_m['clipped_score']:.5f} rmse={res_m['weighted_rmse']:.5f} rounds={fixed_r}",
            flush=True,
        )
        del m_fin, X_tr_l, X_lb_l
        gc.collect()

    # Paired moving-block temporal bootstrap over unique ts_index groups in lockbox
    block_len = max(5, min(20, max(5, len(lb_ts) // 5)))
    boot_block: dict[str, Any] = {
        "block_length": block_len,
        "n_replicates": BOOTSTRAP_REPS,
        "lockbox_unique_ts_groups": int(len(lb_ts)),
        "comparisons": {},
    }
    boot_pairs = [
        ("ridge", best_lgbm_name),
        ("zero", best_lgbm_name),
        ("ridge", "F0_lgbm_strict_median_clip"),
        ("zero", "F0_lgbm_strict_median_clip"),
    ]
    if best_lgbm_name != "F0_lgbm_strict_median_clip":
        boot_pairs.append(("F0_lgbm_strict_median_clip", best_lgbm_name))
    seen_pairs: set[tuple[str, str]] = set()
    for base_m, cand_m in boot_pairs:
        if (base_m, cand_m) in seen_pairs:
            continue
        seen_pairs.add((base_m, cand_m))
        boot_block["comparisons"][f"{cand_m}_vs_{base_m}"] = paired_moving_block_bootstrap(
            ts_all[lb_idx], y_all[lb_idx], lb_preds_store[base_m], lb_preds_store[cand_m], w_all[lb_idx],
            block_length=block_len, n_replicates=BOOTSTRAP_REPS, seed=2026,
        )

    # Safety assertions: verify zero submission artifacts generated
    sub_files = list(out_dir.glob("submission*.csv"))
    assert len(sub_files) == 0, f"FORBIDDEN submission file detected: {sub_files}"

    f0_dev_skill = dev_variants["F0_lgbm_strict_median_clip"]["pooled"]["pooled"]["raw_skill"]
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
            "legacy_diagnostic_blocked_from_lockbox": True,
        },
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "lightgbm": lgb.__version__,
            "pyarrow": pa.__version__,
            "cpu_threads": THREADS,
            "ram_total_mb": round(psutil.virtual_memory().total / (1024**2), 1),
            "peak_rss_mb_end": _ram_mb(),
            "max_rounds": MAX_ROUNDS,
            "patience": PATIENCE,
            "min_data_in_leaf": MIN_DATA_IN_LEAF,
        },
        "train_schema_audit": {
            "train_parquet_bytes": train_bytes,
            "train_parquet_sha256_prefix": train_sha16,
            "rows": n_rows,
            "unique_ids": unique_id_count,
            "zero_weight_rows": zero_weight_rows,
            "feature_count": len(feature_cols),
            "feature_cols_head": feature_cols[:3],
            "feature_cols_tail": feature_cols[-3:],
            "unique_ts_index": n_times,
            "ts_index_range": [ts_min, ts_max],
            "ts_index_gaps": int((ts_max - ts_min + 1) - n_times),
            "horizon_distribution": horizon_dist,
            "categorical_cardinalities": cat_cardinalities,
            "categorical_null_counts": cat_null_counts,
            "rows_with_any_missing_feature": int(np.sum(row_has_missing_all)),
            "rows_with_any_missing_feature_rate": round(float(np.mean(row_has_missing_all)), 6),
            "nonfinite_inf_feature_cells": nonfinite_nonnull_counts,
            "mean_feature_missing_rate": round(float(np.mean(list(missing_rates.values()))), 6),
            "max_feature_missing_rate": round(float(np.max(list(missing_rates.values()))), 6),
            "dev_rows": int(len(dev_idx_all)),
            "lockbox_rows": int(len(lb_idx)),
            "dev_ts_range": [int(dev_ts[0]), int(dev_ts[-1])],
            "lockbox_ts_range": [int(lb_ts[0]), int(lb_ts[-1])],
            "dev_folds_spec": [
                {
                    "id": f["id"],
                    "train_range": f["train_range"],
                    "val_range": f["val_range"],
                    "train_count": f["train_count"],
                    "val_count": f["val_count"],
                }
                for f in folds
            ],
        },
        "dev_baselines": dev_baselines,
        "E02_legacy_diagnostic_dev_only": {
            "scope": "LEGACY_DEVELOPMENT_ONLY_NO_LOCKBOX_NO_EXPORT",
            "E02a_full_dev_prep_clip_only": e02a_prep_only,
            "E02b_outer_early_stop_only": e02b_early_stop_only,
            "E02c_full_combined": e02c_combined,
            "deltas_vs_strict_F0_raw_skill": {
                "E02a_prep_clip_minus_F0": round(e02a_prep_only["pooled"]["pooled"]["raw_skill"] - f0_dev_skill, 8),
                "E02b_outer_early_stop_minus_F0": round(e02b_early_stop_only["pooled"]["pooled"]["raw_skill"] - f0_dev_skill, 8),
                "E02c_full_combined_minus_F0": round(e02c_combined["pooled"]["pooled"]["raw_skill"] - f0_dev_skill, 8),
            },
        },
        "dev_lgbm_ablations": dev_variants,
        "selected_dev_candidate": selected_candidate,
        "selected_best_lgbm_variant": best_lgbm_name,
        "retrospective_lockbox": lb_results,
        "retrospective_lockbox_slices": lb_slices_store,
        "paired_block_bootstrap": boot_block,
    }
    atomic_write_json(out_dir / "k1_kaggle_train_only_results.json", final_report)
    print(f"K1 COMPLETE in {final_report['elapsed_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
