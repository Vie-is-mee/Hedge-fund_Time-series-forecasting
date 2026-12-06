"""P1 model adapters: CatBoost, XGBoost, Recency-weighted / Rolling-window, and Horizon Specialists (T08/T09).

All models strictly obey Forecast V2 contracts:
- Only transformed allowlisted feature views enter fit/predict.
- Recency decay modifies TRAINING loss weights ONLY; evaluation ALWAYS uses original weights.
- Horizon specialist falls back deterministically to pooled model if a horizon has insufficient training rows.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from forecast_lab.contracts import ModelFitError, PredictContractError
from forecast_lab.models.adapters import LightGBMAdapter


def compute_exponential_recency_weights(
    origin_times: np.ndarray,
    base_weights: np.ndarray,
    *,
    half_life_fraction: float = 0.50,
) -> np.ndarray:
    """Multiply base training weights by exp(-ln(2) * age / half_life) strictly on training origins."""
    orig = np.asarray(origin_times, dtype=np.float64).ravel()
    w = np.asarray(base_weights, dtype=np.float64).ravel()
    if len(orig) != len(w) or len(orig) == 0:
        raise ModelFitError("Invalid inputs to compute_exponential_recency_weights.")
    span = float(np.max(orig) - np.min(orig))
    if span <= 0.0:
        return w.copy()
    half_life = max(1.0, span * float(half_life_fraction))
    age = float(np.max(orig)) - orig
    decay = np.exp(-math.log(2.0) * (age / half_life))
    w_rec = w * decay
    # Normalize mean multiplier to 1.0 to preserve gradient scale comparability
    mean_mult = float(np.mean(decay))
    if mean_mult > 0.0:
        w_rec /= mean_mult
    return w_rec


def rolling_window_mask(origin_times: np.ndarray, keep_fraction: float = 0.50) -> np.ndarray:
    """Keep strictly the most recent `keep_fraction` of unique sorted training origin_time groups."""
    orig = np.asarray(origin_times, dtype=np.int64).ravel()
    uniq = np.unique(orig)
    n_keep = max(2, int(math.ceil(len(uniq) * float(keep_fraction))))
    min_keep_t = int(uniq[-n_keep])
    return orig >= min_keep_t


class CatBoostRegressorAdapter:
    """M5: CatBoost with native string categoricals and inner-dev early stopping."""

    model_id = "catboost"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42, threads: int = 4) -> None:
        self.params = dict(params or {})
        self.seed = int(seed)
        self.threads = int(threads)
        self.model: Any = None
        self.best_iteration: int | None = None
        self.fit_seconds: float = 0.0

    def fit(
        self,
        X_num: np.ndarray,
        X_cat_str: list[list[str]],
        y_train: np.ndarray,
        w_train: np.ndarray,
        *,
        inner_eval: tuple[np.ndarray, list[list[str]], np.ndarray, np.ndarray] | None = None,
        fixed_rounds: int | None = None,
    ) -> "CatBoostRegressorAdapter":
        from catboost import CatBoostRegressor, Pool

        t0 = time.perf_counter()
        X_tr_obj, cat_idx = _combine_num_cat_object(X_num, X_cat_str)
        tr_pool = Pool(X_tr_obj, label=y_train, weight=w_train, cat_features=cat_idx)

        iters = int(fixed_rounds) if fixed_rounds is not None else int(self.params.get("iterations", 300))
        cb = CatBoostRegressor(
            iterations=max(1, iters),
            depth=int(self.params.get("depth", 6)),
            learning_rate=float(self.params.get("learning_rate", 0.06)),
            l2_leaf_reg=float(self.params.get("l2_leaf_reg", 3.0)),
            loss_function="RMSE",
            random_seed=self.seed,
            thread_count=self.threads,
            allow_writing_files=False,
            verbose=False,
        )
        if inner_eval is not None and fixed_rounds is None:
            Xn_iv, Xc_iv, y_iv, w_iv = inner_eval
            X_iv_obj, _ = _combine_num_cat_object(Xn_iv, Xc_iv)
            iv_pool = Pool(X_iv_obj, label=y_iv, weight=w_iv, cat_features=cat_idx)
            cb.fit(tr_pool, eval_set=iv_pool, early_stopping_rounds=int(self.params.get("patience", 30)), use_best_model=True)
            bi = cb.get_best_iteration()
            self.best_iteration = max(1, int(bi + 1) if bi is not None and bi >= 0 else iters)
        else:
            cb.fit(tr_pool)
            self.best_iteration = iters
        self.model = cb
        self.fit_seconds = time.perf_counter() - t0
        return self

    def predict(self, X_num: np.ndarray, X_cat_str: list[list[str]]) -> np.ndarray:
        from catboost import Pool

        if self.model is None:
            raise PredictContractError("CatBoostRegressorAdapter predict called before fit.")
        X_obj, cat_idx = _combine_num_cat_object(X_num, X_cat_str)
        preds = np.asarray(self.model.predict(Pool(X_obj, cat_features=cat_idx)), dtype=np.float64).ravel()
        if not np.all(np.isfinite(preds)):
            raise PredictContractError("CatBoost produced non-finite predictions.")
        return preds


def _combine_num_cat_object(X_num: np.ndarray, X_cat_str: list[list[str]]) -> tuple[np.ndarray, list[int]]:
    n = X_num.shape[0]
    n_num = X_num.shape[1]
    n_cat = len(X_cat_str)
    out = np.empty((n, n_num + n_cat), dtype=object)
    for j in range(n_num):
        out[:, j] = X_num[:, j].astype(np.float64)
    cat_idx = []
    for k, col_vals in enumerate(X_cat_str):
        c_pos = n_num + k
        out[:, c_pos] = [("__MISSING__" if v is None else str(v)) for v in col_vals]
        cat_idx.append(c_pos)
    return out, cat_idx


class XGBoostHistAdapter:
    """M6: XGBoost hist regressor with sample weights and inner-dev early stopping."""

    model_id = "xgboost"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42, threads: int = 4) -> None:
        self.params = dict(params or {})
        self.seed = int(seed)
        self.threads = int(threads)
        self.booster: Any = None
        self.best_iteration: int | None = None
        self.fit_seconds: float = 0.0

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        w_train: np.ndarray,
        *,
        inner_eval: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        fixed_rounds: int | None = None,
    ) -> "XGBoostHistAdapter":
        import xgboost as xgb

        t0 = time.perf_counter()
        dtr = xgb.DMatrix(np.asarray(X_train, dtype=np.float32), label=y_train, weight=w_train)
        params = {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "tree_method": "hist",
            "max_depth": int(self.params.get("max_depth", 5)),
            "min_child_weight": float(self.params.get("min_child_weight", 20.0)),
            "subsample": float(self.params.get("subsample", 0.80)),
            "colsample_bytree": float(self.params.get("colsample_bytree", 0.75)),
            "reg_alpha": float(self.params.get("reg_alpha", 1.0)),
            "reg_lambda": float(self.params.get("reg_lambda", 1.0)),
            "eta": float(self.params.get("learning_rate", 0.05)),
            "seed": self.seed,
            "nthread": self.threads,
            "verbosity": 0,
        }
        rounds = int(fixed_rounds) if fixed_rounds is not None else int(self.params.get("max_rounds", 300))
        if inner_eval is not None and fixed_rounds is None:
            X_iv, y_iv, w_iv = inner_eval
            div = xgb.DMatrix(np.asarray(X_iv, dtype=np.float32), label=y_iv, weight=w_iv)
            self.booster = xgb.train(
                params,
                dtr,
                num_boost_round=max(1, rounds),
                evals=[(div, "inner_val")],
                early_stopping_rounds=int(self.params.get("patience", 30)),
                verbose_eval=False,
            )
            self.best_iteration = max(1, int(self.booster.best_iteration + 1))
        else:
            self.booster = xgb.train(params, dtr, num_boost_round=max(1, rounds), verbose_eval=False)
            self.best_iteration = rounds
        self.fit_seconds = time.perf_counter() - t0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        import xgboost as xgb

        if self.booster is None:
            raise PredictContractError("XGBoostHistAdapter predict called before fit.")
        dm = xgb.DMatrix(np.asarray(X, dtype=np.float32))
        if self.best_iteration is not None:
            preds = self.booster.predict(dm, iteration_range=(0, self.best_iteration))
        else:
            preds = self.booster.predict(dm)
        preds = np.asarray(preds, dtype=np.float64).ravel()
        if not np.all(np.isfinite(preds)):
            raise PredictContractError("XGBoost produced non-finite predictions.")
        return preds


class HorizonSpecialistLGBM:
    """M7: One LightGBM specialist per horizon_id with deterministic pooled fallback."""

    model_id = "lgbm_horizon_specialist"

    def __init__(
        self,
        lgbm_params: dict[str, Any],
        *,
        min_train_rows: int = 120,
        seed: int = 42,
        threads: int = 4,
    ) -> None:
        self.lgbm_params = dict(lgbm_params)
        self.min_train_rows = int(min_train_rows)
        self.seed = int(seed)
        self.threads = int(threads)
        self.pooled_model: LightGBMAdapter | None = None
        self.specialists: dict[str, LightGBMAdapter] = {}
        self.fallback_horizons: list[str] = []
        self.best_iterations: dict[str, int] = {}

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        w_train: np.ndarray,
        horizons_train: list[str],
        *,
        cat_indices: list[int],
        feature_names: list[str],
        fixed_rounds_by_h: dict[str, int] | None = None,
        pooled_fixed_rounds: int | None = None,
    ) -> "HorizonSpecialistLGBM":
        # Always fit a pooled fallback model first
        self.pooled_model = LightGBMAdapter(self.lgbm_params, seed=self.seed, threads=self.threads).fit(
            X_train, y_train, w_train, cat_indices=cat_indices, feature_names=feature_names, fixed_rounds=pooled_fixed_rounds
        )
        h_arr = np.asarray(horizons_train)
        for h in sorted(set(horizons_train)):
            mask = h_arr == h
            cnt = int(np.sum(mask))
            if cnt < self.min_train_rows or float(np.sum(w_train[mask])) <= 0.0:
                self.fallback_horizons.append(h)
                continue
            r_h = (fixed_rounds_by_h or {}).get(h, pooled_fixed_rounds)
            spec = LightGBMAdapter(self.lgbm_params, seed=self.seed, threads=self.threads).fit(
                X_train[mask],
                y_train[mask],
                w_train[mask],
                cat_indices=cat_indices,
                feature_names=feature_names,
                fixed_rounds=r_h,
            )
            self.specialists[h] = spec
            self.best_iterations[h] = int(spec.best_iteration or (r_h or 100))
        return self

    def predict(self, X: np.ndarray, horizons: list[str]) -> np.ndarray:
        if self.pooled_model is None:
            raise PredictContractError("HorizonSpecialistLGBM predict called before fit.")
        preds = np.empty(len(horizons), dtype=np.float64)
        h_arr = np.asarray(horizons)
        for h in sorted(set(horizons)):
            mask = h_arr == h
            model = self.specialists.get(h, self.pooled_model)
            preds[mask] = model.predict(X[mask])
        return preds
