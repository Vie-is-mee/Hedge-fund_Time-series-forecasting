"""Uniform ModelAdapter interface and real CPU baselines (zero, mean, Ridge, LightGBM).

Guarantees:
- Models receive ONLY transformed feature views (never raw IDs, labels, weights as features,
  or outer validation labels).
- Safe artifact serialization (JSON + numpy .npz + native LightGBM model.txt — ZERO pickle!).
- LightGBM uses inner dev eval set ONLY for early stopping and refits on full eligible
  outer train with fixed rounds when requested.
- Non-device LightGBM exceptions propagate as ModelFitError (never masked by blind fallback).
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from forecast_lab.contracts import (
    EngineKind,
    ModelFitError,
    PredictContractError,
    atomic_write_json,
    atomic_write_text,
    sha256_file,
)
from forecast_lab.models.device import is_device_or_oom_error, probe_lgbm_device


def _validate_train_targets_weights(y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y64 = np.asarray(y, dtype=np.float64)
    w64 = np.asarray(w, dtype=np.float64)
    if y64.ndim != 1 or w64.ndim != 1 or len(y64) != len(w64) or len(y64) == 0:
        raise ModelFitError("y_train and w_train must be non-empty 1D arrays of equal length.")
    if not np.all(np.isfinite(y64)):
        raise ModelFitError("y_train contains non-finite values.")
    if not np.all(np.isfinite(w64)) or np.any(w64 < 0.0):
        raise ModelFitError("w_train must be finite and >= 0.")
    if float(np.sum(w64)) <= 0.0:
        raise ModelFitError("Sum of training sample weights must be strictly positive.")
    return y64, w64


class BaseModelAdapter(ABC):
    model_id: str
    engine_kind: EngineKind
    input_representation: str  # "none" | "linear_sparse" | "tree_dense"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42, threads: int = 4) -> None:
        self.params = dict(params or {})
        self.seed = int(seed)
        self.threads = int(threads)
        self.best_iteration: int | None = None
        self.requested_device: str = "cpu"
        self.actual_device: str = "cpu"
        self.fallback_used: bool = False
        self.fit_seconds: float = 0.0
        self.feature_names: list[str] = []

    @abstractmethod
    def fit(
        self,
        X_train: Any,
        y_train: np.ndarray,
        w_train: np.ndarray,
        *,
        inner_eval: tuple[Any, np.ndarray, np.ndarray] | None = None,
        cat_indices: list[int] | None = None,
        feature_names: list[str] | None = None,
        fixed_rounds: int | None = None,
    ) -> "BaseModelAdapter":
        ...

    @abstractmethod
    def predict(self, X: Any) -> np.ndarray:
        ...

    @abstractmethod
    def save(self, model_dir: Path) -> dict[str, Any]:
        ...

    @classmethod
    @abstractmethod
    def load(cls, model_dir: Path, meta: dict[str, Any]) -> "BaseModelAdapter":
        ...

    def describe(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "engine_kind": self.engine_kind.value,
            "input_representation": self.input_representation,
            "seed": self.seed,
            "threads": self.threads,
            "requested_device": self.requested_device,
            "actual_device": self.actual_device,
            "fallback_used": self.fallback_used,
            "best_iteration": self.best_iteration,
            "fit_seconds": round(self.fit_seconds, 4),
            "feature_count": len(self.feature_names),
            "feature_names": list(self.feature_names),
            "params": dict(self.params),
        }


class ZeroAdapter(BaseModelAdapter):
    """M0: Constant zero baseline (competition official score == 0 when denom > 0)."""

    model_id = "zero"
    engine_kind = EngineKind.RULE_BASELINE
    input_representation = "none"

    def fit(
        self,
        X_train: Any,
        y_train: np.ndarray,
        w_train: np.ndarray,
        *,
        inner_eval: tuple[Any, np.ndarray, np.ndarray] | None = None,
        cat_indices: list[int] | None = None,
        feature_names: list[str] | None = None,
        fixed_rounds: int | None = None,
    ) -> "ZeroAdapter":
        t0 = time.perf_counter()
        _validate_train_targets_weights(y_train, w_train)
        self.feature_names = list(feature_names or [])
        self.fit_seconds = time.perf_counter() - t0
        return self

    def predict(self, X: Any) -> np.ndarray:
        n = int(X.shape[0]) if hasattr(X, "shape") else len(X)
        return np.zeros(n, dtype=np.float64)

    def save(self, model_dir: Path) -> dict[str, Any]:
        model_dir.mkdir(parents=True, exist_ok=True)
        p = atomic_write_json(model_dir / "zero_model.json", {"constant": 0.0, "feature_names": self.feature_names})
        return {"model_file": p.name, "model_sha256": sha256_file(p), **self.describe()}

    @classmethod
    def load(cls, model_dir: Path, meta: dict[str, Any]) -> "ZeroAdapter":
        obj = cls(params=meta.get("params"), seed=meta.get("seed", 42), threads=meta.get("threads", 4))
        obj.feature_names = list(meta.get("feature_names", []))
        return obj


class WeightedMeanAdapter(BaseModelAdapter):
    """M1: Weighted training target mean computed strictly on eligible training rows."""

    model_id = "mean"
    engine_kind = EngineKind.RULE_BASELINE
    input_representation = "none"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42, threads: int = 4) -> None:
        super().__init__(params=params, seed=seed, threads=threads)
        self.weighted_mean: float = 0.0

    def fit(
        self,
        X_train: Any,
        y_train: np.ndarray,
        w_train: np.ndarray,
        *,
        inner_eval: tuple[Any, np.ndarray, np.ndarray] | None = None,
        cat_indices: list[int] | None = None,
        feature_names: list[str] | None = None,
        fixed_rounds: int | None = None,
    ) -> "WeightedMeanAdapter":
        t0 = time.perf_counter()
        y64, w64 = _validate_train_targets_weights(y_train, w_train)
        self.weighted_mean = float(np.sum(w64 * y64) / np.sum(w64))
        self.feature_names = list(feature_names or [])
        self.fit_seconds = time.perf_counter() - t0
        return self

    def predict(self, X: Any) -> np.ndarray:
        n = int(X.shape[0]) if hasattr(X, "shape") else len(X)
        return np.full(n, self.weighted_mean, dtype=np.float64)

    def save(self, model_dir: Path) -> dict[str, Any]:
        model_dir.mkdir(parents=True, exist_ok=True)
        p = atomic_write_json(
            model_dir / "mean_model.json",
            {"weighted_mean": self.weighted_mean, "feature_names": self.feature_names},
        )
        return {"model_file": p.name, "model_sha256": sha256_file(p), **self.describe()}

    @classmethod
    def load(cls, model_dir: Path, meta: dict[str, Any]) -> "WeightedMeanAdapter":
        with (model_dir / meta["model_file"]).open("r", encoding="utf-8") as fh:
            d = json.load(fh)
        obj = cls(params=meta.get("params"), seed=meta.get("seed", 42), threads=meta.get("threads", 4))
        obj.weighted_mean = float(d["weighted_mean"])
        obj.feature_names = list(d.get("feature_names", meta.get("feature_names", [])))
        return obj


class WeightedRidgeAdapter(BaseModelAdapter):
    """M2: Weighted L2-regularized linear model over sparse standardized+OHE features.

    Serialized safely as numpy float64 coefficients + JSON intercept (zero pickle!).
    """

    model_id = "ridge"
    engine_kind = EngineKind.REAL_MODEL
    input_representation = "linear_sparse"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42, threads: int = 4) -> None:
        super().__init__(params=params, seed=seed, threads=threads)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.n_linear_features_: int = 0

    def fit(
        self,
        X_train: Any,
        y_train: np.ndarray,
        w_train: np.ndarray,
        *,
        inner_eval: tuple[Any, np.ndarray, np.ndarray] | None = None,
        cat_indices: list[int] | None = None,
        feature_names: list[str] | None = None,
        fixed_rounds: int | None = None,
    ) -> "WeightedRidgeAdapter":
        from scipy import sparse
        from sklearn.linear_model import Ridge

        t0 = time.perf_counter()
        y64, w64 = _validate_train_targets_weights(y_train, w_train)
        if not sparse.issparse(X_train):
            X_mat = sparse.csr_matrix(np.asarray(X_train, dtype=np.float64))
        else:
            X_mat = X_train.tocsr()

        if X_mat.shape[0] != len(y64):
            raise ModelFitError(f"X_train rows ({X_mat.shape[0]}) != y_train length ({len(y64)}).")
        if not np.all(np.isfinite(X_mat.data)):
            raise ModelFitError("X_train contains non-finite values for Ridge.")

        alpha = float(self.params.get("alpha", 1.0))
        if alpha <= 0.0:
            raise ModelFitError(f"Ridge alpha must be > 0, got {alpha}")

        # RT-07 fix: normalize sample weights to mean 1.0 by default so L2 alpha is
        # invariant to arbitrary positive rescaling of sample weights (e.g. w ~ 1e7).
        normalize_weights = bool(self.params.get("normalize_weights", True))
        if normalize_weights:
            mean_w = float(np.mean(w64))
            w_fit = w64 / mean_w if mean_w > 0.0 else w64
        else:
            w_fit = w64

        est = Ridge(alpha=alpha, fit_intercept=True, solver="lsqr", tol=1e-6, max_iter=1000, random_state=self.seed)
        est.fit(X_mat, y64, sample_weight=w_fit)

        self.coef_ = np.asarray(est.coef_, dtype=np.float64).ravel()
        self.intercept_ = float(est.intercept_)
        self.n_linear_features_ = int(X_mat.shape[1])
        self.feature_names = list(feature_names or [])
        self.fit_seconds = time.perf_counter() - t0
        return self

    def predict(self, X: Any) -> np.ndarray:
        from scipy import sparse

        if self.coef_ is None:
            raise PredictContractError("WeightedRidgeAdapter.predict called before fit/load.")
        if sparse.issparse(X):
            if X.shape[1] != self.n_linear_features_:
                raise PredictContractError(
                    f"Ridge feature width mismatch: expected {self.n_linear_features_}, got {X.shape[1]}."
                )
            preds = np.asarray(X.dot(self.coef_), dtype=np.float64).ravel() + self.intercept_
        else:
            arr = np.asarray(X, dtype=np.float64)
            if arr.shape[1] != self.n_linear_features_:
                raise PredictContractError(
                    f"Ridge feature width mismatch: expected {self.n_linear_features_}, got {arr.shape[1]}."
                )
            preds = arr @ self.coef_ + self.intercept_
        if not np.all(np.isfinite(preds)):
            raise PredictContractError("WeightedRidgeAdapter produced non-finite predictions.")
        return preds

    def save(self, model_dir: Path) -> dict[str, Any]:
        if self.coef_ is None:
            raise ModelFitError("Cannot save unfitted WeightedRidgeAdapter.")
        model_dir.mkdir(parents=True, exist_ok=True)
        npz_path = model_dir / "ridge_weights.npz"
        np.savez(npz_path, coef=self.coef_.astype(np.float64))
        json_path = atomic_write_json(
            model_dir / "ridge_model.json",
            {
                "intercept": self.intercept_,
                "n_linear_features": self.n_linear_features_,
                "weights_file": npz_path.name,
                "weights_sha256": sha256_file(npz_path),
                "feature_names": self.feature_names,
                "params": self.params,
            },
        )
        return {
            "model_file": json_path.name,
            "model_sha256": sha256_file(json_path),
            "weights_file": npz_path.name,
            "weights_sha256": sha256_file(npz_path),
            **self.describe(),
        }

    @classmethod
    def load(cls, model_dir: Path, meta: dict[str, Any]) -> "WeightedRidgeAdapter":
        with (model_dir / meta["model_file"]).open("r", encoding="utf-8") as fh:
            d = json.load(fh)
        npz_path = model_dir / d["weights_file"]
        actual_sha = sha256_file(npz_path)
        if actual_sha != d["weights_sha256"]:
            raise PredictContractError("Ridge weights_sha256 mismatch on load.")
        with np.load(npz_path, allow_pickle=False) as data:
            coef = np.asarray(data["coef"], dtype=np.float64).ravel()
        obj = cls(params=d.get("params", meta.get("params")), seed=meta.get("seed", 42), threads=meta.get("threads", 4))
        obj.coef_ = coef
        obj.intercept_ = float(d["intercept"])
        obj.n_linear_features_ = int(d["n_linear_features"])
        obj.feature_names = list(d.get("feature_names", meta.get("feature_names", [])))
        return obj


class LightGBMAdapter(BaseModelAdapter):
    """M3: Regularized LightGBM regression with inner-dev early stopping and safe native persistence."""

    model_id = "lgbm"
    engine_kind = EngineKind.REAL_MODEL
    input_representation = "tree_dense"

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        seed: int = 42,
        threads: int = 4,
        requested_device: str = "cpu",
    ) -> None:
        super().__init__(params=params, seed=seed, threads=threads)
        self.requested_device = requested_device
        self.booster: lgb.Booster | None = None

    def _build_lgb_params(self, device: str) -> tuple[dict[str, Any], dict[str, Any], int, int]:
        p = self.params
        max_rounds = int(p.get("max_rounds", 150))
        patience = int(p.get("patience", 20))
        max_bin = int(p.get("max_bin", 63))
        lgb_params = {
            "objective": "regression",
            "metric": "rmse",
            "boosting_type": "gbdt",
            "num_leaves": int(p.get("num_leaves", 15)),
            "max_depth": int(p.get("max_depth", 4)),
            "min_data_in_leaf": int(p.get("min_data_in_leaf", 20)),
            "min_sum_hessian_in_leaf": float(p.get("min_sum_hessian_in_leaf", 1.0)),
            "min_gain_to_split": float(p.get("min_gain_to_split", 0.0)),
            "lambda_l1": float(p.get("lambda_l1", 1.0)),
            "lambda_l2": float(p.get("lambda_l2", 1.0)),
            "feature_fraction": float(p.get("feature_fraction", 0.80)),
            "bagging_fraction": float(p.get("bagging_fraction", 0.80)),
            "bagging_freq": int(p.get("bagging_freq", 5)),
            "learning_rate": float(p.get("learning_rate", 0.05)),
            "max_cat_threshold": int(p.get("max_cat_threshold", 64)),
            "device_type": device,
            "deterministic": True,
            "force_col_wise": True,
            "seed": self.seed,
            "feature_fraction_seed": self.seed + 1,
            "bagging_seed": self.seed + 2,
            "data_random_seed": self.seed + 3,
            "num_threads": self.threads,
            "verbose": -1,
        }
        dataset_params = {"max_bin": max_bin}
        return lgb_params, dataset_params, max_rounds, patience

    def fit(
        self,
        X_train: Any,
        y_train: np.ndarray,
        w_train: np.ndarray,
        *,
        inner_eval: tuple[Any, np.ndarray, np.ndarray] | None = None,
        cat_indices: list[int] | None = None,
        feature_names: list[str] | None = None,
        fixed_rounds: int | None = None,
    ) -> "LightGBMAdapter":
        t0 = time.perf_counter()
        y64, w64 = _validate_train_targets_weights(y_train, w_train)
        X_tr = np.asarray(X_train, dtype=np.float32)
        if X_tr.ndim != 2 or X_tr.shape[0] != len(y64):
            raise ModelFitError(f"X_train shape {X_tr.shape} incompatible with y_train len {len(y64)}.")

        probe = probe_lgbm_device(self.requested_device, self.threads, allow_cpu_fallback=True)
        self.actual_device = probe.actual_device
        self.fallback_used = probe.fallback_used

        lgb_params, dataset_params, max_rounds, patience = self._build_lgb_params(self.actual_device)
        feat_names = list(feature_names) if feature_names else [f"f_{i}" for i in range(X_tr.shape[1])]
        self.feature_names = feat_names
        cats = list(cat_indices or [])

        def _train_once(active_params: dict[str, Any], X_fit: np.ndarray, y_fit: np.ndarray, w_fit: np.ndarray, eval_tuple: Any, rounds: int, use_es: bool) -> lgb.Booster:
            ds_tr = lgb.Dataset(
                X_fit,
                label=y_fit,
                weight=w_fit,
                feature_name=feat_names,
                categorical_feature=cats if cats else "auto",
                params=dataset_params,
                free_raw_data=True,
            )
            valid_sets = [ds_tr]
            valid_names = ["train"]
            callbacks: list[Any] = []
            if eval_tuple is not None and use_es:
                X_iv, y_iv, w_iv = eval_tuple
                y_iv64, w_iv64 = _validate_train_targets_weights(y_iv, w_iv)
                ds_iv = lgb.Dataset(
                    np.asarray(X_iv, dtype=np.float32),
                    label=y_iv64,
                    weight=w_iv64,
                    feature_name=feat_names,
                    categorical_feature=cats if cats else "auto",
                    params=dataset_params,
                    reference=ds_tr,
                    free_raw_data=True,
                )
                valid_sets.append(ds_iv)
                valid_names.append("inner_val")
                callbacks.append(lgb.early_stopping(stopping_rounds=patience, verbose=False))

            return lgb.train(
                active_params,
                ds_tr,
                num_boost_round=max(1, int(rounds)),
                valid_sets=valid_sets,
                valid_names=valid_names,
                callbacks=callbacks,
            )

        try:
            if fixed_rounds is not None:
                rounds = max(1, int(fixed_rounds))
                self.booster = _train_once(lgb_params, X_tr, y64, w64, None, rounds, use_es=False)
                self.best_iteration = rounds
            elif inner_eval is not None:
                # Train with early stopping STRICTLY on inner_eval (never outer val!)
                # Here caller passes inner_train as (X_tr, y64, w64) and inner_val as inner_eval.
                self.booster = _train_once(lgb_params, X_tr, y64, w64, inner_eval, max_rounds, use_es=True)
                self.best_iteration = int(self.booster.best_iteration or max_rounds)
            else:
                self.booster = _train_once(lgb_params, X_tr, y64, w64, None, max_rounds, use_es=False)
                self.best_iteration = max_rounds
        except lgb.basic.LightGBMError as exc:
            if self.actual_device != "cpu" and is_device_or_oom_error(exc):
                self.actual_device = "cpu"
                self.fallback_used = True
                cpu_params = dict(lgb_params, device_type="cpu")
                rounds = max(1, int(fixed_rounds)) if fixed_rounds is not None else max_rounds
                self.booster = _train_once(
                    cpu_params,
                    X_tr,
                    y64,
                    w64,
                    None if fixed_rounds is not None else inner_eval,
                    rounds,
                    use_es=(fixed_rounds is None and inner_eval is not None),
                )
                self.best_iteration = int(self.booster.best_iteration or rounds)
            else:
                # Schema / parameter / data bugs MUST fail closed!
                raise ModelFitError(f"LightGBM training error (not masked by fallback): {exc}") from exc

        self.fit_seconds = time.perf_counter() - t0
        return self

    def predict(self, X: Any) -> np.ndarray:
        if self.booster is None:
            raise PredictContractError("LightGBMAdapter.predict called before fit/load.")
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.booster.num_feature():
            raise PredictContractError(
                f"LightGBM feature width mismatch: expected {self.booster.num_feature()}, got {X_arr.shape}."
            )
        if X_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        preds = np.asarray(
            self.booster.predict(X_arr, num_iteration=self.best_iteration, num_threads=self.threads),
            dtype=np.float64,
        )
        if not np.all(np.isfinite(preds)):
            raise PredictContractError("LightGBMAdapter produced non-finite predictions.")
        return preds

    def save(self, model_dir: Path) -> dict[str, Any]:
        if self.booster is None:
            raise ModelFitError("Cannot save unfitted LightGBMAdapter.")
        model_dir.mkdir(parents=True, exist_ok=True)
        model_str = self.booster.model_to_string(num_iteration=self.best_iteration)
        p = atomic_write_text(model_dir / "model.txt", model_str)
        return {"model_file": p.name, "model_sha256": sha256_file(p), **self.describe()}

    @classmethod
    def load(cls, model_dir: Path, meta: dict[str, Any]) -> "LightGBMAdapter":
        model_path = model_dir / meta["model_file"]
        if not model_path.exists():
            raise PredictContractError(f"LightGBM model file missing: {model_path}")
        if "model_sha256" in meta:
            actual = sha256_file(model_path)
            if actual != meta["model_sha256"]:
                raise PredictContractError(
                    f"LightGBM model.txt SHA-256 mismatch: expected {meta['model_sha256']}, got {actual}."
                )
        booster = lgb.Booster(model_file=str(model_path))
        obj = cls(
            params=meta.get("params"),
            seed=meta.get("seed", 42),
            threads=meta.get("threads", 4),
            requested_device=meta.get("requested_device", "cpu"),
        )
        obj.booster = booster
        obj.actual_device = meta.get("actual_device", "cpu")
        obj.fallback_used = bool(meta.get("fallback_used", False))
        obj.best_iteration = meta.get("best_iteration")
        obj.feature_names = list(booster.feature_name())
        expected_names = meta.get("feature_names")
        if expected_names and list(expected_names) != obj.feature_names:
            raise PredictContractError("Loaded LightGBM feature names do not match bundle manifest.")
        return obj


def create_model_adapter(
    model_name: str,
    *,
    ridge_params: dict[str, Any] | None = None,
    lgbm_params: dict[str, Any] | None = None,
    seed: int = 42,
    threads: int = 4,
    device: str = "cpu",
) -> BaseModelAdapter:
    if model_name == "zero":
        return ZeroAdapter(seed=seed, threads=threads)
    if model_name == "mean":
        return WeightedMeanAdapter(seed=seed, threads=threads)
    if model_name == "ridge":
        return WeightedRidgeAdapter(params=ridge_params, seed=seed, threads=threads)
    if model_name == "lgbm":
        return LightGBMAdapter(params=lgbm_params, seed=seed, threads=threads, requested_device=device)
    raise ModelFitError(f"Unsupported model name: '{model_name}'")


def load_model_adapter(model_dir: Path, meta: dict[str, Any]) -> BaseModelAdapter:
    mid = meta.get("model_id")
    if mid == "zero":
        return ZeroAdapter.load(model_dir, meta)
    if mid == "mean":
        return WeightedMeanAdapter.load(model_dir, meta)
    if mid == "ridge":
        return WeightedRidgeAdapter.load(model_dir, meta)
    if mid == "lgbm":
        return LightGBMAdapter.load(model_dir, meta)
    raise PredictContractError(f"Unsupported model_id in artifact manifest: {mid!r}")
