"""Live LightGBM device capability probe and structured error classification.

Addresses audit finding A07:
- Never assumes `nvidia-smi` implies a CUDA-enabled LightGBM build.
- Runs an actual tiny `lgb.train` fit probe to confirm backend viability.
- Classifies LightGBM errors so only genuine device/OOM failures trigger policy fallback;
  data, schema, or parameter bugs propagate immediately as ModelFitError.
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import asdict, dataclass
from typing import Any

import lightgbm as lgb
import numpy as np

from forecast_lab.contracts import ModelFitError

DEVICE_UNAVAILABLE_PATTERNS = (
    "cuda tree learner was not enabled",
    "gpu tree learner was not enabled",
    "no opencl device found",
    "cuda error",
    "opencl",
    "out of memory",
    "cuda_error_out_of_memory",
)


@dataclass(frozen=True)
class DeviceProbeResult:
    requested_device: str
    actual_device: str
    fallback_used: bool
    nvidia_smi_present: bool
    probe_ms: float
    diagnostic: str
    lightgbm_version: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_device_or_oom_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(pat in msg for pat in DEVICE_UNAVAILABLE_PATTERNS)


def check_nvidia_smi() -> bool:
    try:
        res = subprocess.run(["nvidia-smi"], capture_output=True, timeout=5)
        return res.returncode == 0
    except Exception:
        return False


def _run_tiny_lgb_probe(device: str, threads: int) -> tuple[bool, float, str]:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 4)).astype(np.float32)
    y = (1.5 * X[:, 0] - 0.8 * X[:, 1]).astype(np.float32)
    w = np.ones(120, dtype=np.float32)
    t0 = time.perf_counter()
    try:
        ds = lgb.Dataset(X, label=y, weight=w, params={"max_bin": 31}, free_raw_data=True)
        params = {
            "objective": "regression",
            "metric": "rmse",
            "device_type": device,
            "num_leaves": 7,
            "min_data_in_leaf": 10,
            "learning_rate": 0.1,
            "seed": 42,
            "deterministic": True,
            "force_col_wise": True,
            "num_threads": max(1, int(threads)),
            "verbose": -1,
        }
        model = lgb.train(params, ds, num_boost_round=5)
        preds = model.predict(X[:4])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not np.all(np.isfinite(preds)):
            return False, elapsed_ms, "non-finite probe predictions"
        return True, elapsed_ms, "ok"
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return False, elapsed_ms, f"{type(exc).__name__}: {exc}"


def probe_lgbm_device(
    requested_device: str = "cpu",
    threads: int = 4,
    *,
    allow_cpu_fallback: bool = True,
) -> DeviceProbeResult:
    """Verify actual LightGBM backend via a tiny fit probe."""
    nv_ok = check_nvidia_smi()
    req = requested_device.strip().lower()
    if req not in {"cpu", "cuda", "gpu"}:
        raise ModelFitError(f"Unsupported requested device '{requested_device}'; expected cpu|cuda|gpu.")

    ok, ms, diag = _run_tiny_lgb_probe(req, threads)
    if ok:
        return DeviceProbeResult(
            requested_device=req,
            actual_device=req,
            fallback_used=False,
            nvidia_smi_present=nv_ok,
            probe_ms=round(ms, 2),
            diagnostic=diag,
            lightgbm_version=lgb.__version__,
        )

    if req != "cpu" and allow_cpu_fallback:
        cpu_ok, cpu_ms, cpu_diag = _run_tiny_lgb_probe("cpu", threads)
        if cpu_ok:
            return DeviceProbeResult(
                requested_device=req,
                actual_device="cpu",
                fallback_used=True,
                nvidia_smi_present=nv_ok,
                probe_ms=round(cpu_ms, 2),
                diagnostic=f"Requested '{req}' unavailable ({diag}); fell back to cpu.",
                lightgbm_version=lgb.__version__,
            )
        raise ModelFitError(f"Both '{req}' ({diag}) and cpu fallback ({cpu_diag}) probes failed.")

    raise ModelFitError(f"LightGBM device probe failed for '{req}': {diag}")
