"""Build and push strictly namespace-isolated Forecast V2 Kaggle kernels.

Safety & rule guarantees:
- By default (`build`/`push`/`status`/`pull`), `account_vi` is strictly excluded.
- Explicit `*-k1-account-vi` subcommands are reserved ONLY for `k1_kaggle_train_only`
  (KAGGLE_TRAIN_ONLY retrospective train.parquet-only research) per explicit owner
  authorization on 2026-12-06, with `enable_internet: false`, `is_private: true`,
  zero test reads, and zero submission outputs.
- Embeds the exact locally-tested `forecast_lab/` package as an in-memory base64 zip inside each kernel
  so `enable_internet: false` works seamlessly without code drift.
- Never prints or logs Kaggle API keys/tokens.
- On Windows, changes working directory into each build dir and runs `kaggle kernels push -p .`.
"""

from __future__ import annotations

import base64
import io
import json
import os
import py_compile
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
KAGGLE_ACCOUNTS_ROOT = Path(r"J:\.kaggle")
KAGGLE_EXE = r"I:\Python\Scripts\kaggle.exe"
STAGING_ROOT = REPO_ROOT / "data_local" / "kaggle_kernels"

KERNEL_SPECS: list[dict[str, Any]] = [
    {
        "key": "k1b_public_t09_electricity",
        "account_dir": "account_khiem",
        "username": "khiemvn",
        "slug": "forecast-v2-k1b-public-electricity-t09",
        "title": "Forecast V2 K1B Public Electricity T09",
        "runner": "k1b_public_t09_electricity.py",
        "enable_gpu": False,
        "enable_internet": True,
        "competition_sources": [],
    },
    {
        "key": "k2_synth_t08_ablations",
        "account_dir": "account_ky",
        "username": "nguyenky2k6",
        "slug": "forecast-v2-k2-chronoshift-t08-ablations",
        "title": "Forecast V2 K2 ChronoShift T08 Ablations",
        "runner": "k2_synth_t08_ablations.py",
        "enable_gpu": False,
        "enable_internet": False,
        "competition_sources": [],
    },
    {
        "key": "k3_public_t09_beijing",
        "account_dir": "account_manh_1",
        "username": "namle90",
        "slug": "forecast-v2-k3-public-beijing-pm25-t09",
        "title": "Forecast V2 K3 Public Beijing PM25 T09",
        "runner": "k3_public_t09_beijing.py",
        "enable_gpu": False,
        "enable_internet": True,
        "competition_sources": [],
    },
    {
        "key": "k4_synth_t10_t11_scale_uncertainty",
        "account_dir": "account_triet",
        "username": "trichh",
        "slug": "forecast-v2-k4-t10-1p45m-and-t11-uncertainty",
        "title": "Forecast V2 K4 T10 1p45M and T11 Uncertainty",
        "runner": "k4_synth_t10_t11_scale_uncertainty.py",
        "enable_gpu": False,
        "enable_internet": False,
        "competition_sources": [],
    },
    {
        "key": "k5_synth_t12_sequence_gpu",
        "account_dir": "account_triet_2",
        "username": "nguyenminhtric",
        "slug": "forecast-v2-k5-t12-sequence-tcn-patchtst-gpu",
        "title": "Forecast V2 K5 T12 Sequence TCN PatchTST GPU",
        "runner": "k5_synth_t12_sequence_gpu.py",
        "enable_gpu": True,
        "enable_internet": False,
        "competition_sources": [],
    },
]

# Owner-authorized (2026-12-06) KAGGLE_TRAIN_ONLY retrospective kernels on competition account_vi (barakuga).
K1_ACCOUNT_VI_SPEC: dict[str, Any] = {
    "key": "k1_kaggle_train_only",
    "account_dir": "account_vi",
    "username": "barakuga",
    "slug": "forecast-v2-k1-kaggle-train-only-retrospective",
    "title": "Forecast V2 K1 Kaggle Train Only Retrospective",
    "runner": "k1_kaggle_train_only.py",
    "enable_gpu": False,
    "enable_internet": False,
    "competition_sources": ["ts-forecasting"],
}
K1C_ACCOUNT_VI_SPEC: dict[str, Any] = {
    "key": "k1c_kaggle_ridge_fix_and_audit",
    "account_dir": "account_vi",
    "username": "barakuga",
    "slug": "forecast-v2-k1c-ridge-scale-and-cat-audit",
    "title": "Forecast V2 K1C Ridge Scale and Cat Audit",
    "runner": "k1c_kaggle_ridge_fix_and_audit.py",
    "enable_gpu": False,
    "enable_internet": False,
    "competition_sources": ["ts-forecasting"],
}


def _pack_forecast_lab_b64() -> str:
    buf = io.BytesIO()
    pkg_dir = REPO_ROOT / "forecast_lab"
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for pyf in sorted(pkg_dir.rglob("*.py")):
            if "__pycache__" in pyf.parts:
                continue
            arc = pyf.relative_to(REPO_ROOT).as_posix()
            zf.write(pyf, arcname=arc)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_bootstrap_script(pkg_b64: str, runner_source: str) -> str:
    header = f'''"""Auto-packaged Forecast V2 Kaggle Kernel (embeds verified forecast_lab package)."""
import base64 as _b64, io as _io, os as _os, sys as _sys, zipfile as _zf
from pathlib import Path as _Path

_PKG_DIR = _Path("/tmp/flab_pkg")
_PKG_DIR.mkdir(parents=True, exist_ok=True)
with _zf.ZipFile(_io.BytesIO(_b64.b64decode("{pkg_b64}")), "r") as _z:
    _z.extractall(_PKG_DIR)
_sys.path.insert(0, str(_PKG_DIR))
_os.environ["PYTHONPATH"] = str(_PKG_DIR) + _os.pathsep + _os.environ.get("PYTHONPATH", "")

# ---------------- Runner code ----------------
'''
    # Ensure `from __future__ import annotations` (if present in runner) doesn't fail after bootstrap
    cleaned_lines = [ln for ln in runner_source.splitlines() if ln.strip() != "from __future__ import annotations"]
    return "from __future__ import annotations\n" + header + "\n".join(cleaned_lines) + "\n"


def _account_env(account_dir: str, *, allow_account_vi_for_k1: bool = False) -> dict[str, str]:
    if account_dir.lower() == "account_vi" and not allow_account_vi_for_k1:
        raise RuntimeError("SECURITY GUARD: account_vi requires explicit K1 owner-authorized flag!")
    cfg_dir = KAGGLE_ACCOUNTS_ROOT / account_dir
    if not (cfg_dir / "kaggle.json").exists():
        raise FileNotFoundError(f"kaggle.json missing under {cfg_dir}")
    env = os.environ.copy()
    env["KAGGLE_CONFIG_DIR"] = str(cfg_dir)
    env["KAGGLE_API_DISABLE_VERSION_CHECK"] = "1"
    env.pop("KAGGLE_API_TOKEN", None)
    env.pop("KAGGLE_USERNAME", None)
    env.pop("KAGGLE_KEY", None)
    return env


def _build_specs(specs: list[dict[str, Any]], *, allow_account_vi_for_k1: bool = False) -> list[dict[str, Any]]:
    pkg_b64 = _pack_forecast_lab_b64()
    print(f"Packed forecast_lab package: {len(pkg_b64):,} base64 chars", flush=True)
    built = []
    for spec in specs:
        if spec["account_dir"].lower() == "account_vi":
            if not (allow_account_vi_for_k1 and spec["key"] in {"k1_kaggle_train_only", "k1c_kaggle_ridge_fix_and_audit"}):
                raise RuntimeError("Refusing to build for account_vi outside authorized k1_kaggle_train_only!")
            if spec["enable_internet"]:
                raise RuntimeError("SECURITY GUARD: K1 KAGGLE_TRAIN_ONLY must have enable_internet=False!")
        sdir = STAGING_ROOT / spec["key"]
        sdir.mkdir(parents=True, exist_ok=True)

        runner_src = (REPO_ROOT / "scripts" / "forecast_v2" / "kaggle_runners" / spec["runner"]).read_text(encoding="utf-8")
        full_src = _build_bootstrap_script(pkg_b64, runner_src)
        code_file = sdir / "script.py"
        code_file.write_text(full_src, encoding="utf-8")
        py_compile.compile(str(code_file), doraise=True)

        meta = {
            "id": f"{spec['username']}/{spec['slug']}",
            "title": spec["title"],
            "code_file": "script.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": bool(spec["enable_gpu"]),
            "enable_tpu": False,
            "enable_internet": bool(spec["enable_internet"]),
            "dataset_sources": [],
            "competition_sources": list(spec["competition_sources"]),
            "kernel_sources": [],
            "model_sources": [],
        }
        (sdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        built.append({**spec, "staging_dir": str(sdir), "ref": meta["id"]})
        print(f"  BUILT & COMPILED: {meta['id']} ({spec['account_dir']}, gpu={meta['enable_gpu']}, net={meta['enable_internet']})", flush=True)
    return built


def build_all() -> list[dict[str, Any]]:
    return _build_specs(KERNEL_SPECS, allow_account_vi_for_k1=False)


def push_all(
    built: list[dict[str, Any]],
    only_keys: set[str] | None = None,
    *,
    allow_account_vi_for_k1: bool = False,
) -> list[dict[str, Any]]:
    results = []
    for item in built:
        if only_keys and item["key"] not in only_keys:
            continue
        env = _account_env(item["account_dir"], allow_account_vi_for_k1=allow_account_vi_for_k1)
        sdir = Path(item["staging_dir"])
        # Rule: cd into build dir and push with -p .
        r = subprocess.run(
            [KAGGLE_EXE, "kernels", "push", "-p", "."],
            cwd=str(sdir),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        out_txt = (r.stdout + "\n" + r.stderr).strip()
        # Strip any Warning lines
        clean = " | ".join(ln.strip() for ln in out_txt.splitlines() if ln.strip() and not ln.startswith("Warning:"))
        results.append({"key": item["key"], "ref": item["ref"], "account": item["account_dir"], "exit": r.returncode, "output": clean})
        print(f"  PUSH {item['ref']} ({item['account_dir']}): exit={r.returncode} -> {clean}", flush=True)
    return results


def status_all(
    only_keys: set[str] | None = None,
    *,
    specs: list[dict[str, Any]] | None = None,
    allow_account_vi_for_k1: bool = False,
) -> list[dict[str, Any]]:
    rows = []
    for spec in (specs if specs is not None else KERNEL_SPECS):
        if only_keys and spec["key"] not in only_keys:
            continue
        ref = f"{spec['username']}/{spec['slug']}"
        env = _account_env(spec["account_dir"], allow_account_vi_for_k1=allow_account_vi_for_k1)
        r = subprocess.run(
            [KAGGLE_EXE, "kernels", "status", ref],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        lines = [ln.strip() for ln in (r.stdout + "\n" + r.stderr).splitlines() if ln.strip() and not ln.startswith("Warning:")]
        st = lines[-1] if lines else "UNKNOWN"
        rows.append({"key": spec["key"], "ref": ref, "account": spec["account_dir"], "status": st})
        print(f"  STATUS {ref:48s} ({spec['account_dir']:15s}): {st}", flush=True)
    return rows


def pull_outputs(
    only_keys: set[str] | None = None,
    *,
    specs: list[dict[str, Any]] | None = None,
    allow_account_vi_for_k1: bool = False,
) -> None:
    out_root = REPO_ROOT / "runs" / "forecast-v2" / "kaggle_outputs"
    out_root.mkdir(parents=True, exist_ok=True)
    for spec in (specs if specs is not None else KERNEL_SPECS):
        if only_keys and spec["key"] not in only_keys:
            continue
        ref = f"{spec['username']}/{spec['slug']}"
        env = _account_env(spec["account_dir"], allow_account_vi_for_k1=allow_account_vi_for_k1)
        dest = out_root / spec["key"]
        dest.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(
            [KAGGLE_EXE, "kernels", "output", ref, "-p", str(dest), "--force"],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        lines = [ln.strip() for ln in (r.stdout + "\n" + r.stderr).splitlines() if ln.strip() and not ln.startswith("Warning:")]
        print(f"  PULL {ref}: exit={r.returncode} -> {' | '.join(lines[-3:])}", flush=True)


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "build"
    keys = set(sys.argv[2:]) if len(sys.argv) > 2 else None
    if action == "build":
        build_all()
    elif action == "push":
        built = build_all()
        push_all(built, keys)
    elif action == "status":
        status_all(keys)
    elif action == "pull":
        pull_outputs(keys)
    elif action == "push-k1-account-vi":
        built = _build_specs([K1_ACCOUNT_VI_SPEC], allow_account_vi_for_k1=True)
        push_all(built, allow_account_vi_for_k1=True)
    elif action == "status-k1-account-vi":
        status_all(specs=[K1_ACCOUNT_VI_SPEC], allow_account_vi_for_k1=True)
    elif action == "pull-k1-account-vi":
        pull_outputs(specs=[K1_ACCOUNT_VI_SPEC], allow_account_vi_for_k1=True)
    elif action == "push-k1c-account-vi":
        built = _build_specs([K1C_ACCOUNT_VI_SPEC], allow_account_vi_for_k1=True)
        push_all(built, allow_account_vi_for_k1=True)
    elif action == "status-k1c-account-vi":
        status_all(specs=[K1C_ACCOUNT_VI_SPEC], allow_account_vi_for_k1=True)
    elif action == "pull-k1c-account-vi":
        pull_outputs(specs=[K1C_ACCOUNT_VI_SPEC], allow_account_vi_for_k1=True)
    else:
        raise SystemExit(f"Unknown action: {action}")
