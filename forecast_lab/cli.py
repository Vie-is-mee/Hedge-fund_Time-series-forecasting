"""Command-line interface for Forecast V2 (`python -m forecast_lab ...`).

Uses lazy imports per subcommand so lightweight commands (`generate`, `validate`,
`split`, `fetch-public`, `predict`) never load unnecessary libraries (`sklearn`,
`matplotlib`, etc.) into memory.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

from forecast_lab.config import load_config
from forecast_lab.contracts import ForecastLabError, Namespace


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False))


def cmd_doctor(args: argparse.Namespace) -> int:
    import lightgbm as lgb
    import numpy as np
    import psutil
    import pyarrow as pa
    import sklearn

    from forecast_lab.data.registry import check_dataset_rights
    from forecast_lab.models.device import probe_lgbm_device

    cfg = load_config(args.config)
    probe = probe_lgbm_device(cfg.models.device, cfg.models.threads, allow_cpu_fallback=True)
    disk = shutil.disk_usage(Path.cwd())
    rights_status = "OK"
    rights_detail = ""
    try:
        check_dataset_rights(cfg)
    except ForecastLabError as exc:
        rights_status = exc.status.value
        rights_detail = str(exc)

    summary = {
        "status": "OK" if rights_status == "OK" else rights_status,
        "namespace": cfg.namespace,
        "dataset_id": cfg.dataset_id,
        "config_sha256": cfg.config_sha256(),
        "rights_status": rights_status,
        "rights_detail": rights_detail,
        "device_probe": probe.to_dict(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_physical": psutil.cpu_count(logical=False),
            "cpu_logical": psutil.cpu_count(logical=True),
            "ram_total_mb": round(psutil.virtual_memory().total / (1024**2), 1),
            "ram_available_mb": round(psutil.virtual_memory().available / (1024**2), 1),
            "cwd_disk_free_gb": round(disk.free / (1024**3), 2),
            "numpy": np.__version__,
            "pyarrow": pa.__version__,
            "lightgbm": lgb.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "budget": {
            "max_seconds": cfg.budget.max_seconds,
            "max_rows": cfg.budget.max_rows,
            "max_rss_mb": cfg.budget.max_rss_mb,
            "threads": cfg.models.threads,
        },
    }
    _print_json(summary)
    return 0 if rights_status == "OK" else 2


def cmd_generate(args: argparse.Namespace) -> int:
    from forecast_lab.synthetic.chronoshift import ChronoShiftParams, generate_chronoshift_dataset

    cfg = load_config(args.config)
    if cfg.namespace != Namespace.SYNTHETIC_LAB.value or cfg.synthetic is None:
        raise ForecastLabError("generate is only valid for SYNTHETIC_LAB configs.")
    out_dir = Path(args.out) if args.out else Path(cfg.raw_dir)
    if args.dry_run:
        _print_json(
            {
                "dry_run": True,
                "action": "generate",
                "namespace": cfg.namespace,
                "out_dir": str(out_dir),
                "scenario": args.scenario or cfg.synthetic.scenario,
                "seed": cfg.synthetic.seed,
                "groups": cfg.synthetic.groups,
                "ticks": cfg.synthetic.ticks,
                "leads": cfg.synthetic.leads,
            }
        )
        return 0
    s = cfg.synthetic
    params = ChronoShiftParams(
        scenario=args.scenario or s.scenario,
        seed=s.seed,
        groups=s.groups,
        ticks=s.ticks,
        leads=tuple(s.leads),
        feature_count=s.feature_count,
        observation_delay_ticks=cfg.observation_delay_ticks,
        label_delay_ticks=cfg.label_delay_ticks,
        asof_lags=tuple(s.asof_lags),
        asof_roll_window=s.asof_roll_window,
        dataset_id=cfg.dataset_id,
    )
    manifest = generate_chronoshift_dataset(params, out_dir)
    _print_json(
        {
            "status": "PASS",
            "out_dir": str(out_dir),
            "scenario": manifest["scenario"],
            "counts": manifest["counts"],
            "forecast_inputs_logical_sha256": manifest["files"]["forecast_inputs.parquet"]["logical_sha256"],
        }
    )
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    from forecast_lab.data.registry import validate_dataset_dir

    cfg = load_config(args.config)
    raw_dir = Path(args.data_dir) if args.data_dir else Path(cfg.raw_dir)
    if args.dry_run:
        _print_json({"dry_run": True, "action": "validate", "namespace": cfg.namespace, "raw_dir": str(raw_dir)})
        return 0
    manifest = validate_dataset_dir(cfg, raw_dir, write_manifest=True)
    _print_json(
        {
            "status": "PASS",
            "namespace": manifest.namespace,
            "dataset_id": manifest.dataset_id,
            "row_count": manifest.row_count,
            "valid_label_count": manifest.valid_label_count,
            "missing_label_count": manifest.missing_label_count,
            "unique_origin_count": manifest.unique_origin_count,
            "origin_range": [manifest.origin_min, manifest.origin_max],
            "label_availability_status": manifest.label_availability_status,
        }
    )
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    from forecast_lab.splits.planner import plan_group_time_splits

    cfg = load_config(args.config)
    raw_dir = Path(args.data_dir) if args.data_dir else Path(cfg.raw_dir)
    if args.dry_run:
        _print_json({"dry_run": True, "action": "split", "raw_dir": str(raw_dir), "out": args.out})
        return 0
    manifest = plan_group_time_splits(cfg, raw_dir, args.out)
    _print_json(
        {
            "status": "PASS",
            "split_id": manifest["split_id"],
            "split_sha256": manifest["split_sha256"],
            "folds": len(manifest["folds"]),
            "lockbox_rows": manifest["lockbox"]["val_count"],
            "excluded_counts": manifest["excluded_counts"],
        }
    )
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    from forecast_lab.evaluation.runner import run_dev_backtest

    cfg = load_config(args.config)
    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else cfg.models.names
    if args.dry_run:
        _print_json(
            {
                "dry_run": True,
                "action": "backtest",
                "namespace": cfg.namespace,
                "models": models,
                "split": args.split,
                "out": args.out,
            }
        )
        return 0
    manifest = run_dev_backtest(
        cfg,
        args.split,
        args.out,
        models=models,
        data_dir=args.data_dir,
        registry_path=args.registry,
    )
    _print_json(
        {
            "status": manifest["status"],
            "run_id": manifest["run_id"],
            "selected_dev_candidate": manifest["selected_dev_candidate"],
            "elapsed_seconds": manifest["elapsed_seconds"],
            "out": args.out,
        }
    )
    return 0 if manifest["status"] == "DEV_EVALUATED" else 1


def cmd_freeze(args: argparse.Namespace) -> int:
    from forecast_lab.evaluation.runner import freeze_candidate

    if args.dry_run:
        _print_json({"dry_run": True, "action": "freeze", "run": args.run, "out": args.out})
        return 0
    seal = freeze_candidate(args.run, args.out, registry_path=args.registry)
    _print_json(
        {
            "status": seal["status"],
            "selected_candidate_id": seal["selected_candidate_id"],
            "candidate_seal_sha256": seal["candidate_seal_sha256"],
            "bundles": list(seal["bundles"].keys()),
        }
    )
    return 0


def cmd_evaluate_final(args: argparse.Namespace) -> int:
    from forecast_lab.evaluation.runner import evaluate_final_once

    if args.dry_run:
        _print_json({"dry_run": True, "action": "evaluate-final", "candidate": args.candidate, "out": args.out})
        return 0
    manifest = evaluate_final_once(
        args.candidate,
        args.out,
        exposure_registry_path=args.exposure_registry,
        registry_path=args.registry,
    )
    _print_json(
        {
            "status": manifest["status"],
            "run_id": manifest["run_id"],
            "selected_candidate_id": manifest["selected_candidate_id"],
            "metrics_sha256": manifest["metrics_sha256"],
        }
    )
    return 0


def cmd_benchmark_inference(args: argparse.Namespace) -> int:
    from forecast_lab.inference.streaming import (
        benchmark_inference_parity_and_rss,
        generate_streaming_scale_workload,
    )

    cfg = load_config(args.config)
    frozen = Path(args.candidate)
    with (frozen / "candidate_seal.json").open("r", encoding="utf-8") as fh:
        seal = json.load(fh)
    model_id = args.model or seal["selected_candidate_id"]
    if model_id not in seal["bundles"]:
        raise ForecastLabError(f"Model '{model_id}' not found in frozen bundles: {list(seal['bundles'].keys())}")
    bundle_dir = frozen / seal["bundles"][model_id]["bundle_rel_dir"]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.input:
        input_parquet = Path(args.input)
        workload_meta = {"path": str(input_parquet), "source": "user_supplied_parquet"}
    else:
        n_rows = int(args.rows or cfg.inference.workload_rows)
        input_parquet = out_dir / f"synthetic_scale_{n_rows}.parquet"
        workload_meta = generate_streaming_scale_workload(bundle_dir, input_parquet, n_rows=n_rows, seed=303)

    if args.dry_run:
        _print_json({"dry_run": True, "action": "benchmark-inference", "bundle": str(bundle_dir), "input": str(input_parquet)})
        return 0

    perf = benchmark_inference_parity_and_rss(
        bundle_dir=bundle_dir,
        input_parquet=input_parquet,
        out_dir=out_dir,
        expected_namespace=cfg.namespace,
        batch_sizes=cfg.inference.batch_sizes,
        repeats=int(args.repeats or cfg.inference.repeats),
        parity_atol=cfg.inference.parity_atol,
        parity_rtol=cfg.inference.parity_rtol,
    )
    if not args.input and not args.keep_workload:
        input_parquet.unlink(missing_ok=True)

    _print_json(
        {
            "status": "PASS",
            "model_id": model_id,
            "workload": workload_meta["rows"] if "rows" in workload_meta else perf["input_rows"],
            "full_matrix_peak_rss_mb": perf["full_matrix"]["peak_rss_mb_median"],
            "streaming_peak_rss_mb": {k: v["peak_rss_mb_median"] for k, v in perf["streaming"].items()},
            "out": str(out_dir / "performance.json"),
        }
    )
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    from forecast_lab.inference.streaming import predict_streaming_parquet

    res = predict_streaming_parquet(
        bundle_dir=args.artifact,
        input_parquet=args.input,
        output_parquet=args.out,
        expected_namespace=args.namespace,
        batch_size=int(args.batch_size),
        require_monotonic_origin=bool(args.require_monotonic),
    )
    _print_json({"status": "PASS", **res})
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from forecast_lab.reporting.report import generate_run_report

    res = generate_run_report(args.run, args.out, perf_json_path=args.perf)
    _print_json({"status": "PASS", **res})
    return 0


def cmd_fetch_public(args: argparse.Namespace) -> int:
    from forecast_lab.data.public_beijing import fetch_beijing_pm25

    if args.dataset != "beijing_pm25":
        raise ForecastLabError(f"Unsupported public dataset '{args.dataset}'; currently supported: beijing_pm25")
    if args.dry_run:
        _print_json(
            {
                "dry_run": True,
                "action": "fetch-public",
                "dataset": args.dataset,
                "accept_license": bool(args.accept_license),
                "out": args.out,
            }
        )
        return 0
    manifest = fetch_beijing_pm25(args.out, accept_license=bool(args.accept_license))
    _print_json({"status": "PASS", **manifest})
    return 0


def cmd_legacy_diagnostic(args: argparse.Namespace) -> int:
    from forecast_lab.evaluation.runner import run_legacy_diagnostic_dev_only

    cfg = load_config(args.config)
    rep = run_legacy_diagnostic_dev_only(cfg, args.split, args.out, data_dir=args.data_dir)
    _print_json(
        {
            "status": "PASS",
            "scope": rep["scope"],
            "legacy_raw_skill": rep["legacy_pooled"]["pooled"]["raw_skill"],
            "strict_raw_skill": rep["strict_fold_local_pooled"]["pooled"]["raw_skill"],
            "delta_strict_minus_legacy_raw_skill": rep["delta_strict_minus_legacy_raw_skill"],
        }
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="forecast_lab", description="Forecast V2 — Leakage-Safe Temporal ML Research Lab")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("doctor", help="Check environment, lightgbm device probe, and data rights")
    sp.add_argument("--config", required=True)
    sp.set_defaults(func=cmd_doctor)

    sp = sub.add_parser("generate", help="Generate deterministic ChronoShiftBench synthetic dataset")
    sp.add_argument("--config", required=True)
    sp.add_argument("--out", default=None)
    sp.add_argument("--scenario", default=None)
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_generate)

    sp = sub.add_parser("validate", help="Validate dataset schema, keys, and rights without exposing labels")
    sp.add_argument("--config", required=True)
    sp.add_argument("--data-dir", default=None)
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_validate)

    sp = sub.add_parser("split", help="Plan group-time outer dev, inner dev, and lockbox splits")
    sp.add_argument("--config", required=True)
    sp.add_argument("--data-dir", default=None)
    sp.add_argument("--out", required=True)
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_split)

    sp = sub.add_parser("backtest", help="Run leakage-safe dev walk-forward backtest")
    sp.add_argument("--config", required=True)
    sp.add_argument("--models", default=None)
    sp.add_argument("--split", required=True)
    sp.add_argument("--data-dir", default=None)
    sp.add_argument("--out", required=True)
    sp.add_argument("--registry", default="docs/forecast-v2/RUN_REGISTRY.jsonl")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_backtest)

    sp = sub.add_parser("freeze", help="Freeze dev-selected candidate and comparators before lockbox")
    sp.add_argument("--run", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--registry", default="docs/forecast-v2/RUN_REGISTRY.jsonl")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_freeze)

    sp = sub.add_parser("evaluate-final", help="Evaluate frozen candidate ONCE on locked final split")
    sp.add_argument("--candidate", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--exposure-registry", default="docs/forecast-v2/EXPOSURE_REGISTRY.jsonl")
    sp.add_argument("--registry", default="docs/forecast-v2/RUN_REGISTRY.jsonl")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_evaluate_final)

    sp = sub.add_parser("benchmark-inference", help="Benchmark full-matrix vs streaming Parquet RSS and parity")
    sp.add_argument("--candidate", required=True)
    sp.add_argument("--config", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--model", default=None)
    sp.add_argument("--input", default=None)
    sp.add_argument("--rows", type=int, default=None)
    sp.add_argument("--repeats", type=int, default=None)
    sp.add_argument("--keep-workload", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_benchmark_inference)

    sp = sub.add_parser("predict", help="Run true streaming Parquet inference with a verified model bundle")
    sp.add_argument("--namespace", required=True)
    sp.add_argument("--artifact", required=True)
    sp.add_argument("--input", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--batch-size", type=int, default=16384)
    sp.add_argument("--require-monotonic", action="store_true")
    sp.set_defaults(func=cmd_predict)

    sp = sub.add_parser("report", help="Generate Markdown report and offline PNG plots from run artifacts")
    sp.add_argument("--run", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--perf", default=None)
    sp.set_defaults(func=cmd_report)

    sp = sub.add_parser("fetch-public", help="Explicit opt-in downloader for allowlisted public datasets")
    sp.add_argument("--dataset", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--accept-license", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_fetch_public)

    sp = sub.add_parser("legacy-diagnostic", help="Compare legacy global-dev prep vs strict fold-local on DEV ONLY")
    sp.add_argument("--config", required=True)
    sp.add_argument("--split", required=True)
    sp.add_argument("--data-dir", default=None)
    sp.add_argument("--out", required=True)
    sp.set_defaults(func=cmd_legacy_diagnostic)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ForecastLabError as exc:
        print(
            json.dumps({"status": exc.status.value, "error_type": type(exc).__name__, "message": str(exc)}, sort_keys=True),
            file=sys.stderr,
        )
        return 2
    except Exception as exc:
        print(
            json.dumps({"status": "UNEXPECTED_ERROR", "error_type": type(exc).__name__, "message": str(exc)}, sort_keys=True),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
