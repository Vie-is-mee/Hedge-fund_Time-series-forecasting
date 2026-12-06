"""Generate Markdown benchmark reports and offline matplotlib plots strictly from stored artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from forecast_lab.contracts import atomic_write_text, utc_now_iso


def _fmt(val: float | None, digits: int = 5) -> str:
    if val is None:
        return "UNDEFINED"
    return f"{val:.{digits}f}"


def generate_run_report(
    final_run_dir: str | Path,
    out_dir: str | Path,
    *,
    perf_json_path: str | Path | None = None,
) -> dict[str, Any]:
    """Regenerate Markdown report and PNG plots strictly from saved run artifacts."""
    fin_path = Path(final_run_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fig_dir = out_path / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with (fin_path / "run_manifest.json").open("r", encoding="utf-8") as fh:
        fin_manifest = json.load(fh)
    with (fin_path / "metrics.json").open("r", encoding="utf-8") as fh:
        fin_metrics = json.load(fh)

    dev_path = Path(fin_manifest["dev_run_dir"])
    split_path = Path(fin_manifest["split_dir"])
    with (dev_path / "metrics.json").open("r", encoding="utf-8") as fh:
        dev_metrics = json.load(fh)
    with (split_path / "split_manifest.json").open("r", encoding="utf-8") as fh:
        split_manifest = json.load(fh)

    perf_data: dict[str, Any] | None = None
    if perf_json_path is not None and Path(perf_json_path).exists():
        with Path(perf_json_path).open("r", encoding="utf-8") as fh:
            perf_data = json.load(fh)

    figures_created: list[str] = []

    # Figure 1: Walk-forward chronological split timeline
    fig, ax = plt.subplots(figsize=(8.5, 3.6), dpi=150)
    y_pos = 0
    labels = []
    for fold in split_manifest["folds"]:
        tr_s, tr_e = fold["train_start"], fold["train_end"]
        va_s, va_e = fold["val_start"], fold["val_end"]
        ax.barh(y_pos, tr_e - tr_s + 1, left=tr_s, height=0.55, color="#2563eb", label="Train (eligible)" if y_pos == 0 else "")
        ax.barh(y_pos, va_e - va_s + 1, left=va_s, height=0.55, color="#f59e0b", label="Dev Validation" if y_pos == 0 else "")
        labels.append(fold["id"])
        y_pos += 1
    fin_tr = split_manifest["final_fit_train"]
    lb = split_manifest["lockbox"]
    ax.barh(y_pos, fin_tr["train_end"] - fin_tr["train_start"] + 1, left=fin_tr["train_start"], height=0.55, color="#1d4ed8", alpha=0.8)
    ax.barh(y_pos, lb["val_end"] - lb["val_start"] + 1, left=lb["val_start"], height=0.55, color="#dc2626", label="Locked Final")
    labels.append("final_lockbox")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("origin_time (discrete integer tick)")
    ax.set_title(f"Chronological Group-Time Split — {fin_manifest['dataset_id']} ({fin_manifest['namespace']})")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    f1 = fig_dir / "walk_forward_timeline.png"
    fig.savefig(f1)
    plt.close(fig)
    figures_created.append(str(f1))

    # Figure 2: Dev pooled vs Lockbox raw_skill comparison
    model_ids = sorted(fin_metrics["models"].keys())
    dev_skills = [
        (dev_metrics["models"][m]["pooled_summary"]["pooled"]["raw_skill"] if dev_metrics["models"][m]["pooled_summary"]["pooled"] else 0.0)
        for m in model_ids
    ]
    lb_skills = [
        (fin_metrics["models"][m]["metrics"]["raw_skill"] if fin_metrics["models"][m]["metrics"]["raw_skill"] is not None else 0.0)
        for m in model_ids
    ]
    x = np.arange(len(model_ids))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=150)
    ax.bar(x - w / 2, dev_skills, width=w, label="Dev Pooled raw_skill", color="#3b82f6")
    ax.bar(x + w / 2, lb_skills, width=w, label="Locked Final raw_skill", color="#10b981")
    ax.axhline(0.0, color="#374151", linewidth=0.9, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(model_ids)
    ax.set_ylabel("raw_skill = 1 - SSE / D")
    ax.set_title(f"Model Comparison ({fin_manifest['namespace']} — {fin_manifest['dataset_id']})")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    f2 = fig_dir / "model_comparison.png"
    fig.savefig(f2)
    plt.close(fig)
    figures_created.append(str(f2))

    # Figure 3: Per-horizon lockbox raw_skill for selected candidate vs ridge/mean
    sel_id = fin_metrics["selected_candidate_id"]
    horizons = sorted(fin_metrics["models"][sel_id]["by_horizon"].keys())
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=150)
    for mid in model_ids:
        vals = [
            fin_metrics["models"][mid]["by_horizon"][h]["raw_skill"] or 0.0
            for h in horizons
        ]
        ax.plot(horizons, vals, marker="o", linewidth=2.0, label=mid)
    ax.axhline(0.0, color="#374151", linewidth=0.9, linestyle="--")
    ax.set_xlabel("horizon_id")
    ax.set_ylabel("Lockbox raw_skill")
    ax.set_title(f"Per-Horizon Lockbox Skill — {fin_manifest['dataset_id']}")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    f3 = fig_dir / "horizon_errors.png"
    fig.savefig(f3)
    plt.close(fig)
    figures_created.append(str(f3))

    # Figure 4: Streaming RSS vs Full-Matrix (if perf_data provided)
    if perf_data is not None:
        modes = ["full_matrix"] + list(perf_data["streaming"].keys())
        rss_meds = [perf_data["full_matrix"]["peak_rss_mb_median"]] + [
            perf_data["streaming"][k]["peak_rss_mb_median"] for k in perf_data["streaming"]
        ]
        rps_meds = [perf_data["full_matrix"]["rows_per_second_median"]] + [
            perf_data["streaming"][k]["rows_per_second_median"] for k in perf_data["streaming"]
        ]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8), dpi=150)
        ax1.bar(modes, rss_meds, color=["#ef4444"] + ["#0ea5e9"] * len(perf_data["streaming"]))
        ax1.set_ylabel("Median Peak RSS (MB)")
        ax1.set_title(f"Peak RSS ({perf_data['input_rows']:,} rows)")
        ax1.tick_params(axis="x", rotation=20)
        ax1.grid(axis="y", linestyle="--", alpha=0.35)

        ax2.bar(modes, rps_meds, color=["#ef4444"] + ["#10b981"] * len(perf_data["streaming"]))
        ax2.set_ylabel("Median Throughput (rows/sec)")
        ax2.set_title("End-to-End Inference Throughput")
        ax2.tick_params(axis="x", rotation=20)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        f4 = fig_dir / "streaming_rss_throughput.png"
        fig.savefig(f4)
        plt.close(fig)
        figures_created.append(str(f4))

    # Markdown report strictly from JSON artifacts
    lines = [
        f"# Run Report — {fin_manifest['dataset_id']} ({fin_manifest['namespace']})",
        "",
        f"- **Generated UTC:** `{utc_now_iso()}`",
        f"- **Final Run ID:** `{fin_manifest['run_id']}`",
        f"- **Selected Candidate (Dev-Only Selection):** `{sel_id}`",
        f"- **Split SHA-256:** `{fin_manifest['split_sha256']}`",
        f"- **Candidate Seal SHA-256:** `{fin_manifest['candidate_seal_sha256']}`",
        f"- **Exposure Status:** `{fin_manifest['exposure_status']}`",
        f"- **Lockbox Rows:** `{fin_metrics['lockbox_rows']}` (origin range `{fin_metrics['lockbox_origin_range']}`)",
        "",
        "> **Scope notice:** All numbers below are generated directly from stored `metrics.json` artifacts. "
        "Synthetic results evaluate temporal engineering and robustness only and are NOT Kaggle leaderboard or real-market claims.",
        "",
        "## 1. Model Comparison (Dev Pooled vs Locked Final)",
        "",
        "| Model | Engine | Dev Pooled raw_skill | Dev Clipped Score | Dev Weighted RMSE | Lockbox raw_skill | Lockbox Clipped Score | Lockbox Weighted RMSE | Lockbox Denom D |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in model_ids:
        dp = dev_metrics["models"][m]["pooled_summary"]["pooled"]
        lm = fin_metrics["models"][m]["metrics"]
        tag = f"**{m}** (selected)" if m == sel_id else m
        lines.append(
            f"| {tag} | `{fin_metrics['models'][m]['engine_kind']}` | "
            f"{_fmt(dp['raw_skill'])} | {_fmt(dp['clipped_score'])} | {_fmt(dp['weighted_rmse'])} | "
            f"{_fmt(lm['raw_skill'])} | {_fmt(lm['clipped_score'])} | {_fmt(lm['weighted_rmse'])} | {_fmt(lm['denom'], 2)} |"
        )

    lines += [
        "",
        f"## 2. Per-Horizon Lockbox Metrics (`{sel_id}`)",
        "",
        "| Horizon | n | Support | raw_skill | clipped_score | weighted_rmse | denom D |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for h in horizons:
        hm = fin_metrics["models"][sel_id]["by_horizon"][h]
        lines.append(
            f"| `{h}` | {hm['n']} | `{hm['support_flag']}` | {_fmt(hm['raw_skill'])} | "
            f"{_fmt(hm['clipped_score'])} | {_fmt(hm['weighted_rmse'])} | {_fmt(hm['denom'], 2)} |"
        )

    if perf_data is not None:
        lines += [
            "",
            "## 3. Streaming vs Full-Matrix Inference Performance",
            "",
            f"- **Workload:** `{perf_data['input_rows']:,}` rows x `{perf_data['input_columns']}` columns (`{perf_data['input_bytes']:,}` bytes)",
            "",
            "| Mode | Repeats | Peak RSS Median (MB) | Peak RSS Range (MB) | Elapsed Median (s) | Throughput (rows/s) | Max Abs Parity Error |",
            "|---|---:|---:|---|---:|---:|---:|",
        ]
        fm = perf_data["full_matrix"]
        lines.append(
            f"| `full_matrix` | {fm['repeats']} | {fm['peak_rss_mb_median']:.2f} | "
            f"[{fm['peak_rss_mb_min']:.2f}, {fm['peak_rss_mb_max']:.2f}] | "
            f"{fm['elapsed_seconds_median']:.4f} | {fm['rows_per_second_median']:,.1f} | reference |"
        )
        for k, sr in perf_data["streaming"].items():
            par = sr.get("parity") or {}
            lines.append(
                f"| `streaming ({k})` | {sr['repeats']} | {sr['peak_rss_mb_median']:.2f} | "
                f"[{sr['peak_rss_mb_min']:.2f}, {sr['peak_rss_mb_max']:.2f}] | "
                f"{sr['elapsed_seconds_median']:.4f} | {sr['rows_per_second_median']:,.1f} | "
                f"{par.get('max_abs_error_final', 0.0):.2e} |"
            )

    report_path = atomic_write_text(out_path / "report.md", "\n".join(lines) + "\n")
    return {"report_path": str(report_path), "figures": figures_created}
