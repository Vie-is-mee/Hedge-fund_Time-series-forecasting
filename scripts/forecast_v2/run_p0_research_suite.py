"""Lean stdlib-only orchestrator for P0 pre-registered CPU synthetic benchmarks (T06 & T07).

Keeps the parent process completely free of heavy ML imports (~15 MB RSS) so child CLI
and subprocess RSS benchmarks run cleanly with minimal Windows virtual-memory commit!
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing}" if existing else str(REPO_ROOT)
    return env


def _run_cli(args: list[str]) -> dict[str, Any]:
    res = subprocess.run(
        [sys.executable, "-m", "forecast_lab"] + args,
        cwd=str(REPO_ROOT),
        env=_env(),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"CLI failed ({res.returncode}): {' '.join(args)}\nSTDERR: {res.stderr}\nSTDOUT: {res.stdout}"
        )
    return json.loads(res.stdout)


def _run_py(code: str) -> dict[str, Any]:
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=_env(),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Worker failed ({res.returncode}):\nSTDERR: {res.stderr}\nSTDOUT: {res.stdout}")
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


def main() -> None:
    runs_root = REPO_ROOT / "runs" / "forecast-v2" / "synthetic_lab"
    docs_root = REPO_ROOT / "docs" / "forecast-v2"
    reg_path = docs_root / "RUN_REGISTRY.jsonl"
    exp_path = docs_root / "EXPOSURE_REGISTRY.jsonl"

    for sub in ["smoke_split", "smoke_dev", "smoke_frozen", "smoke_final", "smoke_perf", "smoke_report", "research", "e11_scale"]:
        p = runs_root / sub
        if p.exists():
            shutil.rmtree(p)
    for reg in [reg_path, exp_path]:
        if reg.exists():
            reg.unlink()

    summary: dict[str, Any] = {"executed_utc": _utc_now(), "experiments": {}}

    # ------------------------------------------------------------------
    # 1. E01_SMOKE via exact documented CLI workflow
    # ------------------------------------------------------------------
    print("[1/3] Running E01_SMOKE via CLI...", flush=True)
    smoke_cfg = "configs/forecast-v2/synthetic_smoke.yaml"
    smoke_data = "data_local/synthetic_lab/chronoshift_smoke"
    if (REPO_ROOT / smoke_data).exists():
        shutil.rmtree(REPO_ROOT / smoke_data)

    doc_out = _run_cli(["doctor", "--config", smoke_cfg])
    gen_out = _run_cli(["generate", "--config", smoke_cfg, "--out", smoke_data])
    val_out = _run_cli(["validate", "--config", smoke_cfg, "--data-dir", smoke_data])
    spl_out = _run_cli(["split", "--config", smoke_cfg, "--data-dir", smoke_data, "--out", "runs/forecast-v2/synthetic_lab/smoke_split"])
    bt_out = _run_cli([
        "backtest", "--config", smoke_cfg, "--models", "zero,mean,ridge,lgbm",
        "--split", "runs/forecast-v2/synthetic_lab/smoke_split",
        "--data-dir", smoke_data,
        "--out", "runs/forecast-v2/synthetic_lab/smoke_dev",
        "--registry", str(reg_path),
    ])
    fr_out = _run_cli([
        "freeze",
        "--run", "runs/forecast-v2/synthetic_lab/smoke_dev",
        "--out", "runs/forecast-v2/synthetic_lab/smoke_frozen",
        "--registry", str(reg_path),
    ])
    fin_out = _run_cli([
        "evaluate-final",
        "--candidate", "runs/forecast-v2/synthetic_lab/smoke_frozen",
        "--out", "runs/forecast-v2/synthetic_lab/smoke_final",
        "--exposure-registry", str(exp_path),
        "--registry", str(reg_path),
    ])
    diag_smoke = _run_cli([
        "legacy-diagnostic",
        "--config", smoke_cfg,
        "--split", "runs/forecast-v2/synthetic_lab/smoke_split",
        "--data-dir", smoke_data,
        "--out", "runs/forecast-v2/synthetic_lab/smoke_dev/legacy_diag",
    ])
    perf_smoke = _run_cli([
        "benchmark-inference",
        "--candidate", "runs/forecast-v2/synthetic_lab/smoke_frozen",
        "--config", smoke_cfg,
        "--out", "runs/forecast-v2/synthetic_lab/smoke_perf",
        "--rows", "50000",
        "--repeats", "3",
    ])
    rep_smoke = _run_cli([
        "report",
        "--run", "runs/forecast-v2/synthetic_lab/smoke_final",
        "--out", "runs/forecast-v2/synthetic_lab/smoke_report",
        "--perf", "runs/forecast-v2/synthetic_lab/smoke_perf/performance.json",
    ])

    summary["experiments"]["E01_SMOKE"] = {
        "doctor": doc_out,
        "generate": gen_out,
        "validate": val_out,
        "split": spl_out,
        "backtest": bt_out,
        "freeze": fr_out,
        "evaluate_final": fin_out,
        "legacy_diagnostic": diag_smoke,
        "perf_50k": perf_smoke,
        "report": rep_smoke,
    }
    print(f"  E01_SMOKE PASS: selected={fin_out['selected_candidate_id']}", flush=True)

    # ------------------------------------------------------------------
    # 2. E01_RESEARCH across 4 ChronoShiftBench scenario families
    # ------------------------------------------------------------------
    print("[2/3] Running E01_RESEARCH across 4 ChronoShiftBench scenarios...", flush=True)
    scenarios = ["STATIONARY", "ABRUPT_DRIFT", "MISSING_OUTAGE", "DELAYED_LABEL"]
    research_results: dict[str, Any] = {}

    for idx, scen in enumerate(scenarios):
        scen_seed = 201 + idx
        worker = f"""
import json, shutil
from pathlib import Path
from forecast_lab.config import load_config, validate_config_dict
from forecast_lab.data.registry import validate_dataset_dir
from forecast_lab.evaluation.runner import evaluate_final_once, freeze_candidate, run_dev_backtest, run_legacy_diagnostic_dev_only
from forecast_lab.reporting.report import generate_run_report
from forecast_lab.splits.planner import plan_group_time_splits
from forecast_lab.synthetic.chronoshift import ChronoShiftParams, generate_chronoshift_dataset

repo = Path({str(REPO_ROOT)!r})
scen = {scen!r}
scen_seed = {scen_seed}
scen_data = repo / 'data_local/synthetic_lab/chronoshift_research' / scen.lower()
if scen_data.exists():
    shutil.rmtree(scen_data)
base = load_config(repo / 'configs/forecast-v2/synthetic_research.yaml')
raw_cfg = base.to_dict()
raw_cfg['dataset_id'] = f'chronoshift_research_{{scen.lower()}}'
raw_cfg['data']['raw_dir'] = str(scen_data)
raw_cfg['data']['label_delay_ticks'] = 5 if scen == 'DELAYED_LABEL' else 2
raw_cfg['data']['synthetic']['scenario'] = scen
raw_cfg['data']['synthetic']['seed'] = scen_seed
cfg = validate_config_dict(raw_cfg)
s = cfg.synthetic
gen_m = generate_chronoshift_dataset(
    ChronoShiftParams(
        scenario=scen, seed=scen_seed, groups=s.groups, ticks=s.ticks, leads=tuple(s.leads),
        feature_count=s.feature_count, observation_delay_ticks=0, label_delay_ticks=cfg.label_delay_ticks,
        asof_lags=tuple(s.asof_lags), asof_roll_window=s.asof_roll_window, dataset_id=cfg.dataset_id,
    ),
    scen_data,
)
validate_dataset_dir(cfg, scen_data, write_manifest=True)
scen_run = repo / 'runs/forecast-v2/synthetic_lab/research' / scen.lower()
reg_path = repo / 'docs/forecast-v2/RUN_REGISTRY.jsonl'
exp_path = repo / 'docs/forecast-v2/EXPOSURE_REGISTRY.jsonl'
plan_group_time_splits(cfg, scen_data, scen_run / 'split')
run_dev_backtest(cfg, scen_run / 'split', scen_run / 'dev', data_dir=scen_data, registry_path=reg_path)
freeze_candidate(scen_run / 'dev', scen_run / 'frozen', registry_path=reg_path)
evaluate_final_once(scen_run / 'frozen', scen_run / 'final', exposure_registry_path=exp_path, registry_path=reg_path)
diag_m = run_legacy_diagnostic_dev_only(cfg, scen_run / 'split', scen_run / 'legacy_diag', data_dir=scen_data)
generate_run_report(scen_run / 'final', scen_run / 'report')
dev_m = json.loads((scen_run / 'dev/metrics.json').read_text(encoding='utf-8'))
fin_m = json.loads((scen_run / 'final/metrics.json').read_text(encoding='utf-8'))
out = {{
    'seed': scen_seed,
    'counts': gen_m['counts'],
    'selected_dev_candidate': fin_m['selected_candidate_id'],
    'lockbox_rows': fin_m['lockbox_rows'],
    'dev_pooled': {{mid: dev_m['models'][mid]['pooled_summary']['pooled'] for mid in dev_m['models']}},
    'lockbox': {{mid: fin_m['models'][mid]['metrics'] for mid in fin_m['models']}},
    'legacy_diagnostic': {{
        'legacy_raw_skill': diag_m['legacy_pooled']['pooled']['raw_skill'],
        'strict_raw_skill': diag_m['strict_fold_local_pooled']['pooled']['raw_skill'],
        'delta': diag_m['delta_strict_minus_legacy_raw_skill'],
    }},
}}
print(json.dumps(out))
"""
        res = _run_py(worker)
        research_results[scen] = res
        print(f"  - {scen}: selected={res['selected_dev_candidate']} lockbox_rows={res['lockbox_rows']}", flush=True)

    summary["experiments"]["E01_RESEARCH"] = research_results

    # ------------------------------------------------------------------
    # 3. E11_PERF: 86-feature LightGBM bundle at 100,000 rows (streaming vs full-matrix)
    # ------------------------------------------------------------------
    print("[3/3] Running E11_PERF (86-feature LightGBM, 100,000 rows, 3 fresh repeats each)...", flush=True)
    e11_build_code = f"""
import json, shutil
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from forecast_lab.config import FeaturesConfig
from forecast_lab.features.preprocessor import ClipPolicy, FoldPreprocessor
from forecast_lab.inference.bundle import save_model_bundle
from forecast_lab.inference.streaming import generate_streaming_scale_workload
from forecast_lab.models.adapters import LightGBMAdapter
from forecast_lab.synthetic.chronoshift import ChronoShiftParams, generate_chronoshift_dataset

repo = Path({str(REPO_ROOT)!r})
e11_dir = repo / 'runs/forecast-v2/synthetic_lab/e11_scale'
e11_dir.mkdir(parents=True, exist_ok=True)
e11_data = repo / 'data_local/synthetic_lab/chronoshift_e11_86feat'
if e11_data.exists():
    shutil.rmtree(e11_data)
generate_chronoshift_dataset(
    ChronoShiftParams(scenario='STATIONARY', seed=303, groups=8, ticks=120, leads=(1, 3), feature_count=86, asof_lags=(1,), asof_roll_window=4, dataset_id='chronoshift_e11_86feat'),
    e11_data,
)
fi = pq.read_table(e11_data / 'forecast_inputs.parquet')
lbl = pq.read_table(e11_data / 'labels.parquet')
y = lbl['y'].to_numpy().astype(np.float64)
w = lbl['sample_weight'].to_numpy().astype(np.float64)
fcfg = FeaturesConfig(policy='row_local', allowed_numeric=[f'x{{i}}' for i in range(86)], categoricals=['series_id', 'category', 'horizon_id'])
prep = FoldPreprocessor.fit(fi, fcfg, namespace='SYNTHETIC_LAB', dataset_manifest_sha='e11_86', split_sha='e11_86', train_ids_sha='e11_86', fit_cutoff=119)
clip = ClipPolicy.fit(y, 'e11_86', 'fit_target_percentile_0p1_99p9_buffer10')
X, cats, fnames = FoldPreprocessor.transform_for_trees(fi, prep)
m = LightGBMAdapter(params={{'num_leaves': 31, 'max_depth': 6, 'min_data_in_leaf': 20, 'learning_rate': 0.05, 'max_rounds': 100, 'max_bin': 127}}, seed=42, threads=4).fit(X, y, w, cat_indices=cats, feature_names=fnames, fixed_rounds=100)
bdir = e11_dir / 'bundle_lgbm_86feat'
save_model_bundle(bdir, model=m, preprocessor=prep, clip_policy=clip, namespace='SYNTHETIC_LAB', dataset_id='chronoshift_e11_86feat', dataset_manifest_sha='e11_86', split_sha='e11_86', config_sha='e11_86', config_resolved={{'feature_count': 86, 'model': 'lgbm', 'rounds': 100}})
wl = e11_dir / 'synthetic_scale_100k_86feat.parquet'
meta = generate_streaming_scale_workload(bdir, wl, n_rows=100_000, seed=303, chunk_rows=20_000)
print(json.dumps({{'bundle': str(bdir), 'workload': str(wl), 'bytes': meta['bytes']}}))
"""
    e11_meta = _run_py(e11_build_code)

    # Run the fresh-subprocess RSS & parity benchmark from a lightweight parent!
    e11_bench_code = f"""
import json
from pathlib import Path
from forecast_lab.inference.streaming import benchmark_inference_parity_and_rss
perf = benchmark_inference_parity_and_rss(
    bundle_dir={e11_meta['bundle']!r},
    input_parquet={e11_meta['workload']!r},
    out_dir={str(runs_root / 'e11_scale/perf_100k')!r},
    expected_namespace='SYNTHETIC_LAB',
    batch_sizes=[4096, 16384, 65536],
    repeats=3,
    parity_atol=1e-6,
    parity_rtol=1e-5,
)
Path({e11_meta['workload']!r}).unlink(missing_ok=True)
print(json.dumps(perf))
"""
    perf_200k = _run_py(e11_bench_code)
    summary["experiments"]["E11_PERF_100K_86FEAT"] = perf_200k

    # Copy key report figures into docs/forecast-v2/figures
    _run_cli([
        "report",
        "--run", "runs/forecast-v2/synthetic_lab/research/abrupt_drift/final",
        "--out", "runs/forecast-v2/synthetic_lab/research/abrupt_drift/report_with_perf",
        "--perf", "runs/forecast-v2/synthetic_lab/e11_scale/perf_100k/performance.json",
    ])
    pub_fig_dir = docs_root / "figures"
    pub_fig_dir.mkdir(parents=True, exist_ok=True)
    for fig in (runs_root / "smoke_report" / "figures").glob("*.png"):
        shutil.copy2(fig, pub_fig_dir / f"smoke_{fig.name}")
    for fig in (runs_root / "research" / "abrupt_drift" / "report_with_perf" / "figures").glob("*.png"):
        shutil.copy2(fig, pub_fig_dir / f"research_abrupt_{fig.name}")

    out_summary = runs_root / "p0_suite_summary.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"DONE! Full summary saved to {out_summary}", flush=True)


if __name__ == "__main__":
    main()
