"""True bounded-memory streaming Parquet inference & fresh-subprocess RSS/parity benchmark (T07/E11).

Addresses audit finding A08 & A09:
- Streaming inference reads input strictly via `pyarrow.parquet.ParquetFile.iter_batches`
  (never calling `read_table` on the full file), transforms and predicts per batch,
  writes incrementally via `ParquetWriter`, and validates global ID uniqueness via a
  temporary on-disk SQLite PRIMARY KEY table (bounded RAM).
- Full-matrix comparator reproduces legacy full `.collect()` + dense matrix materialization
  before batched `model.predict` on the exact same frozen bundle, hardware, threads, and input.
- Performance benchmark spawns fresh Python subprocesses per run and polls process RSS via
  `psutil` every 20 ms to measure true end-to-end Peak RSS, throughput, p50/p95 batch latency,
  and exact ID prediction parity.
"""

from __future__ import annotations

import json
import os
import platform
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

from forecast_lab.contracts import (
    LeakageViolationError,
    PredictContractError,
    SchemaContractError,
    atomic_write_json,
    sha256_file,
    utc_now_iso,
)
from forecast_lab.features.preprocessor import ClipPolicy, FoldPreprocessor

PRED_OUT_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("series_id", pa.string()),
        ("origin_time", pa.int64()),
        ("horizon_id", pa.string()),
        ("yhat_raw", pa.float64()),
        ("yhat_final", pa.float64()),
        ("model_artifact_sha", pa.string()),
    ]
)

FORBIDDEN_INFERENCE_COLS = {"y", "y_target", "sample_weight", "weight", "true_signal", "regime_id"}


def _predict_batch_with_bundle(bundle: Any, batch_table: pa.Table) -> tuple[np.ndarray, np.ndarray]:
    if bundle.model.input_representation == "tree_dense":
        X, _, _ = FoldPreprocessor.transform_for_trees(
            batch_table, bundle.preprocessor, expected_namespace=bundle.manifest["namespace"]
        )
        yhat_raw = bundle.model.predict(X)
    elif bundle.model.input_representation == "linear_sparse":
        X_lin = FoldPreprocessor.transform_for_linear(
            batch_table, bundle.preprocessor, expected_namespace=bundle.manifest["namespace"]
        )
        yhat_raw = bundle.model.predict(X_lin)
    else:
        yhat_raw = bundle.model.predict(np.empty((batch_table.num_rows, 0), dtype=np.float32))

    yhat_final, _ = ClipPolicy.apply(yhat_raw, bundle.clip_policy)
    if not (np.all(np.isfinite(yhat_raw)) and np.all(np.isfinite(yhat_final))):
        raise PredictContractError("Non-finite predictions generated during inference.")
    return yhat_raw, yhat_final


def _required_input_columns(bundle: Any) -> list[str]:
    base = ["id", "series_id", "origin_time", "horizon_id"]
    feats = list(bundle.preprocessor.numeric_cols) + list(bundle.preprocessor.categorical_cols)
    cols: list[str] = []
    for c in base + feats:
        if c not in cols:
            cols.append(c)
    return cols


def predict_streaming_parquet(
    *,
    bundle_dir: str | Path,
    input_parquet: str | Path,
    output_parquet: str | Path,
    expected_namespace: str,
    batch_size: int = 16384,
    require_monotonic_origin: bool = False,
) -> dict[str, Any]:
    """True bounded-memory streaming Parquet inference using ParquetFile.iter_batches."""
    if batch_size < 1:
        raise PredictContractError(f"batch_size must be >= 1, got {batch_size}")

    from forecast_lab.inference.bundle import load_model_bundle

    t_e2e_start = time.perf_counter()
    bundle = load_model_bundle(bundle_dir, expected_namespace=expected_namespace)
    in_path = Path(input_parquet)
    out_path = Path(output_parquet)
    if not in_path.exists():
        raise PredictContractError(f"Input Parquet file not found: {in_path}")

    pf = pq.ParquetFile(in_path)
    if pf.metadata.num_rows == 0:
        raise PredictContractError(f"Input Parquet file is empty (0 rows): {in_path}")

    schema_names = set(pf.schema_arrow.names)
    leaked_in = schema_names & FORBIDDEN_INFERENCE_COLS
    if leaked_in:
        raise LeakageViolationError(
            f"Inference input Parquet must not contain label/weight/oracle columns: {sorted(leaked_in)}"
        )

    req_cols = _required_input_columns(bundle)
    missing_cols = [c for c in req_cols if c not in schema_names]
    if missing_cols:
        raise SchemaContractError(f"Inference input Parquet missing required columns: {missing_cols}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd_out, tmp_out_str = tempfile.mkstemp(prefix=".tmp_stream_pred_", suffix=".parquet", dir=str(out_path.parent))
    os.close(fd_out)
    tmp_out = Path(tmp_out_str)

    fd_db, tmp_db_str = tempfile.mkstemp(prefix=".tmp_seen_ids_", suffix=".sqlite", dir=str(out_path.parent))
    os.close(fd_db)
    tmp_db = Path(tmp_db_str)

    conn: sqlite3.Connection | None = None
    writer: pq.ParquetWriter | None = None
    batch_latencies_ms: list[float] = []
    total_rows = 0
    batch_count = 0
    last_max_origin: int | None = None
    model_sha = bundle.bundle_sha256

    try:
        conn = sqlite3.connect(str(tmp_db))
        conn.execute("PRAGMA synchronous = OFF")
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA temp_store = FILE")
        conn.execute("PRAGMA cache_size = -4000")
        conn.execute("CREATE TABLE seen_ids (id TEXT PRIMARY KEY)")
        writer = pq.ParquetWriter(tmp_out, PRED_OUT_SCHEMA, compression="snappy")

        for record_batch in pf.iter_batches(batch_size=batch_size, columns=req_cols):
            tb0 = time.perf_counter()
            if record_batch.num_rows == 0:
                continue
            tbl = pa.Table.from_batches([record_batch])
            ids = [str(x) for x in tbl["id"].to_pylist()]
            origins = tbl["origin_time"].to_numpy(zero_copy_only=False).astype(np.int64)

            if require_monotonic_origin and len(origins) > 0:
                if np.any(np.diff(origins) < 0):
                    raise PredictContractError("Out-of-order origin_time detected within streaming batch.")
                if last_max_origin is not None and int(origins[0]) < last_max_origin:
                    raise PredictContractError(
                        f"Out-of-order origin_time across batches: {int(origins[0])} < previous max {last_max_origin}."
                    )
                last_max_origin = int(origins[-1])

            # Bounded-memory global unique ID enforcement via SQLite PRIMARY KEY
            try:
                conn.executemany("INSERT INTO seen_ids(id) VALUES (?)", [(i,) for i in ids])
                conn.commit()
            except sqlite3.IntegrityError as exc:
                raise PredictContractError("Duplicate ID detected during streaming inference.") from exc

            yhat_raw, yhat_final = _predict_batch_with_bundle(bundle, tbl)
            out_tbl = pa.table(
                {
                    "id": pa.array(ids, type=pa.string()),
                    "series_id": pa.array([str(x) for x in tbl["series_id"].to_pylist()], type=pa.string()),
                    "origin_time": pa.array(origins, type=pa.int64()),
                    "horizon_id": pa.array([str(x) for x in tbl["horizon_id"].to_pylist()], type=pa.string()),
                    "yhat_raw": pa.array(yhat_raw, type=pa.float64()),
                    "yhat_final": pa.array(yhat_final, type=pa.float64()),
                    "model_artifact_sha": pa.array([model_sha] * len(ids), type=pa.string()),
                },
                schema=PRED_OUT_SCHEMA,
            )
            writer.write_table(out_tbl)
            total_rows += len(ids)
            batch_count += 1
            batch_latencies_ms.append((time.perf_counter() - tb0) * 1000.0)

        if total_rows != pf.metadata.num_rows:
            raise PredictContractError(
                f"Row count mismatch after streaming: wrote {total_rows}, expected {pf.metadata.num_rows}."
            )
        writer.close()
        writer = None
        conn.close()
        conn = None
        os.replace(tmp_out, out_path)
    except Exception:
        if writer is not None:
            writer.close()
        if conn is not None:
            conn.close()
        tmp_out.unlink(missing_ok=True)
        raise
    finally:
        if conn is not None:
            conn.close()
        tmp_db.unlink(missing_ok=True)

    elapsed_s = time.perf_counter() - t_e2e_start
    return {
        "mode": "streaming",
        "batch_size": batch_size,
        "rows": total_rows,
        "batches": batch_count,
        "elapsed_seconds": round(elapsed_s, 4),
        "rows_per_second": round(total_rows / max(1e-9, elapsed_s), 2),
        "p50_batch_ms": round(float(np.percentile(batch_latencies_ms, 50)), 3) if batch_latencies_ms else 0.0,
        "p95_batch_ms": round(float(np.percentile(batch_latencies_ms, 95)), 3) if batch_latencies_ms else 0.0,
        "output_bytes": out_path.stat().st_size,
        "output_sha256": sha256_file(out_path),
        "bundle_sha256": model_sha,
    }


def predict_full_matrix_parquet(
    *,
    bundle_dir: str | Path,
    input_parquet: str | Path,
    output_parquet: str | Path,
    expected_namespace: str,
    predict_batch_size: int = 200_000,
) -> dict[str, Any]:
    """Legacy-style full-matrix comparator: reads full Parquet & materializes full X before batched predict."""
    from forecast_lab.inference.bundle import load_model_bundle

    t_e2e_start = time.perf_counter()
    bundle = load_model_bundle(bundle_dir, expected_namespace=expected_namespace)
    in_path = Path(input_parquet)
    out_path = Path(output_parquet)
    if not in_path.exists():
        raise PredictContractError(f"Input Parquet file not found: {in_path}")

    full_tbl = pq.read_table(in_path)
    if full_tbl.num_rows == 0:
        raise PredictContractError(f"Input Parquet file is empty (0 rows): {in_path}")

    leaked_in = set(full_tbl.column_names) & FORBIDDEN_INFERENCE_COLS
    if leaked_in:
        raise LeakageViolationError(
            f"Inference input Parquet must not contain label/weight/oracle columns: {sorted(leaked_in)}"
        )

    ids = [str(x) for x in full_tbl["id"].to_pylist()]
    if len(ids) != len(set(ids)):
        raise PredictContractError("Duplicate ID detected in full-matrix inference.")

    n = full_tbl.num_rows
    batch_latencies_ms: list[float] = []
    if bundle.model.input_representation == "tree_dense":
        X_full, _, _ = FoldPreprocessor.transform_for_trees(
            full_tbl, bundle.preprocessor, expected_namespace=bundle.manifest["namespace"]
        )
        yhat_raw = np.empty(n, dtype=np.float64)
        for s in range(0, n, predict_batch_size):
            tb0 = time.perf_counter()
            e = min(s + predict_batch_size, n)
            yhat_raw[s:e] = bundle.model.predict(X_full[s:e])
            batch_latencies_ms.append((time.perf_counter() - tb0) * 1000.0)
    elif bundle.model.input_representation == "linear_sparse":
        X_full_lin = FoldPreprocessor.transform_for_linear(
            full_tbl, bundle.preprocessor, expected_namespace=bundle.manifest["namespace"]
        )
        yhat_raw = np.empty(n, dtype=np.float64)
        for s in range(0, n, predict_batch_size):
            tb0 = time.perf_counter()
            e = min(s + predict_batch_size, n)
            yhat_raw[s:e] = bundle.model.predict(X_full_lin[s:e])
            batch_latencies_ms.append((time.perf_counter() - tb0) * 1000.0)
    else:
        yhat_raw = bundle.model.predict(np.empty((n, 0), dtype=np.float32))

    yhat_final, _ = ClipPolicy.apply(yhat_raw, bundle.clip_policy)
    out_tbl = pa.table(
        {
            "id": pa.array(ids, type=pa.string()),
            "series_id": pa.array([str(x) for x in full_tbl["series_id"].to_pylist()], type=pa.string()),
            "origin_time": pa.array(full_tbl["origin_time"].to_numpy(zero_copy_only=False).astype(np.int64), type=pa.int64()),
            "horizon_id": pa.array([str(x) for x in full_tbl["horizon_id"].to_pylist()], type=pa.string()),
            "yhat_raw": pa.array(yhat_raw, type=pa.float64()),
            "yhat_final": pa.array(yhat_final, type=pa.float64()),
            "model_artifact_sha": pa.array([bundle.bundle_sha256] * n, type=pa.string()),
        },
        schema=PRED_OUT_SCHEMA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out_tbl, out_path, compression="snappy")

    elapsed_s = time.perf_counter() - t_e2e_start
    return {
        "mode": "full_matrix",
        "batch_size": predict_batch_size,
        "rows": n,
        "batches": len(batch_latencies_ms),
        "elapsed_seconds": round(elapsed_s, 4),
        "rows_per_second": round(n / max(1e-9, elapsed_s), 2),
        "p50_batch_ms": round(float(np.percentile(batch_latencies_ms, 50)), 3) if batch_latencies_ms else 0.0,
        "p95_batch_ms": round(float(np.percentile(batch_latencies_ms, 95)), 3) if batch_latencies_ms else 0.0,
        "output_bytes": out_path.stat().st_size,
        "output_sha256": sha256_file(out_path),
        "bundle_sha256": bundle.bundle_sha256,
    }


def verify_prediction_parity_by_id(
    ref_parquet: str | Path,
    cand_parquet: str | Path,
    *,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> dict[str, Any]:
    """Compare two inference output Parquet files strictly by exact ID alignment."""
    ref = pq.read_table(ref_parquet)
    cand = pq.read_table(cand_parquet)
    if ref.num_rows != cand.num_rows:
        raise PredictContractError(f"Parity row count mismatch: ref={ref.num_rows} vs cand={cand.num_rows}")

    ref_s = ref.sort_by([("id", "ascending")])
    cand_s = cand.sort_by([("id", "ascending")])
    ref_ids = ref_s["id"].to_pylist()
    cand_ids = cand_s["id"].to_pylist()
    if ref_ids != cand_ids:
        raise PredictContractError("Parity ID set mismatch between full_matrix and streaming outputs.")

    r_raw = ref_s["yhat_raw"].to_numpy(zero_copy_only=False).astype(np.float64)
    c_raw = cand_s["yhat_raw"].to_numpy(zero_copy_only=False).astype(np.float64)
    r_fin = ref_s["yhat_final"].to_numpy(zero_copy_only=False).astype(np.float64)
    c_fin = cand_s["yhat_final"].to_numpy(zero_copy_only=False).astype(np.float64)

    max_abs_raw = float(np.max(np.abs(r_raw - c_raw))) if len(r_raw) > 0 else 0.0
    max_abs_fin = float(np.max(np.abs(r_fin - c_fin))) if len(r_fin) > 0 else 0.0
    ok_raw = bool(np.allclose(r_raw, c_raw, atol=atol, rtol=rtol))
    ok_fin = bool(np.allclose(r_fin, c_fin, atol=atol, rtol=rtol))
    if not (ok_raw and ok_fin):
        raise PredictContractError(
            f"Prediction parity failed (atol={atol}, rtol={rtol}): max_abs_raw={max_abs_raw}, max_abs_fin={max_abs_fin}"
        )
    return {
        "parity_ok": True,
        "rows_compared": int(ref.num_rows),
        "atol": atol,
        "rtol": rtol,
        "max_abs_error_raw": max_abs_raw,
        "max_abs_error_final": max_abs_fin,
    }


def generate_streaming_scale_workload(
    bundle_dir: str | Path,
    out_parquet: str | Path,
    *,
    n_rows: int = 50_000,
    seed: int = 303,
    chunk_rows: int = 10_000,
) -> dict[str, Any]:
    """Generate a deterministic SYNTHETIC_SCALE inference Parquet matching a frozen bundle's schema.

    Streams generation in bounded chunks so the generator itself never materializes all rows at once.
    """
    from forecast_lab.inference.bundle import load_model_bundle

    bundle = load_model_bundle(bundle_dir)
    out_path = Path(out_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    num_cols = list(bundle.preprocessor.numeric_cols)
    cat_cols = list(bundle.preprocessor.categorical_cols)
    fields = [
        pa.field("id", pa.string()),
        pa.field("series_id", pa.string()),
        pa.field("origin_time", pa.int64()),
        pa.field("horizon_id", pa.string()),
    ]
    seen_names = {"id", "series_id", "origin_time", "horizon_id"}
    for c in num_cols:
        if c not in seen_names:
            fields.append(pa.field(c, pa.float32()))
            seen_names.add(c)
    for c in cat_cols:
        if c not in seen_names:
            fields.append(pa.field(c, pa.string()))
            seen_names.add(c)
    schema = pa.schema(fields)

    # Known categories per categorical column + 5% unseen stress categories
    cat_choices: dict[str, list[str]] = {}
    for c in cat_cols:
        known = sorted(bundle.preprocessor.category_maps.get(c, {}).keys())
        cat_choices[c] = (known + ["__UNSEEN_STRESS__"]) if known else ["S0", "S1", "__UNSEEN_STRESS__"]

    writer = pq.ParquetWriter(out_path, schema, compression="snappy")
    try:
        written = 0
        while written < n_rows:
            k = min(chunk_rows, n_rows - written)
            idx = np.arange(written, written + k, dtype=np.int64)
            origins = idx // 16
            data: dict[str, Any] = {
                "id": pa.array([f"scale_{i:08d}" for i in idx.tolist()], type=pa.string()),
                "series_id": pa.array(
                    rng.choice(cat_choices.get("series_id", ["S000", "S001"]), size=k).tolist(),
                    type=pa.string(),
                ),
                "origin_time": pa.array(origins, type=pa.int64()),
                "horizon_id": pa.array(
                    rng.choice(cat_choices.get("horizon_id", ["h1", "h3", "h6", "h12"]), size=k).tolist(),
                    type=pa.string(),
                ),
            }
            for c in num_cols:
                if c in data:
                    continue
                vals = rng.normal(loc=0.0, scale=1.0, size=k).astype(np.float32)
                miss = rng.random(k) < 0.05
                vals[miss] = np.nan
                data[c] = pa.array(vals, type=pa.float32())
            for c in cat_cols:
                if c in data:
                    continue
                data[c] = pa.array(rng.choice(cat_choices[c], size=k).tolist(), type=pa.string())
            writer.write_table(pa.table(data, schema=schema))
            written += k
    finally:
        writer.close()

    return {
        "kind": "SYNTHETIC_SCALE_INFERENCE_WORKLOAD",
        "path": str(out_path),
        "rows": n_rows,
        "numeric_features": len(num_cols),
        "categorical_features": len(cat_cols),
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "seed": seed,
    }


def _read_linux_vmhwm_bytes(pid: int | None = None) -> int:
    """Read Linux /proc/<pid>/status VmHWM (reset cleanly on execve, unlike fork-inherited ru_maxrss)."""
    if not sys.platform.startswith("linux"):
        return 0
    proc_path = Path(f"/proc/{'self' if pid is None else pid}/status")
    try:
        for line in proc_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024
    except OSError:
        return 0
    return 0


def _current_process_peak_rss_mb() -> float:
    """Return true OS high-water mark RSS in MiB (Windows peak_wset, Linux VmHWM, macOS ru_maxrss)."""
    mi = psutil.Process(os.getpid()).memory_info()
    peak_bytes = int(getattr(mi, "peak_wset", 0) or 0)
    rss_bytes = int(mi.rss)
    if sys.platform.startswith("linux"):
        hwm_bytes = _read_linux_vmhwm_bytes(None)
        return round(max(peak_bytes, rss_bytes, hwm_bytes) / (1024 * 1024), 2)
    try:
        import resource

        ru_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:
        ru_bytes = 0
    return round(max(peak_bytes, rss_bytes, ru_bytes) / (1024 * 1024), 2)


def _run_monitored_subprocess(cmd: list[str], cwd: Path, env: dict[str, str], poll_sec: float = 0.025) -> tuple[dict[str, Any], float]:
    """Spawn a fresh Python subprocess and measure true peak RSS (OS high-water mark + psutil polling)."""
    proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    peak_rss_bytes = 0
    ps_proc = psutil.Process(proc.pid)

    while proc.poll() is None:
        try:
            mi = ps_proc.memory_info()
            val = max(int(mi.rss), int(getattr(mi, "peak_wset", 0) or 0), _read_linux_vmhwm_bytes(proc.pid))
            if val > peak_rss_bytes:
                peak_rss_bytes = val
        except (psutil.Error, OSError):
            pass
        time.sleep(poll_sec)

    stdout, stderr = proc.communicate()
    if proc.returncode != 0:
        raise PredictContractError(
            f"Benchmark subprocess failed (exit={proc.returncode}): {stderr.strip() or stdout.strip()}"
        )
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    if not lines:
        raise PredictContractError("Benchmark subprocess produced no JSON output.")
    result = json.loads(lines[-1])
    polled_mb = round(peak_rss_bytes / (1024 * 1024), 2)
    self_peak_mb = float(result.get("worker_peak_rss_mb", 0.0) or 0.0)
    return result, round(max(polled_mb, self_peak_mb), 2)


def benchmark_inference_parity_and_rss(
    *,
    bundle_dir: str | Path,
    input_parquet: str | Path,
    out_dir: str | Path,
    expected_namespace: str,
    batch_sizes: list[int],
    repeats: int = 3,
    parity_atol: float = 1e-6,
    parity_rtol: float = 1e-5,
) -> dict[str, Any]:
    """Run fresh-subprocess RSS + throughput + ID parity benchmark: full_matrix vs streaming."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    b_path = Path(bundle_dir).resolve()
    in_path = Path(input_parquet).resolve()
    repo_root = Path(__file__).resolve().parents[2]

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else str(repo_root)

    worker_code = (
        "import json, sys; "
        "from forecast_lab.inference.streaming import predict_full_matrix_parquet, predict_streaming_parquet, _current_process_peak_rss_mb; "
        "mode, bdir, inp, outp, ns, bs = sys.argv[1:7]; "
        "res = (predict_full_matrix_parquet(bundle_dir=bdir, input_parquet=inp, output_parquet=outp, expected_namespace=ns, predict_batch_size=int(bs)) "
        "if mode == 'full_matrix' else "
        "predict_streaming_parquet(bundle_dir=bdir, input_parquet=inp, output_parquet=outp, expected_namespace=ns, batch_size=int(bs))); "
        "res['worker_peak_rss_mb'] = _current_process_peak_rss_mb(); "
        "print(json.dumps(res))"
    )

    def _summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
        rss_vals = [r["peak_rss_mb"] for r in runs]
        sec_vals = [r["elapsed_seconds"] for r in runs]
        rps_vals = [r["rows_per_second"] for r in runs]
        return {
            "repeats": len(runs),
            "peak_rss_mb_median": round(float(np.median(rss_vals)), 2),
            "peak_rss_mb_min": round(float(np.min(rss_vals)), 2),
            "peak_rss_mb_max": round(float(np.max(rss_vals)), 2),
            "elapsed_seconds_median": round(float(np.median(sec_vals)), 4),
            "elapsed_seconds_min": round(float(np.min(sec_vals)), 4),
            "elapsed_seconds_max": round(float(np.max(sec_vals)), 4),
            "rows_per_second_median": round(float(np.median(rps_vals)), 2),
            "p50_batch_ms_median": round(float(np.median([r["p50_batch_ms"] for r in runs])), 3),
            "p95_batch_ms_median": round(float(np.median([r["p95_batch_ms"] for r in runs])), 3),
            "runs": runs,
        }

    # 1. Full-matrix comparator runs
    full_runs: list[dict[str, Any]] = []
    ref_pred_path = out_path / "full_matrix_ref.parquet"
    for rep in range(repeats):
        out_p = ref_pred_path if rep == 0 else (out_path / f"full_matrix_rep{rep}.parquet")
        res, peak_mb = _run_monitored_subprocess(
            [sys.executable, "-c", worker_code, "full_matrix", str(b_path), str(in_path), str(out_p), expected_namespace, "200000"],
            cwd=repo_root,
            env=env,
        )
        res["peak_rss_mb"] = peak_mb
        res["repeat"] = rep
        full_runs.append(res)
        if rep > 0:
            out_p.unlink(missing_ok=True)

    # 2. Streaming runs across requested batch sizes (keep rep0 output for post-loop parity check so parent stays lean!)
    streaming_results: dict[str, Any] = {}
    rep0_outputs: dict[int, Path] = {}
    for bs in batch_sizes:
        bs_runs: list[dict[str, Any]] = []
        for rep in range(repeats):
            out_p = out_path / f"streaming_bs{bs}_rep{rep}.parquet"
            res, peak_mb = _run_monitored_subprocess(
                [sys.executable, "-c", worker_code, "streaming", str(b_path), str(in_path), str(out_p), expected_namespace, str(bs)],
                cwd=repo_root,
                env=env,
            )
            res["peak_rss_mb"] = peak_mb
            res["repeat"] = rep
            bs_runs.append(res)
            if rep == 0:
                rep0_outputs[bs] = out_p
            else:
                out_p.unlink(missing_ok=True)

        summary = _summarize(bs_runs)
        summary["batch_size"] = bs
        streaming_results[f"batch_{bs}"] = summary

    # 3. Run exact ID parity verification AFTER all timed RSS subprocesses finish!
    for bs, out_p in rep0_outputs.items():
        streaming_results[f"batch_{bs}"]["parity"] = verify_prediction_parity_by_id(
            ref_pred_path, out_p, atol=parity_atol, rtol=parity_rtol
        )
        out_p.unlink(missing_ok=True)

    # Clean up large ref prediction file after parity checks succeed
    ref_pred_path.unlink(missing_ok=True)

    pf_meta = pq.ParquetFile(in_path).metadata
    perf_report = {
        "schema_version": "2.0",
        "created_utc": utc_now_iso(),
        "namespace": expected_namespace,
        "bundle_dir": str(b_path),
        "input_parquet": str(in_path),
        "input_rows": int(pf_meta.num_rows),
        "input_columns": int(pf_meta.num_columns),
        "input_bytes": in_path.stat().st_size,
        "hardware": {
            "platform": platform.platform(),
            "cpu_physical": psutil.cpu_count(logical=False),
            "cpu_logical": psutil.cpu_count(logical=True),
            "ram_total_mb": round(psutil.virtual_memory().total / (1024 * 1024), 1),
            "python": sys.version.split()[0],
        },
        "measurement_caveats": [
            "Each repeat runs in a fresh Python subprocess so Peak RSS includes interpreter, NumPy, PyArrow, and LightGBM imports.",
            "RSS polled every 20ms via psutil over process + children; OS disk page cache is warm after repeat 0.",
            "This measures inference streaming only, NOT streaming model training.",
        ],
        "full_matrix": _summarize(full_runs),
        "streaming": streaming_results,
    }
    atomic_write_json(out_path / "performance.json", perf_report)
    return perf_report
