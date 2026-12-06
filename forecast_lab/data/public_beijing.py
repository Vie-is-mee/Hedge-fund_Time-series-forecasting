"""Safe opt-in UCI Beijing Multi-Site Air Quality (Dataset 501) adapter.

Strictly isolated in PUBLIC_FORECAST namespace.
- Never downloads by default; requires explicit accept_license=True and allowlisted UCI HTTPS URL.
- Safe archive extraction: blocks zip-slip path traversal, excessive extracted bytes, and high zip ratio.
- Converts raw station CSVs into canonical V2 Parquet tables (observations, forecast_inputs,
  availability, labels) with strict trailing as-of features, zero future weather, and exact
  Asia/Shanghai hourly grid ticks.
"""

from __future__ import annotations

import csv
import io
import math
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from forecast_lab.contracts import (
    DataRightsError,
    Namespace,
    SchemaContractError,
    atomic_write_json,
    atomic_write_parquet,
    safe_resolve_under,
    sha256_arrow_table_logical,
    sha256_file,
    utc_now_iso,
)
from forecast_lab.features.asof import (
    NO_SOURCE_TIME_SENTINEL,
    assert_asof_monotonic_audit,
    build_strict_asof_features,
)

BEIJING_OFFICIAL_URL = (
    "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
)
BEIJING_ALLOWED_HOSTS = frozenset({"archive.ics.uci.edu"})
BEIJING_LICENSE = "CC-BY-4.0 (Song Chen, 2017; DOI:10.24432/C5RK5G)"
MAX_ARCHIVE_BYTES = 25 * 1024 * 1024  # 25 MB cap
MAX_EXTRACTED_BYTES = 120 * 1024 * 1024  # 120 MB cap
MAX_COMPRESSION_RATIO = 50.0

REQUIRED_CSV_COLS = {"year", "month", "day", "hour", "PM2.5", "TEMP", "PRES", "DEWP", "RAIN", "WSPM", "station"}
MET_FEATURE_COLS = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
EPOCH_START = datetime(2013, 3, 1, 0, 0, tzinfo=timezone.utc)


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> list[Path]:
    """Safely extract zip archive with path-traversal, byte-count, and zip-bomb checks."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    total_uncompressed = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            if info.compress_size > 0:
                ratio = info.file_size / info.compress_size
                if ratio > MAX_COMPRESSION_RATIO:
                    raise SchemaContractError(
                        f"Zip compression ratio {ratio:.1f} exceeds cap {MAX_COMPRESSION_RATIO} for {info.filename}"
                    )
            total_uncompressed += info.file_size
            if total_uncompressed > MAX_EXTRACTED_BYTES:
                raise SchemaContractError(
                    f"Extracted bytes {total_uncompressed} exceed safety cap {MAX_EXTRACTED_BYTES}"
                )
            target_path = safe_resolve_under(dest_dir, info.filename)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target_path.open("wb") as dst:
                while True:
                    chunk = src.read(65536)
                    if not chunk:
                        break
                    dst.write(chunk)
            extracted.append(target_path)
    return extracted


def fetch_beijing_pm25(
    out_dir: str | Path,
    *,
    accept_license: bool = False,
    url: str = BEIJING_OFFICIAL_URL,
) -> dict[str, Any]:
    """Explicit opt-in downloader for UCI Beijing Multi-Site Air Quality dataset."""
    if not accept_license:
        raise DataRightsError(
            f"Explicit --accept-license is required before downloading UCI Beijing PM2.5 ({BEIJING_LICENSE})."
        )
    if not url.startswith("https://"):
        raise DataRightsError("Only HTTPS URLs on allowlisted hosts are permitted.")
    host = url.split("/")[2]
    if host not in BEIJING_ALLOWED_HOSTS:
        raise DataRightsError(f"Host '{host}' is not in allowlist {sorted(BEIJING_ALLOWED_HOSTS)}.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    zip_path = out_path / "beijing_pm25_raw.zip"

    req = urllib.request.Request(url, headers={"User-Agent": "forecast-lab/2.0"})
    total = 0
    with urllib.request.urlopen(req, timeout=60) as resp, zip_path.open("wb") as fh:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_ARCHIVE_BYTES:
                raise SchemaContractError(
                    f"Downloaded archive exceeded safety cap {MAX_ARCHIVE_BYTES} bytes."
                )
            fh.write(chunk)

    extracted = safe_extract_zip(zip_path, out_path / "extracted")
    # Always extract any nested PRSA zip archives safely (UCI wraps PRSA2017_Data_*.zip inside outer zip)
    for inner_zip in sorted((out_path / "extracted").rglob("*.zip")):
        if "__MACOSX" in inner_zip.parts:
            continue
        safe_extract_zip(inner_zip, out_path / "extracted" / "inner")
    csv_files = [
        p
        for p in sorted((out_path / "extracted").rglob("*.csv"))
        if "__MACOSX" not in p.parts and not p.name.startswith("._")
    ]

    manifest = {
        "schema_version": "2.0",
        "namespace": Namespace.PUBLIC_FORECAST.value,
        "dataset_id": "beijing_pm25",
        "source_url": url,
        "license": BEIJING_LICENSE,
        "downloaded_utc": utc_now_iso(),
        "archive_bytes": zip_path.stat().st_size,
        "archive_sha256": sha256_file(zip_path),
        "extracted_file_count": len(extracted),
        "csv_file_count": len(csv_files),
    }
    atomic_write_json(out_path / "download-manifest.json", manifest)
    return manifest


def _parse_float_or_nan(raw: str) -> float:
    s = raw.strip()
    if not s or s.upper() == "NA":
        return math.nan
    val = float(s)
    return val if math.isfinite(val) else math.nan


def build_beijing_canonical_dataset(
    csv_paths: list[Path],
    out_dir: str | Path,
    *,
    leads: tuple[int, ...] = (1, 3, 6, 24),
    asof_lags: tuple[int, ...] = (1, 3, 6, 12, 24),
    roll_window: int = 24,
    observation_delay_hours: int = 0,
    label_delay_hours: int = 0,
    allowed_stations: list[str] | None = None,
    dataset_id: str = "beijing_pm25",
) -> dict[str, Any]:
    """Convert raw Beijing PM2.5 station CSVs into canonical leak-free Parquet tables."""
    if not csv_paths:
        raise SchemaContractError("No Beijing station CSV files supplied.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Parse rows and detect duplicate (station, hour_tick)
    records_by_station: dict[str, dict[int, dict[str, float]]] = {}
    for csv_p in sorted(csv_paths):
        with Path(csv_p).open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or not REQUIRED_CSV_COLS.issubset(set(reader.fieldnames)):
                raise SchemaContractError(
                    f"CSV {csv_p.name} missing required Beijing columns: "
                    f"{sorted(REQUIRED_CSV_COLS - set(reader.fieldnames or []))}"
                )
            for row in reader:
                st = str(row["station"]).strip()
                if allowed_stations is not None and st not in allowed_stations:
                    continue
                dt = datetime(
                    int(row["year"]),
                    int(row["month"]),
                    int(row["day"]),
                    int(row["hour"]),
                    0,
                    tzinfo=timezone.utc,
                )
                hour_tick = int((dt - EPOCH_START).total_seconds() // 3600)
                st_map = records_by_station.setdefault(st, {})
                if hour_tick in st_map:
                    raise SchemaContractError(
                        f"Duplicate local timestamp tick={hour_tick} for station='{st}'."
                    )
                st_map[hour_tick] = {
                    "PM2.5": _parse_float_or_nan(row["PM2.5"]),
                    "TEMP": _parse_float_or_nan(row["TEMP"]),
                    "PRES": _parse_float_or_nan(row["PRES"]),
                    "DEWP": _parse_float_or_nan(row["DEWP"]),
                    "RAIN": _parse_float_or_nan(row["RAIN"]),
                    "WSPM": _parse_float_or_nan(row["WSPM"]),
                    "hour": float(int(row["hour"])),
                    "dow": float(dt.weekday()),
                }

    if not records_by_station:
        raise SchemaContractError("No valid station records parsed after filtering.")

    # Build observations table
    obs_series: list[str] = []
    obs_time: list[int] = []
    obs_avail: list[int] = []
    obs_v: list[float] = []
    for st in sorted(records_by_station.keys()):
        for t in sorted(records_by_station[st].keys()):
            obs_series.append(st)
            obs_time.append(t)
            obs_avail.append(t + observation_delay_hours)
            obs_v.append(records_by_station[st][t]["PM2.5"])

    # Build forecast instances (strictly observed met at origin_time - obs_delay, never future weather)
    fi_id: list[str] = []
    fi_series: list[str] = []
    fi_origin: list[int] = []
    fi_horizon: list[str] = []
    fi_lead: list[int] = []
    fi_src_idx: list[int] = []
    fi_met: dict[str, list[float]] = {c: [] for c in MET_FEATURE_COLS}
    fi_cal_cols: dict[str, list[float]] = {
        "hour_sin": [],
        "hour_cos": [],
        "dow_sin": [],
        "dow_cos": [],
    }
    fi_met_src_time: list[int] = []

    av_target_time: list[int] = []
    av_label_avail: list[int] = []
    av_has_valid: list[bool] = []
    lbl_y: list[float] = []
    lbl_w: list[float] = []

    row_i = 0
    for st in sorted(records_by_station.keys()):
        st_map = records_by_station[st]
        ticks = sorted(st_map.keys())
        max_tick = ticks[-1]
        for t in ticks:
            met_t = t - observation_delay_hours
            met_rec = st_map.get(met_t)
            for h in leads:
                tgt_t = t + h
                if tgt_t > max_tick:
                    continue
                tgt_rec = st_map.get(tgt_t)
                y_val = tgt_rec["PM2.5"] if tgt_rec is not None else math.nan

                # Known deterministic calendar of target timestamp (permitted per spec §6.3)
                hour_val = (t + h) % 24
                dow_val = ((t + h) // 24) % 7

                fi_id.append(f"{st}_t{t:06d}_h{h:02d}")
                fi_series.append(st)
                fi_origin.append(t)
                fi_horizon.append(f"h{h}")
                fi_lead.append(h)
                fi_src_idx.append(row_i)
                for mc in MET_FEATURE_COLS:
                    fi_met[mc].append(met_rec[mc] if met_rec is not None else math.nan)
                fi_met_src_time.append(met_t if met_rec is not None else NO_SOURCE_TIME_SENTINEL)
                fi_cal_cols["hour_sin"].append(math.sin(2.0 * math.pi * hour_val / 24.0))
                fi_cal_cols["hour_cos"].append(math.cos(2.0 * math.pi * hour_val / 24.0))
                fi_cal_cols["dow_sin"].append(math.sin(2.0 * math.pi * dow_val / 7.0))
                fi_cal_cols["dow_cos"].append(math.cos(2.0 * math.pi * dow_val / 7.0))

                av_target_time.append(tgt_t)
                av_label_avail.append(tgt_t + label_delay_hours)
                av_has_valid.append(math.isfinite(y_val))
                lbl_y.append(y_val)
                lbl_w.append(1.0)
                row_i += 1

    asof_feats = build_strict_asof_features(
        obs_series=obs_series,
        obs_time=np.asarray(obs_time, dtype=np.int64),
        obs_available_at=np.asarray(obs_avail, dtype=np.int64),
        obs_value=np.asarray(obs_v, dtype=np.float64),
        req_series=fi_series,
        req_origin_time=np.asarray(fi_origin, dtype=np.int64),
        lags=list(asof_lags),
        roll_window=roll_window,
        include_current=True,
        value_prefix="pm25",
    )
    combined_max_src = np.maximum(
        np.asarray(fi_met_src_time, dtype=np.int64),
        asof_feats["feature_max_source_time"],
    )
    asof_audit = assert_asof_monotonic_audit(np.asarray(fi_origin, dtype=np.int64), combined_max_src)

    fi_arrays: dict[str, Any] = {
        "id": pa.array(fi_id, type=pa.string()),
        "series_id": pa.array(fi_series, type=pa.string()),
        "origin_time": pa.array(fi_origin, type=pa.int64()),
        "horizon_id": pa.array(fi_horizon, type=pa.string()),
        "lead_steps": pa.array(fi_lead, type=pa.int32()),
        "source_row_index": pa.array(fi_src_idx, type=pa.int64()),
    }
    for mc in MET_FEATURE_COLS:
        fi_arrays[mc] = pa.array(fi_met[mc], type=pa.float32())
    for cc, vals in fi_cal_cols.items():
        fi_arrays[cc] = pa.array(vals, type=pa.float32())
    for k, arr in asof_feats.items():
        if k != "feature_max_source_time":
            fi_arrays[k] = pa.array(arr, type=pa.float32())
    fi_arrays["feature_max_source_time"] = pa.array(combined_max_src, type=pa.int64())

    fi_tbl = pa.table(fi_arrays)
    av_tbl = pa.table(
        {
            "id": pa.array(fi_id, type=pa.string()),
            "series_id": pa.array(fi_series, type=pa.string()),
            "origin_time": pa.array(fi_origin, type=pa.int64()),
            "horizon_id": pa.array(fi_horizon, type=pa.string()),
            "lead_steps": pa.array(fi_lead, type=pa.int32()),
            "target_time": pa.array(av_target_time, type=pa.int64()),
            "label_available_at": pa.array(av_label_avail, type=pa.int64()),
            "has_valid_label": pa.array(av_has_valid, type=pa.bool_()),
        }
    )
    lbl_tbl = pa.table(
        {
            "id": pa.array(fi_id, type=pa.string()),
            "y": pa.array(lbl_y, type=pa.float64()),
            "sample_weight": pa.array(lbl_w, type=pa.float64()),
        }
    )

    p_fi = atomic_write_parquet(out_path / "forecast_inputs.parquet", fi_tbl)
    p_av = atomic_write_parquet(out_path / "availability.parquet", av_tbl)
    p_lbl = atomic_write_parquet(out_path / "labels.parquet", lbl_tbl)

    manifest = {
        "schema_version": "2.0",
        "namespace": Namespace.PUBLIC_FORECAST.value,
        "dataset_id": dataset_id,
        "license": BEIJING_LICENSE,
        "timezone": "Asia/Shanghai (no DST observed; hourly integer tick from 2013-03-01T00:00)",
        "observation_delay_hours": observation_delay_hours,
        "label_delay_hours": label_delay_hours,
        "stations": sorted(records_by_station.keys()),
        "leads": list(leads),
        "asof_audit": asof_audit,
        "counts": {
            "forecast_rows": int(fi_tbl.num_rows),
            "valid_label_rows": int(sum(av_has_valid)),
            "missing_label_rows": int(len(av_has_valid) - sum(av_has_valid)),
        },
        "files": {
            "forecast_inputs.parquet": {
                "sha256": sha256_file(p_fi),
                "logical_sha256": sha256_arrow_table_logical(fi_tbl, ["origin_time", "series_id", "horizon_id", "id"]),
            },
            "availability.parquet": {
                "sha256": sha256_file(p_av),
                "logical_sha256": sha256_arrow_table_logical(av_tbl, ["origin_time", "series_id", "horizon_id", "id"]),
            },
            "labels.parquet": {
                "sha256": sha256_file(p_lbl),
                "logical_sha256": sha256_arrow_table_logical(lbl_tbl, ["id"]),
            },
        },
    }
    atomic_write_json(out_path / "scenario_manifest.json", manifest)
    return manifest
