"""ChronoShiftBench (chronoshift-v1) deterministic synthetic forecasting testbed.

Implements controlled multi-entity, multi-horizon time series with explicit
data generating processes, regime shifts, missingness/outages, cold-start
groups, delayed label availability, irregular ticks, and a LINEAR_TEACHER
noise-free/noisy control fixture.

Strictly isolated in namespace SYNTHETIC_LAB. Not a replica of Kaggle data
and never used to claim real-market financial performance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from forecast_lab.contracts import (
    Namespace,
    SchemaContractError,
    atomic_write_json,
    atomic_write_parquet,
    sha256_arrow_table_logical,
    sha256_file,
    utc_now_iso,
)
from forecast_lab.features.asof import (
    NO_SOURCE_TIME_SENTINEL,
    assert_asof_monotonic_audit,
    build_strict_asof_features,
)

GENERATOR_VERSION = "chronoshift-v1"
GENERATOR_VERSION_INT = 1001
BURN_IN_TICKS = 64


@dataclass(frozen=True)
class ChronoShiftParams:
    scenario: str = "STATIONARY"
    seed: int = 101
    groups: int = 6
    ticks: int = 240
    leads: tuple[int, ...] = (1, 3, 6, 12)
    feature_count: int = 8
    observation_delay_ticks: int = 0
    label_delay_ticks: int = 2
    asof_lags: tuple[int, ...] = (1, 3, 6)
    asof_roll_window: int = 6
    dataset_id: str = "chronoshift_v1"
    noise_free_teacher: bool = False


def _regime_schedule(scenario: str, t: int, total_ticks: int) -> tuple[str, float, float, float, float]:
    """Return (regime_id, phi, sigma_eps, beta, cov_offset) for tick t in [0, total_ticks)."""
    frac = t / max(1, total_ticks)
    if scenario == "STATIONARY":
        return "r0_stationary", 0.55, 0.70, 1.0, 0.0
    if scenario == "ABRUPT_DRIFT":
        if frac < 0.60:
            return "r0_base", 0.55, 0.70, 1.0, 0.0
        if frac < 0.85:
            return "r1_abrupt_flip", 0.15, 1.20, -0.6, 2.0
        return "r2_late_shift", 0.80, 0.50, -0.8, 2.5
    if scenario == "GRADUAL_DRIFT":
        if frac < 0.50:
            return "r0_pre", 0.55, 0.70, 1.0, 0.0
        if frac <= 0.75:
            alpha = (frac - 0.50) / 0.25
            beta = 1.0 + alpha * (-1.6)
            return "r1_gradual", 0.55 - 0.30 * alpha, 0.70 + 0.40 * alpha, beta, 2.0 * alpha
        return "r2_post", 0.25, 1.10, -0.6, 2.0
    if scenario == "RECURRING":
        if frac < 0.45:
            return "r0_base", 0.55, 0.70, 1.0, 0.0
        if frac < 0.75:
            return "r1_switched", 0.15, 1.20, -0.6, 2.0
        return "r0_reverted", 0.55, 0.70, 1.0, 0.0
    if scenario == "LOW_SNR":
        return "r0_low_snr", 0.55, 0.70, 0.45, 0.0
    if scenario in {"MISSING_OUTAGE", "COLD_START", "DELAYED_LABEL", "IRREGULAR_TIME", "LINEAR_TEACHER"}:
        return f"r0_{scenario.lower()}", 0.55, 0.70, 1.0, 0.0
    raise SchemaContractError(f"Unsupported ChronoShiftBench scenario: '{scenario}'")


def generate_chronoshift_dataset(
    params: ChronoShiftParams,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Generate deterministic ChronoShiftBench tables and manifest under out_dir."""
    if params.groups < 1 or params.ticks < 12 or params.feature_count < 3:
        raise SchemaContractError(
            "ChronoShiftParams requires groups>=1, ticks>=12, feature_count>=3."
        )
    if not params.leads or any(h <= 0 for h in params.leads):
        raise SchemaContractError("leads must be non-empty positive integers.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Independent SeedSequence child streams (spec §10.1)
    ss = np.random.SeedSequence([GENERATOR_VERSION_INT, int(params.seed)])
    (
        rng_factor,
        rng_group,
        rng_innov,
        rng_obs_noise,
        rng_feat,
        rng_miss,
        rng_irreg,
        rng_weight,
        rng_label_mask,
    ) = [np.random.default_rng(child) for child in ss.spawn(9)]

    T = params.ticks
    G = params.groups
    F = params.feature_count
    B = BURN_IN_TICKS
    total_sim = B + T

    # Group static parameters
    b_g = rng_group.normal(loc=0.0, scale=0.3, size=G)
    a_g = rng_group.uniform(low=0.7, high=1.3, size=G)
    phase_g = rng_group.uniform(low=0.0, high=2.0 * math.pi, size=G)

    # Cold-start birth tick per group (active only at t >= birth_tick)
    birth_tick = np.zeros(G, dtype=np.int64)
    cat_by_group = [f"cat_{g % 5}" for g in range(G)]
    if params.scenario == "COLD_START" and G >= 3:
        late_start = int(math.floor(0.85 * T))
        cold_group = G - 1
        birth_tick[cold_group] = late_start
        cat_by_group[cold_group] = "cat_cold_late"

    # Simulate common factor f_t sequentially (burn-in + T)
    f_all = np.zeros(total_sim, dtype=np.float64)
    f_eps = rng_factor.normal(loc=0.0, scale=0.6, size=total_sim)
    for idx in range(1, total_sim):
        f_all[idx] = 0.8 * f_all[idx - 1] + f_eps[idx]

    # Simulate group latent z_{g,t}, true_signal, and observed v_{g,t}
    z_all = np.zeros((G, total_sim), dtype=np.float64)
    v_true = np.zeros((G, T), dtype=np.float64)
    true_signal = np.zeros((G, T), dtype=np.float64)
    regime_ids = [""] * T
    cov_offsets = np.zeros(T, dtype=np.float64)

    eta_scale = 2.2 if params.scenario == "LOW_SNR" else 0.45
    if params.scenario == "LINEAR_TEACHER" and params.noise_free_teacher:
        eta_scale = 0.0

    # Pre-generate base covariates x0..x{F-1} per (g, t)
    x_raw = np.zeros((G, T, F), dtype=np.float64)

    for idx in range(1, total_sim):
        t_out = idx - B
        if t_out >= 0:
            reg_id, phi, sigma_eps, beta, cov_off = _regime_schedule(params.scenario, t_out, T)
            regime_ids[t_out] = reg_id
            cov_offsets[t_out] = cov_off
        else:
            phi, sigma_eps, beta, cov_off = 0.55, 0.70, 1.0, 0.0

        eps_t = rng_innov.normal(loc=0.0, scale=sigma_eps, size=G)
        z_all[:, idx] = (
            phi * z_all[:, idx - 1]
            + a_g * f_all[idx]
            + 0.15 * np.sin(2.0 * math.pi * idx / 24.0 + phase_g)
            + eps_t
        )

        if t_out >= 0:
            z_t = z_all[:, idx]
            f_t = f_all[idx]
            eta_t = rng_obs_noise.normal(loc=0.0, scale=eta_scale, size=G) if eta_scale > 0 else np.zeros(G)

            # Covariates observable at tick t_out
            x0 = z_t + rng_feat.normal(0.0, 0.20, size=G) + cov_off
            x1 = f_t + rng_feat.normal(0.0, 0.25, size=G)
            x2 = np.full(G, math.sin(2.0 * math.pi * t_out / 24.0), dtype=np.float64)
            x_raw[:, t_out, 0] = x0
            x_raw[:, t_out, 1] = x1
            x_raw[:, t_out, 2] = x2

            if params.scenario == "LINEAR_TEACHER":
                sig_t = 2.0 * x0 - 1.5 * x1 + 0.3 * x2
                true_signal[:, t_out] = sig_t
                v_true[:, t_out] = sig_t + eta_t
            else:
                sig_t = b_g + beta * z_t + 0.20 * f_t + 0.15 * (z_t**2 - 1.0)
                true_signal[:, t_out] = sig_t
                v_true[:, t_out] = sig_t + eta_t

            if F >= 4:
                prev_v = v_true[:, t_out - 1] if t_out > 0 else np.zeros(G)
                x_raw[:, t_out, 3] = prev_v + rng_feat.normal(0.0, 0.15, size=G)
            if F >= 5:
                x_raw[:, t_out, 4] = rng_feat.normal(0.0, 1.0, size=G)
            for ch in range(5, F):
                if ch % 2 == 0:
                    x_raw[:, t_out, ch] = rng_feat.normal(0.0, 1.0, size=G)
                else:
                    x_raw[:, t_out, ch] = 0.2 * z_t + rng_feat.normal(0.0, 0.8, size=G)

    # Apply missingness & outages to observed signals (never corrupting gold true_signal/v_true)
    v_obs = v_true.copy()
    x_obs = x_raw.copy()
    corruption_tag = np.full((G, T), "clean", dtype=object)

    if params.scenario != "LINEAR_TEACHER":
        base_miss_p = 0.20 if params.scenario == "MISSING_OUTAGE" else 0.05
        # MAR missingness conditioned on contemporaneous group parity and x2 (never future)
        for g in range(G):
            for t in range(T):
                p_cell = min(0.45, base_miss_p + (0.05 if (g % 2 == 0 and x_raw[g, t, 2] > 0) else 0.0))
                if rng_miss.random() < p_cell * 0.4:
                    v_obs[g, t] = np.nan
                    corruption_tag[g, t] = "mar_obs_missing"
                for ch in range(F):
                    if rng_miss.random() < p_cell:
                        x_obs[g, t, ch] = np.nan

        if params.scenario == "MISSING_OUTAGE":
            out_start = int(math.floor(0.72 * T))
            out_end = int(math.floor(0.78 * T))
            outage_groups = [g for g in range(G) if g % 2 == 0]
            for g in outage_groups:
                v_obs[g, out_start:out_end] = np.nan
                x_obs[g, out_start:out_end, :] = np.nan
                corruption_tag[g, out_start:out_end] = "block_outage"

    # Irregular missing ticks: drop observation rows deterministically
    obs_present = np.ones((G, T), dtype=bool)
    for g in range(G):
        if birth_tick[g] > 0:
            obs_present[g, : birth_tick[g]] = False
    if params.scenario == "IRREGULAR_TIME":
        drop_mask = rng_irreg.random((G, T)) < 0.15
        # Preserve tick 0..2 so warmup exists
        drop_mask[:, :3] = False
        obs_present &= ~drop_mask

    # Build observations.parquet rows (strictly observed, sorted by time_tick, series_id)
    obs_series_list: list[str] = []
    obs_cat_list: list[str] = []
    obs_time_list: list[int] = []
    obs_avail_list: list[int] = []
    obs_v_list: list[float] = []
    obs_x_cols: dict[str, list[float]] = {f"x{ch}": [] for ch in range(F)}

    # Also build quick lookup for x_obs at exact (g, tick) subject to obs_available_at <= origin_time
    obs_x_lookup: dict[tuple[int, int], tuple[int, np.ndarray]] = {}

    for t in range(T):
        avail_t = t + params.observation_delay_ticks
        for g in range(G):
            if not obs_present[g, t]:
                continue
            sid = f"S{g:03d}"
            obs_series_list.append(sid)
            obs_cat_list.append(cat_by_group[g])
            obs_time_list.append(t)
            obs_avail_list.append(avail_t)
            obs_v_list.append(float(v_obs[g, t]))
            for ch in range(F):
                obs_x_cols[f"x{ch}"].append(float(x_obs[g, t, ch]))
            obs_x_lookup[(g, t)] = (avail_t, x_obs[g, t, :])

    obs_arrays: dict[str, Any] = {
        "series_id": pa.array(obs_series_list, type=pa.string()),
        "category": pa.array(obs_cat_list, type=pa.string()),
        "time_tick": pa.array(obs_time_list, type=pa.int64()),
        "obs_available_at": pa.array(obs_avail_list, type=pa.int64()),
        "v_obs": pa.array(obs_v_list, type=pa.float32()),
    }
    for ch in range(F):
        obs_arrays[f"x{ch}"] = pa.array(obs_x_cols[f"x{ch}"], type=pa.float32())
    observations_table = pa.table(obs_arrays)

    # Build forecast instances for every active (origin_time, series_id, horizon_id)
    # where target_time = origin_time + h <= T - 1
    effective_label_delay = params.label_delay_ticks
    if params.scenario == "DELAYED_LABEL" and effective_label_delay < 5:
        effective_label_delay = 5

    fi_id: list[str] = []
    fi_series: list[str] = []
    fi_cat: list[str] = []
    fi_origin: list[int] = []
    fi_horizon: list[str] = []
    fi_lead: list[int] = []
    fi_src_idx: list[int] = []
    fi_x_cols: dict[str, list[float]] = {f"x{ch}": [] for ch in range(F)}
    fi_x_src_time: list[int] = []

    av_target_time: list[int] = []
    av_label_avail: list[int] = []
    av_has_valid_label: list[bool] = []

    lbl_y: list[float] = []
    lbl_w: list[float] = []

    orc_scenario: list[str] = []
    orc_regime: list[str] = []
    orc_true_sig: list[float] = []
    orc_corr: list[str] = []

    row_idx = 0
    zero_w_draws = rng_weight.random((T, G, len(params.leads)))
    label_miss_draws = rng_label_mask.random((T, G, len(params.leads)))

    for t in range(T):
        for g in range(G):
            if not obs_present[g, t]:
                continue
            sid = f"S{g:03d}"
            cat_val = cat_by_group[g]
            # Look up covariates from most recent tick <= t whose obs_available_at <= t
            x_query_tick = t - params.observation_delay_ticks
            x_entry = obs_x_lookup.get((g, x_query_tick))
            if x_entry is not None and x_entry[0] <= t:
                x_vec = x_entry[1]
                x_src_t = x_query_tick
            else:
                x_vec = np.full(F, np.nan, dtype=np.float64)
                x_src_t = NO_SOURCE_TIME_SENTINEL

            for h_idx, h in enumerate(params.leads):
                target_t = t + h
                if target_t >= T:
                    continue

                # For LINEAR_TEACHER, target at (g, t, h) is deterministic function of current x at origin t
                # (with known target_time=t+h and label_available_at=t+h+delay)
                if params.scenario == "LINEAR_TEACHER":
                    y_val = float(v_true[g, t])
                    sig_val = float(true_signal[g, t])
                else:
                    y_val = float(v_true[g, target_t])
                    sig_val = float(true_signal[g, target_t])

                # Controlled label missingness (2% in MISSING_OUTAGE; 0% in LINEAR_TEACHER/STATIONARY smoke)
                label_missing = (
                    params.scenario == "MISSING_OUTAGE" and label_miss_draws[t, g, h_idx] < 0.02
                )
                if label_missing:
                    y_val = math.nan

                # Deterministic weight per group/horizon with controlled 5% zero-weight stress in non-teacher
                w_val = 0.5 + 0.5 * (g % 3) + 0.1 * h
                if params.scenario != "LINEAR_TEACHER" and zero_w_draws[t, g, h_idx] < 0.02:
                    w_val = 0.0

                row_id = f"{params.scenario}_{sid}_t{t:05d}_h{h:02d}"
                fi_id.append(row_id)
                fi_series.append(sid)
                fi_cat.append(cat_val)
                fi_origin.append(t)
                fi_horizon.append(f"h{h}")
                fi_lead.append(h)
                fi_src_idx.append(row_idx)
                for ch in range(F):
                    fi_x_cols[f"x{ch}"].append(float(x_vec[ch]))
                fi_x_src_time.append(x_src_t)

                av_target_time.append(target_t)
                av_label_avail.append(target_t + effective_label_delay)
                av_has_valid_label.append(math.isfinite(y_val))

                lbl_y.append(y_val)
                lbl_w.append(float(w_val))

                orc_scenario.append(params.scenario)
                orc_regime.append(regime_ids[t])
                orc_true_sig.append(sig_val)
                orc_corr.append(str(corruption_tag[g, t]))
                row_idx += 1

    # Compute strict trailing as-of features from observations.parquet ONLY
    asof_feats = build_strict_asof_features(
        obs_series=obs_series_list,
        obs_time=np.asarray(obs_time_list, dtype=np.int64),
        obs_available_at=np.asarray(obs_avail_list, dtype=np.int64),
        obs_value=np.asarray(obs_v_list, dtype=np.float64),
        req_series=fi_series,
        req_origin_time=np.asarray(fi_origin, dtype=np.int64),
        lags=list(params.asof_lags),
        roll_window=params.asof_roll_window,
        include_current=True,
        value_prefix="obs_v",
    )

    # Combined feature_max_source_time across both covariate tick and as-of lags
    combined_max_src = np.maximum(
        np.asarray(fi_x_src_time, dtype=np.int64),
        asof_feats["feature_max_source_time"],
    )
    asof_audit = assert_asof_monotonic_audit(
        np.asarray(fi_origin, dtype=np.int64),
        combined_max_src,
    )

    fi_arrays: dict[str, Any] = {
        "id": pa.array(fi_id, type=pa.string()),
        "series_id": pa.array(fi_series, type=pa.string()),
        "category": pa.array(fi_cat, type=pa.string()),
        "origin_time": pa.array(fi_origin, type=pa.int64()),
        "horizon_id": pa.array(fi_horizon, type=pa.string()),
        "lead_steps": pa.array(fi_lead, type=pa.int32()),
        "source_row_index": pa.array(fi_src_idx, type=pa.int64()),
    }
    for ch in range(F):
        fi_arrays[f"x{ch}"] = pa.array(fi_x_cols[f"x{ch}"], type=pa.float32())
    for k, arr in asof_feats.items():
        if k == "feature_max_source_time":
            continue
        fi_arrays[k] = pa.array(arr, type=pa.float32())
    fi_arrays["feature_max_source_time"] = pa.array(combined_max_src, type=pa.int64())
    forecast_inputs_table = pa.table(fi_arrays)

    availability_table = pa.table(
        {
            "id": pa.array(fi_id, type=pa.string()),
            "series_id": pa.array(fi_series, type=pa.string()),
            "origin_time": pa.array(fi_origin, type=pa.int64()),
            "horizon_id": pa.array(fi_horizon, type=pa.string()),
            "lead_steps": pa.array(fi_lead, type=pa.int32()),
            "target_time": pa.array(av_target_time, type=pa.int64()),
            "label_available_at": pa.array(av_label_avail, type=pa.int64()),
            "has_valid_label": pa.array(av_has_valid_label, type=pa.bool_()),
        }
    )

    labels_table = pa.table(
        {
            "id": pa.array(fi_id, type=pa.string()),
            "y": pa.array(lbl_y, type=pa.float64()),
            "sample_weight": pa.array(lbl_w, type=pa.float64()),
        }
    )

    oracle_table = pa.table(
        {
            "id": pa.array(fi_id, type=pa.string()),
            "series_id": pa.array(fi_series, type=pa.string()),
            "origin_time": pa.array(fi_origin, type=pa.int64()),
            "horizon_id": pa.array(fi_horizon, type=pa.string()),
            "scenario_id": pa.array(orc_scenario, type=pa.string()),
            "regime_id": pa.array(orc_regime, type=pa.string()),
            "true_signal": pa.array(orc_true_sig, type=pa.float64()),
            "corruption_tag": pa.array(orc_corr, type=pa.string()),
        }
    )

    p_obs = atomic_write_parquet(out_path / "observations.parquet", observations_table)
    p_fi = atomic_write_parquet(out_path / "forecast_inputs.parquet", forecast_inputs_table)
    p_av = atomic_write_parquet(out_path / "availability.parquet", availability_table)
    p_lbl = atomic_write_parquet(out_path / "labels.parquet", labels_table)
    p_orc = atomic_write_parquet(out_path / "oracle_metadata.parquet", oracle_table)

    numeric_feature_names = [f"x{ch}" for ch in range(F)] + [
        k for k in asof_feats.keys() if k != "feature_max_source_time"
    ]

    manifest = {
        "schema_version": "2.0",
        "namespace": Namespace.SYNTHETIC_LAB.value,
        "dataset_id": params.dataset_id,
        "generator_version": GENERATOR_VERSION,
        "created_utc": utc_now_iso(),
        "numpy_version": np.__version__,
        "pyarrow_version": pa.__version__,
        "scenario": params.scenario,
        "seed": params.seed,
        "groups": params.groups,
        "ticks": params.ticks,
        "leads": list(params.leads),
        "feature_count": params.feature_count,
        "numeric_features": numeric_feature_names,
        "categorical_features": ["series_id", "category", "horizon_id"],
        "observation_delay_ticks": params.observation_delay_ticks,
        "label_delay_ticks": effective_label_delay,
        "label_availability_policy": "known",
        "asof_audit": asof_audit,
        "counts": {
            "observations_rows": int(observations_table.num_rows),
            "forecast_rows": int(forecast_inputs_table.num_rows),
            "valid_label_rows": int(sum(av_has_valid_label)),
            "missing_label_rows": int(len(av_has_valid_label) - sum(av_has_valid_label)),
            "unique_origins": int(len(set(fi_origin))),
            "unique_series": int(len(set(fi_series))),
        },
        "rights": {
            "provenance": "self_authored_synthetic_dgp",
            "license_id": "MIT-compatible-project-authored",
            "use_allowed": True,
            "redistribution_allowed": True,
            "not_kaggle_data": True,
        },
        "files": {
            "observations.parquet": {
                "sha256": sha256_file(p_obs),
                "logical_sha256": sha256_arrow_table_logical(observations_table, ["time_tick", "series_id"]),
                "bytes": p_obs.stat().st_size,
            },
            "forecast_inputs.parquet": {
                "sha256": sha256_file(p_fi),
                "logical_sha256": sha256_arrow_table_logical(forecast_inputs_table, ["origin_time", "series_id", "horizon_id", "id"]),
                "bytes": p_fi.stat().st_size,
            },
            "availability.parquet": {
                "sha256": sha256_file(p_av),
                "logical_sha256": sha256_arrow_table_logical(availability_table, ["origin_time", "series_id", "horizon_id", "id"]),
                "bytes": p_av.stat().st_size,
            },
            "labels.parquet": {
                "sha256": sha256_file(p_lbl),
                "logical_sha256": sha256_arrow_table_logical(labels_table, ["id"]),
                "bytes": p_lbl.stat().st_size,
            },
            "oracle_metadata.parquet": {
                "sha256": sha256_file(p_orc),
                "logical_sha256": sha256_arrow_table_logical(oracle_table, ["id"]),
                "bytes": p_orc.stat().st_size,
            },
        },
    }
    atomic_write_json(out_path / "scenario_manifest.json", manifest)
    return manifest
