"""Genuine temporal sequence neural baselines (T12 / P2): Causal Dilated TCN and PatchTST-style Encoder.

STRICT SCIENTIFIC GUARANTEES (Spec §13):
- Operates ONLY on true chronological sliding windows `[B, L, F]` built exclusively from
  raw observations satisfying `obs_available_at <= origin_time` and `time_tick <= origin_time`.
- NEVER reshapes 86 anonymized static features into fake timesteps and NEVER touches KAGGLE_TRAIN_ONLY.
- Train-only normalization computed strictly on eligible training windows; explicit missingness
  mask channel passed to the sequence encoder; gradient clipping & inner-dev early stopping.
- Verifies actual runtime device (`cpu` vs `cuda` T4) and uses fp32 or tested fp16 (never assumes BF16).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from forecast_lab.contracts import LeakageViolationError, SchemaContractError


@dataclass
class CausalSequenceTensorSet:
    """Strictly causal sequence tensor `[N, L, 2*F]` (normalized values + observed mask) + embeddings."""

    X_seq: np.ndarray  # float32 [N, L, 2*F]
    series_idx: np.ndarray  # int64 [N]
    horizon_idx: np.ndarray  # int64 [N]
    valid_window_mask: np.ndarray  # bool [N] (has >= min_obs_in_window observed ticks)
    max_source_time: np.ndarray  # int64 [N]


def build_causal_sequence_windows(
    *,
    obs_series: list[str],
    obs_time: np.ndarray,
    obs_available_at: np.ndarray,
    obs_matrix: np.ndarray,  # [N_obs, F] float32 (may contain NaN)
    req_series: list[str],
    req_origin_time: np.ndarray,
    req_horizon_id: list[str],
    seq_len: int = 48,
    series_vocab: dict[str, int],
    horizon_vocab: dict[str, int],
    means: np.ndarray,  # [F] train-only
    stds: np.ndarray,  # [F] train-only (> 0)
    min_obs_in_window: int = 6,
) -> CausalSequenceTensorSet:
    """Construct `[N, L, 2*F]` strictly causal windows from raw observations with `obs_available_at <= origin_time`."""
    n_obs, F = obs_matrix.shape
    n_req = len(req_series)
    if seq_len < 4:
        raise SchemaContractError(f"seq_len must be >= 4, got {seq_len}")

    # Index observations by (series_id, time_tick) -> (avail_t, row_idx)
    by_series: dict[str, dict[int, tuple[int, int]]] = {}
    for i in range(n_obs):
        t = int(obs_time[i])
        av = int(obs_available_at[i])
        if av < t:
            raise LeakageViolationError(f"obs_available_at={av} < time_tick={t}")
        by_series.setdefault(obs_series[i], {})[t] = (av, i)

    X_seq = np.zeros((n_req, seq_len, 2 * F), dtype=np.float32)
    s_idx = np.zeros(n_req, dtype=np.int64)
    h_idx = np.zeros(n_req, dtype=np.int64)
    valid_win = np.zeros(n_req, dtype=bool)
    max_src = np.full(n_req, np.iinfo(np.int64).min, dtype=np.int64)

    inv_std = (1.0 / np.where(stds > 1e-8, stds, 1.0)).astype(np.float32)
    m32 = means.astype(np.float32)

    for i in range(n_req):
        s = req_series[i]
        t0 = int(req_origin_time[i])
        s_idx[i] = series_vocab.get(s, 0)  # 0 = UNK
        h_idx[i] = horizon_vocab.get(req_horizon_id[i], 0)
        bucket = by_series.get(s)
        if not bucket:
            continue

        obs_ticks_found = 0
        row_max_t = np.iinfo(np.int64).min
        start_t = t0 - seq_len + 1
        for step in range(seq_len):
            tau = start_t + step
            if tau > t0:
                raise LeakageViolationError("Window step exceeded origin_time!")
            rec = bucket.get(tau)
            if rec is None:
                continue
            av_t, obs_row = rec
            if av_t > t0:
                continue  # Observation not yet available at origin t0!
            raw_vec = obs_matrix[obs_row]
            fin = np.isfinite(raw_vec)
            if np.any(fin):
                obs_ticks_found += 1
                if tau > row_max_t:
                    row_max_t = tau
                norm_vec = np.where(fin, (raw_vec - m32) * inv_std, 0.0)
                X_seq[i, step, :F] = np.clip(norm_vec, -10.0, 10.0)
                X_seq[i, step, F:] = fin.astype(np.float32)

        if row_max_t != np.iinfo(np.int64).min and row_max_t > t0:
            raise LeakageViolationError(f"Sequence window max_source_time={row_max_t} > origin_time={t0}")
        max_src[i] = row_max_t
        valid_win[i] = obs_ticks_found >= min_obs_in_window

    return CausalSequenceTensorSet(
        X_seq=X_seq,
        series_idx=s_idx,
        horizon_idx=h_idx,
        valid_window_mask=valid_win,
        max_source_time=max_src,
    )


def fit_sequence_normalizer_train_only(
    obs_time: np.ndarray,
    obs_available_at: np.ndarray,
    obs_matrix: np.ndarray,
    fit_cutoff: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit channel means/stds strictly on observations with time_tick <= fit_cutoff AND obs_available_at <= fit_cutoff."""
    mask = (obs_time <= fit_cutoff) & (obs_available_at <= fit_cutoff)
    sub = obs_matrix[mask].astype(np.float64)
    F = obs_matrix.shape[1]
    means = np.zeros(F, dtype=np.float64)
    stds = np.ones(F, dtype=np.float64)
    for j in range(F):
        fin = sub[:, j][np.isfinite(sub[:, j])]
        if len(fin) > 0:
            means[j] = float(np.mean(fin))
            sd = float(np.std(fin))
            stds[j] = sd if sd > 1e-8 else 1.0
    return means, stds


def train_and_predict_sequence_model(
    arch: str,
    *,
    train_set: CausalSequenceTensorSet,
    y_train: np.ndarray,
    w_train: np.ndarray,
    inner_val_set: CausalSequenceTensorSet,
    y_inner_val: np.ndarray,
    w_inner_val: np.ndarray,
    eval_set: CausalSequenceTensorSet,
    n_series_vocab: int,
    n_horizon_vocab: int,
    seed: int = 42,
    epochs: int = 18,
    patience: int = 4,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    prefer_cuda: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train CausalDilatedTCN or PatchTSTEncoder with inner-dev early stopping and return predictions + telemetry."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available() and prefer_cuda:
        device = torch.device("cuda")
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
        gpu_name = torch.cuda.get_device_name(0)
    else:
        device = torch.device("cpu")
        gpu_name = None

    in_channels = int(train_set.X_seq.shape[2])
    seq_len = int(train_set.X_seq.shape[1])

    class CausalResBlock(nn.Module):
        def __init__(self, c_in: int, c_out: int, dilation: int, dropout: float = 0.1) -> None:
            super().__init__()
            self.pad = 2 * dilation  # kernel_size=3 strictly left-padded (zero future lookahead!)
            self.conv1 = nn.Conv1d(c_in, c_out, kernel_size=3, dilation=dilation)
            self.conv2 = nn.Conv1d(c_out, c_out, kernel_size=3, dilation=dilation)
            self.act = nn.GELU()
            self.drop = nn.Dropout(dropout)
            self.skip = nn.Conv1d(c_in, c_out, kernel_size=1) if c_in != c_out else nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = nn.functional.pad(x, (self.pad, 0))
            h = self.drop(self.act(self.conv1(h)))
            h = nn.functional.pad(h, (self.pad, 0))
            h = self.drop(self.act(self.conv2(h)))
            return h + self.skip(x)

    class CausalDilatedTCN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.Sequential(
                CausalResBlock(in_channels, 48, dilation=1),
                CausalResBlock(48, 48, dilation=2),
                CausalResBlock(48, 48, dilation=4),
                CausalResBlock(48, 48, dilation=8),
            )
            self.s_emb = nn.Embedding(max(2, n_series_vocab), 8)
            self.h_emb = nn.Embedding(max(2, n_horizon_vocab), 8)
            self.head = nn.Sequential(nn.Linear(48 + 16, 32), nn.GELU(), nn.Linear(32, 1))

        def forward(self, x_seq: torch.Tensor, s_id: torch.Tensor, h_id: torch.Tensor) -> torch.Tensor:
            # x_seq: [B, L, C] -> [B, C, L]
            h = self.blocks(x_seq.transpose(1, 2))
            last = h[:, :, -1]  # strictly last causal step
            feat = torch.cat([last, self.s_emb(s_id), self.h_emb(h_id)], dim=-1)
            return self.head(feat).squeeze(-1)

    class PatchTSTEncoder(nn.Module):
        """PatchTST-inspired temporal patch Transformer operating strictly on causal historical windows."""

        def __init__(self, patch_len: int = 8, stride: int = 4, d_model: int = 64) -> None:
            super().__init__()
            self.patch_len = patch_len
            self.stride = stride
            n_patches = (seq_len - patch_len) // stride + 1
            if n_patches < 1:
                raise SchemaContractError("seq_len too short for patch_len.")
            self.patch_proj = nn.Linear(patch_len * in_channels, d_model)
            self.pos_emb = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=4, dim_feedforward=128, dropout=0.1, activation="gelu", batch_first=True
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
            self.s_emb = nn.Embedding(max(2, n_series_vocab), 8)
            self.h_emb = nn.Embedding(max(2, n_horizon_vocab), 8)
            self.head = nn.Sequential(nn.Linear(d_model + 16, 32), nn.GELU(), nn.Linear(32, 1))

        def forward(self, x_seq: torch.Tensor, s_id: torch.Tensor, h_id: torch.Tensor) -> torch.Tensor:
            # Unfold along time axis: [B, n_patches, C, patch_len] -> [B, n_patches, patch_len*C]
            patches = x_seq.unfold(dimension=1, size=self.patch_len, step=self.stride)
            B, P, C, PL = patches.shape
            tokens = self.patch_proj(patches.reshape(B, P, C * PL)) + self.pos_emb[:, :P, :]
            enc = self.encoder(tokens)
            pooled = enc[:, -1, :]
            feat = torch.cat([pooled, self.s_emb(s_id), self.h_emb(h_id)], dim=-1)
            return self.head(feat).squeeze(-1)

    if arch == "tcn":
        net: nn.Module = CausalDilatedTCN().to(device)
    elif arch == "patchtst":
        net = PatchTSTEncoder().to(device)
    else:
        raise SchemaContractError(f"Unsupported sequence architecture: '{arch}'")

    n_params = int(sum(p.numel() for p in net.parameters()))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)

    tr_ds = TensorDataset(
        torch.from_numpy(train_set.X_seq),
        torch.from_numpy(train_set.series_idx),
        torch.from_numpy(train_set.horizon_idx),
        torch.from_numpy(y_train.astype(np.float32)),
        torch.from_numpy(w_train.astype(np.float32)),
    )
    iv_ds = TensorDataset(
        torch.from_numpy(inner_val_set.X_seq),
        torch.from_numpy(inner_val_set.series_idx),
        torch.from_numpy(inner_val_set.horizon_idx),
        torch.from_numpy(y_inner_val.astype(np.float32)),
        torch.from_numpy(w_inner_val.astype(np.float32)),
    )
    ev_ds = TensorDataset(
        torch.from_numpy(eval_set.X_seq),
        torch.from_numpy(eval_set.series_idx),
        torch.from_numpy(eval_set.horizon_idx),
    )

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    iv_loader = DataLoader(iv_ds, batch_size=256, shuffle=False)
    ev_loader = DataLoader(ev_ds, batch_size=256, shuffle=False)

    t0 = time.perf_counter()
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    bad_epochs = 0

    for ep in range(1, epochs + 1):
        net.train()
        for bx, bs, bh, by, bw in tr_loader:
            bx, bs, bh, by, bw = bx.to(device), bs.to(device), bh.to(device), by.to(device), bw.to(device)
            opt.zero_grad(set_to_none=True)
            pred = net(bx, bs, bh)
            sw = torch.clamp(bw.sum(), min=1e-8)
            loss = (bw * (pred - by) ** 2).sum() / sw
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            opt.step()

        # Inner validation weighted MSE
        net.eval()
        val_sse = 0.0
        val_sw = 0.0
        with torch.no_grad():
            for bx, bs, bh, by, bw in iv_loader:
                bx, bs, bh, by, bw = bx.to(device), bs.to(device), bh.to(device), by.to(device), bw.to(device)
                pred = net(bx, bs, bh)
                val_sse += float((bw * (pred - by) ** 2).sum().item())
                val_sw += float(bw.sum().item())
        val_loss = val_sse / max(1e-8, val_sw)
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = ep
            bad_epochs = 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        net.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    net.eval()
    preds_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for bx, bs, bh in ev_loader:
            bx, bs, bh = bx.to(device), bs.to(device), bh.to(device)
            p = net(bx, bs, bh).detach().cpu().numpy().astype(np.float64)
            preds_chunks.append(p)
    preds = np.concatenate(preds_chunks, axis=0) if preds_chunks else np.empty(0, dtype=np.float64)
    elapsed_s = round(time.perf_counter() - t0, 3)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if device.type == "cuda"
        else None
    )

    return preds, {
        "arch": arch,
        "device": str(device),
        "gpu_name": gpu_name,
        "dtype": "float32",
        "params": n_params,
        "best_epoch": best_epoch,
        "best_inner_val_wmse": round(best_val_loss, 6),
        "train_seconds": elapsed_s,
        "peak_gpu_vram_mb": peak_vram_mb,
    }
