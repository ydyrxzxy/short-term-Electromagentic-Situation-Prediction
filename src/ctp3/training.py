"""Supervised training for the optional compact residual models.

Training is deliberately data-format agnostic: callers provide a canonical
dataset (through the same adapters used at inference) and a JSON config.  The
fallback engines remain the default when no checkpoint is configured.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .adapters import load_dataset
from .config import Config, load_config
from .models import TemporalResidualNet, TrackSequenceNet, save_checkpoint
from .schema import CanonicalDataset


def _bin(t: float, step_s: float) -> int:
    return int(round(t / step_s))


def _seed_torch(seed: int) -> None:
    """Make model initialisation reproducible across training runs.

    NumPy generators were already seeded per epoch, but the torch parameter
    initialisation was not.  Without this, otherwise identical smoke runs
    could flip a model gate and therefore change the shipped prediction.
    """
    torch.manual_seed(int(seed))


def _temporal_windows(
    series_by_bin: dict[int, float],
    history: int,
    horizon: int,
    step_s: float = 60.0,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """Build windows; the fourth element is the absolute origin time (seconds).

    Keeping the origin on the window lets the trainer make a chronological
    hold-out split instead of randomly splitting overlapping windows.
    """
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    for origin, anchor in sorted(series_by_bin.items()):
        hist_vals = np.full(history, np.nan, dtype=np.float64)
        hist_mask = np.zeros(history, dtype=bool)
        for i in range(history):
            v = series_by_bin.get(origin - history + 1 + i)
            if v is not None:
                hist_vals[i] = v
                hist_mask[i] = True
        if not hist_mask[-1]:
            continue
        if hist_mask.sum() < max(2, history // 2):
            continue
        fut_vals = np.full(horizon, np.nan, dtype=np.float64)
        fut_mask = np.zeros(horizon, dtype=bool)
        for i in range(horizon):
            v = series_by_bin.get(origin + 1 + i)
            if v is not None:
                fut_vals[i] = v
                fut_mask[i] = True
        if fut_mask.sum() < 2:
            continue
        x = np.zeros((history, 2), dtype=np.float32)
        x[:, 0] = np.where(hist_mask, hist_vals - anchor, 0.0)
        x[:, 1] = hist_mask.astype(np.float32)
        y = np.where(fut_mask, fut_vals - anchor, 0.0).astype(np.float32)
        out.append((x, y, fut_mask.astype(np.float32), float(origin) * float(step_s)))
    return out


def build_field_training_data(ds: CanonicalDataset, cfg: Config) -> tuple[list, dict[str, Any]]:
    step = float(cfg.get("field.step_s", 60))
    history = int(cfg.get("field.history_steps", 10))
    horizon = int(cfg.get("field.horizon_steps", 5))
    grouped: dict[str, list[Any]] = defaultdict(list)
    for r in ds.field:
        grouped[r.cell_id].append(r)
    windows: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    for cell_id, records in sorted(grouped.items()):
        by_bin: dict[int, list[float]] = defaultdict(list)
        for r in records:
            by_bin[_bin(r.t_utc.timestamp(), step)].append(float(r.value))
        series = {b: float(np.mean(vals)) for b, vals in by_bin.items()}
        windows.extend(_temporal_windows(series, history, horizon, step))
    return windows, {
        "cells": len(grouped),
        "field_unit": ds.field_unit,
        "unit_status": ds.field_unit_status,
        "history_steps": history,
        "horizon_steps": horizon,
    }


def _aggregate_source(records, step: float, aggregation: str) -> dict[str, dict[int, float]]:
    raw: dict[str, dict[str, dict[int, list[tuple[float, float]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for r in records:
        raw[r.source_id][r.channel_id][_bin(r.t_utc.timestamp(), step)].append(
            (float(r.occupancy_pct), float(max(r.bandwidth_hz, 1.0)))
        )
    out: dict[str, dict[int, float]] = {}
    for source, channels in raw.items():
        series: dict[int, float] = {}
        bins = sorted({b for per_channel in channels.values() for b in per_channel})
        for b in bins:
            values = []
            weights = []
            for per_channel in channels.values():
                entries = per_channel.get(b)
                if entries:
                    values.append(float(np.mean([e[0] for e in entries])))
                    weights.append(float(np.mean([e[1] for e in entries])))
            if not values:
                continue
            if aggregation == "mean":
                series[b] = float(np.mean(values))
            elif aggregation == "bandwidth_weighted":
                series[b] = float(np.average(values, weights=weights))
            else:
                series[b] = float(max(values))
        if series:
            out[source] = series
    return out


def build_occupancy_training_data(ds: CanonicalDataset, cfg: Config) -> tuple[list, dict[str, Any]]:
    step = float(cfg.get("occupancy.step_s", 60))
    history = int(cfg.get("occupancy.history_steps", 15))
    horizon = int(cfg.get("occupancy.horizon_steps", 5))
    aggregation = str(cfg.get("occupancy.aggregation", "max"))
    sources = _aggregate_source(ds.occupancy, step, aggregation)
    windows: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    for source, series in sorted(sources.items()):
        windows.extend(_temporal_windows(series, history, horizon, step))
    return windows, {
        "sources": len(sources),
        "aggregation": aggregation,
        "history_steps": history,
        "horizon_steps": horizon,
    }


def _track_arrays_for_origin(
    points: list[Any],
    origin_t: float,
    lookback: int,
    horizon: int,
    step_s: float,
    scale_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    ts = np.asarray([p.t_utc.timestamp() for p in points], dtype=np.float64)
    xs = np.asarray([p.east_m for p in points], dtype=np.float64)
    ys = np.asarray([p.north_m for p in points], dtype=np.float64)
    if ts.size < 4:
        return None
    order = np.argsort(ts)
    ts, xs, ys = ts[order], xs[order], ys[order]
    times = np.asarray(
        [origin_t + (i - (lookback - 1)) * step_s for i in range(lookback + horizon)],
        dtype=np.float64,
    )
    observed = (times >= ts[0] - 1e-6) & (times <= ts[-1] + 1e-6)
    x = np.interp(times, ts, xs)
    y = np.interp(times, ts, ys)
    hist_mask = observed[:lookback]
    if not hist_mask[-1] or hist_mask.sum() < max(2, lookback // 2):
        return None
    if observed[lookback:].sum() < 2:
        return None
    anchor_x, anchor_y = x[lookback - 1], y[lookback - 1]
    seq = np.zeros((lookback, 3), dtype=np.float32)
    seq[:, 0] = (x[:lookback] - anchor_x) / scale_m
    seq[:, 1] = (y[:lookback] - anchor_y) / scale_m
    seq[:, 2] = hist_mask.astype(np.float32)
    future = np.stack(
        ((x[lookback:] - anchor_x) / scale_m, (y[lookback:] - anchor_y) / scale_m), axis=-1
    ).astype(np.float32)
    return seq, future, observed[lookback:].astype(np.float32)


def build_track_training_data(ds: CanonicalDataset, cfg: Config) -> tuple[list, dict[str, Any]]:
    step = float(cfg.get("track.step_s", 5))
    lookback = int(cfg.get("track.model_lookback", 12))
    horizon = int(round(float(cfg.get("track.horizon_s", 300)) / step))
    scale = float(cfg.get("track.scale_m", 100.0))
    grouped: dict[str, list[Any]] = defaultdict(list)
    for r in ds.tracks:
        if r.is_target:
            grouped[r.trajectory_id].append(r)
    windows: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    for tid, records in sorted(grouped.items()):
        records = sorted(records, key=lambda r: r.t_utc)
        if len(records) < lookback + 3:
            continue
        last_t = records[-1].t_utc.timestamp()
        first_t = records[0].t_utc.timestamp()
        # Candidate origins are regular grid points so the model sees the same
        # 5-second cadence as inference.
        origin = first_t
        while origin <= last_t + 1e-6:
            sample = _track_arrays_for_origin(records, origin, lookback, horizon, step, scale)
            if sample is not None:
                windows.append((*sample, float(origin)))
            origin += step
    return windows, {
        "tracks": len(grouped),
        "lookback": lookback,
        "horizon_steps": horizon,
        "scale_m": scale,
    }


def _split(
    n: int,
    val_fraction: float,
    seed: int,
    origins: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Split rows for validation.

    When origin timestamps are available, hold out the latest fraction of
    distinct origins.  This mirrors the real task (forecast future time slices
    from the past) and prevents adjacent, heavily overlapping windows from
    landing on both sides of the split.  A deterministic random split is kept
    as a fallback for datasets without usable time origins.
    """
    if origins is not None:
        unique = sorted({float(o) for o in origins})
        if len(unique) >= 2:
            n_val = max(1, int(round(len(unique) * val_fraction)))
            n_val = min(n_val, len(unique) - 1)
            val_origins = set(unique[-n_val:])
            val_idx = np.asarray(
                [i for i, origin in enumerate(origins) if float(origin) in val_origins],
                dtype=int,
            )
            train_idx = np.asarray(
                [i for i, origin in enumerate(origins) if float(origin) not in val_origins],
                dtype=int,
            )
            if len(train_idx) and len(val_idx):
                return train_idx, val_idx
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    if n < 10:
        return order, np.empty(0, dtype=int)
    n_val = max(1, int(round(n * val_fraction)))
    return order[n_val:], order[:n_val]


def _masked_huber(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, delta: float = 0.5) -> torch.Tensor:
    err = nn.functional.smooth_l1_loss(pred, target, reduction="none", beta=delta)
    denom = mask.sum().clamp_min(1.0)
    return (err * mask).sum() / denom


def _train_temporal(
    kind: str,
    windows: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    cfg: Config,
    metadata: dict[str, Any],
) -> tuple[nn.Module, dict[str, Any]]:
    x = np.stack([w[0] for w in windows]).astype(np.float32)  # N,H,2
    y = np.stack([w[1] for w in windows]).astype(np.float32)
    m = np.stack([w[2] for w in windows]).astype(np.float32)
    history = x.shape[1]
    horizon = y.shape[1]
    hidden = int(cfg.get("field.tcn_hidden" if kind == "field" else "occupancy.tcn_hidden", 64))
    layers = int(cfg.get("field.tcn_layers" if kind == "field" else "occupancy.tcn_layers", 3))
    model_config = {
        "history_steps": history,
        "horizon_steps": horizon,
        "hidden": hidden,
        "layers": layers,
        "in_channels": 2,
    }
    _seed_torch(int(cfg.get("training.seed", 42)))
    model = TemporalResidualNet(**model_config)
    xt = torch.from_numpy(x.transpose(0, 2, 1))
    yt = torch.from_numpy(y)
    mt = torch.from_numpy(m)
    split = _split(
        len(windows),
        float(cfg.get("training.val_fraction", 0.2)),
        int(cfg.get("training.seed", 42)),
        origins=[w[3] for w in windows],
    )
    train_idx, val_idx = split
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("training.learning_rate", 1e-3)),
        weight_decay=float(cfg.get("training.weight_decay", 1e-4)),
    )
    epochs = max(1, int(cfg.get("training.epochs", 8)))
    batch = max(1, int(cfg.get("training.batch_size", 128)))
    best: tuple[float, dict[str, Any] | None] = (math.inf, None)
    history_loss: list[dict[str, float]] = []
    for epoch in range(epochs):
        model.train()
        rng = np.random.default_rng(int(cfg.get("training.seed", 42)) + epoch)
        order = rng.permutation(train_idx)
        total = 0.0
        count = 0
        for start in range(0, len(order), batch):
            idx = torch.as_tensor(order[start:start + batch])
            pred, log_scale = model(xt[idx])
            mse_mask = mt[idx]
            loss_point = _masked_huber(pred, yt[idx], mse_mask)
            # Gaussian NLL keeps the uncertainty output from collapsing.
            nll = 0.5 * (
                ((yt[idx] - pred) ** 2) * torch.exp(-2.0 * log_scale) + 2.0 * log_scale
            )
            loss_nll = (nll * mse_mask).sum() / mse_mask.sum().clamp_min(1.0)
            loss = loss_point + 0.2 * loss_nll
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(idx)
            count += len(idx)
        train_loss = total / max(count, 1)
        val_loss = None
        if len(val_idx):
            model.eval()
            with torch.no_grad():
                vidx = torch.as_tensor(val_idx)
                vp, vl = model(xt[vidx])
                vm = mt[vidx]
                val_point = _masked_huber(vp, yt[vidx], vm)
                val_nll = 0.5 * (
                    ((yt[vidx] - vp) ** 2) * torch.exp(-2.0 * vl) + 2.0 * vl
                )
                val_loss = float((val_point + 0.2 * (val_nll * vm).sum() / vm.sum().clamp_min(1.0)).item())
        history_loss.append({"epoch": float(epoch + 1), "train": train_loss, "val": float(val_loss if val_loss is not None else train_loss)})
        score = float(val_loss if val_loss is not None else train_loss)
        if score < best[0]:
            best = (score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    if best[1] is not None:
        model.load_state_dict(best[1])
    gate = _validation_gate(model, xt, yt, mt, train_idx, val_idx, temporal=True)
    metrics = {
        "n_windows": int(len(windows)),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "best_loss": float(best[0]),
        "history": history_loss,
        "model_config": model_config,
        "model_gate": gate,
    }
    metadata = dict(metadata)
    metadata["training"] = metrics
    return model, {"model_config": model_config, "metadata": metadata, "metrics": metrics}


def _train_track(
    windows: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    cfg: Config,
    metadata: dict[str, Any],
) -> tuple[nn.Module, dict[str, Any]]:
    x = np.stack([w[0] for w in windows]).astype(np.float32)  # N,L,3
    y = np.stack([w[1] for w in windows]).astype(np.float32)  # N,H,2
    m = np.stack([w[2] for w in windows]).astype(np.float32)  # N,H
    lookback = x.shape[1]
    horizon = y.shape[1]
    hidden = int(cfg.get("track.model_hidden", 64))
    model_config = {
        "lookback": lookback,
        "horizon_steps": horizon,
        "hidden": hidden,
        "in_channels": 3,
    }
    _seed_torch(int(cfg.get("training.seed", 42)))
    model = TrackSequenceNet(**model_config)
    xt = torch.from_numpy(x)
    yt = torch.from_numpy(y)
    mt = torch.from_numpy(m)[..., None]
    split = _split(
        len(windows),
        float(cfg.get("training.val_fraction", 0.2)),
        int(cfg.get("training.seed", 42)),
        origins=[w[3] for w in windows],
    )
    train_idx, val_idx = split
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("training.learning_rate", 1e-3)),
        weight_decay=float(cfg.get("training.weight_decay", 1e-4)),
    )
    best: tuple[float, dict[str, Any] | None] = (math.inf, None)
    history_loss: list[dict[str, float]] = []
    for epoch in range(max(1, int(cfg.get("training.epochs", 8)))):
        model.train()
        order = np.random.default_rng(int(cfg.get("training.seed", 42)) + epoch).permutation(train_idx)
        batch = max(1, int(cfg.get("training.batch_size", 128)))
        for start in range(0, len(order), batch):
            idx = torch.as_tensor(order[start:start + batch])
            pred = model(xt[idx])
            loss = _masked_huber(pred, yt[idx], mt[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        val_loss = None
        if len(val_idx):
            model.eval()
            with torch.no_grad():
                vidx = torch.as_tensor(val_idx)
                val_loss = float(_masked_huber(model(xt[vidx]), yt[vidx], mt[vidx]).item())
        score = float(val_loss if val_loss is not None else loss.item())
        history_loss.append({"epoch": float(epoch + 1), "train": float(loss.item()), "val": float(score)})
        if score < best[0]:
            best = (score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    if best[1] is not None:
        model.load_state_dict(best[1])
    gate = _validation_gate(model, xt, yt, mt, train_idx, val_idx, temporal=False)
    metrics = {
        "n_windows": int(len(windows)),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "best_loss": float(best[0]),
        "history": history_loss,
        "model_config": model_config,
        "model_gate": gate,
    }
    metadata = dict(metadata)
    metadata["training"] = metrics
    return model, {"model_config": model_config, "metadata": metadata, "metrics": metrics}


def _validation_gate(
    model: nn.Module,
    xt: torch.Tensor,
    yt: torch.Tensor,
    mt: torch.Tensor,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    *,
    temporal: bool,
) -> dict[str, Any]:
    """Compare the learned residual with the persistence/anchor fallback.

    A model is only enabled when it beats the zero-residual fallback on the
    held-out validation split.  This prevents a poorly trained checkpoint from
    silently replacing a safer deterministic forecast.
    """
    if not len(val_idx):
        return {
            "enabled": False,
            "criterion": "held-out Huber point loss",
            "reason": "no validation windows",
        }
    idx = torch.as_tensor(val_idx)
    model.eval()
    with torch.no_grad():
        if temporal:
            pred, _ = model(xt[idx])
            baseline = torch.zeros_like(yt[idx])
            baseline_name = "persistence"
        else:
            pred = model(xt[idx])
            # Track windows are scaled relative to the latest history point.
            # The last two input positions therefore encode a constant-velocity
            # extrapolation; it is a much stronger baseline than zero motion.
            steps = torch.arange(
                1, yt.shape[1] + 1, dtype=xt.dtype, device=xt.device
            ).view(1, -1, 1)
            baseline = -xt[idx, -2, :2].unsqueeze(1) * steps
            baseline_name = "constant_velocity"
        mask = mt[idx]
        model_loss = float(_masked_huber(pred, yt[idx], mask).item())
        anchor_loss = float(_masked_huber(baseline, yt[idx], mask).item())
    enabled = bool(model_loss < anchor_loss)
    return {
        "enabled": enabled,
        "criterion": "held-out Huber point loss",
        "baseline": baseline_name,
        "model_loss": model_loss,
        "anchor_loss": anchor_loss,
        "reason": (
            f"model beats {baseline_name} on validation"
            if enabled
            else f"{baseline_name} beats model on validation"
        ),
    }


def train_task(
    task: str,
    history_dir: str | Path,
    output_path: str | Path,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    cfg = load_config(config_path) if config_path else Config()
    ds = load_dataset(history_dir, cfg)
    if task == "field":
        windows, meta = build_field_training_data(ds, cfg)
        if not windows:
            raise ValueError("no field training windows (need at least 10 history + 5 future bins per cell)")
        model, result = _train_temporal("field", windows, cfg, meta)
        kind = "field"
    elif task == "occupancy":
        windows, meta = build_occupancy_training_data(ds, cfg)
        if not windows:
            raise ValueError("no occupancy training windows (need at least 15 history + 5 future bins per source)")
        model, result = _train_temporal("occupancy", windows, cfg, meta)
        kind = "occupancy"
    elif task == "track":
        windows, meta = build_track_training_data(ds, cfg)
        if not windows:
            raise ValueError("no track training windows (need at least lookback + 3 points and future observations)")
        model, result = _train_track(windows, cfg, meta)
        kind = "track"
    else:
        raise ValueError(f"unsupported task: {task}")
    save_checkpoint(
        output_path,
        model,
        kind=kind,
        model_config=result["model_config"],
        metadata=result["metadata"],
    )
    return {
        "task": task,
        "output": str(Path(output_path).resolve()),
        "n_windows": result["metrics"]["n_windows"],
        "best_loss": result["metrics"]["best_loss"],
        "model_config": result["model_config"],
        "metadata": result["metadata"],
    }
