"""Evaluate the trained real-data checkpoints on the chronological hold-out split.

The reported field MAE is in the history's native unit.  The current real-data
history keeps receiver levels in ``dBμV`` and is explicitly uncalibrated, so this
is not an official dBV/m score.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ctp3.adapters import load_dataset
from ctp3.config import load_config
from ctp3.models import load_model
from ctp3 import training


def _split(windows, cfg):
    return training._split(
        len(windows),
        float(cfg.get("training.val_fraction", 0.2)),
        int(cfg.get("training.seed", 42)),
        origins=[w[3] for w in windows],
    )


def evaluate_temporal(windows, model, cfg, scale: float = 1.0) -> dict:
    x = np.stack([w[0] for w in windows]).astype(np.float32)
    y = np.stack([w[1] for w in windows]).astype(np.float32)
    mask = np.stack([w[2] for w in windows]).astype(np.float32)
    train_idx, val_idx = _split(windows, cfg)
    xt = torch.from_numpy(x.transpose(0, 2, 1))
    vidx = torch.as_tensor(val_idx)
    with torch.no_grad():
        pred, _ = model(xt[vidx])
    pred = pred.numpy() * scale
    truth = y[val_idx] * scale
    mask_v = mask[val_idx] > 0
    model_err = np.abs(pred - truth)[mask_v]
    base_err = np.abs(truth)[mask_v]
    return {
        "n_windows": len(windows),
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "model_mae": float(model_err.mean()),
        "persistence_mae": float(base_err.mean()),
        "model_rmse": float(np.sqrt(((pred - truth)[mask_v] ** 2).mean())),
        "persistence_rmse": float(np.sqrt((truth[mask_v] ** 2).mean())),
    }


def evaluate_track(windows, model, cfg, scale: float) -> dict:
    x = np.stack([w[0] for w in windows]).astype(np.float32)
    y = np.stack([w[1] for w in windows]).astype(np.float32)
    mask = np.stack([w[2] for w in windows]).astype(np.float32)
    train_idx, val_idx = _split(windows, cfg)
    vidx = torch.as_tensor(val_idx)
    with torch.no_grad():
        pred = model(torch.from_numpy(x[vidx])).numpy()
    truth = y[val_idx]
    mask_v = mask[val_idx] > 0
    steps = np.arange(1, y.shape[1] + 1, dtype=np.float32)[None, :, None]
    base = -x[val_idx, -2, :2][:, None, :] * steps
    model_dist = np.linalg.norm(pred - truth, axis=-1) * scale
    base_dist = np.linalg.norm(base - truth, axis=-1) * scale
    model_ade = float(model_dist[mask_v].mean())
    base_ade = float(base_dist[mask_v].mean())
    last = mask_v[:, -1]
    model_fde = float(model_dist[last, -1].mean()) if last.any() else None
    base_fde = float(base_dist[last, -1].mean()) if last.any() else None
    return {
        "n_windows": len(windows),
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "model_ade_m": model_ade,
        "constant_velocity_ade_m": base_ade,
        "model_fde_m": model_fde,
        "constant_velocity_fde_m": base_fde,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=Path("data/history_real"))
    parser.add_argument("--config", type=Path, default=Path("configs/real_pipeline.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/real_eval.json"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds = load_dataset(args.history, cfg)
    result = {}
    task_specs = [
        ("field", training.build_field_training_data, "models/field_real.pt", 1.0),
        ("occupancy", training.build_occupancy_training_data, "models/occupancy_real.pt", 1.0),
        ("track", training.build_track_training_data, "models/track_real.pt",
         float(cfg.get("track.scale_m", 100.0))),
    ]
    for task, builder, checkpoint_path, scale in task_specs:
        windows, meta = builder(ds, cfg)
        model, _ = load_model(checkpoint_path)
        if task == "track":
            metrics = evaluate_track(windows, model, cfg, scale)
        else:
            metrics = evaluate_temporal(windows, model, cfg, scale)
        result[task] = {"metadata": meta, "metrics": metrics}
        print(task, json.dumps(metrics, ensure_ascii=False))

    result["notes"] = [
        "Validation uses the chronological latest-origin hold-out split from training.",
        "Field MAE is in uncalibrated receiver dBμV, not official dBV/m.",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("wrote", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
