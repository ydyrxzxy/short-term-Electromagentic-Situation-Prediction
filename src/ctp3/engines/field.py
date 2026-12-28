"""Field (electric-field strength) short-horizon predictor.

L0/L1 fallback:
    anchor + bounded temporal trend, with a local RBF Gaussian process used
    for target cells without a direct history.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np

from ..config import Config
from ..features import gp_predict, linear_fit, robust_sigma, weighted_average
from ..schema import CanonicalDataset, TargetCell
from ..timeutil import to_iso


Z90 = 1.2815515655446004


@dataclass
class _CellSeries:
    cell_id: str
    east_m: float
    north_m: float
    times: list[float]
    values: list[float]


class FieldEngine:
    def __init__(self, dataset: CanonicalDataset, config: Config, model=None):
        self.ds = dataset
        self.config = config
        self.model = model

    def predict(self, origin: datetime, *, horizon_steps: int = 5) -> dict[str, Any]:
        cfg = self.config.section("field")
        step_s = int(cfg["step_s"])
        history = int(cfg["history_steps"])
        records = [r for r in self.ds.field if r.t_utc <= origin]
        warnings: list[str] = []
        unit = self.ds.field_unit
        status = self.ds.field_unit_status
        model = self.model
        if model is not None:
            model_horizon = int(getattr(model, "horizon_steps", 0))
            if model_horizon and int(horizon_steps) > model_horizon:
                warnings.append(
                    f"field model covers {model_horizon} steps but {int(horizon_steps)} were requested; "
                    "using deterministic fallback"
                )
                model = None
        if not records:
            return {
                "blocks": [],
                "origin_utc": to_iso(origin),
                "field_unit": unit,
                "unit_status": status,
                "method": "insufficient_field_history",
                "warnings": ["field history is empty"],
                "diagnostics": {"field_rows_used": 0},
            }

        cells = _build_series(records, origin, step_s, history)
        targets = _resolve_targets(self.ds, cells)
        if not targets:
            warnings.append("no target cells supplied or inferable from field history")
            return {
                "blocks": [],
                "origin_utc": to_iso(origin),
                "field_unit": unit,
                "unit_status": status,
                "method": "target_cells_unavailable",
                "warnings": warnings,
                "diagnostics": {"field_rows_used": len(records), "cells": len(cells)},
            }

        # A snapshot for spatial fallback: per-cell latest observation within
        # the requested history window.
        obs_ids = [cid for cid, s in cells.items() if s.values]
        obs_xy = np.asarray([[cells[cid].east_m, cells[cid].north_m] for cid in obs_ids], dtype=np.float64)
        obs_val = np.asarray([cells[cid].values[-1] for cid in obs_ids], dtype=np.float64)
        obs_t = np.asarray([cells[cid].times[-1] for cid in obs_ids], dtype=np.float64)

        # Spatial trend for cells with enough history.
        slope_ids: list[str] = []
        slopes: list[float] = []
        for cid in obs_ids:
            s = cells[cid]
            if len(s.times) >= 3:
                _, b, _ = linear_fit(s.times, s.values)
                slope_ids.append(cid)
                slopes.append(float(b))
        slope_xy = np.asarray([[cells[cid].east_m, cells[cid].north_m] for cid in slope_ids], dtype=np.float64) if slope_ids else np.empty((0, 2))
        slope_arr = np.asarray(slopes, dtype=np.float64)

        gp_len = float(cfg["gp_length_m"])
        gp_noise = float(cfg["gp_noise"])
        spatial_k = int(cfg["spatial_k"])
        blocks: list[dict[str, Any]] = []
        cell_anchor: dict[str, tuple[float, float, float, str, str]] = {}
        cell_neural: dict[str, tuple[float, np.ndarray, np.ndarray]] = {}

        short = {}
        runtime_fallbacks = []
        for target in targets:
            s = cells.get(target.cell_id)
            if cfg.get("short_window") and s and s.values:
                from .short_window import field_forecast
                short[target.cell_id] = field_forecast(s.values, horizon_steps)
                raw = short[target.cell_id]
                if cfg.get("validate_level"):
                    # For complete histories require predictive evidence before
                    # changing V1's grid forecast. Retain the existing missing-data
                    # correction path below for incomplete receiver histories.
                    if len(s.values)==10:
                        from .match import validated_level
                        short[target.cell_id] = validated_level(
                            s.values, s.times, raw, cfg.get("utility_model"), target.cell_id,
                            warnings, runtime_fallbacks,
                            end=-1 if self.ds.metadata.get("official_json") else 0)
                        continue
                if cfg.get("radio_model"):
                    from .radio import predict_radio
                    short[target.cell_id] = predict_radio(
                        "field", s.values, s.times, short[target.cell_id], cfg["radio_model"], warnings,
                        target=target.cell_id, failures=runtime_fallbacks)
                if cfg.get("selector"):
                    from .selection import adjust_series
                    short[target.cell_id] = adjust_series(
                        "field", s.values, short[target.cell_id], cfg["selector"])
                if cfg.get("minute_model"):
                    from .calibration import guarded
                    short[target.cell_id] = guarded("field",s.values,s.times,short[target.cell_id],
                                                    cfg["minute_model"],target.cell_id,warnings,runtime_fallbacks)
                if cfg.get("receiver_model") and target.cell_id not in runtime_fallbacks:
                    from .receiver import guarded_receiver
                    short[target.cell_id] = guarded_receiver(s.values,s.times,raw,short[target.cell_id],
                        cfg["receiver_model"],True,target.cell_id,warnings,runtime_fallbacks)
                if cfg.get("resolution_model") and target.cell_id not in runtime_fallbacks:
                    from .resolution import guarded as refine_radio
                    short[target.cell_id] = refine_radio(s.values,s.times,raw,short[target.cell_id],
                        cfg["resolution_model"],True,target.cell_id,warnings,runtime_fallbacks,
                        masked=cfg.get("masked_model"),end=-1 if self.ds.metadata.get("official_json") else 0)
                if cfg.get("utility_model") and target.cell_id not in runtime_fallbacks:
                    from .utility import guarded as vote
                    short[target.cell_id] = vote(s.values,s.times,raw,short[target.cell_id],
                        cfg["utility_model"],True,target.cell_id,warnings,runtime_fallbacks,
                        end=-1 if self.ds.metadata.get("official_json") else 0)
                continue
            if model is not None:
                neural = _neural_input(s, int(getattr(model, "history_steps", history)))
                if neural is not None:
                    x, anchor = neural
                    import torch
                    with torch.inference_mode():
                        mean, log_scale = model(
                            torch.from_numpy(x.T[None].astype(np.float32))
                        )
                    cell_neural[target.cell_id] = (
                        anchor,
                        mean[0].cpu().numpy(),
                        log_scale[0].cpu().numpy(),
                    )
                    continue
            if s is not None and len(s.times) >= 2:
                # Project the most recent reading to the forecast origin with
                # a clipped local slope.
                times = np.asarray(s.times, dtype=np.float64)
                vals = np.asarray(s.values, dtype=np.float64)
                anchor_t = float(times[-1])
                anchor = float(vals[-1])
                if len(vals) >= 2:
                    _, slope, fit_sigma = linear_fit(times, vals)
                    slope = float(np.clip(slope, -float(cfg["max_slope_db_per_min"]),
                                          float(cfg["max_slope_db_per_min"])))
                    sigma0 = max(float(cfg["min_sigma_db"]), float(fit_sigma))
                    basis = "fallback_anchor_trend"
                    quality = "ok" if len(vals) >= 4 else "low_history"
                else:
                    slope, sigma0 = 0.0, max(float(cfg["min_sigma_db"]), 1.0)
                    basis, quality = "fallback_last_value", "low_history"
                anchor = anchor + slope * (-anchor_t) if anchor_t < 0 else anchor
                cell_anchor[target.cell_id] = (anchor, slope, sigma0, basis, quality)
                continue

            # No direct-target history: spatial GP then bounded persistence.
            if obs_ids:
                q = np.asarray([[target.east_m, target.north_m]], dtype=np.float64)
                try:
                    means, stds = gp_predict(obs_xy, obs_val, q, length_scale=gp_len,
                                             noise=gp_noise, k=spatial_k)
                    anchor = float(means[0])
                    sigma0 = max(float(cfg["min_sigma_db"]) * 1.5, float(stds[0]) * 2.0)
                    slope = 0.0
                    slope_std = 0.0
                    if slope_ids:
                        sm, ss = gp_predict(slope_xy, slope_arr, q, length_scale=gp_len,
                                            noise=gp_noise, k=spatial_k)
                        slope = float(np.clip(sm[0], -float(cfg["max_slope_db_per_min"]),
                                              float(cfg["max_slope_db_per_min"])))
                        slope_std = float(ss[0]) * 2.0
                    sigma0 = max(sigma0, slope_std)
                    basis = "fallback_gp_anchor"
                    quality = "imputed"
                except (ValueError, np.linalg.LinAlgError) as exc:
                    warnings.append(f"GP failed for {target.cell_id}: {exc}")
                    # IDW fallback
                    d = np.linalg.norm(obs_xy - np.asarray([target.east_m, target.north_m])[None, :], axis=1)
                    w = 1.0 / np.maximum(d, 1.0)
                    anchor = weighted_average(obs_val, w)
                    slope = 0.0
                    sigma0 = max(float(cfg["min_sigma_db"]), 2.0)
                    basis, quality = "fallback_idw_anchor", "imputed"
            else:
                anchor, slope, sigma0 = 0.0, 0.0, 3.0
                basis, quality = "no_field_history", "insufficient"
                warnings.append(f"no field observation for target {target.cell_id}")
            cell_anchor[target.cell_id] = (anchor, slope, sigma0, basis, quality)

        if self.ds.metadata.get("official_json") and len(short) == 5:
            from .short_window import shared_field_forecast
            stamps = cells[next(iter(short))].times
            if all(cells[cid].times == stamps for cid in short) and np.all(np.diff(stamps) == 1):
                joint = shared_field_forecast([cells[cid].values for cid in short], horizon_steps)
                if joint is not None:
                    for cid, path in zip(short, joint):
                        short[cid] = path, short[cid][1], "shared_grid_change"

        for k in range(1, horizon_steps + 1):
            # Official grid values are snapshots at minute starts.
            offset = k - 1 if self.ds.metadata.get("official_json") and cfg.get("short_window") else k
            t = origin.timestamp() + offset * step_s
            cells_out: list[dict[str, Any]] = []
            for target in targets:
                if target.cell_id in short:
                    path, sigma, basis = short[target.cell_id]
                    p50 = float(np.clip(path[k - 1], *cfg["bounds"]))
                    quality = "ok"
                elif target.cell_id in cell_neural:
                    anchor, mean, log_scale = cell_neural[target.cell_id]
                    change = float(mean[k - 1])
                    change = float(np.clip(change, -float(cfg["max_change_db"]), float(cfg["max_change_db"])))
                    p50 = float(np.clip(anchor + change, *cfg["bounds"]))
                    sigma = max(float(cfg["min_sigma_db"]), float(np.exp(log_scale[k - 1])))
                    sigma *= math.sqrt(k)
                    basis, quality = "model_residual", "ok"
                else:
                    anchor, slope, sigma0, basis, quality = cell_anchor[target.cell_id]
                    # Anchor was projected to origin; future is origin + k.
                    change = slope * k
                    change = float(np.clip(change, -float(cfg["max_change_db"]), float(cfg["max_change_db"])))
                    p50 = float(np.clip(anchor + change, *cfg["bounds"]))
                    # Uncertainty grows with horizon.
                    sigma = math.sqrt(max(0.0, sigma0) ** 2 + (0.15 * k) ** 2)
                p10 = max(float(cfg["bounds"][0]), p50 - Z90 * sigma)
                p90 = min(float(cfg["bounds"][1]), p50 + Z90 * sigma)
                p10, p90 = min(p10, p50), max(p90, p50)
                cells_out.append({
                    "cell_id": target.cell_id,
                    "east_m": float(target.east_m),
                    "north_m": float(target.north_m),
                    "p10": round(float(p10), 6),
                    "p50": round(float(p50), 6),
                    "p90": round(float(p90), 6),
                    "basis": basis,
                    "quality": quality,
                })
            blocks.append({
                "t_minutes": k,
                "snapshot_utc": to_iso(datetime.fromtimestamp(t, tz=origin.tzinfo)),
                "unit": unit,
                "cells": cells_out,
            })

        used_bases = sorted({c["basis"] for b in blocks for c in b["cells"]})
        return {
            "blocks": blocks,
            "origin_utc": to_iso(origin),
            "field_unit": unit,
            "unit_status": status,
            "method": "+".join(used_bases) if used_bases else "insufficient_field_history",
            "warnings": warnings,
            "diagnostics": {
                "field_rows_used": len(records),
                "observed_cells": len(cells),
                "neural_targets": sorted(cell_neural),
                "runtime_fallbacks": runtime_fallbacks,
                "target_cells": [t.cell_id for t in targets],
                "targets": [{"cell_id": t.cell_id, "east_m": t.east_m, "north_m": t.north_m} for t in targets],
                "bases": used_bases,
            },
        }


def _build_series(records, origin: datetime, step_s: int, history: int) -> dict[str, _CellSeries]:
    buckets: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    coords: dict[str, tuple[float, float]] = {}
    for r in records:
        tmin = (r.t_utc - origin).total_seconds() / step_s
        idx = int(math.floor(tmin + 0.5))
        if idx < -history or idx > 0:
            continue
        buckets[r.cell_id][idx].append(float(r.value))
        coords[r.cell_id] = (float(r.east_m), float(r.north_m))
    out: dict[str, _CellSeries] = {}
    for cid, by_t in buckets.items():
        keys = sorted(by_t)
        out[cid] = _CellSeries(
            cell_id=cid, east_m=coords[cid][0], north_m=coords[cid][1],
            times=[float(k) for k in keys],
            values=[float(np.mean(by_t[k])) for k in keys],
        )
    return out


def _neural_input(series: _CellSeries | None, history: int) -> tuple[np.ndarray, float] | None:
    """Return model input anchored at the forecast origin, if it is available."""
    if series is None or history < 2:
        return None
    by_bin = {int(round(t)): v for t, v in zip(series.times, series.values)}
    if 0 not in by_bin:
        return None
    anchor = float(by_bin[0])
    x = np.zeros((history, 2), dtype=np.float32)
    valid = 0
    for i in range(history):
        value = by_bin.get(i - (history - 1))
        if value is not None:
            x[i, 0] = value - anchor
            x[i, 1] = 1.0
            valid += 1
    if valid < max(2, history // 2) or x[-1, 1] == 0:
        return None
    return x, anchor


def _resolve_targets(ds: CanonicalDataset, cells: dict[str, _CellSeries]) -> list[TargetCell]:
    if ds.target_cells:
        return list(ds.target_cells)
    if ds.grid_spec.target_cells:
        return list(ds.grid_spec.target_cells)
    if not cells:
        return []
    # Infer five well-supported cells.  This is a compatibility fallback; the
    # official caller should supply target cells explicitly.
    ordered = sorted(cells.values(), key=lambda s: (-len(s.values), s.cell_id))
    return [TargetCell(s.cell_id, s.east_m, s.north_m) for s in ordered[:5]]
