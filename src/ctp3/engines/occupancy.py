"""Source-level spectrum-occupancy fallback predictor."""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime
from typing import Any

import numpy as np

from ..config import Config
from ..features import clip_percent, linear_fit, robust_sigma
from ..schema import CanonicalDataset
from ..timeutil import to_iso


Z90 = 1.2815515655446004


def snapshot_prior(snapshots):
    """Background occupancy estimated from simultaneous source summaries."""
    if len(snapshots) < 5:
        return None
    ordered = np.sort(snapshots)
    gaps = np.diff(ordered)
    split = int(np.argmax(gaps)) + 1
    if (min(split, len(ordered)-split) >= len(ordered)/3
            and gaps.max() > max(5., 2*np.median(gaps))):
        return float(np.median(ordered[:split]))
    return float(np.mean(ordered[1:-1]))


class OccupancyEngine:
    def __init__(self, dataset: CanonicalDataset, config: Config, model=None):
        self.ds = dataset
        self.config = config
        self.model = model

    def predict(self, origin: datetime, *, horizon_steps: int = 5) -> dict[str, Any]:
        cfg = self.config.section("occupancy")
        step_s = int(cfg["step_s"])
        history = int(cfg["history_steps"])
        records = [r for r in self.ds.occupancy if r.t_utc <= origin]
        warnings: list[str] = []
        model = self.model
        if model is not None:
            model_horizon = int(getattr(model, "horizon_steps", 0))
            if model_horizon and int(horizon_steps) > model_horizon:
                warnings.append(
                    f"occupancy model covers {model_horizon} steps but {int(horizon_steps)} were requested; "
                    "using deterministic fallback"
                )
                model = None
        if not records:
            return {
                "blocks": [],
                "origin_utc": to_iso(origin),
                "method": "insufficient_occupancy_history",
                "warnings": ["occupancy history is empty"],
                "diagnostics": {"occupancy_rows_used": 0},
            }
        series = _source_series(records, origin, step_s, history, str(cfg["aggregation"]))
        if not series:
            return {
                "blocks": [],
                "origin_utc": to_iso(origin),
                "method": "insufficient_occupancy_history",
                "warnings": ["no valid occupancy source series"],
                "diagnostics": {"occupancy_rows_used": len(records)},
            }

        forecast: dict[str, tuple[float, float, float, str, str]] = {}
        neural: dict[str, tuple[float, np.ndarray, np.ndarray]] = {}
        short = {}
        runtime_fallbacks = []
        snapshots = [v[0][1] for v in series.values() if len(v) == 1]
        prior = None if cfg.get("independent_snapshots") else snapshot_prior(snapshots)
        for source, points in series.items():
            tvals = np.asarray([p[0] for p in points], dtype=np.float64)
            vals = np.asarray([p[1] for p in points], dtype=np.float64)
            if cfg.get("short_window"):
                from .short_window import duty_forecast
                short[source] = duty_forecast(vals, horizon_steps, prior, times=tvals)
                raw = short[source]
                if cfg.get("radio_model"):
                    from .radio import predict_radio
                    short[source] = predict_radio(
                        "occupancy", vals, tvals, short[source], cfg["radio_model"], warnings,
                        target=source, failures=runtime_fallbacks)
                if cfg.get("selector"):
                    from .selection import adjust_series
                    short[source] = adjust_series("occupancy", vals, short[source], cfg["selector"])
                if cfg.get("minute_model"):
                    from .calibration import guarded
                    short[source] = guarded("occupancy",vals,tvals,short[source],cfg["minute_model"],
                                            source,warnings,runtime_fallbacks)
                if cfg.get("receiver_model") and source not in runtime_fallbacks:
                    from .receiver import guarded_receiver
                    short[source] = guarded_receiver(vals,tvals,raw,short[source],cfg["receiver_model"],
                                                     False,source,warnings,runtime_fallbacks)
                if cfg.get("resolution_model") and source not in runtime_fallbacks:
                    from .resolution import guarded as refine_radio
                    short[source] = refine_radio(vals,tvals,raw,short[source],cfg["resolution_model"],
                                                False,source,warnings,runtime_fallbacks,
                                                masked=cfg.get("masked_model"))
                if cfg.get("utility_model") and source not in runtime_fallbacks:
                    from .utility import guarded as vote
                    short[source] = vote(vals,tvals,raw,short[source],cfg["utility_model"],
                                         False,source,warnings,runtime_fallbacks)
                continue
            if model is not None:
                x = _neural_input(points, int(getattr(model, "history_steps", history)))
                if x is not None:
                    import torch
                    with torch.inference_mode():
                        mean, log_scale = model(
                            torch.from_numpy(x.T[None].astype(np.float32))
                        )
                    neural[source] = (
                        float(vals[-1]),
                        mean[0].cpu().numpy(),
                        log_scale[0].cpu().numpy(),
                    )
                    continue
            last = float(vals[-1])
            n = len(vals)
            # EWMA has more influence when the series is noisy; last value
            # dominates otherwise.
            alpha = float(cfg["ewma_alpha"])
            ewma = float(vals[0])
            for v in vals[1:]:
                ewma = alpha * float(v) + (1.0 - alpha) * ewma
            base = last if n == 1 else 0.65 * last + 0.35 * ewma
            slope = 0.0
            sigma = 2.0
            if n >= 3:
                _, slope, fit_sigma = linear_fit(tvals, vals)
                slope = float(np.clip(slope, -8.0, 8.0))
                if last < float(cfg["active_threshold"]):
                    # A quiet source should not be pushed into a high ramp by
                    # a noisy linear fit; use only a damped continuation.
                    slope = float(np.clip(slope, -2.0, 2.0))
                sigma = max(0.5, float(fit_sigma), robust_sigma(vals[-8:]))
            elif n == 2:
                slope = float(np.clip((vals[1] - vals[0]) / max(tvals[1] - tvals[0], 1e-9), -8.0, 8.0))
                sigma = max(0.5, abs(vals[1] - vals[0]) * 0.5)
            base = clip_percent(base)
            forecast[source] = (base, slope, sigma, "fallback_ewma_trend", "ok" if n >= 4 else "low_history")

        blocks: list[dict[str, Any]] = []
        for k in range(1, horizon_steps + 1):
            t = origin.timestamp() + k * step_s
            sources: list[dict[str, Any]] = []
            # Damped cumulative trend: the first minute is the full slope,
            # later minutes decay.
            cumulative = sum(0.7 ** j for j in range(1, k + 1))
            for source in sorted(set(forecast) | set(neural) | set(short)):
                if source in short:
                    path, sigma, basis = short[source]
                    pct = float(path[k - 1])
                    quality = "aggregate" if len(series[source]) == 1 else "ok"
                elif source in neural:
                    anchor, mean, log_scale = neural[source]
                    pct = clip_percent(anchor + float(mean[k - 1]))
                    sigma = max(0.5, float(np.exp(log_scale[k - 1]))) * math.sqrt(k)
                    basis, quality = "model_residual", "ok"
                else:
                    base, slope, sigma0, basis, quality = forecast[source]
                    pct = clip_percent(base + slope * cumulative)
                    sigma = math.sqrt(max(0.0, sigma0) ** 2 + (0.25 * k) ** 2)
                p10 = max(0.0, pct - Z90 * sigma)
                p90 = min(100.0, pct + Z90 * sigma)
                p10, p90 = min(p10, pct), max(p90, pct)
                sources.append({
                    "source": source,
                    "pct": round(float(pct), 6),
                    "p10": round(float(p10), 6),
                    "p90": round(float(p90), 6),
                    "basis": basis,
                    "quality": quality,
                })
            blocks.append({
                "t_minutes": k,
                "t_utc": to_iso(datetime.fromtimestamp(t, tz=origin.tzinfo)),
                "sources": sources,
            })

        return {
            "blocks": blocks,
            "origin_utc": to_iso(origin),
            "method": ("+".join(sorted({s[2] for s in short.values()})) if short else
                       "model_residual+fallback_source_ewma_trend" if neural else "fallback_source_ewma_trend"),
            "warnings": warnings,
            "diagnostics": {
                "occupancy_rows_used": len(records),
                "sources": sorted(series),
                "source_count": len(series),
                "aggregation": str(cfg["aggregation"]),
                "neural_sources": sorted(neural),
                "runtime_fallbacks": runtime_fallbacks,
            },
        }


def _source_series(
    records, origin: datetime, step_s: int, history: int, aggregation: str
) -> dict[str, list[tuple[float, float]]]:
    # source -> channel -> relative bin -> [(pct, bandwidth), ...]
    raw: dict[str, dict[str, dict[int, list[tuple[float, float]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for r in records:
        tmin = (r.t_utc - origin).total_seconds() / step_s
        idx = int(math.floor(tmin + 0.5))
        if idx < -history or idx > 0:
            continue
        raw[r.source_id][r.channel_id][idx].append((float(r.occupancy_pct), float(r.bandwidth_hz)))
    out: dict[str, list[tuple[float, float]]] = {}
    for source, channels in raw.items():
        bins = sorted({idx for per_channel in channels.values() for idx in per_channel})
        points: list[tuple[float, float]] = []
        for idx in bins:
            channel_values: list[float] = []
            weights: list[float] = []
            for per_channel in channels.values():
                entries = per_channel.get(idx)
                if not entries:
                    continue
                channel_values.append(float(np.mean([e[0] for e in entries])))
                weights.append(float(np.mean([max(e[1], 1.0) for e in entries])))
            if not channel_values:
                continue
            if aggregation == "mean":
                value = float(np.mean(channel_values))
            elif aggregation == "bandwidth_weighted":
                value = float(np.average(channel_values, weights=weights))
            else:
                value = float(max(channel_values))
            points.append((float(idx), clip_percent(value)))
        if points:
            out[source] = points
    return out


def _neural_input(points: list[tuple[float, float]], history: int) -> np.ndarray | None:
    if history < 2:
        return None
    by_bin = {int(round(t)): v for t, v in points}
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
    return x
