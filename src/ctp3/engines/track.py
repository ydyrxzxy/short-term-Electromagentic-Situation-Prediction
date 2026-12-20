"""Trajectory short-horizon predictor with a five-primitive IMM-style fallback."""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime
from typing import Any

import numpy as np
import torch

from ..config import Config
from ..features import linear_fit
from ..schema import CanonicalDataset
from ..timeutil import to_iso


class TrackEngine:
    def __init__(self, dataset: CanonicalDataset, config: Config, model=None, scale_m: float = 100.0):
        self.ds = dataset
        self.config = config
        self.model = model
        self.scale_m = float(scale_m)

    def predict(self, origin: datetime, *, horizon_steps: int = 5) -> dict[str, Any]:
        cfg = self.config.section("track")
        step_s = int(cfg["step_s"])
        horizon_s = int(horizon_steps) * 60
        lookback = float(cfg["lookback_s"])
        max_points = int(cfg["max_history_points"])
        warnings: list[str] = []
        model = self.model
        if model is not None:
            model_horizon_s = int(getattr(model, "horizon_steps", 0)) * step_s
            if model_horizon_s > 0 and horizon_s > model_horizon_s:
                warnings.append(
                    f"track model covers {model_horizon_s}s but {horizon_s}s were requested; "
                    "using deterministic fallback"
                )
                model = None
        records = [r for r in self.ds.tracks if r.t_utc <= origin and r.is_target]
        by_id: dict[str, list] = defaultdict(list)
        for r in records:
            by_id[r.trajectory_id].append(r)
        if not by_id:
            return {
                "tracks": [],
                "origin_utc": to_iso(origin),
                "method": "insufficient_track_history",
                "warnings": ["track history is empty"],
                "diagnostics": {"track_rows_used": 0, "track_count": 0},
            }

        output: list[dict[str, Any]] = []
        for tid in sorted(by_id):
            pts = sorted(by_id[tid], key=lambda r: r.t_utc)
            recent = [r for r in pts if (origin - r.t_utc).total_seconds() <= lookback * 2.0]
            if len(recent) >= 2:
                pts = recent
            pts = pts[-max_points:]
            if model is not None:
                neural = _predict_model(
                    tid,
                    pts,
                    origin,
                    model,
                    step_s,
                    self.scale_m,
                    horizon_points=max(1, int(math.ceil(horizon_s / step_s))),
                )
                if neural is not None:
                    output.append(neural)
                    continue
            track = _predict_one(
                tid, pts, origin, step_s, horizon_s,
                max_speed=float(cfg["max_speed_mps"]),
                max_turn=float(cfg["max_turn_rate_radps"]),
                max_accel=float(cfg["max_accel_mps2"]),
                turn_prior=float(cfg["turn_rate_prior_radps"]),
                damping_tau=float(cfg["damping_tau_s"]),
                lookback=lookback,
            )
            if track is not None:
                output.append(track)
            else:
                warnings.append(f"trajectory {tid} has no usable position")

        return {
            "tracks": output,
            "origin_utc": to_iso(origin),
            "method": "model_gru_trajectory+fallback_imm_five_primitives" if model is not None else "fallback_imm_five_primitives",
            "warnings": warnings,
            "diagnostics": {
                "track_rows_used": len(records),
                "track_count": len(output),
                "trajectory_ids": [t["trajectory_id"] for t in output],
                "model_tracks": sum(1 for t in output if str(t.get("basis", "")).startswith("model_")),
            },
        }


def _predict_model(
    tid: str,
    pts,
    origin: datetime,
    model,
    step_s: int,
    scale_m: float,
    horizon_points: int | None = None,
) -> dict[str, Any] | None:
    if not pts:
        return None
    last = pts[-1]
    # The model is anchored at the forecast origin.  For tracks whose last
    # observation is not at the origin, use the well-tested fallback rather
    # than silently extrapolating a stale state.
    if abs((origin - last.t_utc).total_seconds()) > 1e-6:
        return None
    lookback = int(getattr(model, "lookback", 0))
    horizon = int(getattr(model, "horizon_steps", 0))
    if lookback < 2 or horizon < 1:
        return None
    if horizon_points is not None:
        horizon = min(horizon, max(1, int(horizon_points)))
    ts = np.asarray([p.t_utc.timestamp() for p in pts], dtype=np.float64)
    xs = np.asarray([p.east_m for p in pts], dtype=np.float64)
    ys = np.asarray([p.north_m for p in pts], dtype=np.float64)
    if ts.size < 2:
        return None
    order = np.argsort(ts)
    ts, xs, ys = ts[order], xs[order], ys[order]
    hist_times = np.asarray(
        [origin.timestamp() + (i - (lookback - 1)) * step_s for i in range(lookback)],
        dtype=np.float64,
    )
    hist_mask = (hist_times >= ts[0] - 1e-6) & (hist_times <= ts[-1] + 1e-6)
    if not hist_mask[-1] or hist_mask.sum() < max(2, lookback // 2):
        return None
    hx = np.interp(hist_times, ts, xs)
    hy = np.interp(hist_times, ts, ys)
    anchor_x, anchor_y = float(hx[-1]), float(hy[-1])
    x = np.zeros((lookback, 3), dtype=np.float32)
    x[:, 0] = (hx - anchor_x) / scale_m
    x[:, 1] = (hy - anchor_y) / scale_m
    x[:, 2] = hist_mask.astype(np.float32)
    with torch.inference_mode():
        pred = model(torch.from_numpy(x[None])).cpu().numpy()[0]
    pred = pred[:horizon]
    pos = np.stack((anchor_x + pred[:, 0] * scale_m, anchor_y + pred[:, 1] * scale_m), axis=-1)
    times = [origin.timestamp() + (i + 1) * step_s for i in range(horizon)]
    quality = min(1.0, len(pts) / 8.0)
    pos_sigma = float(np.mean([p.sigma_xy_m for p in pts if p.sigma_xy_m is not None])) if any(
        p.sigma_xy_m is not None for p in pts) else 30.0
    confidence_value = float(np.clip(0.7 * quality + 0.3 / (1.0 + max(pos_sigma, 0.0) / 50.0), 0.0, 1.0))
    points = [
        {
            "t_utc": to_iso(datetime.fromtimestamp(t, tz=origin.tzinfo)),
            "east_m": round(float(p[0]), 6),
            "north_m": round(float(p[1]), 6),
            "conf": _confidence_label(confidence_value),
        }
        for t, p in zip(times, pos)
    ]
    return {
        "trajectory_id": tid,
        "source_id": last.source_id or tid,
        "basis": "model_gru_trajectory",
        "confidence": _confidence_label(confidence_value),
        "confidence_numeric": round(confidence_value, 4),
        "velocity_mps": round(float(
            math.hypot(
                (xs[-1] - xs[0]) / max(ts[-1] - ts[0], 1e-9),
                (ys[-1] - ys[0]) / max(ts[-1] - ts[0], 1e-9),
            )
        ), 4),
        "points": points,
        "quality": "ok" if len(pts) >= 4 else "low_history",
    }


def _predict_one(
    tid: str,
    pts,
    origin: datetime,
    step_s: int,
    horizon_s: int,
    *,
    max_speed: float,
    max_turn: float,
    max_accel: float,
    turn_prior: float,
    damping_tau: float,
    lookback: float,
) -> dict[str, Any] | None:
    if not pts:
        return None
    last = pts[-1]
    x0, y0 = float(last.east_m), float(last.north_m)
    n = len(pts)
    if n >= 2:
        times = np.asarray([(r.t_utc - origin).total_seconds() for r in pts], dtype=np.float64)
        xs = np.asarray([r.east_m for r in pts], dtype=np.float64)
        ys = np.asarray([r.north_m for r in pts], dtype=np.float64)
        _, vx, sx = linear_fit(times, xs)
        _, vy, sy = linear_fit(times, ys)
        # A bad timestamp gap makes the least-squares slope unusable.
        span = float(times[-1] - times[0])
        if span <= 0:
            vx = vy = 0.0
        vx = float(np.clip(vx, -max_speed, max_speed))
        vy = float(np.clip(vy, -max_speed, max_speed))
        speed = math.hypot(vx, vy)
        if speed > max_speed:
            vx, vy = vx * max_speed / speed, vy * max_speed / speed
            speed = max_speed
        heading = math.atan2(vy, vx)
        # Fit a turn from the last three positions.
        turn = 0.0
        if n >= 3:
            old = pts[-3]
            mid = pts[-2]
            h1 = math.atan2(mid.north_m - old.north_m, mid.east_m - old.east_m)
            h2 = math.atan2(last.north_m - mid.north_m, last.east_m - mid.east_m)
            dt1 = max((mid.t_utc - old.t_utc).total_seconds(), 1e-9)
            dt2 = max((last.t_utc - mid.t_utc).total_seconds(), 1e-9)
            dh = math.atan2(math.sin(h2 - h1), math.cos(h2 - h1))
            turn = dh / max(0.5 * (dt1 + dt2), 1e-9)
            turn = float(np.clip(turn, -max_turn, max_turn))
        pos_sigma = float(np.mean([r.sigma_xy_m for r in pts if r.sigma_xy_m is not None])) if any(
            r.sigma_xy_m is not None for r in pts) else 30.0
        quality_obs = min(1.0, n / 8.0)
        age = max(0.0, (origin - last.t_utc).total_seconds())
        quality_age = math.exp(-0.5 * age / max(lookback, 1.0))
        quality_sigma = 1.0 / (1.0 + max(pos_sigma, 0.0) / 50.0)
        confidence = float(np.clip(0.5 * quality_obs + 0.3 * quality_age + 0.2 * quality_sigma, 0.0, 1.0))
    else:
        times = np.asarray([(r.t_utc - origin).total_seconds() for r in pts], dtype=np.float64)
        vx, vy, speed, heading, turn = 0.0, 0.0, 0.0, 0.0, 0.0
        quality_obs, quality_age, quality_sigma = 0.1, 1.0, 0.5
        confidence = 0.2
        pos_sigma = float(last.sigma_xy_m or 100.0)

    # A constant-acceleration primitive is enabled only when a quadratic fit
    # explains the recent positions materially better than a straight line.
    # This captures slowly accelerating / decelerating tracks without making
    # every trajectory extrapolate its last curvature for five minutes.
    accel_x = accel_y = 0.0
    accel_weight = 0.0
    if n >= 6:
        try:
            t_mean = float(times.mean())
            tt = times - t_mean
            coef_x = np.polyfit(tt, xs, 2)
            coef_y = np.polyfit(tt, ys, 2)
            ax = float(2.0 * coef_x[0])
            ay = float(2.0 * coef_y[0])
            # Velocity at the forecast origin, derived from the quadratic fit.
            vx_quad = float(coef_x[1] - 2.0 * coef_x[0] * t_mean)
            vy_quad = float(coef_y[1] - 2.0 * coef_y[0] * t_mean)
            lin_x = np.polyval(np.polyfit(tt, xs, 1), tt)
            lin_y = np.polyval(np.polyfit(tt, ys, 1), tt)
            quad_x = np.polyval(coef_x, tt)
            quad_y = np.polyval(coef_y, tt)
            rms_lin = float(np.sqrt(np.mean((xs - lin_x) ** 2 + (ys - lin_y) ** 2)))
            rms_quad = float(np.sqrt(np.mean((xs - quad_x) ** 2 + (ys - quad_y) ** 2)))
            accel_mag = math.hypot(ax, ay)
            normal_accel = abs(ax * vy - ay * vx) / max(speed, 1e-9)
            if (
                rms_lin > 1e-3
                and rms_quad < 0.6 * rms_lin
                and 1e-4 < accel_mag <= max_accel
                and (
                    speed < 1e-3
                    or normal_accel <= 0.4 * accel_mag
                    or abs(turn) <= max(1e-4, turn_prior * 0.25)
                )
            ):
                qspeed = math.hypot(vx_quad, vy_quad)
                if qspeed > max_speed:
                    vx_quad *= max_speed / qspeed
                    vy_quad *= max_speed / qspeed
                vx, vy = vx_quad, vy_quad
                speed = math.hypot(vx, vy)
                heading = math.atan2(vy, vx)
                accel_x, accel_y = ax, ay
                accel_weight = min(
                    0.90, 0.25 + 0.65 * (1.0 - rms_quad / max(rms_lin, 1e-9))
                )
        except (np.linalg.LinAlgError, ValueError):
            accel_weight = 0.0

    # Project the estimate from the last observation to the forecast origin.
    age = max(0.0, (origin - last.t_utc).total_seconds())
    px = x0 + vx * age
    py = y0 + vy * age

    # Five motion primitives.  The low-speed fallback gives hold/damped
    # priority; turn primitives receive weight only when there is evidence of
    # a turn in the recent track.
    if n < 2:
        primitives = {"hold": 1.0}
    else:
        hold = 0.25 * math.exp(-(speed / 3.0) ** 2)
        damped = 0.25
        straight = 0.35 + 0.25 * min(speed / 20.0, 1.0)
        turn_strength = min(1.0, abs(turn) / max(turn_prior, 1e-6))
        left = 0.10 * turn_strength + 0.05
        right = 0.10 * turn_strength + 0.05
        total = hold + damped + straight + left + right
        primitives = {
            "hold": hold / total,
            "damped": damped / total,
            "straight": straight / total,
            "left": left / total,
            "right": right / total,
        }
        if accel_weight > 0.0:
            primitives = {name: weight * (1.0 - accel_weight) for name, weight in primitives.items()}
            primitives["accel"] = accel_weight

    n_steps = max(1, int(math.ceil(horizon_s / step_s)))
    times_out = [origin.timestamp() + (i + 1) * step_s for i in range(n_steps)]
    conf_label = _confidence_label(confidence)
    positions: list[tuple[float, float]] = []
    # Precompute each primitive once.
    primitive_positions: dict[str, list[tuple[float, float]]] = {}
    for name in primitives:
        primitive_positions[name] = _simulate_primitive(
            name, px, py, vx, vy, heading, turn, step_s, n_steps,
            max_speed=max_speed, max_accel=max_accel, max_turn=max_turn, turn_prior=turn_prior,
            damping_tau=damping_tau, ax=accel_x, ay=accel_y,
        )
    for i in range(n_steps):
        xx = sum(primitives[name] * primitive_positions[name][i][0] for name in primitives)
        yy = sum(primitives[name] * primitive_positions[name][i][1] for name in primitives)
        positions.append((xx, yy))
    points = [
        {
            "t_utc": to_iso(datetime.fromtimestamp(t, tz=origin.tzinfo)),
            "east_m": round(float(x), 6),
            "north_m": round(float(y), 6),
            "conf": conf_label,
        }
        for t, (x, y) in zip(times_out, positions)
    ]
    source_id = last.source_id or tid
    basis = "fallback_imm_five_primitives" if n >= 2 else "fallback_hold_single_point"
    if n >= 2 and speed < 1e-6:
        basis = "fallback_hold_zero_speed"
    return {
        "trajectory_id": tid,
        "source_id": source_id,
        "basis": basis,
        "confidence": conf_label,
        "confidence_numeric": round(confidence, 4),
        "velocity_mps": round(float(speed), 4),
        "acceleration_mps2": [round(float(accel_x), 6), round(float(accel_y), 6)],
        "points": points,
        "quality": "ok" if n >= 4 else "low_history",
    }


def _simulate_primitive(
    name: str, px: float, py: float, vx: float, vy: float, heading: float, turn: float,
    step_s: int, n_steps: int, *, max_speed: float, max_turn: float,
    turn_prior: float, damping_tau: float, ax: float = 0.0, ay: float = 0.0,
    max_accel: float = 3.0,
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    speed = math.hypot(vx, vy)
    if name == "hold":
        return [(px, py) for _ in range(n_steps)]
    if name == "damped":
        for i in range(n_steps):
            t = (i + 1) * step_s
            factor = 1.0 - math.exp(-t / max(damping_tau, 1e-6))
            # Integral of v0*exp(-t/tau) from 0 to T.
            distance = max(0.0, speed * max(damping_tau, 0.0) * (1.0 - math.exp(-t / max(damping_tau, 1e-6))))
            out.append((px + math.cos(heading) * distance, py + math.sin(heading) * distance))
        return out
    if name == "accel":
        accel_mag = math.hypot(ax, ay)
        if accel_mag > max_accel:
            ax, ay = ax * max_accel / accel_mag, ay * max_accel / accel_mag
        t_end = max(1, n_steps) * step_s
        end_speed = math.hypot(vx + ax * t_end, vy + ay * t_end)
        if end_speed > max_speed and accel_mag > 1e-12:
            room = max(0.0, max_speed - math.hypot(vx, vy))
            limit = room / max(t_end, 1e-9)
            scale = min(1.0, limit / max(accel_mag, 1e-12))
            ax, ay = ax * scale, ay * scale
        out = []
        for i in range(n_steps):
            t = (i + 1) * step_s
            out.append((px + vx * t + 0.5 * ax * t * t, py + vy * t + 0.5 * ay * t * t))
        return out
    omega = 0.0
    if name == "left":
        omega = max(turn_prior, abs(turn))
    elif name == "right":
        omega = -max(turn_prior, abs(turn))
    omega = float(np.clip(omega, -max_turn, max_turn))
    v = min(speed, max_speed)
    # Straight uses the current heading; a turn primitive rotates the heading.
    h = heading
    x, y = px, py
    for i in range(n_steps):
        if name in ("left", "right"):
            h += omega * step_s
        x += v * step_s * math.cos(h)
        y += v * step_s * math.sin(h)
        out.append((x, y))
    return out


def _confidence_label(value: float) -> str:
    if value >= 0.85:
        return "A"
    if value >= 0.7:
        return "B"
    if value >= 0.5:
        return "C"
    return "D"
