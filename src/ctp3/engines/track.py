"""Trajectory short-horizon predictor with a five-primitive IMM-style fallback."""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any

import numpy as np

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

    def predict(self, origin: datetime, *, horizon_steps: int = 5, candidate_log=None,
                refinement_log=None, near_log=None, recovery_log=None, correction_log=None,
                departure_log=None, ambiguity_log=None) -> dict[str, Any]:
        cfg = self.config.section("track")
        step_s = int(cfg["step_s"])
        horizon_s = int(horizon_steps) * 60
        lookback = float(cfg["lookback_s"])
        max_points = int(cfg["max_history_points"])
        max_age = float(cfg.get("max_age_s", 300.0))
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
        stale_ids: list[str] = []
        rejected_ends: list[str] = []
        delayed: dict[str, float] = {}
        runtime_fallbacks: list[str] = []
        ar_enabled = bool(cfg.get("ar_enabled", True))
        ar_order = int(cfg.get("ar_order", 10))
        ar_orders = cfg.get("ar_orders", []) or [ar_order]
        ar_orders = list(dict.fromkeys(int(order) for order in ar_orders))
        ar_top_k = int(cfg.get("ar_ensemble_top_k", 3))
        ar_max_history = int(cfg.get("ar_max_history_points", 120))
        ar_min_history = int(cfg.get("ar_min_history", 36))
        ar_validation_steps = int(cfg.get("ar_validation_steps", 24))
        ar_max_root = float(cfg.get("ar_max_root", 1.02))
        ar_ridge = float(cfg.get("ar_ridge", 0.0001))
        ar_min_coverage = float(cfg.get("ar_min_coverage", 0.8))
        n_steps = max(1, int(math.ceil(horizon_s / step_s)))
        if cfg.get("short_window"):
            from .short_window import shared_dwell
            max_speed = float(cfg["max_speed_mps"])
            active = []
            unfiltered = {}
            for tid, rows in by_id.items():
                pts = sorted((r for r in rows if (origin - r.t_utc).total_seconds() <= 600),
                             key=lambda r: r.t_utc)
                if cfg.get("validate_motion"):
                    unfiltered[tid] = pts
                by_id[tid] = _resolve_fixes(pts, max_speed)
            # Compare simultaneous changes before filtering individual spikes.
            handoffs = _confirmed_site_changes(by_id, max_speed)
            for tid, rows in by_id.items():
                pts = _remove_isolated_spikes(rows, max_speed)
                if (cfg.get("adaptive") and tid not in handoffs
                        and _terminal_jump(pts, max_speed)):
                    rejected_ends.append(tid)
                    pts = pts[:-1]
                    if tid in unfiltered:
                        unfiltered[tid] = [p for p in unfiltered[tid] if p.t_utc <= pts[-1].t_utc]
                by_id[tid] = pts
                if pts and (origin - pts[-1].t_utc).total_seconds() <= max_age:
                    active.append([(r.east_m, r.north_m) for r in pts])
            hub = shared_dwell(active)
        for tid in sorted(by_id):
            history_pts = sorted(by_id[tid], key=lambda r: r.t_utc)
            pts = list(history_pts)
            if not pts or (origin - pts[-1].t_utc).total_seconds() > max_age:
                stale_ids.append(tid)
                continue
            if cfg.get("short_window"):
                age = (origin - pts[-1].t_utc).total_seconds()
                if cfg.get("adaptive") and age > 10:
                    delayed[tid] = age
                output.append(_short_track(
                    tid, pts, origin, step_s, horizon_s, max_speed, hub,
                    changed_at=handoffs.get(tid), selector=cfg.get("selector"),
                    candidate_log=candidate_log, adaptive=cfg.get("adaptive", False),
                    gain_model=cfg.get("gain_model"), warnings=warnings,
                    unfiltered=unfiltered.get(tid), runtime_fallbacks=runtime_fallbacks,
                    max_accel=float(cfg["max_accel_mps2"]),
                    refinement=cfg.get("refinement_model"), refinement_log=refinement_log,
                    near_model=cfg.get("near_model"), near_log=near_log,
                    recovery=cfg.get("recovery_model"), recovery_log=recovery_log,
                    correction=cfg.get("correction_model"), correction_log=correction_log,
                    departure=cfg.get("departure_model"), departure_log=departure_log,
                    ambiguity=cfg.get("ambiguity_model"), ambiguity_log=ambiguity_log,
                    drift=cfg.get("drift_model")))
                continue
            if ar_enabled:
                ar_candidates = []
                for order in ar_orders:
                    ar_track = _predict_ar(
                        tid,
                        history_pts,
                        origin,
                        step_s,
                        n_steps,
                        order=order,
                        max_history=ar_max_history,
                        min_history=ar_min_history,
                        validation_steps=ar_validation_steps,
                        max_root=ar_max_root,
                        ridge=ar_ridge,
                        min_coverage=ar_min_coverage,
                        max_speed=float(cfg["max_speed_mps"]),
                    )
                    if ar_track is not None:
                        ar_candidates.append(ar_track)
                if ar_candidates:
                    output.append(
                        _merge_ar_candidates(
                            ar_candidates, top_k=ar_top_k, step_s=step_s
                        )
                    )
                    continue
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
                    horizon_points=n_steps,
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

        method_parts = []
        if cfg.get("short_window"):
            ar_enabled = False
            method_parts = sorted({t["basis"] for t in output})
        if ar_enabled:
            method_parts.append("adaptive_ar")
        if model is not None:
            method_parts.append("model_gru_trajectory")
        if not cfg.get("short_window"):
            method_parts.append("fallback_imm_five_primitives")
        return {
            "tracks": output,
            "origin_utc": to_iso(origin),
            "method": "+".join(method_parts),
            "warnings": warnings,
            "diagnostics": {
                "track_rows_used": len(records),
                "track_count": len(output),
                "trajectory_ids": [t["trajectory_id"] for t in output],
                "ar_tracks": sum(1 for t in output if str(t.get("basis", "")).startswith("adaptive_ar")),
                "ar_order": ar_order,
                "ar_enabled": ar_enabled,
                "model_tracks": sum(1 for t in output if str(t.get("basis", "")).startswith("model_")),
                "fallback_tracks": sum(
                    1 for t in output if str(t.get("basis", "")).startswith("fallback_")
                ),
                "stale_track_count": len(stale_ids),
                "stale_track_ids": stale_ids,
                "rejected_terminal_ids": sorted(rejected_ends),
                "delayed_observations_s": delayed,
                "runtime_fallbacks": runtime_fallbacks,
            },
        }


def _terminal_jump(points, max_speed):
    """A lone unreachable last fix after a coherent, densely sampled tail."""
    if len(points) < 6:
        return False
    before, last = points[-2:]
    dt = (last.t_utc - before.t_utc).total_seconds()
    jump = math.hypot(last.east_m-before.east_m, last.north_m-before.north_m)
    # Allow timing jitter, normal GNSS error, outages and sustained site changes.
    if not 0 < dt <= 10 or jump <= max(100., 1.5 * dt * max_speed):
        return False
    for a, b in zip(points[-6:-2], points[-5:-1]):
        gap = (b.t_utc - a.t_utc).total_seconds()
        if not 0 < gap <= 10 or math.hypot(b.east_m-a.east_m, b.north_m-a.north_m) > max_speed*gap:
            return False
    return True


def _remove_isolated_spikes(points, max_speed):
    """Reject isolated jumps with a physically consistent bridge on both sides."""
    if len(points) < 3:
        return points
    positions = np.array([(p.east_m, p.north_m) for p in points])
    dt = np.array([(b.t_utc-a.t_utc).total_seconds() for a,b in zip(points, points[1:])])
    jump = np.linalg.norm(np.diff(positions, axis=0), axis=1) > max_speed*dt
    # Frequent switching is handled by the full-rate residence estimator.
    if not jump.any() or jump.sum() > max(2, .05 * len(jump)):
        return points
    bridge = np.linalg.norm(positions[2:] - positions[:-2], axis=1)
    isolated = jump[1:] & jump[:-1] & (bridge <= max_speed * (dt[1:] + dt[:-1]))
    keep = np.r_[True, ~isolated, True]
    return [p for p, valid in zip(points, keep) if valid]


def _resolve_fixes(points, max_speed):
    """Find the least-cost path through conflicting fixes for one source."""
    if all(a.t_utc != b.t_utc for a, b in zip(points, points[1:])):
        return points
    groups = defaultdict(list)
    for point in points:
        groups[point.t_utc].append(point)
    layers = [sorted(group, key=lambda p: (p.east_m, p.north_m))
              for group in groups.values()]
    costs = np.zeros(len(layers[0]))
    parents = []
    for before, after in zip(layers, layers[1:]):
        dt = (after[0].t_utc - before[0].t_utc).total_seconds()
        links, next_costs = [], []
        for point in after:
            distances = np.array([math.hypot(prev.east_m-point.east_m, prev.north_m-point.north_m)
                                  for prev in before])
            # The extra penalty favours physically reachable transitions.
            trials = costs + distances + 5 * np.maximum(0., distances-max_speed*dt)
            parent = int(np.argmin(trials))
            links.append(parent)
            next_costs.append(trials[parent])
        costs = np.asarray(next_costs)
        parents.append(links)
    index = int(np.argmin(costs))
    path = [layers[-1][index]]
    for layer, links in zip(reversed(layers[:-1]), reversed(parents)):
        index = links[index]
        path.append(layer[index])
    return path[::-1]


def _confirmed_site_changes(by_id, max_speed):
    """Confirm sparse site changes when simultaneous fixes support both endpoints.

    Some receivers switch between stationary sites at the same instant. Keep
    their reported IDs and require evidence of both a departure and an arrival.
    """
    changes = defaultdict(list)
    for tid, points in by_id.items():
        for before, after in zip(points, points[1:]):
            dt = (after.t_utc - before.t_utc).total_seconds()
            distance = math.hypot(after.east_m-before.east_m, after.north_m-before.north_m)
            if dt <= 5 and distance > max(100, max_speed*dt):
                changes[after.t_utc].append((tid, before, after))

    def near(a, b):
        return math.hypot(a.east_m-b.east_m, a.north_m-b.north_m) <= 10

    confirmed = {}
    for stamp, moves in changes.items():
        if len(moves) < 2:
            continue
        for tid, before, after in moves:
            points = by_id[tid]
            if not 0 < (points[-1].t_utc-stamp).total_seconds() < 20:
                continue
            prior = [p for p in points if 0 < (stamp-p.t_utc).total_seconds() <= 20]
            if len(prior) < 3 or not all(near(p, before) for p in prior):
                continue
            if any(not near(p, after) for p in points if p.t_utc >= stamp):
                continue
            if (any(other != tid and near(src, after) for other, src, _ in moves)
                    and any(other != tid and near(dst, before) for other, _, dst in moves)):
                confirmed[tid] = stamp
    return confirmed


def _short_track(tid, pts, origin, step_s, horizon_s, max_speed, hub, changed_at=None,
                 selector=None, candidate_log=None, adaptive=False, gain_model=None, warnings=None,
                 unfiltered=None, runtime_fallbacks=None, max_accel=3., refinement=None,
                 refinement_log=None, near_model=None, near_log=None,
                 recovery=None, recovery_log=None, correction=None, correction_log=None,
                 departure=None, departure_log=None, ambiguity=None, ambiguity_log=None, drift=None):
    from .short_window import motion_forecast
    if changed_at is not None:
        pts = [p for p in pts if p.t_utc >= changed_at]
    last = pts[-1]
    times = [(p.t_utc - origin).total_seconds() for p in pts]
    xy = [(p.east_m, p.north_m) for p in pts]
    offsets = list(range(step_s, horizon_s, step_s)) + [horizon_s]

    def record_failure(message):
        if warnings is not None:
            warnings.append(f"{tid}: {message}")
        if runtime_fallbacks is not None:
            runtime_fallbacks.append(tid)

    try:
        path, basis = motion_forecast(times, xy, offsets, max_speed, hub)
        if adaptive and (np.shape(path) != (len(offsets), 2) or not np.isfinite(path).all()):
            raise FloatingPointError("invalid short-window path")
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        if not adaptive:
            raise
        path, basis = np.tile(xy[-1], (len(offsets), 1)), "fallback_hold"
        record_failure(f"motion unavailable ({exc}), holding last valid position")
    if changed_at is not None and basis != "fallback_hold":
        basis = "confirmed_site_change"
    if adaptive and step_s == 5 and horizon_s == 300 and changed_at is None and basis != "fallback_hold":
        from .adaptive import forecast, recover_course
        try:
            history = None
            if unfiltered is not None:
                history = ([(p.t_utc-origin).total_seconds() for p in unfiltered],
                           [(p.east_m,p.north_m) for p in unfiltered])
            candidate, chosen = forecast(times, xy, path, max_speed, gain_model, history=history)
            if np.shape(candidate) != np.shape(path) or not np.isfinite(candidate).all():
                raise ValueError("invalid adaptive motion forecast")
            if chosen != "baseline":
                path, basis = candidate, chosen
            elif basis in {"residence_filter", "jump_filter", "return_to_dwell",
                           "dwell_cluster", "patrol_center", "damped_velocity"}:
                repaired = recover_course(times, xy, path, max_speed)
                if repaired is not None:
                    path, basis = repaired, "validated_recent_course"
        except (KeyError, TypeError, ValueError, IndexError, ArithmeticError, np.linalg.LinAlgError) as exc:
            record_failure(f"adaptive motion unavailable ({exc}), using short-window path")
    elif (selector or candidate_log is not None) and step_s == 5 and horizon_s == 300 and basis != "fallback_hold":
        from .selection import guarded_motion, motion_choices, select
        extended = bool(selector and selector.get("extended"))
        choices = motion_choices(times, xy, offsets, path, max_speed, extended=extended,
                                 recovery=bool(selector and selector.get("recovery")))
        if candidate_log is not None:
            candidate_log[tid] = (*choices, times, xy)
        if selector and selector.get("guarded"):
            path, chosen = guarded_motion(times, xy, choices, selector)
        else:
            path, chosen = select(choices, selector if selector and "names" in selector else None)
        if chosen != "baseline":
            basis = chosen if chosen == "revisited_site" else ("forest_" if extended else "ridge_") + chosen
    boundary = None
    rc1_basis = None
    rc2_basis = None
    rc3_basis = None
    rc31_basis = None
    rc32_basis = None
    rc33_basis = None
    before_pause = None
    if adaptive and step_s == 5 and horizon_s == 300:
        from .adaptive import align_start
        path, boundary = align_start(times, xy, path, basis, max_speed, max_accel)
        reference_path = path.copy() if departure else None
        if ambiguity or ambiguity_log is not None:
            reference = np.vstack([xy[-1] if boundary is None else boundary,path])
        if ((refinement or refinement_log is not None) and changed_at is None
                and tid not in (runtime_fallbacks or [])):
            from .refinement import choose, proposals
            anchor = np.asarray(xy[-1]) if boundary is None else boundary
            try:
                options = proposals(times, xy, anchor, path, basis, max_speed)
                if options is not None:
                    if refinement_log is not None:
                        refinement_log[tid] = (anchor, path, options)
                    result = choose(options, refinement) if refinement else None
                    if result is not None:
                        path, basis = result
            except (KeyError, TypeError, ValueError, IndexError, ArithmeticError, np.linalg.LinAlgError) as exc:
                record_failure(f"trajectory refinement unavailable ({exc}), retaining V1.0 path")
        if ((near_model or near_log is not None) and changed_at is None
                and tid not in (runtime_fallbacks or [])):
            from . import near_term
            anchor = np.asarray(xy[-1]) if boundary is None else boundary
            try:
                options = near_term.proposals(times, xy, anchor, path, basis, max_speed)
                if options is not None:
                    if near_log is not None:
                        near_log[tid] = (anchor, path, options)
                    result = near_term.choose(options, near_model) if near_model else None
                    if result is not None:
                        if correction and result[1] == "near_pause":
                            before_pause = path
                        rc1_basis = basis
                        path, basis = result
            except (KeyError, TypeError, ValueError, IndexError, ArithmeticError, np.linalg.LinAlgError) as exc:
                record_failure(f"near-term correction unavailable ({exc}), retaining RC1 path")
        if ((recovery or recovery_log is not None) and changed_at is None
                and tid not in (runtime_fallbacks or [])):
            anchor = np.asarray(xy[-1]) if boundary is None else boundary
            if recovery_log is not None:
                recovery_log[tid] = (np.column_stack([times, xy]), anchor, path, basis)
            if recovery:
                from . import recovery as motion_recovery
                try:
                    opts = motion_recovery.proposals(times,xy,anchor,path,basis,max_speed)
                    choice = motion_recovery.choose(opts,recovery) if opts is not None else None
                    if choice is None:
                        from .turning import forecast as turn_forecast
                        choice = turn_forecast(times,xy,basis,max_speed)
                    if choice is None:
                        choice = motion_recovery.previous_site(times,xy,path,basis,max_speed)
                    if choice is not None:
                        revised, action = choice
                        rc2_basis = basis
                        boundary, path, basis = revised[0], revised[1:], action
                except (KeyError, TypeError, ValueError, IndexError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    record_failure(f"motion recovery unavailable ({exc}), retaining RC2 path")
        if ((correction or correction_log is not None) and changed_at is None
                and tid not in (runtime_fallbacks or [])):
            anchor = np.asarray(xy[-1]) if boundary is None else boundary
            if correction_log is not None:
                correction_log[tid] = (np.column_stack([times,xy]),anchor,path,basis)
            if correction:
                from . import correction as adjust
                try:
                    opts = adjust.proposals(times,xy,anchor,path,basis,max_speed)
                    choice = adjust.choose(opts,correction) if opts is not None else None
                    if choice is not None:
                        revised, action = choice
                        rc3_basis = basis
                        boundary, path, basis = revised[0], revised[1:], action
                    elif (basis == "near_pause" and before_pause is not None and opts is not None
                          and adjust.ambiguous_pause(opts)):
                        rc3_basis = basis
                        path, basis = before_pause, "corrected_pause"
                except (KeyError,TypeError,IndexError,ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                    record_failure(f"trajectory correction unavailable ({exc}), retaining RC3 path")
        if ((departure or departure_log is not None) and changed_at is None
                and tid not in (runtime_fallbacks or [])):
            from . import departure as leave
            anchor = np.asarray(xy[-1]) if boundary is None else boundary
            try:
                opts = leave.proposals(times,xy,anchor,path,basis,max_speed)
                if opts is not None:
                    if departure_log is not None:
                        departure_log[tid] = (anchor,path,opts)
                    result = leave.choose(opts,departure) if departure else None
                    if result is not None:
                        rc31_basis = basis
                        revised,basis = result
                        boundary,path = revised[0],revised[1:]
                if departure and rc31_basis is None and basis.startswith(("refined_","recovery_","near_")):
                    revised = leave.uncertain_tail(times,xy,anchor,path,reference_path,max_speed)
                    if revised is not None:
                        rc31_basis = basis
                        boundary,path,basis = revised[0],revised[1:],"departure_return"
            except (KeyError,TypeError,IndexError,ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                record_failure(f"departure correction unavailable ({exc}), retaining RC3.1 path")
        if ((ambiguity or ambiguity_log is not None) and changed_at is None
                and tid not in (runtime_fallbacks or [])):
            previous = np.vstack([xy[-1] if boundary is None else boundary,path])
            if ambiguity_log is not None:
                ambiguity_log[tid] = (np.column_stack([times,xy]),reference,previous,basis)
            if ambiguity:
                from . import ambiguity as identity
                try:
                    result = identity.recover_origin(times,xy,previous,basis,max_speed)
                    if result is None:
                        result = identity.recurring_stop(times,xy,previous,basis,max_speed)
                    if result is None:
                        options = identity.proposals(times,xy,reference,previous,basis,max_speed)
                        result = identity.choose(options,ambiguity) if options is not None else None
                    if result is not None:
                        rc32_basis = basis
                        revised,basis = result
                        boundary,path = revised[0],revised[1:]
                except (KeyError,TypeError,IndexError,ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                    record_failure(f"identity resolution unavailable ({exc}), retaining RC3.2 path")
        if drift and changed_at is None and tid not in (runtime_fallbacks or []):
            from . import periodic_drift
            try:
                previous = np.vstack([xy[-1] if boundary is None else boundary,path])
                options = periodic_drift.proposal(times,xy,previous,basis,max_speed)
                revised = periodic_drift.choose(options,drift)
                if revised is not None:
                    rc33_basis = basis
                    boundary,path,basis = revised[0],revised[1:],"periodic_drift"
            except (KeyError,TypeError,IndexError,ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                record_failure(f"periodic drift unavailable ({exc}), retaining RC3.3 path")
    confidence = "B" if basis in {"harmonic_holdout", "confirmed_velocity"} else "C"
    heights = [p.up_m for p in pts[-7:] if p.up_m is not None]
    altitude = float(np.median(heights)) if heights else None
    altitudes = [altitude]*len(offsets)
    if adaptive and heights:
        from .adaptive import vertical
        try:
            trend = vertical(times, [p.up_m for p in pts], offsets, altitude)
            if np.shape(trend) != (len(offsets),) or not np.isfinite(trend).all():
                raise FloatingPointError("invalid vertical forecast")
            altitudes = trend
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            record_failure(f"vertical forecast unavailable ({exc}), using median altitude")

    def point(stamp, x, y, z):
        return {"t_utc": to_iso(stamp), "east_m": round(float(x), 6),
                "north_m": round(float(y), 6), "up_m": z, "conf": confidence}
    return {
        "trajectory_id": tid, "source_id": last.source_id,
        "basis": basis, "confidence": confidence,
        **({"rc1_basis": rc1_basis} if rc1_basis is not None else {}),
        **({"rc2_basis": rc2_basis} if rc2_basis is not None else {}),
        **({"rc3_basis": rc3_basis} if rc3_basis is not None else {}),
        **({"rc31_basis": rc31_basis} if rc31_basis is not None else {}),
        **({"rc32_basis": rc32_basis} if rc32_basis is not None else {}),
        **({"rc33_basis": rc33_basis} if rc33_basis is not None else {}),
        "last_observed": point(last.t_utc, *xy[-1], last.up_m),
        **({"origin_estimate": point(origin, *boundary, last.up_m)} if boundary is not None else {}),
        "points": [point(origin + timedelta(seconds=s), *p, z) for s, p, z in zip(offsets, path, altitudes)],
        "quality": "ok" if len(pts) > 4 else "low_history",
    }


def _predict_ar(
    tid: str,
    pts,
    origin: datetime,
    step_s: int,
    horizon_points: int,
    *,
    order: int,
    max_history: int,
    min_history: int,
    validation_steps: int,
    max_root: float,
    ridge: float,
    min_coverage: float,
    max_speed: float,
) -> dict[str, Any] | None:
    """Adaptive AR position forecast.

    The candidate is accepted only if a tail of the track's own history is
    predicted better than persistence.  Official sample tracks are strongly
    periodic, so this gives a large gain there, while it is rejected on noisy
    real RTK tracks where the GRU/primitive fallback is safer.
    """
    if len(pts) < 3 or order < 2:
        return None
    t_end = origin.timestamp()
    t_start = pts[0].t_utc.timestamp()
    if t_end < t_start:
        return None
    available = int(math.floor((t_end - t_start) / step_s)) + 1
    count = min(int(max_history), available)
    if count < min_history or count <= order + 2:
        return None
    grid = t_end - (count - 1 - np.arange(count, dtype=np.float64)) * step_s
    ts = np.asarray([p.t_utc.timestamp() for p in pts], dtype=np.float64)
    xs = np.asarray([p.east_m for p in pts], dtype=np.float64)
    ys = np.asarray([p.north_m for p in pts], dtype=np.float64)
    if ts.size < 2 or np.any(np.diff(ts) <= 0):
        return None
    right = np.clip(np.searchsorted(ts, grid, side="left"), 0, ts.size - 1)
    left = np.clip(right - 1, 0, ts.size - 1)
    nearest = np.minimum(np.abs(grid - ts[left]), np.abs(grid - ts[right]))
    supported = nearest <= 0.6 * step_s
    if not supported[-1] or float(supported.mean()) < min_coverage:
        return None
    if int(supported.sum()) < min_history:
        return None
    x_hist = np.interp(grid, ts, xs)
    y_hist = np.interp(grid, ts, ys)
    series = np.column_stack([x_hist, y_hist])

    val_steps = min(int(validation_steps), count - order - 4)
    if val_steps < 4:
        return None
    prefix = series[:-val_steps]
    coef_val_x = _fit_ar(prefix[:, 0], order, ridge, max_root)
    coef_val_y = _fit_ar(prefix[:, 1], order, ridge, max_root)
    if coef_val_x is None or coef_val_y is None:
        return None
    pred_val = np.column_stack([
        _ar_forecast(prefix[:, 0], coef_val_x, order, val_steps),
        _ar_forecast(prefix[:, 1], coef_val_y, order, val_steps),
    ])
    if not _valid_ar_path(pred_val, prefix[-1], step_s, max_speed):
        return None
    truth_val = series[-val_steps:]
    persistence = np.repeat(prefix[-1][None, :], val_steps, axis=0)
    ar_ade, ar_score = _ar_metrics(pred_val, truth_val)
    pe_ade, pe_score = _ar_metrics(persistence, truth_val)
    if not (ar_score > pe_score and ar_ade < pe_ade):
        return None

    coef_x = _fit_ar(series[:, 0], order, ridge, max_root)
    coef_y = _fit_ar(series[:, 1], order, ridge, max_root)
    if coef_x is None or coef_y is None:
        return None
    positions = np.column_stack([
        _ar_forecast(series[:, 0], coef_x, order, horizon_points),
        _ar_forecast(series[:, 1], coef_y, order, horizon_points),
    ])
    if not _valid_ar_path(positions, series[-1], step_s, max_speed):
        return None

    last = pts[-1]
    times = [origin.timestamp() + (i + 1) * step_s for i in range(horizon_points)]
    quality_obs = min(1.0, count / 60.0)
    confidence = float(np.clip(0.7 * ar_score + 0.3 * quality_obs, 0.0, 1.0))
    conf_label = _confidence_label(confidence)
    points = [
        {
            "t_utc": to_iso(datetime.fromtimestamp(t, tz=origin.tzinfo)),
            "east_m": round(float(p[0]), 6),
            "north_m": round(float(p[1]), 6),
            "up_m": last.up_m,
            "conf": conf_label,
        }
        for t, p in zip(times, positions)
    ]
    travelled = float(np.linalg.norm(positions[-1] - series[-1]))
    return {
        "trajectory_id": tid,
        "source_id": last.source_id or tid,
        "last_observed": {
            "t_utc": to_iso(last.t_utc),
            "east_m": round(float(last.east_m), 6),
            "north_m": round(float(last.north_m), 6),
            "up_m": last.up_m,
        },
        "basis": f"adaptive_ar_{order}",
        "confidence": conf_label,
        "confidence_numeric": round(confidence, 4),
        "velocity_mps": round(travelled / max(horizon_points * step_s, 1e-9), 4),
        "acceleration_mps2": [0.0, 0.0],
        "points": points,
        "quality": "ok" if count >= 4 else "low_history",
        "ar_validation": {
            "order": order,
            "steps": val_steps,
            "score": round(float(ar_score), 4),
            "persistence_score": round(float(pe_score), 4),
            "ade_m": round(float(ar_ade), 3),
            "persistence_ade_m": round(float(pe_ade), 3),
        },
    }


def _merge_ar_candidates(
    candidates: list[dict[str, Any]], *, top_k: int, step_s: int
) -> dict[str, Any]:
    """Blend the best validation-gated AR orders.

    Validation scores saturate at 1.0 on easy tracks, so the distance mean is
    used as the tie-breaker.  Averaging several orders avoids committing the
    whole five-minute horizon to one arbitrarily chosen model order.
    """
    ranked = sorted(
        candidates,
        key=lambda item: (
            float(item.get("ar_validation", {}).get("score", -1.0)),
            -float(item.get("ar_validation", {}).get("ade_m", float("inf"))),
        ),
        reverse=True,
    )
    selected = ranked[: max(1, int(top_k))]
    if len(selected) == 1:
        return selected[0]
    orders = [
        int(item.get("ar_validation", {}).get("order", 0)) for item in selected
    ]
    base = selected[0]
    point_count = min(len(item.get("points", [])) for item in selected)
    points = []
    for index in range(point_count):
        east = sum(float(item["points"][index]["east_m"]) for item in selected) / len(selected)
        north = sum(float(item["points"][index]["north_m"]) for item in selected) / len(selected)
        up_values = [
            item["points"][index].get("up_m")
            for item in selected
            if item["points"][index].get("up_m") is not None
        ]
        points.append(
            {
                "t_utc": base["points"][index]["t_utc"],
                "east_m": round(east, 6),
                "north_m": round(north, 6),
                "up_m": (sum(float(value) for value in up_values) / len(up_values))
                if up_values
                else None,
                "conf": base["points"][index].get("conf", base.get("confidence", "B")),
            }
        )
    confidence = sum(float(item.get("confidence_numeric", 0.0)) for item in selected) / len(selected)
    last_obs = base.get("last_observed", {})
    anchor_east = float(last_obs.get("east_m", 0.0))
    anchor_north = float(last_obs.get("north_m", 0.0))
    travelled = math.hypot(
        float(points[-1]["east_m"]) - anchor_east,
        float(points[-1]["north_m"]) - anchor_north,
    ) if points else 0.0
    validations = [item.get("ar_validation", {}) for item in selected]

    def mean_metric(name: str) -> float:
        values = [float(v[name]) for v in validations if v.get(name) is not None]
        return sum(values) / len(values) if values else 0.0

    return {
        "trajectory_id": base["trajectory_id"],
        "source_id": base.get("source_id", base["trajectory_id"]),
        "last_observed": last_obs,
        "basis": "adaptive_ar_ensemble_" + "_".join(str(order) for order in orders),
        "confidence": _confidence_label(confidence),
        "confidence_numeric": round(confidence, 4),
        "velocity_mps": round(travelled / max(point_count * step_s, 1e-9), 4),
        "acceleration_mps2": [0.0, 0.0],
        "points": points,
        "quality": "ok" if all(item.get("quality") == "ok" for item in selected) else "low_history",
        "ar_validation": {
            "orders": orders,
            "steps": max(int(v.get("steps", 0)) for v in validations),
            "score": round(mean_metric("score"), 4),
            "persistence_score": round(mean_metric("persistence_score"), 4),
            "ade_m": round(mean_metric("ade_m"), 3),
            "persistence_ade_m": round(mean_metric("persistence_ade_m"), 3),
        },
    }


def _fit_ar(series: np.ndarray, order: int, ridge: float, max_root: float):
    n = len(series)
    if n <= order + 2:
        return None
    lagged = [series[order - k - 1:n - k - 1] for k in range(order)]
    design = np.column_stack(lagged + [np.ones(n - order, dtype=np.float64)])
    target = series[order:]
    penalty = np.eye(order + 1, dtype=np.float64) * ridge
    penalty[-1, -1] = 0.0
    try:
        coef = np.linalg.solve(design.T @ design + penalty, design.T @ target)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(design, target, rcond=None)[0]
    if not np.all(np.isfinite(coef)):
        return None
    try:
        roots = np.roots(np.r_[1.0, -coef[:order]])
    except (np.linalg.LinAlgError, ValueError):
        return None
    if roots.size and (not np.all(np.isfinite(roots)) or float(np.max(np.abs(roots))) > max_root):
        return None
    return coef


def _ar_forecast(series: np.ndarray, coef: np.ndarray, order: int, horizon: int) -> np.ndarray:
    buf = np.asarray(series[-order:], dtype=np.float64).copy()
    out = np.empty(horizon, dtype=np.float64)
    for i in range(horizon):
        nxt = float(np.dot(coef[:order], buf[::-1]) + coef[-1])
        if not math.isfinite(nxt):
            return np.full(horizon, np.nan, dtype=np.float64)
        out[i] = nxt
        buf = np.concatenate([buf[1:], [nxt]])
    return out


def _ar_metrics(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    distance = np.linalg.norm(pred - truth, axis=-1)
    scores = np.where(
        distance <= 100.0,
        1.0,
        np.where(distance <= 300.0, (300.0 - distance) / 200.0, 0.0),
    )
    return float(distance.mean()), float(scores.mean())


def _valid_ar_path(pred: np.ndarray, anchor: np.ndarray, step_s: int, max_speed: float) -> bool:
    if pred is None or not np.all(np.isfinite(pred)):
        return False
    previous = np.vstack([np.asarray(anchor, dtype=np.float64)[None, :], pred])
    steps = np.linalg.norm(np.diff(previous, axis=0), axis=-1)
    if steps.size and float(steps.max()) > max_speed * step_s * 1.5:
        return False
    radius = float(np.linalg.norm(pred[-1] - anchor))
    if radius > max_speed * step_s * len(pred) * 1.2:
        return False
    return True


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
    import torch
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
            "up_m": last.up_m,
            "conf": _confidence_label(confidence_value),
        }
        for t, p in zip(times, pos)
    ]
    return {
        "trajectory_id": tid,
        "source_id": last.source_id or tid,
        "last_observed": {
            "t_utc": to_iso(last.t_utc),
            "east_m": round(float(last.east_m), 6),
            "north_m": round(float(last.north_m), 6),
            "up_m": last.up_m,
        },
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
            "up_m": last.up_m,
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
        "last_observed": {
            "t_utc": to_iso(last.t_utc),
            "east_m": round(float(last.east_m), 6),
            "north_m": round(float(last.north_m), 6),
            "up_m": last.up_m,
        },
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
