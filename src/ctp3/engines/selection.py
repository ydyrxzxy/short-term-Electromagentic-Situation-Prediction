"""History-only candidates for optional ridge and tree selectors."""
from __future__ import annotations

import numpy as np


def temporal_choices(task, values, baseline):
    """Estimate score gains over the existing path, without absolute field levels."""
    y = np.asarray(values, float)
    center = np.median(y)
    scale = max(.5, np.median(abs(y - center)) * 1.4826)
    delta = np.diff(y)
    recent = np.median(y[-3:])
    features = np.array([
        np.log1p(scale), (y[-1] - center) / scale, (recent - center) / scale,
        np.mean(np.sign(delta)), np.mean(abs(delta)) / scale,
        abs(np.mean(baseline) - recent) / scale,
        np.mean(y) / 100 if task == "occupancy" else 0.,
    ])
    size = len(baseline)
    paths = {
        "baseline": baseline, "last": np.full(size, y[-1]),
        "recent": np.full(size, recent), "mean": np.full(size, y.mean()),
    }
    return features, paths


def motion_choices(times, positions, offsets, baseline, max_speed, *, extended=False,
                   recovery=False):
    """Invariant to translation and rotation. All alternatives start at the last fix."""
    t, p, h = map(lambda a: np.asarray(a, dtype=float), (times, positions, offsets))
    paths = {"baseline": baseline, "hold": np.broadcast_to(p[-1], baseline.shape)}
    # Estimate drift using an interval in seconds, independent of sampling rate.
    recent = t >= t[-1] - 35
    dt = np.diff(t[recent])
    steps = np.diff(p[recent], axis=0)
    dist = np.linalg.norm(steps, axis=1)
    shift = p[-1] - p[recent][0]
    length = np.linalg.norm(shift)
    straight = length / max(1., dist.sum())
    v = shift / max(1., dt.sum())
    speed = np.linalg.norm(v)
    jump_rate = np.mean(dist > dt * max_speed) if len(dt) else 0.
    if (len(dt) < 3 or dt.sum() < 15 or dt.max() > 12 or t[-1] < -10
            or jump_rate or straight < .7 or speed > max_speed):
        v = np.zeros(2)
    for tau in (30, 120):
        paths[f"damped{tau}"] = p[-1] + (-tau * np.expm1(-h / tau))[:, None] * v
    spread = np.linalg.norm(p - p[-1], axis=1)
    move = np.linalg.norm(baseline - p[-1], axis=1)
    features = np.array([
        np.log1p(-t[-1]), (t[-1] - t[0]) / 600, np.log1p(speed), straight,
        jump_rate, np.log1p(np.median(spread)), np.log1p(np.max(move)),
        np.log1p(np.mean(move[:6])), np.mean(spread <= 100),
    ])
    if extended:
        extra = []
        # Estimate velocity over several durations, using real elapsed time.
        # Noise at a single endpoint should not determine a 300-second course.
        for duration in (20, 60, 150):
            keep = t >= t[-1] - duration
            a = t[keep] - t[keep].mean()
            b = p[keep] - p[keep].mean(axis=0)
            slope = a @ b / max(1.e-8, a @ a)
            residual = np.linalg.norm(b - a[:,None]*slope, axis=1)
            rms = np.sqrt(np.mean(residual**2))
            span = np.ptp(a)
            rate = np.linalg.norm(slope)
            agreement = np.linalg.norm(baseline[-1]-p[-1]-slope*h[-1])
            extra.extend([np.log1p(rate), np.log1p(rms), np.log1p(agreement),
                          rate*span / (rate*span + rms + 1.)])
            if duration == 60:
                if (span < 35 or len(a) < 5 or rate > max_speed or t[-1] < -10
                        or rms > max(30, .15 * rate * span)):
                    slope = np.zeros(2)
                paths["linear"] = p[-1] + h[:,None]*slope
        features = np.r_[features, extra]
    if recovery:
        # Recent evidence of stopping at a previously visited location.
        past = t < t[-1] - 90
        tail = t >= t[-1] - 10
        revisit = np.mean(spread[past] < 50) if past.any() else 0.
        close = np.mean(spread[tail] < 10)
        older = t < t[-1] - 10
        trend = np.median(spread[older & recent]) if (older & recent).any() else 0.
        features = np.r_[features, revisit, close, np.log1p(trend),
                         np.log1p(np.median(spread[tail])),
                         np.mean(spread < 25), np.log1p(np.max(spread)),
                         close * np.log1p(np.max(move))]
    return features, paths


def selector_in_domain(features, model):
    """Distinguish broken selector parameters from an unfamiliar input."""
    center, scale = (np.asarray(model[key], float) for key in ("center", "scale"))
    if (center.shape != features.shape or scale.shape != features.shape
            or not np.isfinite(center).all() or not np.isfinite(scale).all() or np.any(scale <= 0)
            or not np.isfinite(model["margin"]) or not np.isfinite(features).all()):
        raise ValueError("invalid selector parameters or features")
    return np.max(abs((features-center)/scale)) <= 4


def forest_gain(features, trees):
    # Each internal node stores feature index, threshold and right child.
    # In pre-order traversal the left child immediately follows its parent.
    values = []
    for tree in trees:
        index = 0
        while tree[index][0] >= 0:
            j, threshold, right = tree[index]
            if not index < right < len(tree):
                raise ValueError("invalid selector tree")
            index = index + 1 if features[j] <= threshold else right
        values.append(tree[index][1:])
    return np.mean(values, axis=0)


def guarded_motion(times, positions, choices, model):
    """Allow a stop decision only after an observed excursion back to a stable site."""
    t = np.asarray(times, float)
    xy = np.asarray(positions, float)
    features, paths = choices
    baseline = paths["baseline"]
    if len(t) < 5 or t[-1] < -5:
        return baseline, "baseline"
    # Use covered seconds, so a high-rate burst cannot create a dwell.
    d = np.linalg.norm(xy-xy[-1], axis=1)
    dt = np.diff(t)
    covered = np.where(dt <= 10, dt, 0.)
    tail = t >= t[-1]-10
    stationary = (np.ptp(t[tail]) >= 5 and np.mean(d[tail] <= 15) >= .75
                  and np.median(d[tail]) <= 5)
    if stationary:
        # Look for a long initial dwell, then motion outside the scoring radius.
        early = t <= t[0] + 120
        close = (d < 50) & early
        dwell = covered[close[1:] & close[:-1]].sum()
        away = (d > 200) & ~early
        excursion = covered[away[1:] & away[:-1]].sum()
        if dwell >= 90 and excursion >= 30 and np.max(np.linalg.norm(baseline-xy[-1],axis=1)) > 100:
            return paths["hold"], "revisited_site"
        return baseline, "baseline"
    if model.get("rule_only"):
        return baseline, "baseline"
    # The learned path can extend an observed course but cannot freeze a
    # moving target or override history with a spurious stop.
    path, name = select((features, paths), model)
    if name == "baseline" or np.linalg.norm(path[-1]-xy[-1]) < 1.:
        return baseline, "baseline"
    return path, name


def select(choices, model):
    features, paths = choices
    if model and list(paths)[1:] == model["names"]:
        z = (features - model["center"]) / model["scale"]
        if np.isfinite(z).all() and np.max(abs(z)) <= 4:
            if "trees" in model:
                gain = forest_gain(features.astype(np.float32), model["trees"])
            else:
                gain = np.r_[1., z] @ model["weights"]
            if np.isfinite(gain).all() and gain.max() > model["margin"]:
                name = model["names"][int(gain.argmax())]
                return paths[name], name
    return paths["baseline"], "baseline"


def adjust_series(task, values, forecast, model):
    path, sigma, basis = forecast
    if model and len(values) >= 4 and len(path) == 5:
        path, name = select(temporal_choices(task, values, path), model)
        if name != "baseline":
            basis = "ridge_" + name
    return path, sigma, basis
