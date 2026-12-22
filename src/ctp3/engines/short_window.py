"""Causal, weight-free predictors for the competition's short history."""
from __future__ import annotations

import numpy as np


def field_forecast(values, steps=5):
    """Robust level, with a separate path for coherent drift and cycles."""
    y = np.asarray(values, float)
    h = np.arange(1, steps + 1)
    level = np.median(y[-4:])
    # Retain the latest innovation only when confirmed by two observations.
    center = np.median(y)
    if len(y) >= 4 and np.all((y[-2:] - center) * (y[-1] - center) > 0):
        level = 0.55 * level + 0.45 * np.mean(y[-2:])
    noise = max(0.5, 1.4826 * np.median(abs(y - center)))
    if len(y) >= 6:
        i, j = np.triu_indices(len(y), 1)
        slope = np.median((y[j] - y[i]) / (j - i))
        t = np.arange(1 - len(y), 1)
        anchor = np.median(y - slope * t)
        residual = np.median(abs(y - anchor - slope * t))
        consistent = np.mean(np.sign(slope) * np.diff(y) > 0) >= 0.75
        if consistent and residual < 0.35 * noise and abs(slope) > 0.12 and abs(y[-1] - anchor) < 2 * noise:
            return anchor + slope * h, max(0.5, residual * 1.48), "robust_drift"
        for lag in range(2, len(y) // 2 + 1):
            if noise > 0.8 and np.mean(abs(y[lag:] - y[:-lag])) < 0.25 * noise:
                return y[-lag:][(h - 1) % lag], noise, "repeated_cycle"
    return np.full(steps, level), noise, "robust_level"


def duty_forecast(values, steps=5, prior=None, times=None):
    """Estimate duty in percent. Never manufacture transitions from an aggregate."""
    y = np.asarray(values, float)
    if len(y) == 1:
        level = y[0]
        if prior is not None:
            # One pseudo-minute against ten observed minutes. Near the endpoints
            # shrinkage fades to zero to preserve silent and continuous signals.
            weight = min(1., level / 15., (100. - level) / 15.) / 11.
            level += np.clip(prior - level, -30., 30.) * weight
        return np.full(steps, level), 3., "snapshot_shrinkage" if prior is not None else "snapshot"
    med = np.median(y)
    sigma = max(0.5, 1.4826 * np.median(abs(y - med)))
    # A two-state chain is useful for intermittent sources with well separated
    # regimes. Use a smoothed transition matrix and the actual state means.
    cuts = np.sort(y)
    gap = np.argmax(np.diff(cuts))
    state = (y > cuts[gap]).astype(int)
    consecutive = times is None or (times[-1] == 0 and np.all(np.diff(times) == 1))
    if (consecutive and len(y) >= 6 and np.diff(cuts)[gap] >= 20 and
            np.bincount(state, minlength=2).min() >= 2 and
            np.count_nonzero(np.diff(state)) >= 3):
        counts = np.full((2, 2), 0.25)
        np.add.at(counts, (state[:-1], state[1:]), 1.0)
        transition = counts / counts.sum(axis=1, keepdims=True)
        dist = np.eye(2)[state[-1]]
        levels = np.array([y[state == s].mean() for s in (0, 1)])
        path = []
        for _ in range(steps):
            dist = dist @ transition
            path.append(dist @ levels)
        return np.array(path), sigma, "markov_duty"
    # Limit the influence of isolated interference or truncated first minutes.
    level = np.mean(np.clip(y, med - 1.5 * sigma, med + 1.5 * sigma))
    # Regularise towards the mean, particularly with little history.
    level = 0.5 * (level + y.mean()) if len(y) >= 6 else y.mean()
    # When most of a high-duty carrier is stable near the ceiling, an
    # isolated deep fade can dominate the mean. Prefer the upper cluster
    # only if the observations have recovered from that fade.
    upper = y[y >= 90.]
    if len(upper) >= 4 and len(upper) >= 0.4 * len(y) and np.min(y) < 50 and y[-1] > 50:
        level = np.mean(upper)
    elif len(y) >= 6 and np.ptp(y) > 40:
        level = 0.5 * (med + y.mean())
    elif len(y) >= 5:
        level = 0.7 * level + 0.3 * np.mean(y[-3:])
    return np.full(steps, level), sigma, "robust_duty"


def _harmonic(t, y, future):
    """Profile out offset, phase and amplitude for each trial frequency."""
    if np.std(y) < 3:
        return np.full(len(future), np.median(y))
    span = t[-1] - t[0]
    # Avoid fitting a small fragment of a very long sinusoid to linear motion.
    cycles = np.linspace(0.75, min(10., len(t) / 6.), 320)
    phase = 2 * np.pi * cycles[:, None] * (t - t[-1]) / span
    design = np.stack([np.ones_like(phase), np.cos(phase), np.sin(phase)], axis=2)
    tr = design.transpose(0, 2, 1)
    coef = np.linalg.solve(tr @ design + np.eye(3) * 1e-6, tr @ y[:, None])
    i = np.argmin(np.sum(((design @ coef)[:, :, 0] - y) ** 2, axis=1))
    a, b, c = coef[i, :, 0]
    phi = (future - t[-1]) * (2 * np.pi * cycles[i] / span)
    return a + b * np.cos(phi) + c * np.sin(phi)


def _periodic(t, xy, future):
    if len(t) < 42 or np.max(np.diff(t)) > 3 * np.median(np.diff(t)):
        return None
    cut = len(t) - min(24, len(t) // 4)
    def fit(n, times):
        return np.column_stack([_harmonic(t[:n], y[:n], times) for y in xy.T])
    check = fit(cut, t[cut:])
    err = np.linalg.norm(check - xy[cut:], axis=1).mean()
    hold = np.linalg.norm(xy[cut:] - xy[cut - 1], axis=1).mean()
    if err > 65 or err >= 0.48 * hold:
        return None
    fitted = fit(len(t), np.r_[t, future])
    residual = np.linalg.norm(fitted[:len(t)] - xy, axis=1).mean()
    if residual > 50 or residual > 0.35 * np.linalg.norm(xy.std(0)):
        return None
    return fitted[len(t):]


def _mode(xy, radius=85.):
    distances = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
    support = distances < radius
    best = support[np.argmax(support.sum(1))]
    return np.median(xy[best], axis=0), best.mean()


def motion_forecast(times, positions, future, max_speed=50., hub=None):
    """Predict at requested seconds using exclusively observations at t <= 0."""
    t, xy, h = np.asarray(times, float), np.asarray(positions, float), np.asarray(future, float)
    if (len(t) == 0 or xy.shape != (len(t), 2) or t[-1] > 0 or np.any(np.diff(t) <= 0)
            or np.any(h <= 0) or np.any(np.diff(h) <= 0) or max_speed <= 0):
        raise ValueError("motion requires sorted, unique history and positive horizons")
    # Downsample high-rate receivers without mixing future samples into history.
    idx = np.unique(np.r_[np.searchsorted(t, np.arange(t[0], t[-1], 5)), len(t)-1])
    t, xy = t[idx][-121:], xy[idx][-121:]
    last = xy[-1]
    path = _periodic(t, xy, h)
    basis = "harmonic_holdout"
    if path is None:
        recent = xy[t >= t[-1] - 100]
        local, support = _mode(recent)
        tail = xy[t >= t[-1] - 25]
        vel = (last - tail[0]) / max(1., t[-1] - t[-len(tail)])
        distance = np.linalg.norm(last - xy[0])
        if len(xy) >= 5:
            line = (t - t[-1])[:, None] * vel + last
            straight = np.max(np.linalg.norm(xy - line, axis=1)) < 12
        else:
            straight = False
        patrol = xy[t >= t[-1] - 175]
        center = np.median(patrol, axis=0)
        radius = np.percentile(np.linalg.norm(patrol - center, axis=1), 75)
        # Detect a turnaround on a corridor. Replay past positions in reverse
        # order at the observed inbound speed instead of joining endpoints.
        reverse = None
        if len(xy) >= 25 and distance > 300:
            excursion = np.linalg.norm(xy - xy[0], axis=1)
            peak = int(np.argmax(excursion))
            if 4 <= len(xy)-peak <= 16 and peak >= 12 and excursion[peak]-distance > 70:
                route = xy[:peak+1][::-1]
                segments = np.linalg.norm(np.diff(route, axis=0), axis=1)
                arc = np.r_[0., np.cumsum(segments)]
                progress = np.argmin(np.linalg.norm(route - last, axis=1))
                if (arc[-1] < 1.35 * excursion[peak] and np.max(segments) < 150
                        and np.linalg.norm(route[progress]-last) < 90):
                    v = arc[progress] / max(t[-1] - t[peak], 1.)
                    positions = arc[progress] + (h - t[-1]) * v
                    reverse = np.column_stack([np.interp(positions, arc, col) for col in route.T])
        if reverse is not None:
            path, basis = reverse, "corridor_reversal"
        elif straight and distance > 25:
            path = last + (h - t[-1])[:, None] * vel
            basis = "confirmed_velocity"
        elif support >= 0.8 or radius < 25:
            # Suppress impossible RTK jumps without freezing slow motion.
            anchor = local if np.linalg.norm(local - last) > 200 else 0.7 * last + 0.3 * local
            if radius < 25:
                anchor = center
            path = np.tile(anchor, (len(h), 1))
            basis = "dwell_cluster"
        else:
            # A compact patrol is safer to extrapolate around its centre.
            jumps = np.linalg.norm(np.diff(recent, axis=0), axis=1) > 250.
            if len(recent) >= 12 and np.mean(jumps) > 0.35:
                # Look beyond the latest jitter burst for the predominant
                # repeated position, without discarding any evaluation points.
                goal, _ = _mode(patrol)
                duration, basis = 15., "jump_filter"
            elif radius < 230 and len(patrol) > 12:
                core = patrol[np.linalg.norm(patrol-center, axis=1) <= 2 * radius]
                goal = (np.mean(core, axis=0) + center) / 2
                duration, basis = 40., "patrol_center"
            elif len(xy) >= 18 and np.ptp(xy, axis=0).max() > 350:
                # Long excursions: use the first dwell site or a shared launch
                # site inferred from multiple histories in this observation.
                start, _ = _mode(xy[:max(3, len(xy)//5)])
                goal = start if hub is None else hub
                extent = np.linalg.norm(last - goal)
                speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / np.diff(t)
                cruise = np.clip(np.percentile(speed, 75), 4., 16.)
                duration = np.clip(extent / cruise, 30., 280.)
                # A sustained, nearly straight approach is more informative
                # than a remote or incorrect base, especially after a turn.
                recent_vec = last - recent[0]
                straightness = np.linalg.norm(recent_vec) / max(
                    1., np.linalg.norm(np.diff(recent, axis=0), axis=1).sum())
                if (straightness > 0.55 and np.linalg.norm(vel) > 2 and
                        np.dot(vel, goal - last) > 0 and extent < 600):
                    projected = last + vel * 65
                    if np.linalg.norm(projected - goal) > 250:
                        goal = projected
                        duration = 65.
                basis = "return_to_dwell"
            else:
                goal, duration, basis = last + np.clip(vel, -5, 5) * 15., 30., "damped_velocity"
            path = last + np.minimum(1., (h - t[-1]) / duration)[:, None] * (goal - last)
    # Limit each step, including the transition from the final observation.
    prev = last
    for i, duration in enumerate(np.diff(np.r_[t[-1], h])):
        delta = path[i] - prev
        path[i] = prev + delta * min(1., max_speed * duration / max(np.linalg.norm(delta), 1e-8))
        prev = path[i]
    return path, basis


def shared_dwell(histories):
    """Return a common base only if at least two active tracks visited it."""
    samples, ids = [], []
    for i, xy in enumerate(histories):
        part = xy[::max(1, len(xy) // 30)]
        samples.extend(part)
        ids.extend([i] * len(part))
    if len(set(ids)) < 2:
        return None
    p = np.asarray(samples)
    base, density = _mode(p)
    near = np.linalg.norm(p - base, axis=1) < 85
    if density < 0.12 or len(set(np.asarray(ids)[near])) < 2:
        return None
    return base
