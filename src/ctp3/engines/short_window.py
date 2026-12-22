"""Causal, weight-free predictors for the competition's short history."""
from __future__ import annotations

import numpy as np

from .motion_selection import choose_course, recent_stop, residence_center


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
    if noise < 1.5 and len(y) >= 6 and np.max(abs(y-center)) <= 5*noise:
        # Stabilise narrow-band levels without smoothing a sustained step.
        if abs(np.median(y[-3:])-center) < noise:
            level = 0.5 * (level + np.mean(np.clip(y, center-2*noise, center+2*noise)))
    # Compare two complete five-minute blocks. Avoid replaying narrow spikes
    # or treating a shift in the block average as seasonality.
    if len(y) >= 10 and noise >= 1.:
        previous, latest = y[-10:-5], y[-5:]
        if (np.min([previous.std(), latest.std()]) > .5
                and abs(previous.mean() - latest.mean()) < 1.
                and np.corrcoef(previous, latest)[0, 1] > .4):
            phase = (previous + latest) / 2
            if phase.max() - center > 3 * noise:
                if np.all(latest[-2:] < center) and abs(np.diff(latest[-2:])[0]) < noise:
                    level = latest[-2:].mean()
            else:
                correction = np.clip(phase - level, -4., 4.)
                return level + .5 * correction[(h-1) % 5], noise, "damped_cycle"
    return np.full(steps, level), noise, "robust_level"


def shared_field_forecast(values, steps=5):
    """Pool synchronized grids only if the common change wins on held-out minutes."""
    y = np.asarray(values, float)
    if len(y) < 3 or y.shape[1] < 9:
        return None
    differences = np.diff(y, axis=1)
    common = np.median(differences, axis=0)
    if np.std(common) < .5 or np.median(abs(differences-common)) > .5 * np.std(common):
        return None

    def pooled(history, count):
        signal = np.median(history-history[:, :1], axis=0)
        offsets = np.median(history-signal, axis=1)
        return offsets[:, None] + field_forecast(signal, count)[0]

    validation = y[:, :-3]
    independent = np.array([field_forecast(row, 3)[0] for row in validation])
    def score(path):
        error = abs(y[:, -3:]-path)
        return np.sum(error <= 3) + np.sum(error <= 6)

    candidate = pooled(validation, 3)
    if score(candidate) <= score(independent):
        return None
    return pooled(y, steps)


def duty_forecast(values, steps=5, prior=None, times=None):
    """Estimate duty in percent. Never manufacture transitions from an aggregate."""
    y = np.asarray(values, float)
    if len(y) == 1:
        level = y[0]
        if prior is not None and abs(prior - level) > 3.:
            # Limit cross-channel influence to two percentage points.
            weight = min(1., level / 15., (100. - level) / 15.)
            level += np.clip((prior - level) / 6., -2., 2.) * weight
        return np.full(steps, level), 3., "snapshot_shrinkage" if prior is not None else "snapshot"
    med = np.median(y)
    sigma = max(0.5, 1.4826 * np.median(abs(y - med)))
    # A two-state chain is useful for intermittent sources with well separated
    # regimes. Use a smoothed transition matrix and the actual state means.
    cuts = np.sort(y)
    gap = np.argmax(np.diff(cuts))
    state = (y > cuts[gap]).astype(int)
    consecutive = times is None or (times[-1] == 0 and np.all(np.diff(times) == 1))
    if consecutive and len(y) >= 8:
        # A repeating run of several ON/OFF minutes carries phase information
        # that a memoryless two-state chain cannot preserve.
        for period in range(3, len(y)//2+1):
            cycle = y[-period:]
            repeating = np.array_equal(state[period:], state[:-period])
            if (repeating and np.diff(cuts)[gap] >= 10
                    and np.any(np.diff(state[-period:]) == 0)
                    and np.bincount(state, minlength=2).min() >= 2):
                typical = [np.median(y[index::period]) for index in range(period)]
                return np.take(typical, (len(y)+np.arange(steps)) % period), sigma, "duration_cycle"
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
    if (len(y) >= 5 and med >= 90 and y[-1] >= med and y[-2] >= 90
            and len(upper) >= 0.6*len(y) and np.max(y) >= 99):
        level = 0.5 * (level + np.mean(upper))
    if consecutive and len(y) >= 8 and med < 40 and np.max(y) < 50:
        # For intermittent traffic prefer the latest local baseline. After a
        # sustained recovery, use a damped increment to avoid overshooting.
        change = np.diff(y[-4:])
        if np.all(change > 0) and y[-1] > med and y[-4] < med:
            level = min(y.max() + sigma, y[-1] + .5 * np.median(change))
        else:
            level = .5 * (level + np.median(y[-3:]))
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


def _recent_reversal(t, xy, h, hub=None):
    """Fit a return leg only if both sides of the turn follow the same corridor."""
    if len(t) < 20:
        return None
    velocity = (xy[-1] - xy[-5]) / (t[-1] - t[-5])
    speed = np.linalg.norm(velocity)
    if not 2 <= speed <= 25:
        return None
    direction = velocity / speed
    along = (xy - xy[-1]) @ direction
    peak = len(t) - 16 + np.argmin(along[-16:])
    if peak < 10 or peak > len(t)-4 or along[peak] > -55:
        return None
    # Walk back along the outbound leg until it stops or turns.
    start = peak
    while start > 0 and t[start]-t[start-1] <= 12:
        step = np.linalg.norm(xy[start]-xy[start-1])
        if step > 100 or along[start-1] < along[start]-10 or (peak-start > 8 and step < 3):
            break
        start -= 1
    route = xy[start:peak+1][::-1]
    if len(route) < 10 or along[start] < 120:
        return None
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(route,axis=0),axis=1))]
    if arc[-1] > 1.25 * (along[start]-along[peak]):
        return None
    near = np.argmin(np.linalg.norm(route - xy[-1],axis=1))
    if np.linalg.norm(route[near]-xy[-1]) > 65:
        return None
    elapsed = h - t[-1]
    distance = arc[near] + elapsed*speed
    path = np.column_stack([np.interp(distance, arc, col) for col in route.T])
    if hub is None:
        return path
    # When the logged route ends short of the base, allow a slower final
    # approach. Longer unobserved legs need stronger evidence of direction.
    remaining = hub - route[-1]
    gap = np.linalg.norm(remaining)
    covered = np.linalg.norm(route[-1] - xy[-1])
    if 100 < gap < 2 * covered and remaining @ direction > .75 * gap:
        arrival = (arc[-1] - arc[near]) / speed
        if gap > covered:
            arrival += gap / speed
        else:
            distance = arc[near] + elapsed * speed * .9
            path = np.column_stack([np.interp(distance, arc, col) for col in route.T])
            arrival /= .9
        progress = np.clip((elapsed-arrival) * .75 * speed / gap, 0, 1)
        path += progress[:, None] * remaining
    return path


def _closed_loop(t, xy, h):
    """Match recent arcs to a previous lap, allowing a change in lap speed."""
    if len(t) < 21:
        return None
    dt = np.diff(t)
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / dt
    gaps = np.flatnonzero((dt > 10) | (speed > 30))
    start = gaps[-1] + 1 if len(gaps) else 0
    span = t[-1] - t[start]
    lags = np.arange(60., min(240., span / 1.5) + 0.1, 2.)
    if not len(lags):
        return None
    def sample(offset):
        return np.stack([np.interp(t[-1]+offset, t, col) for col in xy.T], axis=-1)
    lag, rate = np.meshgrid(lags, np.arange(.65, 1.36, .05))
    # Compare equal fractions of a lap, including tangent continuity at closure.
    offsets = -lag[..., None] * np.linspace(0., .55, 15)
    earlier = offsets * rate[..., None] - lag[..., None]
    error = np.linalg.norm(sample(offsets) - sample(earlier), axis=-1)
    loss = error.mean(-1) + .4 * error[..., 0] + 15 * abs(rate-1)
    loss[earlier[..., -1] < -span] = np.inf
    best = np.unravel_index(loss.argmin(), loss.shape)
    period = lag[best]
    lap = sample(np.linspace(-period, 0., 41))
    center = lap[:-1].mean(0)
    major, minor = np.linalg.svd(lap[:-1]-center, compute_uv=False) / np.sqrt(40)
    if (major < 40 or minor < .18 * major or loss[best] > min(60, .5 * major)
            or np.max(error[best]) > .65 * major):
        return None
    # Correct a small seam mismatch and damp accumulated phase uncertainty.
    elapsed = h - t[-1]
    lap += np.linspace(1, 0, len(lap))[:, None]*(xy[-1]-lap[0])
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(lap,axis=0),axis=1))]
    window = min(30., period/3)
    recent = sample(np.linspace(-window, 0, 7))
    cruise = np.linalg.norm(np.diff(recent,axis=0),axis=1).sum()/window
    nominal = arc[-1] / period
    if not .45 * nominal <= cruise <= 1.8 * nominal:
        return None
    pace = .5 * (cruise + nominal * rate[best])
    phase = (elapsed * pace) % arc[-1]
    path = np.column_stack([np.interp(phase, arc, col) for col in lap.T])
    confidence = np.exp(-loss[best]/major * (elapsed/period)**2 * .4)
    return center + confidence[:, None]*(path-center)


def motion_forecast(times, positions, future, max_speed=50., hub=None):
    """Predict at requested seconds using exclusively observations at t <= 0."""
    t, xy, h = np.asarray(times, float), np.asarray(positions, float), np.asarray(future, float)
    if (t.ndim != 1 or h.ndim != 1 or not len(t) or not len(h) or xy.shape != (len(t), 2)
            or not all(np.isfinite(v).all() for v in (t, xy, h, max_speed))
            or t[-1] > 0 or np.any(np.diff(t) <= 0)
            or np.any(h <= 0) or np.any(np.diff(h) <= 0) or max_speed <= 0):
        raise ValueError("motion requires sorted, unique history and positive horizons")
    # Estimate residence before decimation. Alternating fixes can otherwise
    # lock to the 5 s sample phase and make a transient location look stable.
    fix = recent_stop(t, xy, max_speed)
    fix_method = "confirmed_stop"
    if fix is None and len(t) >= 100:
        speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / np.diff(t)
        if np.mean(speed[-100:] > max_speed) >= 0.15:
            sample = xy[-600:]
            # Count neighbours of candidate fixes in bounded memory.
            candidates = sample[::max(1,len(sample)//80)]
            near = np.linalg.norm(candidates[:,None] - sample[None,:],axis=2) < 85
            cluster = near[near.sum(axis=1).argmax()]
            if cluster.mean() >= 0.35 and cluster[-100:].mean() >= 0.25:
                fix = residence_center(sample, np.median(sample[cluster],axis=0))
                fix_method = "residence_filter"
    # Downsample high-rate receivers without mixing future samples into history.
    idx = np.unique(np.r_[np.searchsorted(t, np.arange(t[0], t[-1], 5)), len(t)-1])
    t, xy = t[idx][-121:], xy[idx][-121:]
    last = xy[-1]
    path = _periodic(t, xy, h)
    basis = "harmonic_holdout"
    if path is None and len(t) >= 60:
        for length in (70, 54, 42):
            if length >= len(t):
                continue
            tail = xy[-length:]
            if np.max(np.linalg.norm(np.diff(tail,axis=0),axis=1)) > 150:
                continue
            # Near-collinear oscillations may be a single reversal. A local
            # orbit must exhibit measurable extent along two independent axes.
            major, minor = np.linalg.svd(tail-tail.mean(0), compute_uv=False)
            if minor < 0.12 * major:
                continue
            path = _periodic(t[-length:], tail, h)
            if path is not None:
                basis = "recent_harmonic"
                break
    if path is None:
        loop = _closed_loop(t, xy, h)
        if loop is not None:
            path, basis = loop, "phase_replay"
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
        reverse = _recent_reversal(t, xy, h, hub)
        if reverse is not None and hub is not None:
            # Do not turn an outbound excursion into a long trip away from
            # a shared dwell site solely because of a short change in heading.
            if np.linalg.norm(reverse[-1]-hub) > np.linalg.norm(last-hub) + 100:
                reverse = None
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
                # A stale fix in a compact area can cover several previously
                # visited sites if their bounding box fits inside a 100 m ball.
                if t[-1] < -60 and np.linalg.norm(np.ptp(xy, axis=0)) <= 200:
                    anchor = (xy.min(axis=0) + xy.max(axis=0)) / 2
            elif hub is not None and np.linalg.norm(hub-last) < 150 and vel @ (hub-last) > 0:
                if np.mean(np.linalg.norm(xy-hub, axis=1) < 100) >= .25:
                    anchor = .5 * (anchor + hub)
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
                travelled = np.linalg.norm(np.diff(patrol, axis=0), axis=1).sum()
                outbound = np.linalg.norm(last-patrol[0]) > .4 * travelled
                if (outbound and t[-1]-t[-3] <= 12
                        and np.max(np.linalg.norm(xy[-3:]-last, axis=1)) < 10):
                    goal = last
                elif hub is not None and np.linalg.norm(last-hub) < 100:
                    goal = .5 * (goal + hub)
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
                        # For a re-accelerating approach, blend in the newest
                        # reliable heading and reach the projected site sooner.
                        fast = (last - xy[-3]) / (t[-1] - t[-3])
                        ratio = np.linalg.norm(fast) / np.linalg.norm(vel)
                        if (1.2 < ratio < 3 and np.linalg.norm(fast) <= max_speed
                                and fast @ vel > .9 * np.linalg.norm(fast) * np.linalg.norm(vel)):
                            heading = (fast + vel) / np.linalg.norm(fast + vel)
                            projected = last + heading * np.linalg.norm(vel) * 70.
                            duration = np.linalg.norm(projected-last) / np.linalg.norm(fast)
                        else:
                            duration = 65.
                        goal = projected
                basis = "return_to_dwell"
            else:
                goal, duration, basis = last + np.clip(vel, -5, 5) * 15., 30., "damped_velocity"
            elapsed = h - t[-1]
            if basis == "return_to_dwell" and extent > 200:
                # A stop away from base is evidence against instant departure.
                stopped = np.flatnonzero(np.linalg.norm(xy-last, axis=1) > 12)
                if len(stopped):
                    pause = t[-1] - t[stopped[-1]+1]
                    if pause >= 10 and np.max(np.diff(t[stopped[-1]:])) <= 10:
                        wait = np.clip(2 * pause, 40., 60.)
                        elapsed = np.maximum(0., elapsed - wait)
                        duration = max(duration, extent / 7.)
                        basis = "paused_return"
            path = last + np.minimum(1., elapsed / duration)[:, None] * (goal - last)
    if fix is not None:
        path, basis = np.tile(fix, (len(h),1)), fix_method
    elif basis in {"patrol_center", "dwell_cluster", "return_to_dwell", "damped_velocity"} and len(t) >= 5:
        # Retain a sustained local course until the longer-term model takes over.
        dt = np.diff(t[-5:])
        v = np.diff(xy[-5:],axis=0) / dt[:,None]
        drift = np.median(v,axis=0)
        speed = np.linalg.norm(drift)
        if (np.max(dt) <= 10 and 1 < speed <= max_speed and
                np.max(np.linalg.norm(v-drift,axis=1)) < .5 * speed):
            elapsed = h - t[-1]
            weight = np.exp(-(elapsed / 35.)**2)[:,None]
            path += weight * (last + elapsed[:,None]*drift - path)
        path, course = choose_course(t, xy, h, path)
        if course:
            basis = "validated_" + course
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
