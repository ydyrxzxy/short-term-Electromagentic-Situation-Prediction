"""Short-history route candidates, scored only on observed portions of the track."""
import numpy as np


def _courses(t, xy, elapsed):
    """Build comparable stationary, linear and coordinated-turn forecasts."""
    paths = {"hold": np.broadcast_to(xy[-1], (len(elapsed), 2))}
    if len(t) < 5 or np.max(np.diff(t[-5:])) > 10:
        return paths
    velocity = np.diff(xy[-5:], axis=0) / np.diff(t[-5:])[:, None]
    speeds = np.linalg.norm(velocity, axis=1)
    speed = np.median(speeds)
    if speed < 1 or speed > 35 or np.max(abs(speeds-speed)) > .35 * speed:
        return paths
    heading = np.unwrap(np.arctan2(velocity[:, 1], velocity[:, 0]))
    if np.ptp(heading) < .35:
        paths["linear"] = xy[-1] + elapsed[:, None] * np.median(velocity, axis=0)
    mid = (t[-5:-1] + t[-4:]) * .5
    rates = np.diff(heading) / np.diff(mid)
    omega = np.median(rates)
    if .008 < abs(omega) < .25 and np.max(abs(rates-omega)) < .4 * abs(omega):
        angle = heading[-1] + omega * (t[-1] - mid[-1])
        end = angle + omega * elapsed
        paths["turn"] = xy[-1] + speed / omega * np.column_stack(
            (np.sin(end)-np.sin(angle), np.cos(angle)-np.cos(end)))
    return paths


def _credit(path, actual):
    error = np.linalg.norm(path - actual, axis=1)
    return np.mean(np.clip((300 - error) / 200, 0, 1))


def _best_course(t, xy, current, low, high):
    scores = {name: [] for name in current if name != "hold"}
    seen = set()
    for cutoff in np.arange(t[-1] - high, t[0] + 20, -30):
        n = np.searchsorted(t, cutoff, side="right")
        # A long gap can otherwise give a single observation multiple votes.
        if n in seen or cutoff - t[n-1] > 10:
            continue
        seen.add(n)
        offsets = t[n:] - t[n-1]
        valid = (offsets > low) & (offsets <= high)
        if valid.sum() < (high - low) / 10:
            continue
        paths = _courses(t[:n], xy[:n], offsets[valid])
        actual = xy[n:][valid]
        hold = _credit(paths["hold"], actual)
        for name in scores.keys() & paths.keys():
            scores[name].append((_credit(paths[name], actual), hold))
    winners = {}
    for name, pairs in scores.items():
        if len(pairs) >= 3:
            score, hold = np.mean(pairs, axis=0)
            if score >= .85 and score > hold + .1:
                winners[name] = score
    return max(winners, key=winners.get, default=None)


def choose_course(t, xy, h, fallback):
    """Require repeated wins over holding, using a separate score per horizon."""
    elapsed = h - t[-1]
    current = _courses(t, xy, elapsed)
    if len(current) < 2 or t[-1] - t[0] < 180 or t[-1] < -10:
        return fallback, None
    chosen = None
    end = 0
    for low, high in ((0, 30), (30, 120), (120, 300)):
        if elapsed[-1] <= low:
            break
        best = _best_course(t, xy, current, low, high)
        if not best or (chosen and best != chosen):
            break
        chosen = best
        end = high
    if not chosen:
        return fallback, None
    # Fade from the last supported leg toward the original route.
    weight = np.clip((elapsed - end) / 30, 0., 1.)[:, None]
    return (1 - weight) * current[chosen] + weight * fallback, chosen


def recent_stop(t, xy, max_speed):
    """Confirm a sustained new fix after an abrupt change in reported position."""
    if len(t) < 6:
        return None
    outside = np.flatnonzero(np.linalg.norm(xy - xy[-1], axis=1) > 10.)
    if not len(outside):
        return None
    previous = outside[-1]
    first = previous + 1
    if (len(t) - first < 5 or t[-1] - t[first] < 20
            or np.max(np.diff(t[first:])) > 10):
        return None
    jump = np.linalg.norm(xy[first] - xy[previous])
    if jump <= max(100., max_speed * (t[first] - t[previous])):
        return None
    return np.median(xy[first:], axis=0)


def residence_center(sample, anchor):
    """Optimise threshold credit near the dominant fix, ignoring distant outliers."""
    delta = sample - anchor
    distances = np.linalg.norm(delta, axis=1)
    nearby = delta[(distances > 100) & (distances < 300)]
    if len(nearby) < .1 * len(sample):
        return anchor
    direction = np.median(nearby, axis=0)
    length = np.linalg.norm(direction)
    if length < 50:
        return anchor
    candidates = anchor + np.arange(0, 41, 10)[:, None] * direction/length
    error = np.linalg.norm(sample[:, None] - candidates, axis=2)
    score = np.clip((300-error)/200, 0, 1).mean(0)
    best = score.argmax()
    return candidates[best] if score[best] > score[0] + .025 else anchor
