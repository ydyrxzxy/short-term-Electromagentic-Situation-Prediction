"""Optional V1.1 trajectory corrections relative to the complete V1.0 forecast."""
from __future__ import annotations

import numpy as np

from .adaptive import H, bounded
from .selection import forest_gain, selector_in_domain

ACTIONS = ("hold", "cruise", "brake", "short_course", "home")
PROTECTED = {"confirmed_stop", "confirmed_site_change", "revisited_site",
             "phase_replay", "harmonic_holdout", "recent_harmonic", "fallback_hold"}


def _fit(a, p, speed):
    """Consensus over lines through the last fix, followed by a fit on inliers."""
    # a is time relative to the last observation, p is displacement from it.
    usable = a <= -9
    if usable.sum() < 3:
        return None
    slopes = p[usable] / a[usable, None]
    slopes = slopes[np.linalg.norm(slopes, axis=1) <= speed]
    slopes = np.vstack([slopes, np.zeros(2)])
    error = np.linalg.norm(p - slopes[:, None, :]*a[None, :, None], axis=2)
    agreement = np.clip(1 - (error/40.)**2, 0, 1) @ np.exp(a/90.)
    good = error[agreement.argmax()] <= 35
    if good.sum() < 5 or a[good][0] > -24:
        return None
    # A zero-intercept fit would amplify noise on the final observation.
    s, xy = a[good], p[good]
    z = s - s.mean()
    v = z @ (xy-xy.mean(0)) / (z @ z)
    bias = xy.mean(0) - v*s.mean()
    e = np.linalg.norm(p-bias-a[:, None]*v, axis=1)
    support = e <= 30
    if (np.linalg.norm(v) > speed or not support[-1] or support.sum() < 5
            or np.max(np.diff(a[support])) > 24):
        return None
    return v, bias, e, support


def _prior_reversal(a, xy, velocity):
    """Identify an earlier change of direction on the current corridor."""
    rate = np.linalg.norm(velocity)
    if rate < 1.5:
        return False
    direction = velocity / rate
    along = xy @ direction
    across = np.abs(xy @ np.array([-direction[1], direction[0]]))
    # Look for both directions before the recent fit. Require multiple
    # independent displacements rather than one pair of swapped locations.
    starts = np.arange(-570, -120, 30)
    left = np.searchsorted(a, starts)
    right = np.searchsorted(a, starts+30)
    dt = a[right]-a[left]
    dx = along[right]-along[left]
    same = ((dt >= 20) & (dt <= 40) & (across[left] < 40) & (across[right] < 40)
            & (np.abs(dx) >= .5*rate*dt) & (np.abs(dx) <= 1.5*rate*dt))
    return np.count_nonzero(same & (dx < 0)) >= 2 and np.count_nonzero(same & (dx > 0)) >= 2


def proposals(times, positions, anchor, base, basis, speed):
    """Build bounded alternatives using only the truncated, cleaned history."""
    if basis in PROTECTED or len(times) < 8 or times[-1] < -90:
        return None
    t = np.asarray(times, float)
    p = np.asarray(positions, float)
    origin = np.asarray(anchor, float)
    age = -t[-1]
    if t[-1] - t[0] < 45:
        return None
    # Sample at most 201 points even if timestamps arrive in bursts.
    idx = np.unique(np.searchsorted(t, t[-1] + np.arange(-600, 1, 3)))
    a = t[idx] - t[-1]
    xy = p[idx] - p[-1]
    recent = a >= -120
    fit = _fit(a[recent], xy[recent], speed)
    if fit is None:
        return None
    v, bias, residual, support = fit
    rate = np.linalg.norm(v)
    s = a[recent]
    valid = s[support]
    span = -valid[0]
    near = s >= -24
    move = np.linalg.norm(base-origin, axis=1)
    if rate < .6 and move.max() < 80:
        return None

    # Compare the full fit to an earlier segment of the same inliers.
    inliers = s[support]
    points = xy[recent][support]
    earlier = inliers <= -15
    if earlier.sum() < 3 or np.ptp(inliers[earlier]) < 12:
        return None
    z = inliers[earlier] - inliers[earlier].mean()
    previous = z @ points[earlier] / (z @ z)
    past_end = points[earlier].mean(0) - previous*inliers[earlier].mean()
    tail_error = np.linalg.norm(xy[recent][near] - past_end - s[near, None]*previous, axis=1)
    velocity_error = np.linalg.norm(previous-v)
    consistent = np.linalg.norm(xy-bias-a[:, None]*v, axis=1) < 40
    jumps = np.linalg.norm(np.diff(xy, axis=0), axis=1) > speed*np.diff(a)

    # Locate an early dwell site without absolute coordinates or source IDs.
    initial = xy[a <= a[0]+90]
    home = np.median(initial, axis=0)
    home_distance = np.linalg.norm(home)
    home_support = np.mean(np.linalg.norm(initial-home, axis=1) < 40)
    direction = v / max(rate, 1.e-6)
    toward = direction @ home / max(1., home_distance)
    elapsed = H + age
    cruise = p[-1] + bias + elapsed[:, None]*v
    brake = p[-1] + bias + (-60*np.expm1(-elapsed/60))[:, None]*v
    blend = np.clip((100-elapsed)/60, 0, 1)[:, None]
    short = base + blend*(cruise-base)
    arrival = np.minimum(1., elapsed * rate / max(1., home_distance))
    returning = p[-1] + arrival[:, None]*home
    hold = np.broadcast_to(origin, base.shape)
    paths = np.stack([bounded(path, origin, speed) for path in
                      (hold, cruise, brake, short, returning)])
    alignment = (base[[5, 17, -1]]-origin) @ direction / np.maximum(1., move[[5, 17, -1]])
    features = np.r_[
        np.log1p([age, rate, velocity_error, span, np.max(np.diff(valid)),
                  np.median(residual[support]), np.linalg.norm(bias),
                  np.median(tail_error), np.linalg.norm(past_end),
                  home_distance, move[5], move[17], move[-1], move.max(),
                  np.linalg.norm(base[5]-cruise[5]), np.linalg.norm(base[-1]-cruise[-1])]),
        alignment, support.mean(), support[near].mean(), consistent.mean(),
        consistent[a >= -300].mean(), jumps.mean(), home_support, toward,
        float(basis == "residence_filter"), float(basis == "return_to_dwell"),
    ]
    # Use the same candidate pool when fitting and deploying. Deployment also
    # requires sufficient duration and coverage for the selected action.
    moving = (rate >= .8 and age <= 40 and span >= 36 and support[near].mean() >= .5
              and velocity_error <= max(1., .4*rate) and np.median(tail_error) <= 35)
    eligible = np.array([rate < 1.5 and support[near].mean() >= .6,
                         moving and span >= 66 and age <= 15,
                         moving, moving and age <= 15,
                         moving and toward > .85 and home_support >= .6 and home_distance > 120])
    eligible &= np.max(np.linalg.norm(paths-base, axis=2), axis=1) >= 60
    if not eligible.any():
        return None
    coverage = support.mean()
    sustained = (span >= 60 and coverage >= .6 and np.max(np.diff(valid)) <= 15
                 and not _prior_reversal(a, xy, v))
    # A five-minute replacement requires at least as much observed history.
    # With a shorter history only allow a temporary course correction.
    full = sustained and -a[0] >= H[-1]
    stable_site = full and span >= 90 and coverage >= .7 and age <= 15
    reliable_return = full and span >= 75
    # The 120 s fit must also explain observations outside its fitting interval.
    # A single outbound leg is insufficient evidence for another 300 s of cruise.
    earlier_motion = (a >= -180) & (a < -120)
    long_course = (full and span >= 90 and earlier_motion.sum() >= 4
                   and consistent[earlier_motion].mean() >= .5)
    evidence = np.array([stable_site, long_course, full, sustained, reliable_return])
    return features, paths, eligible, evidence


def predict_gains(x, trees):
    # sklearn quantizes inputs to float32 but compares with float64 thresholds.
    # NumPy 2 otherwise rounds scalar thresholds to float32 near split boundaries.
    return forest_gain(x.astype(np.float32).astype(np.float64), trees)


def choose(options, model):
    """A positive predicted gain must exceed the margin after downside penalties."""
    x, paths, eligible, evidence = options
    if not selector_in_domain(x, model):
        return None
    gains = predict_gains(x, model["trees"])
    if gains.shape != (len(ACTIONS),) or not np.isfinite(gains).all():
        raise ValueError("invalid refinement scores")
    scores = np.where(eligible & evidence, gains, -np.inf)
    best = int(scores.argmax())
    if scores[best] <= model["margin"]:
        return None
    return paths[best], "refined_" + ACTIONS[best]
