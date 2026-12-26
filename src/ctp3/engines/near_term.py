"""RC2: locally supported alternatives with an exact return to the RC1 path."""
import numpy as np

from .adaptive import H, bounded
from .refinement import PROTECTED, _fit, predict_gains
from .selection import selector_in_domain

ACTIONS = ("pause", "continue", "slow", "curve")
END = 18  # 90 seconds on the submission grid


def reconnect(base, anchor, prefix, speed):
    """Blend into the original path and require a reachable, exact join."""
    out = base.copy()
    weight = np.clip((90-H[:END])/45, 0, 1)[:,None]
    desired = base[:END] + weight*(prefix-base[:END])
    segment = bounded(desired, anchor, speed)
    # If the fade needed excessive speed, start a straight bridge earlier.
    remaining = np.linalg.norm(segment[:-1]-base[END-1], axis=1)
    feasible = np.flatnonzero(remaining <= speed*(90-H[:END-1]))
    if not len(feasible):
        return out
    n = int(feasible[-1])+1
    out[:n] = segment[:n]
    out[n:END] = np.linspace(segment[n-1], base[END-1], END-n+1)[1:]
    return out


def _slope(t, p):
    z = t-t.mean()
    return z @ (p-p.mean(0)) / (z @ z)


def proposals(times, positions, anchor, base, basis, speed):
    if (len(times) < 7 or times[-1] < -20 or basis in PROTECTED
            or basis in {"confirmed_velocity","refined_cruise","refined_home"}):
        return None
    t = np.asarray(times, float)
    p = np.asarray(positions, float)
    # Use up to 46 actual observations. No interpolated fixes vote on motion.
    idx = np.unique(np.searchsorted(t, t[-1]+np.arange(-90,1,2)))
    a = t[idx]-t[-1]
    xy = p[idx]-p[-1]
    tail = a >= -44
    s, q = a[tail], xy[tail]
    fit = _fit(s,q,speed)
    if fit is None:
        return None
    v, bias, error, ok = fit
    b, r = s[ok], q[ok]
    if (ok.mean() < .5 or -b[0] < 24 or np.max(np.diff(b)) > 12
            or (b >= -12).sum() < 2):
        return None
    age = -t[-1]
    k = len(b)//2
    left, right = slice(0,k+1), slice(k,None)
    early, late = _slope(b[left],r[left]), _slope(b[right],r[right])
    rate = np.linalg.norm(v)
    diff = np.linalg.norm(late-early)
    late_rate = np.linalg.norm(late)
    speed_error = abs(late_rate-np.linalg.norm(early))
    along = v / max(rate,1.e-6)
    moving = (rate >= 1.2 and late_rate >= .6 and late_rate <= speed
              and diff <= max(2.5,rate*.65))
    pause = late_rate < 2.5 and np.ptp(r[b>=-12],axis=0).max() < 35
    if not (moving or pause):
        return None
    # Turn rate from consecutive velocity fits. Do not extrapolate more than
    # a quarter turn or use a heading change inferred from near-zero velocity.
    angle = np.arctan2(early[0]*late[1]-early[1]*late[0],early@late)
    omega = angle/(b[right].mean()-b[left].mean())
    turning = (moving and len(b)>=9 and .006 <= abs(omega) <= .06 and
               speed_error < .35*rate and np.median(error[ok]) < 10)
    h = H[:END]+age
    line = p[-1]+bias+h[:,None]*v
    slow = p[-1]+bias+(-24*np.expm1(-h/24))[:,None]*v
    curve = line
    if turning:
        heading = np.arctan2(late[1],late[0]) - omega*b[right].mean()
        turn = heading+np.clip(omega*h,-np.pi/2,np.pi/2)
        curve = p[-1]+late_rate/omega*np.column_stack([
            np.sin(turn)-np.sin(heading),np.cos(heading)-np.cos(turn)])
    origin = np.asarray(anchor, float)
    hold = np.broadcast_to(origin,line.shape)
    enabled = np.array([pause,moving,moving,turning])
    paths = np.stack([reconnect(base,origin,path,speed) if active else base
                      for active,path in zip(enabled,(hold,line,slow,curve))])
    gap = np.linalg.norm(paths[:,:END]-base[:END],axis=2)
    enabled &= gap.max(axis=1) >= 50.
    if not enabled.any():
        return None
    ref = base[[2,5,11,17]]-origin
    dist = np.linalg.norm(ref,axis=1)
    direction = ref @ along / np.maximum(1.,dist)
    consistency = np.linalg.norm(xy-bias-a[:,None]*v,axis=1) < 35
    jumps = np.linalg.norm(np.diff(xy,axis=0),axis=1) > speed*np.diff(a)
    # Keep ambiguous examples for fitting, but veto the change at inference.
    # Two different sources can each form a plausible short trajectory.
    reliable = jumps.mean() < .15 or ok.mean() >= 2/3
    features = np.r_[
        np.log1p([age,rate,late_rate,diff,speed_error,-b[0],np.max(np.diff(b)),
                  np.linalg.norm(bias),np.median(error[ok]),np.max(error[ok]),
                  np.linalg.norm(r[-1]-r[0]),np.median(np.diff(a))]),
        np.log1p(dist), direction, np.log1p(gap.max(axis=1)),
        ok.mean(),consistency.mean(),jumps.mean(),abs(angle),
        float(basis == "residence_filter"),float(basis == "return_to_dwell"),
        float(basis.startswith("refined_"))]
    return features,paths,enabled,reliable


def choose(options, model):
    x, paths, enabled, reliable = options
    if not reliable or not enabled.any() or not selector_in_domain(x,model):
        return None
    gain = predict_gains(x,model["trees"])
    if gain.shape != (len(ACTIONS),) or not np.isfinite(gain).all():
        raise ValueError("invalid near-term scores")
    scores = np.where(enabled,gain,-np.inf)
    i = int(scores.argmax())
    if scores[i] <= model["margin"]:
        return None
    if not np.isfinite(paths[i]).all():
        raise ValueError("nonfinite near-term path")
    return paths[i], "near_" + ACTIONS[i]
