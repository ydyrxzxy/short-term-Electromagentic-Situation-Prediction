"""Causal motion candidates and horizon-specific selection, NumPy only."""
from __future__ import annotations

import numpy as np

from .selection import forest_gain, guarded_motion, selector_in_domain

BANDS = (0, 30, 90, 180, 300)
OPTIONS = ("baseline", "hold", "drift", "linear", "repeat")
H = np.arange(5., 301., 5.)


def imm_velocity(t, p):
    """Three interacting filters with shared isotropic covariance per spatial axis.

    The two columns are independent observations with a common mode. Position
    and velocity mix before each variable-time Kalman update.
    """
    dt = np.diff(t)
    vel = np.diff(p, axis=0)/dt[:, None]
    noise = np.clip(np.median(np.linalg.norm(np.diff(vel, axis=0), axis=1))
                    * np.median(dt)/2.5, .5, 25.)
    accel = np.clip(np.median(np.linalg.norm(np.diff(vel, axis=0),axis=1)/dt[1:]), .25, 4.)
    prob = np.array([.3, .5, .2])
    means = np.tile(np.stack([p[0], vel[0]]), (3,1,1))
    cov = np.tile(np.diag([noise**2, 25.]), (3,1,1))
    # Stationary, nearly constant velocity, and high process-noise motion.
    scale = np.array([.04, .07, accel])
    for delta, point in zip(dt, p[1:]):
        persistence = np.exp(-delta/50)
        transition = persistence*np.eye(3) + (1-persistence)*np.array([.35,.45,.20])
        prior = prob @ transition
        mix = (prob[:,None]*transition/prior).T
        mu = np.einsum("ji,ikl->jkl", mix, means)
        d = means[None] - mu[:,None]
        mixture = np.einsum("ji,jikl->jkl", mix, cov[None]+d@d.swapaxes(-1,-2)/2)
        decay = np.exp(-delta/1.5)
        f = np.array([[[1,1.5*(1-decay)],[0,decay]], [[1,delta],[0,1]], [[1,delta],[0,1]]])
        g = np.array([delta**2/2, delta])
        cov = f @ mixture @ f.swapaxes(-1,-2) + scale[:,None,None]**2*np.outer(g,g)
        means = f @ mu
        err = point-means[:,0]
        var = cov[:,0,0]+noise**2
        gain = cov[:,:,0]/var[:,None]
        means += gain[:,:,None]*err[:,None,:]
        cov -= gain[:,:,None]*cov[:,None,0,:]
        logp = np.log(prior/var) - .5*np.sum(err**2,axis=1)/var
        prob = np.exp(logp-logp.max())
        prob /= prob.sum()
    return prob @ means[:,1], prob, noise


def repeat_path(t, p, future):
    """Replay a matched complete earlier route after a repeated approach."""
    available = t[-1]-t[0]
    if available < 150 or np.max(np.diff(t)) > 15:
        return None
    grid = np.arange(0, -available-1.e-6, -5.)[::-1]+t[-1]
    pos = np.column_stack([np.interp(grid,t,c) for c in p.T])
    width = 13
    suffix = pos[-width:]
    span = np.linalg.norm(np.ptp(suffix,axis=0))
    if span < 60:
        return None
    lags = np.arange(width, len(grid)//2+1)
    if not len(lags):
        return None
    reference = pos[-np.arange(width,0,-1)[None,:]-lags[:,None]]
    error = np.linalg.norm(reference-suffix,axis=2)
    loss = np.mean(error,axis=1) + error[:,-1]*.5
    i = loss.argmin()
    lag = lags[i]
    # Matching a single turn is insufficient. Require two similar full laps.
    if loss[i] > min(40,span*.2) or np.mean(np.linalg.norm(
            pos[-2*lag:-lag]-pos[-lag:],axis=1)) > min(55,span*.25):
        return None
    phase = (future-t[-1]) % (5*lag)
    lap = pos[-lag-1:].copy()
    lap += np.linspace(1,0,len(lap))[:,None]*(lap[-1]-lap[0])
    return np.column_stack([np.interp(phase,np.arange(lag+1)*5,c) for c in lap.T])


def bounded(path, anchor, speed):
    result = np.array(path, float, copy=True)
    if np.max(np.linalg.norm(np.diff(np.vstack([anchor,result]),axis=0),axis=1)) <= 5*speed:
        return result
    prev = anchor
    for i, point in enumerate(result):
        delta = point-prev
        result[i] = prev + delta*min(1.,5*speed/max(np.linalg.norm(delta),1.e-8))
        prev = result[i]
    return result


def align_start(times, positions, path, basis, speed, acceleration):
    """Respect the five-second grid, including the boundary after a gap."""
    anchor = np.asarray(positions[-1], float)
    age = -times[-1]
    delta = path[0] - anchor
    distance = np.linalg.norm(delta)
    boundary = None
    if distance > 5*speed and age > 0 and basis == "confirmed_velocity":
        # Only a confirmed straight course supports projecting a missing fix.
        boundary = anchor + delta * min(age / (age+5), age*speed/distance)
        anchor = boundary
    elif distance >= 5*speed-1.e-6 and age <= 10:
        # A distant dwell site can pull a track back at top speed immediately.
        # Limit the initial change of velocity if the recent course is credible.
        dt = times[-1] - np.asarray(times)
        recent = (dt >= 3) & (dt <= 15)
        if recent.sum() >= 3:
            velocities = (anchor-np.asarray(positions)[recent])/dt[recent,None]
            velocity = np.median(velocities, axis=0)
            consistent = np.linalg.norm(velocities-velocity, axis=1) <= 5
            if consistent.all() and np.linalg.norm(velocity) <= speed:
                change = delta - 5*velocity
                limit = acceleration * 5 * (age+2.5)
                path = path.copy()
                path[0] = anchor + 5*velocity + change*min(1.,limit/max(np.linalg.norm(change),1.e-8))
    return bounded(path, anchor, speed), boundary


def recover_course(times, positions, path, speed):
    """Check a possible false return to an old site against a held-out tail."""
    t = np.asarray(times, float)
    if len(t) < 10 or t[-1] < -10 or t[-1] - t[0] < 75:
        return None
    # One fix per three seconds bounds pairwise cost and limits burst influence.
    index = np.unique(np.searchsorted(t, t[-1] + np.arange(-105, 1, 3)))
    a = t[index] - t[-1]
    p = np.asarray(positions, float)[index]
    n = np.searchsorted(a, -20, side="right")
    if n < 7 or len(a)-n < 3 or a[n-1]-a[0] < 50:
        return None
    i, j = np.triu_indices(n, 1)
    spans = a[j]-a[i]
    far = spans >= 25
    if far.sum() < 6:
        return None
    # Median long-baseline slopes resist individual swapped fixes. The final
    # twenty seconds play no role in fitting velocity or position.
    v = np.median((p[j[far]]-p[i[far]]) / spans[far, None], axis=0)
    rate = np.linalg.norm(v)
    if not 1.5 <= rate <= speed:
        return None
    intercept = np.median(p[:n]-a[:n,None]*v, axis=0)
    good = np.linalg.norm(p-intercept-a[:,None]*v, axis=1) <= 20
    if (not good[-1] or good[:n].mean() < .7 or good[n:].mean() < .7
            or np.max(np.diff(a[good])) > 15 or np.ptp(a[good]) < 75):
        return None
    elapsed = H - t[-1]
    line = p[-1] + elapsed[:,None]*v
    # Only repair a contradictory near-term heading. Keep the long forecast.
    if (path[5]-p[-1]) @ v > 0 or np.linalg.norm(line[5]-path[5]) <= 100:
        return None
    weight = np.clip((75-elapsed)/45, 0, 1)[:,None]
    return path + weight*(line-path)


def candidates(times, positions, base, speed):
    t, p = np.asarray(times,float), np.asarray(positions,float)
    hold = np.broadcast_to(p[-1],base.shape)
    fallback, rule = guarded_motion(t,p,(None,dict(baseline=base,hold=hold)),{"rule_only":True})
    if rule != "baseline" or len(t)<6 or t[-1]<-10:
        return fallback, rule, None
    # Avoid interpolation across gaps or impossible jumps when estimating velocity.
    gaps = np.flatnonzero((np.diff(t)>15) | (np.linalg.norm(np.diff(p,axis=0),axis=1)>speed*np.diff(t)))
    start = gaps[-1]+1 if len(gaps) else 0
    t, p = t[start:], p[start:]
    if len(t)<6 or t[-1]-t[0]<40:
        return base, rule, None
    j = np.unique(np.r_[np.searchsorted(t, np.arange(t[-1]-100,t[-1],5.)),len(t)-1])
    a, b = t[j], p[j]
    if len(j)<5 or np.max(np.linalg.norm(b-b[-1],axis=1)) < 20:
        return base, rule, None
    velocity, prob, noise = imm_velocity(a,b)
    rate = np.linalg.norm(velocity)
    if not np.isfinite(rate) or rate > speed:
        return base, rule, None
    # Blend the recent filter state with a long-window fit when straight.
    z = a-a.mean()
    slope = z @ (b-b.mean(0)) / (z @ z)
    residual = np.linalg.norm(b-b.mean(0)-z[:,None]*slope,axis=1)
    direct = np.linalg.norm(b[-1]-b[0])/max(1.,np.linalg.norm(np.diff(b,axis=0),axis=1).sum())
    recent = np.linalg.norm(b[-1]-b[-min(4,len(b))])
    drift = p[-1]+(-75*np.expm1(-H/75))[:,None]*velocity
    line = p[-1]+H[:,None]*(slope*.8+velocity*.2)
    repeat = repeat_path(t,p,H)
    paths = np.stack([base, hold, drift, bounded(line,p[-1],speed),
                      base if repeat is None else bounded(repeat,p[-1],speed)])
    move = np.linalg.norm(base-p[-1],axis=1)
    features = np.r_[prob, np.log1p([rate,noise,np.linalg.norm(slope),np.mean(residual),
                          np.linalg.norm(slope-velocity),recent,np.max(move),move[5],move[17],
                          np.linalg.norm(line[-1]-base[-1])]),direct,
                     float(repeat is not None), (a[-1]-a[0])/100]
    return base, rule, (features, paths)


def supported(t, p, chosen, speed):
    """Check only the proposed bands against earlier held-out observations."""
    from .short_window import motion_forecast

    t, p = np.asarray(t, float), np.asarray(p, float)
    if np.any(np.diff(t) == 0):
        # An exact repeat is one observation. Omit conflicting timestamps from
        # both sides of a holdout, never resolve them using a later position.
        starts = np.r_[0, np.flatnonzero(np.diff(t)) + 1]
        low = np.minimum.reduceat(p, starts, axis=0)
        high = np.maximum.reduceat(p, starts, axis=0)
        valid = starts[np.all(low == high, axis=1)]
        if len(valid) < 6:
            return np.zeros_like(chosen)
        t, p = t[valid], p[valid]
    keep = chosen.copy()
    cache = {}
    for lo, hi in zip(BANDS, BANDS[1:]):
        band = (H>lo)&(H<=hi)
        index = chosen[band][0]
        if not index:
            continue
        gains = []
        # Disjoint target intervals within a horizon. No future observation
        # influences a historical fit, including any target at the cutoff.
        for j in range(3):
            cutoff = t[-1]-hi-j*(hi-lo)
            if cutoff-t[0] < 90:
                break
            n = np.searchsorted(t,cutoff,side="right")
            a = t[:n]-cutoff
            b = p[:n]
            if len(a)<6 or a[-1]<-10 or np.any(np.diff(a)<=0):
                continue
            actual = (t>cutoff+lo)&(t<=cutoff+hi)
            if actual.sum()<max(3,(hi-lo)/10):
                continue
            if cutoff not in cache:
                original = motion_forecast(a,b,H,max_speed=speed)[0]
                cache[cutoff] = candidates(a,b,original,speed)[2]
            opts = cache[cutoff]
            if opts is None:
                continue
            def score(path):
                series = np.vstack([b[-1],path])
                pred = np.column_stack([np.interp(t[actual]-cutoff, np.r_[0,H], col)
                                        for col in series.T])
                return np.mean(np.clip((300-np.linalg.norm(pred-p[actual],axis=1))/200,0,1))
            gains.append(score(opts[1][index])-score(opts[1][0]))
        if len(gains)<2 or np.mean(gains)<.03 or min(gains)<-.05:
            keep[band] = 0
    return keep


def forecast(times, positions, base, speed, model, *, history=None):
    fallback, rule, options = candidates(times, positions, base, speed)
    if options is None:
        return fallback, rule
    x, paths = options
    chosen = np.zeros(len(H),int)
    if model and selector_in_domain(x, model):
        gain = forest_gain(x.astype(np.float32),model["trees"]).reshape(len(BANDS)-1,len(OPTIONS)-1)
        if not np.isfinite(gain).all():
            raise ValueError("non-finite motion selector scores")
        for scores, lo, hi in zip(gain, BANDS, BANDS[1:]):
            winner = int(np.argmax(scores))+1
            if scores[winner-1] > model["margin"]:
                chosen[(H>lo)&(H<=hi)] = winner
    # Require actual movement evidence to replace an existing path.
    if x[8] < np.log1p(15) or x[0] > .7:
        chosen[:] = 0
    if not chosen.any() and x[14] and np.max(np.linalg.norm(paths[4]-base,axis=1)) > 100:
        chosen[:] = 4
    if history is not None and chosen.any():
        chosen = supported(*history, chosen, speed)
        # A lone short intervention creates two changes of course. Demand
        # support over at least a minute before deviating from the base.
        if np.count_nonzero(chosen)*5 < 60:
            chosen[:] = 0
    if not chosen.any():
        return base, rule
    result = paths[chosen,np.arange(len(H))].copy()
    for i in np.flatnonzero(np.diff(chosen))+1:
        n = min(6,len(H)-i)
        result[i:i+n] += np.linspace(1,0,n)[:,None]*(paths[chosen[i-1],i]-result[i])
    return bounded(result,np.asarray(positions[-1]),speed), "adaptive_" + "_".join(
        OPTIONS[i] for i in chosen[np.r_[True,np.diff(chosen)!=0]])


def vertical(times, values, offsets, default):
    """Damp a climb only when it extrapolated accurately into the recent tail."""
    out = [default]*len(offsets)
    valid = [(s,v) for s,v in zip(times,values) if v is not None and s >= -90]
    if len(valid)<8:
        return out
    a,b = np.array(valid).T
    if a[-1]<-5 or np.ptp(a)<30 or np.max(np.diff(a))>15 or b.min()<0 or b.max()>200:
        return out
    def line(t,y):
        z = t-t.mean()
        slope = z @ (y-y.mean())/(z @ z)
        return slope, y.mean()-slope*t.mean()
    k = len(a)*2//3
    slope, intercept = line(a[:k],b[:k])
    err = np.mean(abs(slope*a[k:]+intercept-b[k:]))
    velocity, level = line(a,b)
    if (err < .5*np.mean(abs(b[k:]-b[k-1])) and err<3 and .05<abs(velocity)<5
            and abs(velocity-slope)<.3*abs(velocity)):
        return np.clip(level-velocity*45*np.expm1(-np.array(offsets)/45),0,200).tolist()
    return out
