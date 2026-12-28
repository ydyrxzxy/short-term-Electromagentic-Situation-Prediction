"""Drift plus a periodic residual, validated on a withheld tail of the history."""
import numpy as np

from .recovery import GRID, norm, _limit
from .refinement import predict_gains
from .selection import selector_in_domain


DIM = 22
PROTECTED = {"confirmed_stop", "confirmed_site_change", "fallback_hold",
             "revisited_site", "harmonic_holdout", "phase_replay"}


def design(t, omega):
    angle = t * np.atleast_1d(omega)[:, None]
    return np.stack([np.ones_like(angle), np.broadcast_to(t / 300., angle.shape),
                     np.cos(angle), np.sin(angle)], axis=2)


def fit(t, points, omega):
    # Solve jointly in both coordinates. Only the frequency needs a search.
    x = design(t, omega)
    xt = x.transpose(0, 2, 1)
    coef = np.linalg.solve(xt @ x + np.eye(4) * 1.e-7, xt @ points)
    residual = norm(x @ coef - points)
    i = np.minimum(residual, 150.).mean(1).argmin()
    return omega[i], coef[i], residual[i]


def search(t, points):
    span = np.ptp(t)
    w, _, err = fit(t, points, np.arange(4.8/span, .146, .0015))
    keep = err < max(40., 2.5*np.median(err))
    if keep.sum()<24 or keep.mean()<.65 or np.ptp(t[keep])<.75*span:
        return None
    w, b, _ = fit(t[keep], points[keep], w+np.linspace(-.0015,.0015,31))
    error = norm(design(t,w)[0] @ b - points)
    return w, b, error


def proposal(times, positions, base, basis, speed):
    if (basis in PROTECTED or basis.startswith("identity_") or len(times)<50
            or times[-1]<-245 or times[-1]-times[0]<320):
        return None
    t = np.asarray(times, float)
    p = np.asarray(positions, float)
    # Bound pairwise work independently of the device sampling rate.
    idx = np.unique(np.searchsorted(t, t[-1]+np.arange(-600.,1.,4.)))
    t, p = t[idx], p[idx]
    if len(t)<48 or np.ptp(t)<320.:
        return None
    dt = abs(t[:, None]-t)
    window = dt<58
    reachable = norm(p[:,None]-p)<75+min(speed,29.)*dt
    ok = (reachable & window).sum(1)>=.6*window.sum(1)
    if ok.mean()<.68 or ok.sum()<48:
        return None
    last_time = t[-1]
    t, p = t[ok], p[ok]
    if np.max(np.diff(t))>60 or np.ptp(t)<315. or last_time-t[-1]>28.:
        return None
    anchor = np.median(p,0)
    p = p-anchor
    if np.quantile(norm(p),.75)<220.:
        return None
    early = t<=t[-1]-min(105.,np.ptp(t)*.2)
    if early.sum()<34 or (~early).sum()<7:
        return None
    prefix = search(t[early],p[early])
    if prefix is None:
        return None
    w0, b0, e0 = prefix
    tail = np.median(norm(design(t[~early],w0)[0] @ b0 - p[~early]))
    if tail>100.:
        return None
    full = search(t,p)
    if full is None:
        return None
    w, b, e = full
    rate = norm(b[1])/300.
    amp = np.linalg.norm(b[2:])
    change = norm(b[1]-b0[1])/300.
    if (not 1.25<=rate<=min(28.,speed) or amp<36. or amp*w>30.
            or np.median(e)>min(65.,.55*amp) or tail>.9*amp or abs(w-w0)>.007):
        return None
    use = e<max(45.,2.5*np.median(e))
    if use.mean()<.68:
        return None
    end = np.flatnonzero(use)[-1]
    if last_time-t[end]>28.:
        return None
    path = design(GRID,w)[0] @ b
    prior = design(GRID,w0)[0] @ b0
    distance = norm(path-prior)
    # Require agreement on the future as well as on the observed tail.
    if distance.mean()>110. or w*np.ptp(t)<5.4:
        return None
    out = _limit(path+anchor, p[end]+anchor, -t[end], speed)
    gap = norm(out-base)
    features = np.array([w,w*np.ptp(t),rate,amp,change,amp*w,np.median(e),np.median(e0),
                         tail,abs(w-w0),use.mean(),distance.mean(),distance[-1],-t[end],
                         len(t),np.max(np.diff(t)),np.median(e)/amp,tail/amp,
                         gap.mean(),gap[-1],norm(base[0]-base[-1]),norm(out[0]-out[-1])])
    return np.log1p(features), out


def choose(options, model):
    if options is None:
        return None
    x, path = options
    if not selector_in_domain(x,model):
        return None
    score = predict_gains(x, model["trees"])
    if score.shape!=(2,) or not np.isfinite(score).all() or not np.isfinite(path).all():
        raise ValueError("invalid periodic drift estimate")
    if score[0]>model["margin"] and score[1]>=model["quality"]:
        return path
    return None
