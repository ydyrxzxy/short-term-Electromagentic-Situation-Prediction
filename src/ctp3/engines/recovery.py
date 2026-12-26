"""Motion recovery across irregular sampling and missing tails, relative to RC2."""
import numpy as np

from .adaptive import H, bounded
from .refinement import predict_gains
from .selection import selector_in_domain

ACTIONS = ("course", "trend", "cruise", "glide", "dwell", "period")
GRID = np.r_[0., H]


def norm(x):
    return np.linalg.norm(x, axis=-1)


def previous_site(times,positions,base,basis,speed):
    """Recover a frequently observed site when the latest fix is stale."""
    if basis not in {"dwell_cluster","patrol_center","paused_return","damped_velocity"}:
        return None
    t = np.asarray(times,float)
    if len(t)<30 or not 45<=-t[-1]<=260 or np.ptp(t)<150:
        return None
    p = np.asarray(positions,float)
    # A legitimate departure should not be pulled back to an older site.
    # Require multiple physically impossible switches in the latest minute.
    tail = t>=t[-1]-60
    jumps = norm(np.diff(p[tail],axis=0)) > np.maximum(100.,speed*np.diff(t[tail]))
    if jumps.sum()<3:
        return None
    idx = np.unique(np.searchsorted(t,t[-1]+np.arange(-600,1,3)))
    xy = p[idx]
    if len(xy)<25:
        return None
    close = norm(xy[:,None]-xy) < 65.
    support = close[close.sum(1).argmax()]
    if support.mean()<.65 or np.ptp(t[idx][support]) < 100:
        return None
    site = xy[support].mean(0)
    if norm(site-base[-1])<300 or norm(site-p[-1]) > -t[-1]*speed:
        return None
    return np.tile(site,(61,1)), "recovery_site"


def _line(t, p, span):
    """A long-baseline slope with radial residual reweighting."""
    use = t >= -span
    a, q = t[use], p[use]
    if len(a) < 5 or np.ptp(a) < .45*span:
        return None
    ids = np.unique(np.linspace(0, len(a)-1, min(20,len(a))).astype(int))
    i, j = np.triu_indices(len(ids),1)
    i, j = ids[i], ids[j]
    long = a[j]-a[i] >= np.ptp(a)*.4
    rates = (q[j[long]]-q[i[long]])/(a[j[long]]-a[i[long]])[:,None]
    v = rates.mean(0)
    for _ in range(3):
        v = np.average(rates, axis=0, weights=1/np.maximum(.1,norm(rates-v)))
    origins = q-a[:,None]*v
    start = origins.mean(0)
    for _ in range(3):
        start = np.average(origins, axis=0, weights=1/np.maximum(5.,norm(origins-start)))
    err = norm(origins-start)
    ok = err <= max(35.,2.5*np.median(err))
    if ok.sum() < 4 or np.ptp(a[ok]) < .4*span:
        return None
    z = a[ok]-a[ok].mean()
    v = z @ q[ok] / (z@z)
    start = (q[ok]-a[ok,None]*v).mean(0)
    return v, start, np.median(norm(q-start-a[:,None]*v)), ok.mean()


def _cycle(t,p,elapsed):
    """Match whole route segments in physical seconds, allowing irregular fixes."""
    span = -t[0]
    if span < 200 or len(t) < 35 or np.max(np.diff(t)) > 45:
        return None
    # A valid lag must explain at least 100 seconds of overlapping history.
    lags = np.arange(60., min(span-100.,span*.8)+1,2.)
    query = np.arange(0.,-span,-5.)
    def at(a):
        return np.stack([np.interp(a,t,axis) for axis in p.T],axis=-1)
    cur = at(query)
    radius = np.median(norm(cur-cur.mean(0)))
    if radius < 60:
        return None
    def loss(periods):
        lag = query[None,:]-periods[:,None]
        dist = norm(cur[None,:]-at(lag))
        valid = lag >= t[0]
        return (np.minimum(dist,150.)*valid).sum(1) / valid.sum(1)
    values = loss(lags)
    best = lags[values.argmin()]
    fine = np.arange(best-1.,best+1.01,.25)
    losses = loss(fine)
    j = losses.argmin()
    period, error = fine[j], losses[j]
    if error > min(60.,.42*radius):
        return None
    # Blend over all prior cycles at the requested phase.
    phases = (elapsed % period)[None,:]-period*np.arange(1,12)[:,None]
    valid = phases>=t[0]
    samples = at(phases)
    route = (samples*valid[:,:,None]).sum(0)/valid.sum(0)[:,None]
    return route, period, error, radius


def _limit(path, last, age, speed):
    # The origin estimate may move only as far as the elapsed time permits.
    delta = path[0]-last
    anchor = last+delta*min(1.,age*speed/max(1.e-9,norm(delta)))
    return np.vstack([anchor,bounded(path[1:],anchor,speed)])


def proposals(times, positions, anchor, base, basis, speed):
    if (len(times)<16 or times[-1]<-260 or times[-1]-times[0]<150 or
            basis in {"confirmed_site_change","confirmed_stop","fallback_hold",
                      "phase_replay","harmonic_holdout","revisited_site"}):
        return None
    t = np.asarray(times,float)
    p = np.asarray(positions,float)
    idx = np.unique(np.searchsorted(t,t[-1]+np.arange(-600,1,3.)))
    last = p[-1]
    age = -t[-1]
    a, q = t[idx]-t[-1], p[idx]-last
    if np.percentile(norm(q),90)<100:
        return None
    # Isolated switches and small foreign clusters fail neighborhood support.
    dt = abs(a[:,None]-a)
    local = (dt<=60)
    possible = norm(q[:,None]-q) <= 60+dt*min(30.,speed)
    keep = (possible & local).sum(1) >= .55*local.sum(1)
    jumps = norm(np.diff(q,axis=0)) > speed*np.diff(a)
    if (keep.sum()<16 or keep.mean()<.60 or jumps.mean()>.32 or
            -a[keep][-1]>22 or -a[keep][0]<150):
        return None
    recent = a>=-80
    if recent.sum()<5 or keep[recent].mean()<.55:
        return None
    clean_t, clean = a[keep], q[keep]
    elapsed = GRID+age
    cycle = _cycle(clean_t,clean,elapsed)
    fits = [_line(clean_t,clean,s) for s in (55,145,-clean_t[0])]
    if any(x is None for x in fits):
        return None
    (v,b,e,s), (w,c,f,u), (z,d,g,h) = fits
    rates = norm(np.stack([v,w,z]))
    recent_ok = (s >= .65 and norm(b)<85 and e<45 and
                 np.diff(clean_t[clean_t>=-55]).max()<25)
    confident = (f<60 and u>=.65 and norm(c)<150)
    line = b+elapsed[:,None]*v
    medium = b+elapsed[:,None]*w
    cruise = d+elapsed[:,None]*z
    glide = b+(-70*np.expm1(-elapsed/70))[:,None]*v
    hold = np.broadcast_to(b,line.shape)
    loop, period, error, radius = cycle if cycle else (hold,0.,0.,0.)
    enabled = np.array([
        recent_ok and 1.2<rates[0]<=speed,
        confident and 1.2<rates[1]<=speed and norm(b)<100,
        h>=.7 and 1.2<rates[2]<=speed and g<180 and norm(d)<280,
        recent_ok and 1.2<rates[0]<=speed,
        recent_ok and rates[0]<2.5,
        cycle is not None])
    if not enabled.any():
        return None
    original = np.vstack([anchor,base])
    paths = np.stack([_limit(last+path,last,age,speed) if on else original
                      for on,path in zip(enabled,(line,medium,cruise,glide,hold,loop))])
    gaps = norm(paths-original)
    enabled &= gaps.max(1) >= 65.
    if not enabled.any():
        return None
    ref = original[[6,18,36,60]]-last
    heading = v/max(1.e-6,norm(v))
    past = clean_t < -145
    direction = ref @ heading / np.maximum(1.,norm(ref))
    # Earlier history checks the recent slope on an interval it never fitted.
    back_error = norm(clean[past]-c-clean_t[past,None]*w)
    spread = np.percentile(norm(clean),[25,50,90])
    features = np.r_[
        np.log1p([age,-clean_t[0],np.median(np.diff(clean_t)),np.max(np.diff(clean_t)),
                  *rates,norm(v-w),norm(w-z),norm(v-z),norm(b),norm(c),norm(d),e,f,g,
                  *spread,period,error,radius]),
        np.log1p(norm(ref)),np.log1p(gaps.mean(1)),direction,
        s,u,h,keep.mean(),keep[recent].mean(),jumps.mean(),(back_error<100).mean(),
        float(basis=="return_to_dwell"),float(basis.startswith("near_")),
        float(basis=="residence_filter")]
    return features, paths, enabled


def choose(options, model):
    x,paths,enabled = options
    if not enabled.any() or not selector_in_domain(x,model):
        return None
    gain = predict_gains(x,model["trees"])
    if gain.shape != (len(ACTIONS),) or not np.isfinite(gain).all():
        raise ValueError("invalid recovery scores")
    # Veto the highest-ranked change as a whole. A weaker alternative can
    # depend on the same unreliable observations.
    k = int(np.argmax(np.where(enabled,gain,-np.inf)))
    if gain[k]<=model["margin"]:
        return None
    # A full forecast of forward travel needs at least five minutes of
    # observed history. A shorter one-way leg may end before the next fix.
    enabled = enabled.copy()
    if x[1] < np.log1p(300.):
        enabled[:3] = False
    # Don't turn a temporary slowdown into a five-minute stop, or project
    # a local heading far beyond a gap if earlier motion contradicts it.
    age,span,local_rate,offset,residual,trend_error = np.expm1(x[[0,1,4,10,13,14]])
    if local_rate > .7 or residual>20:
        enabled[4] = False
    if offset>40 or residual>30 or (age>30 and trend_error>70):
        enabled[0] = False
    # A low lag error may come from a long dwell with occasional site changes.
    # Require actual movement through the predicted cycle, consistent with
    # the historical radius, and a plausible transition from the last fix.
    if enabled[-1]:
        route = paths[-1]
        spread = np.percentile(norm(route-route.mean(0)),75)
        radius = np.expm1(x[21])
        error = np.expm1(x[20])
        period = np.expm1(x[19])
        if (spread < max(60.,.55*radius,2*error) or residual>45
                or (span<1.5*period and error>35)):
            enabled[-1] = False
    if not enabled[k]:
        return None
    if not np.isfinite(paths[k]).all():
        raise ValueError("invalid recovery forecast")
    return paths[k], "recovery_"+ACTIONS[k]
