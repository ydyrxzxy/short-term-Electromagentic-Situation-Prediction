"""RC3.1: resolve recurring site conflicts and uncertain turns after RC3."""
import numpy as np

from .recovery import GRID, norm, _limit
from .refinement import predict_gains
from .selection import selector_in_domain

PROTECTED = {"confirmed_site_change","confirmed_stop","fallback_hold","revisited_site",
             "harmonic_holdout","phase_replay","recovery_turn","recovery_site"}


def site(t,p,base,basis,speed):
    if (basis not in {"residence_filter","jump_filter","dwell_cluster","patrol_center","near_pause"}
            or len(t)<80 or t[-1]<-12):
        return None
    t,p = t[-600:],p[-600:]
    dt = np.diff(t)
    jumps = norm(np.diff(p,axis=0))>np.maximum(speed*dt,100.)
    recent = t>=t[-1]-100.
    if recent.sum()<15 or jumps[recent[1:]].sum()<4 or jumps[recent[1:]].mean()<.12:
        return None
    # Repeated sites, not repeated timestamps. Each observation votes for
    # a neighborhood, excluding transients far from any established site.
    ix = np.unique(np.linspace(0,len(p)-1,min(95,len(p))).astype(int))
    neighbors = norm(p[ix,None]-p)<70
    scores = neighbors.mean(1)*.55+neighbors[:,recent].mean(1)*.45
    if basis=="near_pause":
        # Only shorten a pause when RC3 already settles at a repeated site.
        if norm(base[18:]-base[-1]).max()>35.:
            return None
        scores = np.where(norm(p[ix]-base[-1])<70,scores,0.)
        if not scores.any():
            return None
    cluster = neighbors[scores.argmax()]
    pos = p[cluster].mean(0)
    dist = norm(p-pos)
    inlier = dist<75.
    trusted = np.flatnonzero(inlier)
    if (len(trusted)<30 or inlier.mean()<.35 or inlier[recent].mean()<.3
            or -t[trusted[-1]]>20 or np.ptp(t[inlier])<90):
        return None
    # Ignore a last fix only if it is unreachable from a well-supported site.
    last = trusted[-1]
    shift = norm(p[-1]-pos)
    if shift<300. or shift<speed*(t[-1]-t[last]):
        return None
    # The new origin must be reachable from the latest accepted observation.
    anchor = p[last]+(pos-p[last])*min(1.,-t[last]*speed/max(dist[last],1.e-9))
    path = _limit(np.tile(pos,(61,1)),anchor,0.,speed)
    gap = norm(path-base)
    competitor = np.max((neighbors & ~inlier).mean(1))
    evidence = np.r_[inlier.mean(),inlier[recent].mean(),inlier[-20:].mean(),competitor,
                     float(basis=="near_pause"),inlier[-40:-20].mean(),
                     jumps.mean(),jumps[recent[1:]].mean(),float(basis=="residence_filter"),
                     np.log1p([shift,dist[last],np.median(dist[inlier]),-t[last],-t[-1],
                               np.median(dt),np.ptp(t[inlier]),gap[0],gap[6],gap[-1]])]
    return "site",evidence,path[None],np.array([True])


def _fit(t,z,omega):
    # Compare the residuals of complex rotations. For each rate, estimate a
    # center and radius vector simultaneously instead of differencing fixes.
    wave = np.exp(1j*omega[:,None]*t)
    centered = wave-wave.mean(1,keepdims=True)
    amps = (centered.conj()@z)/np.maximum(1.e-9,np.sum(abs(centered)**2,axis=1))
    centers = z.mean()-amps*wave.mean(1)
    error = abs(amps[:,None]*wave+centers[:,None]-z)
    best = np.argmin(np.minimum(error,120.).mean(1))
    return omega[best],amps[best],centers[best],error[best]


def _rotation(t,z,span):
    ids = t>=-span
    a,q = t[ids],z[ids]
    if len(a)<9 or np.ptp(a)<.65*span:
        return None
    rates = np.arange(.006,.0801,.003)
    w,amp,c,e = _fit(a,q,np.r_[-rates,rates])
    good = e<max(35.,2.2*np.median(e))
    if good.sum()<8 or np.ptp(a[good])<.55*span:
        return None
    w,amp,c,_ = _fit(a[good],q[good],w+np.arange(-.003,.00301,.00025))
    residual = abs(c+amp*np.exp(1j*a*w)-q)
    return w,amp,c,np.median(residual),np.mean(residual<55.)


def turn(t,p,base,basis,speed):
    if t[-1]<-115 or np.ptp(t)<240 or len(t)<40:
        return None
    idx = np.unique(np.searchsorted(t,t[-1]+np.arange(-510,1,4.)))
    a = t[idx]-t[-1]
    q = p[idx]-p[-1]
    if len(a)<40 or np.percentile(norm(q),80)<150:
        return None
    # Remove short, unreachable groups before estimating turning rates.
    delta = abs(a[:,None]-a)
    local = delta<=50
    ok = ((norm(q[:,None]-q)<=60+min(speed,27.)*delta)&local).sum(1)>=.60*local.sum(1)
    if ok.mean()<.70 or ok.sum()<35:
        return None
    a = a[ok]
    if a[-1]<-18 or np.max(np.diff(a))>45:
        return None
    z = q[ok,0]+1j*q[ok,1]
    if np.median(abs(np.diff(z)))<1.:
        return None
    # Discard nearly straight motion before the more expensive fit.
    x = np.arange(-215.,-15.,15.)
    loc = np.interp(x,a,z)
    legs = loc[2:]-loc[:-2]
    rotation = np.angle(legs[1:]*np.conj(legs[:-1]))
    if (np.median(abs(legs))<45. or
            max((rotation>.065).mean(),(rotation<-.065).mean())<.60):
        return None
    elapsed = GRID-t[-1]
    fits = [_rotation(a,z,span) for span in (110.,225.,-a[0])]
    if any(r is None for r in fits):
        return None
    params = []
    paths = []
    enabled = []
    for w,amp,c,err,support in fits:
        raw = c+amp*np.exp(1j*w*elapsed)
        path = _limit(p[-1]+np.column_stack([raw.real,raw.imag]),p[-1],-t[-1],speed)
        valid = (1.5<=abs(amp*w)<=min(28.,speed) and .007<=abs(w)<=.08
                 and support>=.55 and err<54. and abs(c+amp)<100.
                 and norm(path-base).max()>=80)
        params.extend([np.log1p(abs(amp)),np.log1p(abs(amp*w)),abs(w)*30,
                       np.log1p(err),support,np.log1p(abs(c+amp)),np.log1p(norm(path-base).mean())])
        paths.append(path)
        enabled.append(valid)
    if not any(enabled):
        return None
    rates = np.array([r[0] for r in fits])
    features = np.r_[params,np.log1p([-t[-1],-a[0],np.median(np.diff(a)),np.max(np.diff(a)),
                                      np.median(abs(z)),np.median(abs(legs))]),
                     ok.mean(),np.sign(rates[0])*np.median(rotation),np.std(rotation),
                     abs(np.diff(rates))*30,float(basis=="return_to_dwell"),
                     float(basis.startswith("recovery_"))]
    return "turn",features,np.stack(paths),np.array(enabled)


def proposals(times,positions,anchor,base,basis,speed):
    if basis in PROTECTED or len(times)<40:
        return None
    t,p = np.asarray(times,float),np.asarray(positions,float)
    ref = np.vstack([anchor,base])
    return site(t,p,ref,basis,speed) or turn(t,p,ref,basis,speed)


def ambiguous_pause(options):
    """Two repeatedly alternating fixes cannot establish a physical stop."""
    kind,x,_,_ = options
    # The site gate already requires repeated impossible jumps, a distant
    # final fix and a supported destination. Keep the original approach
    # when both sites recur, even if moving the origin is too risky.
    return (kind=="site" and x[0]>.5 and x[3]>.2 and x[6]>.2 and x[7]>.25
            and x[-1]<np.log1p(80.))


def choose(options,models):
    kind,x,paths,active = options
    model = models[kind]
    if not selector_in_domain(x,model):
        return None
    gain = predict_gains(x,model["trees"])
    if gain.shape != active.shape or not np.isfinite(gain).all():
        raise ValueError("invalid correction gain")
    best = int(np.argmax(np.where(active,gain,-np.inf)))
    if not active[best]:
        return None
    threshold = model["margin"]
    if kind=="site" and x[-1]<np.log1p(80.) and x[0]>.5:
        # Same destination as RC3. Only the unreliable approach is removed.
        threshold = .001
    if gain[best]<=threshold:
        return None
    path = paths[best]
    if not np.isfinite(path).all():
        raise ValueError("invalid correction path")
    return path,"corrected_"+kind+str(best)
