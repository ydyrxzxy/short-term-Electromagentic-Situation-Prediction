"""Resolve an ambiguous departure with two stationary radio fixes in the history."""
import numpy as np

from .recovery import GRID, norm, _limit
from .refinement import predict_gains
from .selection import selector_in_domain


ACTIONS = ("direct", "brief", "short", "coast", "stop", "v1")
PROTECTED = {"confirmed_stop","confirmed_site_change","fallback_hold","harmonic_holdout",
             "revisited_site","recovery_turn","phase_replay"}


def validate(model):
    """Reject an incompatible or truncated forest before activating any stage."""
    if tuple(model["actions"])!=ACTIONS or not model["trees"]:
        raise ValueError("invalid identity model")
    selector_in_domain(np.zeros(24),model)
    if model["margin"]<0.:
        raise ValueError("negative identity margin")
    for tree in model["trees"]:
        if not tree:
            raise ValueError("empty identity tree")
        for i,node in enumerate(tree):
            if not node:
                raise ValueError("empty identity node")
            if node[0]==-1:
                if len(node)!=1+len(ACTIONS):
                    raise ValueError("invalid identity leaf")
            elif (len(node)!=3 or type(node[0]) is not int or not 0<=node[0]<24
                  or type(node[2]) is not int or not i+1<node[2]<len(tree)):
                raise ValueError("invalid identity split")
            if not all(isinstance(x,(int,float)) and -np.inf<x<np.inf for x in node):
                raise ValueError("invalid identity value")


def recurring_stop(times,positions,base,basis,speed):
    """Reject a projected second departure from a repeatedly occupied site."""
    if basis!="paused_return" or len(times)<24 or not -30.<=times[-1]<=0.:
        return None
    t,x = np.asarray(times,float),np.asarray(positions,float)
    dt = np.diff(t)
    if np.median(dt)<3. or norm(base[-1]-x[-1])<300.:
        return None
    jumps = norm(np.diff(x,axis=0))>np.maximum(100.,speed*dt)
    if jumps.sum()<6 or jumps.mean()<.10:
        return None
    near = norm(x-x[-1])<65.
    if near.mean()<.50 or near[t>=t[-1]-120.].mean()<.50 or np.ptp(t[near])<240.:
        return None
    site = np.median(x[near],axis=0)
    if np.median(norm(x[near]-site))>15.:
        return None
    return _limit(np.tile(site,(61,1)),x[-1],-t[-1],speed),"identity_residence"


def recover_origin(times,positions,base,basis,speed):
    """Allow an already selected stationary destination to be reached in a gap.

    A path clipped from the last fix a second time at the forecast origin
    otherwise repeats the trip. Never infer a new destination from the gap.
    """
    if basis not in {"jump_filter","residence_filter","return_to_dwell",
                     "dwell_cluster","patrol_center"} or len(times)<60:
        return None
    age = -times[-1]
    if not 45.<=age<=300.:
        return None
    t,x = np.asarray(times,float),np.asarray(positions,float)
    destination = base[-1]
    distance = norm(destination-x[-1])
    if distance>age*speed*.5 or distance<=5.*speed:
        return None
    # Require sustained historical support, then a speed-limited transition
    # terminating in a flat forecast. Exclude delayed or changing destinations.
    close = norm(x-destination)<65.
    if close.mean()<.30 or np.ptp(t[close])<180.:
        return None
    steps = norm(np.diff(base,axis=0))
    slow = np.flatnonzero(steps<speed*5.-1.e-6)
    if not len(slow) or slow[0]==0 or slow[0]>len(steps)//2:
        return None
    if (norm(base[0]-x[-1])>1.e-5 or
            norm(base[slow[0]+1:]-destination).max()>1.e-5):
        return None
    return np.tile(destination,(len(base),1)),"identity_gap"


def sites(t,p):
    # Establish two distinct modes *before* judging which one may have moved.
    early = t<=-180.
    recent = t>=-45.
    if early.sum()<45 or recent.sum()<12:
        return None
    ids = np.flatnonzero(early)
    sampled = ids[np.linspace(0,len(ids)-1,min(48,len(ids))).astype(int)]
    dense = norm(p[sampled,None]-p[ids])<70.
    neighbors = dense.mean(1)
    first = int(neighbors.argmax())
    other = norm(p[sampled]-p[sampled[first]])>180.
    if not other.any():
        return None
    second = int((neighbors*other).argmax())
    if neighbors[second]<.06:
        return None
    centers = np.stack([np.median(p[ids][dense[i]],axis=0) for i in (first,second)])
    inside = norm(p[None,:,:]-centers[:,None,:])<76.
    support = inside[:,early].mean(1)
    tail = inside[:,recent].mean(1)
    k = int((support-tail).argmax())
    if (support[k]<.28 or support[k]-tail[k]<.20 or support.sum()<.72 or
            tail[k]>.25 or np.ptp(t[inside[k]])<175.):
        return None
    return centers[k],centers[1-k],inside[k],inside[1-k],support[k],tail[1-k]


def robust_line(t,p):
    # Median velocity over separated fixes; reject residuals before least squares.
    i,j = np.triu_indices(len(t),1)
    far = t[j]-t[i]>=14.
    i,j = i[far],j[far]
    if len(i)<5:
        return None
    v = np.median((p[j]-p[i])/(t[j]-t[i])[:,None],axis=0)
    origin = np.median(p-t[:,None]*v,axis=0)
    dist = norm(p-origin-t[:,None]*v)
    good = dist<max(32.,min(72.,np.median(dist)*2.7))
    if good.sum()<9 or good.mean()<.6 or np.ptp(t[good])<23. or t[good][-1]<-15.:
        return None
    s,q = t[good],p[good]
    a = s-s.mean()
    v = a@(q-q.mean(0))/(a@a)
    origin = q.mean(0)-s.mean()*v
    return origin,v,good,np.median(norm(q-origin-s[:,None]*v))


def _consistent_cruise(t,p,home,foreign,contact,last,recent,speed):
    """Check whether a longer departure segment independently supports cruising."""
    use = (t>t[contact])&~foreign
    if use.sum()<24 or np.ptp(t[use])<85.:
        return None
    seg = t[use]
    fit = robust_line(seg,p[use]-home)
    if fit is None:
        return None
    offset,v,valid,error = fit
    rate = norm(v)
    # A mismatch of 1/3 m/s alone costs 100 m over the forecast horizon.
    if (not 1.5<=rate<=min(speed,26.) or error>4. or valid.mean()<.85
            or np.ptp(seg[valid])<85. or np.max(np.diff(seg[valid]))>20.
            or seg[valid][-1]!=t[last] or norm(v-recent)>1./3.
            or v@offset<.997*rate*norm(offset)):
        return None
    return _limit(home+offset+GRID[:,None]*v,p[last],-t[last],speed)


def _return(start,velocity,home,delay,speed):
    # Coast briefly, decelerate and smoothly return to the established site.
    # The cubic has zero endpoint speeds. Its peak speed is 1.5 times the mean.
    braking = min(12.,norm(velocity)/2.5)
    dt = np.clip(GRID-delay,0.,braking)
    distance = np.minimum(GRID,delay)+dt*(1.-.5*dt/max(braking,1.e-8))
    penultimate = start+(delay+.5*braking)*velocity
    route = start+distance[:,None]*velocity
    length = norm(home-penultimate)
    duration = max(15.,1.55*length/speed,np.sqrt(6*length/3.))
    u = np.clip((GRID-delay-braking)/duration,0.,1.)
    return route+(u*u*(3.-2.*u))[:,None]*(home-penultimate)


def proposals(times,positions,reference,base,basis,speed):
    if basis in PROTECTED or len(times)<90 or times[-1]<-12 or times[0]>-350:
        return None
    t = np.asarray(times,float)
    p = np.asarray(positions,float)
    # Bound work on high rate devices. Use actual timestamps, not interpolated fixes.
    if len(t)>601:
        ids = np.unique(np.searchsorted(t,t[-1]+np.arange(-600.,1.)))
        t,p = t[ids],p[ids]
    jumps = norm(np.diff(p,axis=0))>np.maximum(100.,speed*np.diff(t))
    if jumps.sum()<8 or np.sum(jumps&(t[1:]>-130))<3:
        return None
    result = sites(t,p)
    if result is None:
        return None
    home,foreign,local,interference,support,tail = result
    contact = np.flatnonzero(local)[-1]
    if -t[contact]>200.:
        return None
    moving = (~interference)&(t>=-62.)&(t>t[contact]-6.)
    if moving.sum()<10 or np.ptp(t[moving])<24:
        return None
    seg,xy = t[moving],p[moving]-home
    fit = robust_line(seg,xy)
    if fit is None:
        return None
    offset,v,valid,err = fit
    rate = norm(v)
    displacement = norm(offset)
    if (not 1.5<=rate<=min(26.,speed) or displacement<145. or err>35.
            or np.ptp(norm(xy[valid]))<74.):
        return None
    # A cluster of fixes at an unrelated location is not proof of motion.
    radial = (v@offset)/max(1.,rate*displacement)
    if radial<.20:
        return None
    last = np.flatnonzero(moving)[valid][-1]
    if np.any(~interference[last+1:]):
        return None
    # Starting from a recent accepted observation protects against a final
    # foreign burst. The original, unmodified observation is still reported.
    anchor = p[last]
    start = anchor-v*t[last]
    if norm(start-home-offset)>75.:
        return None
    origin = start
    cruise = _consistent_cruise(t,p,home,interference,contact,last,v,speed)
    paths = [_return(origin,np.zeros(2),home,0.,speed)]
    paths += [_return(origin,v,home,d,speed) for d in (12.,25.,60.)]
    paths += [origin+(-12.*np.expm1(-GRID/12.))[:,None]*v,reference]
    paths = np.stack([_limit(q,anchor,-t[last],speed) for q in paths])
    features = np.r_[support,local.mean(),interference.mean(),tail,valid.mean(),
                     jumps.mean(),radial,np.mean(local[t>=-180]),
                     np.log1p([rate,err,displacement,norm(home-foreign),-t[contact],-t[last],
                               np.ptp(seg[valid]),np.max(np.diff(seg[valid])),
                               norm(origin-base[0]),norm(base[-1]-home),norm(reference[-1]-home),
                               norm(base[6]-origin),norm(base[18]-origin),norm(base[-1]-origin)]),
                     float(basis.startswith("near_")),float(basis.startswith("recovery_"))]
    return features,paths,cruise


def choose(options,model):
    x,paths,cruise = options
    if cruise is not None:
        if not np.isfinite(cruise).all():
            raise ValueError("invalid cruise path")
        return cruise,"identity_cruise"
    if not selector_in_domain(x,model):
        return None
    gains = predict_gains(x,model["trees"])
    if gains.shape!=(len(ACTIONS),) or not np.isfinite(gains).all():
        raise ValueError("invalid ambiguity scores")
    best = int(np.argmax(gains))
    if gains[best]<=model["margin"]:
        return None
    # A brief coast provides little evidence to abandon a site accounting for
    # two thirds of the earlier fixes. Retain V1 if it stays close to that
    # site on average. Its proposal has already passed the same speed bound.
    if ACTIONS[best]=="brief" and x[0]>=2./3.:
        home = paths[ACTIONS.index("direct"),-1]
        prior = ACTIONS.index("v1")
        if norm(paths[prior]-home).mean()<100.:
            best = prior
    chosen = paths[best]
    if not np.isfinite(chosen).all():
        raise ValueError("invalid ambiguous motion path")
    return chosen,"identity_"+ACTIONS[best]
