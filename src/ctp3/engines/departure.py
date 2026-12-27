"""Protect genuine departures from a stationary interferer in mixed fixes."""
import numpy as np

from .recovery import GRID,norm,_limit
from .refinement import predict_gains
from .selection import selector_in_domain


def proposals(times,positions,anchor,base,basis,speed):
    if basis not in {"residence_filter","jump_filter","patrol_center","dwell_cluster"}:
        return None
    t = np.asarray(times,float)
    if len(t)<60 or t[-1]<-10 or t[-1]>0:
        return None
    p = np.asarray(positions,float)
    idx = np.unique(np.searchsorted(t,t[-1]+np.arange(-80,1)))
    a = t[idx]-t[-1]
    q = p[idx]-p[-1]
    if len(a)<20 or a[0]>-53:
        return None
    jumps = norm(np.diff(q,axis=0))>np.maximum(100.,np.diff(a)*speed)
    if jumps.sum()<3:
        return None
    # Fit lines through the last fix. Each older fix votes for the velocity
    # that explains the most independent observations under a noise floor.
    use = (a<=-12)&(a>=-60)
    v = q[use]/a[use,None]
    if not len(v):
        return None
    residuals = norm(q-v[:,None,:]*a[None,:,None])
    vote = (residuals<32.)&(a>=-60)
    mask = vote[vote.sum(1).argmax()]
    if (mask.sum()<15 or np.ptp(a[mask])<32. or mask.sum()<.45*np.sum(a>=-60)
            or (mask&(a>=-10)).sum()<4):
        return None
    s = a[mask]
    points = q[mask]
    vel = (s-s.mean())@(points-points.mean(0))/np.sum((s-s.mean())**2)
    origin = points.mean(0)-vel*s.mean()
    err = norm(points-s[:,None]*vel-origin)
    rate = norm(vel)
    if (not 3.<=rate<=min(24.,speed) or norm(origin)>25 or np.median(err)>16
            or norm(points[0]-points[-1])<130):
        return None
    # Only intervene when the old path leaves the supported course early.
    ref = np.vstack([anchor,base])
    if norm(ref[6]-(p[-1]+vel*(30.-t[-1])))<140.:
        return None
    # Evidence for a short course does not establish the entire future route.
    # Rejoin the old trajectory no later than the measured span or one minute.
    end = min(12,int(np.ptp(s)//5))
    duration = GRID[end]
    cruise = p[-1]+(GRID-t[-1])[:,None]*vel
    paths = []
    for fraction in (.20,.40,.60):
        weight = np.clip((GRID/duration-fraction)/(1.-fraction),0,1)
        weight = weight*weight*(3.-2.*weight)
        path = (1.-weight[:,None])*cruise+weight[:,None]*ref
        path = _limit(path,p[-1],-t[-1],speed)
        # If the smooth blend would arrive late, use the last reachable
        # point and a linear connection instead of changing the tail.
        reach = norm(path[:end]-ref[end]) <= speed*(duration-GRID[:end])
        if not np.any(reach):
            return None
        last = np.flatnonzero(reach)[-1]
        path[last:end+1] = np.linspace(path[last],ref[end],end-last+1)
        path[end:] = ref[end:]
        paths.append(path)
    x = np.r_[mask.mean(),jumps.mean(),np.ptp(s)/60.,np.mean(mask[a>=-16]),
              np.log1p([rate,norm(origin),np.median(err),np.max(err),np.max(np.diff(s)),
                        -t[-1],norm(ref[-1]-p[-1]),norm(ref[6]-p[-1])]),
              ((ref[[3,6,12,24]]-p[-1])@vel)/(rate*1000.),
              float(basis=="residence_filter")]
    return x,np.stack(paths)


def choose(options,model):
    x,paths = options
    if not selector_in_domain(x,model):
        return None
    gains = predict_gains(x,model["trees"])
    if gains.shape!=(3,) or not np.isfinite(gains).all():
        raise ValueError("invalid departure gains")
    idx = int(gains.argmax())
    if gains[idx]<=model["margin"]:
        return None
    return paths[idx],"departure_"+str(idx)


def uncertain_tail(times,positions,anchor,path,original,speed):
    """Keep short-term motion but avoid extrapolating ambiguous departures indefinitely."""
    if len(times)<=120 or times[-1]<-10 or norm(path[-1]-original[-1])<=200.:
        return None
    t = np.asarray(times,float)
    p = np.asarray(positions,float)
    home = original[-1]
    if norm(original[-12:]-home).max()>=40 or norm(p[-1]-home)<=150.:
        return None
    jumps = norm(np.diff(p,axis=0))>np.maximum(100.,speed*np.diff(t))
    at_home = norm(p-home)<80.
    if (jumps.mean()<=.08 or jumps[-65:].sum()<4 or at_home.mean()<=.45
            or np.ptp(t[at_home])<210. or np.sum(at_home&(t>-150.))<5):
        return None
    # A new static cluster is a possible relocation. Do not force a return
    # when all fixes away from home form a single compact site.
    away = (t>-60.)&~at_home
    if away.sum()<10 or np.percentile(norm(p[away]-p[-1]),75)<100.:
        return None
    stitched = np.vstack([anchor,path[:17],original[17:]])
    return _limit(stitched,p[-1],-t[-1],speed)
