"""Continuous turn estimation with a held-out historical segment."""
import numpy as np

from .recovery import GRID, _limit


def _arc(t, omega, change):
    # Integrate a unit velocity. Time is scaled to 100 s to condition the fit.
    grid = np.arange(np.floor(t.min()),np.ceil(max(t.max(),0.))+1)
    u = (grid[:-1]+.5)/100.
    step = np.exp(1j*(omega*u+.5*change*u*u))
    phase = np.column_stack([step,1j*u*step,.5j*u*u*step])
    values = np.vstack([np.zeros(3),np.cumsum(phase,axis=0)])
    return np.stack([np.interp(t,grid,col) for col in values.T],axis=1)


def _fit(t,z,omega,change,iterations):
    """Iteratively reweight position residuals, fitting both coordinates together."""
    wt = np.ones(len(t))
    for i in range(iterations):
        arc,dw,da = _arc(t,omega,change).T
        design = np.column_stack([np.ones(len(t)),arc])
        bias,v = np.linalg.lstsq(design*wt[:,None],z*wt,rcond=None)[0]
        r = z-bias-v*arc
        scale = max(8.,np.median(abs(r))*1.5)
        wt = np.minimum(1.,scale/np.maximum(1.e-8,abs(r)))
        if i == iterations-1:
            return bias,v,omega,change
        jac = np.column_stack([design,1j*design,v*dw,v*da])*wt[:,None]
        step = np.linalg.lstsq(np.vstack([jac.real,jac.imag]),
                              np.r_[r.real*wt,r.imag*wt],rcond=None)[0]
        omega += np.clip(step[-2],-.8,.8)
        change += np.clip(step[-1],-.6,.6)
        if abs(change)>2. or abs(omega)>8.:
            return None


def _project(t, fit):
    bias,v,w,d = fit
    return bias+v*_arc(t,w,d)[:,0]


def forecast(times,positions,basis,speed):
    if (basis in {"confirmed_stop","confirmed_site_change","fallback_hold","revisited_site",
                  "phase_replay","harmonic_holdout"} or
            len(times)<55 or times[-1]<-100 or times[-1]-times[0]<360):
        return None
    t = np.asarray(times,float)
    p = np.asarray(positions,float)
    # Use a bounded number of observed fixes; do not fill a large internal gap.
    idx = np.unique(np.searchsorted(t,t[-1]+np.arange(-360,1,1)))
    a = t[idx]-t[-1]
    q = p[idx]-p[-1]
    if len(a)<55 or np.max(np.diff(a))>40 or np.percentile(np.linalg.norm(q,axis=1),80)<140:
        return None
    z = q[:,0]+1j*q[:,1]
    past = a<=-55
    if past.sum()<40 or (~past).sum()<7:
        return None
    # Consecutive headings over overlapping displacement intervals. Wrapping
    # their differences makes the estimate independent of global heading.
    x = np.arange(-345.,-55.,12.)
    centers = np.interp(x,a[past],z[past])
    legs = centers[3:]-centers[:-3]
    rates = np.angle(legs[1:]*np.conj(legs[:-1]))/12
    if np.median(abs(legs))<60 or abs(np.median(rates))<.012:
        return None
    if max((rates>.003).mean(),(rates<-.003).mean())<.65:
        return None
    fit = _fit(a[past],z[past],100*np.median(rates),0.,7)
    if fit is None:
        return None
    residual = abs(_project(a,fit)-z)
    if (np.median(residual[past])>22 or np.median(residual[~past])>35 or
            (residual[~past]<60).mean()<.65 or (residual[past]<50).mean()<.8):
        return None
    fitted = _fit(a,z,fit[2],fit[3],5)
    if fitted is None:
        return None
    _,v,w,d = fitted
    # Require a stable, sustained turn, never a reversal inferred from jitter.
    if (not 1.5<=abs(v)<=speed or abs(w)<.65 or (w-3.6*d)*w<=0
            or abs(w-fit[2])>.35 or abs(d-fit[3])>.25):
        return None
    elapsed = GRID-t[-1]
    full = _project(np.r_[a,elapsed],fitted)
    path = full[len(a):]
    if abs(full[len(a)-1])>60 or np.median(abs(full[:len(a)]-z))>20:
        return None
    # If rotation would change sign, continue on the tangent instead.
    if w*d<0:
        limit = -100*w/d
        if elapsed[-1]>limit:
            before = elapsed<=limit
            if before.sum()<2:
                return None
            i = before.sum()-1
            path[i+1:] = path[i]+(elapsed[i+1:]-elapsed[i])*(path[i]-path[i-1])/5.
    xy = p[-1]+np.column_stack([path.real,path.imag])
    return _limit(xy,p[-1],-t[-1],speed),"recovery_turn"
