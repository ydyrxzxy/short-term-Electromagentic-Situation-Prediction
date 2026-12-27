"""Relative score models for complete ten-minute radio histories."""
import numpy as np

from .refinement import predict_gains
from .selection import selector_in_domain


def occupancy_options(y, base):
    y = np.asarray(y,float)
    base = np.asarray(base,float)
    center = np.median(y)
    delta = np.diff(y)
    mad = np.median(abs(y-center))
    unit = max(1.,1.4826*mad)
    clipped = np.clip(y,center-2*unit,center+2*unit)
    recent = np.median(y[-3:])
    stepped = np.mean(y[-2:])
    # A robust slope over several baselines, with damped future increments.
    i,j = np.triu_indices(10,2)
    slope = np.median((y[j]-y[i])/(j-i))
    intercept = np.median(y+slope*np.arange(9,-1,-1))
    drift = intercept+slope*np.cumsum(.65**np.arange(1,6))
    phase = .5*(y[:5]+y[5:])
    paths = np.stack([base,*[np.full(5,v) for v in
                     (center,clipped.mean(),y.mean(),recent,stepped,y[-1])],drift,phase])
    paths = np.clip(paths,0,100)
    features = np.r_[np.log1p([unit,np.ptp(y),np.ptp(y[-5:]),abs(delta).mean(),abs(delta).max()]),
                     (base.mean()-center)/unit,(recent-center)/unit,(stepped-center)/unit,
                     (y[-1]-center)/unit,(y.mean()-center)/unit,slope/unit,
                     (y[5:].mean()-y[:5].mean())/unit,np.mean(delta>0),np.mean(delta==0),
                     np.mean(delta[1:]*delta[:-1]<0),abs(y[5:]-y[:5]).mean()/unit,
                     (y[-5:]-center)/unit,np.log1p(np.ptp(base))]
    features = np.r_[features,center/100.,np.mean(y>=98.),np.mean(y<=2.)]
    return features,paths


def _adjust(x,paths,model):
    if not selector_in_domain(x,model):
        return None
    gain = predict_gains(x,model["trees"])
    if gain.shape!=(len(paths)-1,) or not np.isfinite(gain).all():
        raise ValueError("invalid radio calibration")
    idx = int(np.argmax(gain))
    if gain[idx]<=model["margin"]:
        return None
    return paths[idx+1]-paths[0]


def quiet_level(values):
    y = np.asarray(values,float)
    return np.ptp(y)<2. and abs(y[:5].mean()-y[5:].mean())<1.


def level_features(values,base):
    delta = np.asarray(values,float)-base[0]
    return np.clip(np.r_[delta,delta.mean(),np.median(delta),
                         np.median(delta[-5:]),np.median(delta[-3:])],-4.,4.)


def calibrate(task,values,times,original,model):
    base,sigma,method = original
    if (len(values)!=10 or len(base)!=5 or times[-1] not in ((-1,0) if task=="field" else (0,))
            or np.any(np.diff(times)!=1) or method in {"robust_drift","repeated_cycle","damped_cycle"}):
        return original
    if task=="field":
        group = "quiet" if quiet_level(values) else "active"
        # For moderate changes preserve the robust level, particularly at
        # the edge of the three-dB full-credit interval.
        if group=="active" and np.ptp(values)<6.:
            return original
        coef = np.asarray(model["levels"][group],float)
        change = np.clip(level_features(values,base)@coef,-.75,.75)
    else:
        x,paths = occupancy_options(values,base)
        change = _adjust(x,paths,model)
        if change is None:
            return original
        other = _adjust(x,paths,model["peer"])
        if other is None or other.mean()*change.mean()<=0:
            return original
        shift = min(abs(other.mean()),abs(change.mean()))*np.sign(change.mean())
        change = np.full(5,shift)
    if np.max(abs(change))<1.e-6:
        return original
    result = base+np.clip(change,-model["limit"],model["limit"])
    if not np.isfinite(result).all():
        raise ValueError("invalid calibrated values")
    if task=="occupancy":
        result = np.clip(result,0,100)
    return result,sigma,"calibrated_"+method


def guarded(task,values,times,original,model,name,warnings,failures):
    try:
        return calibrate(task,values,times,original,model)
    except (KeyError,IndexError,TypeError,ValueError,ArithmeticError) as exc:
        warnings.append(f"{name}: {task} calibration unavailable ({exc}), retaining RC3 forecast")
        failures.append(name)
        return original
