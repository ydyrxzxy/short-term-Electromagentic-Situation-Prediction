"""Short-window prediction using relative levels and channel statistics."""
import numpy as np
from .refinement import predict_gains


def describe(history,field):
    """Batch features. Receiver labels, frequencies and absolute field levels are excluded."""
    y = np.asarray(history,float)
    if y.ndim!=2 or y.shape[1]!=10 or not np.isfinite(y).all():
        raise ValueError("expected ten finite minute observations")
    mid = np.median(y,axis=1)
    diff = y-mid[:,None]
    scale = np.maximum(.45 if field else 1.5,1.4826*np.median(abs(diff),axis=1))
    z = np.clip(diff/scale[:,None],-6.,6.)
    avg = z.mean(1)
    last = np.median(z[:,-3:],axis=1)
    clip = np.clip(z,-1.5,1.5)
    recent = z[:,-3:].mean(1)
    jump = np.diff(z,axis=1)
    span = np.ptp(z,axis=1)
    order = np.sort(z,axis=1)
    drift = np.median(z[:,5:]-z[:,:5],axis=1)
    inputs = [z, np.log1p(scale), np.log1p(np.ptp(y,axis=1)),span,
              avg,clip.mean(1),last,recent,np.mean(z[:,-2:],1),
              np.mean(z[:,5:],1),drift,abs(jump).mean(1),abs(jump).max(1),
              np.mean(jump[:,1:]*jump[:,:-1]<0,1),
              np.mean(jump>0,1),np.mean(jump==0,1),np.std(z[:,:5],1),
              np.std(z[:,5:],1),np.max(np.diff(order,axis=1),axis=1),
              np.mean(abs(z[:,5:]-z[:,:5]),1),np.mean(abs(z[:,2:]-z[:,:-2]),1)]
    if not field:
        inputs.extend([mid/100.,np.mean(y>98.,1),np.mean(y<2.,1)])
    # Offset choices estimate where the graded error intervals should be centered.
    centers = np.column_stack([np.zeros(len(y)),avg,clip.mean(1),recent,last,
                               z[:,-1],z[:,-2:].mean(1),z[:,5:].mean(1),
                               order[:,2:8].mean(1),last+.4*drift])
    return np.column_stack(inputs),mid,scale,centers


def alternatives(mid,scale,centers,gains,field):
    # Smoothly combine candidate level estimates by their expected score.
    scores = gains[:,5:]
    w = np.exp((scores-scores.max(1,keepdims=True))/.045)
    vote = np.sum(centers*w,1)/w.sum(1)
    reg = gains[:,:5]
    mix = .60*reg+.40*vote[:,None]
    robust = .50*centers[:,2]+.25*centers[:,7]+.25*centers[:,4]
    def constant(z):
        return np.broadcast_to(z[:,None],reg.shape)
    methods = np.stack([reg,constant(vote),mix,constant(robust),
                        .5*(reg+constant(robust)),constant(centers[:,1]),
                        constant(centers[:,2]),constant(centers[:,7])],axis=1)
    paths = mid[:,None,None]+scale[:,None,None]*methods
    return paths if field else np.clip(paths,0.,100.)


def forecast(values,times,raw,old,model,field):
    if (len(values)!=10 or len(raw[0])!=5 or times[-1] not in ((-1,0) if field else (0,))
            or not np.all(np.diff(times)==1)):
        return old
    if raw[2] in ("robust_drift","repeated_cycle","damped_cycle","duration_cycle"):
        return raw
    x,mid,scale,centers = describe(np.asarray(values)[None,:],field)
    g = predict_gains(x[0],model["trees"])
    if g.shape!=(15,) or not np.isfinite(g).all():
        raise ValueError("invalid receiver model output")
    if not field and np.max(g[5:])<.005:
        return raw
    path = alternatives(mid,scale,centers,g[None,:],field)[0,model["choice"]]
    delta = np.clip(path-raw[0],-model["limit"],model["limit"])*model["weight"]
    result = raw[0]+delta
    if not np.isfinite(result).all():
        raise ValueError("non-finite receiver prediction")
    return result,raw[1],"receiver_"+raw[2]


def guarded_receiver(values,times,raw,old,model,field,name,warnings,failures):
    try:
        return forecast(values,times,raw,old,model,field)
    except (KeyError,IndexError,TypeError,ValueError,ArithmeticError) as exc:
        warnings.append(f"{name}: receiver model unavailable ({exc}), retaining RC3.1 forecast")
        failures.append(name)
        return old
