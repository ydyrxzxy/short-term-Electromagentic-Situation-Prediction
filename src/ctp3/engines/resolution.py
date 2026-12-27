"""Conservative short-window corrections for the RC3.3 challenger."""
import numpy as np

from .receiver import describe


def field_levels(h,raw,weight,latest):
    """Offset invariant shrinkage for a range narrower than one score interval."""
    center = np.median(h,axis=1,keepdims=True)
    scale = np.maximum(.35,1.4826*np.median(abs(h-center),axis=1,keepdims=True))
    tail = np.clip(h[:,-2:],center-2.5*scale,center+2.5*scale)
    endpoint = latest*tail[:,1:]+(1.-latest)*tail[:,:1]
    return .5*raw + (.5-weight)*center + weight*endpoint


def inputs(h,raw):
    # No channel identifiers, device labels or future samples.
    x,m,s,_ = describe(h,False)
    loc = m[:,None]
    scale = np.maximum(s,.5*np.std(h,axis=1))[:,None]
    z = np.clip((h-loc)/scale,-5.,5.)
    d = np.diff(z,axis=1)
    features = np.column_stack([x,np.clip((raw.mean(1,keepdims=True)-loc)/scale,-5.,5.),
        np.ptp(raw,1)/scale[:,0],np.log1p(scale),np.mean(d[:,1:]*d[:,:-1],1),
        np.mean(abs(z[:,5:]-z[:,:5]),1),np.mean(abs(z[:,4:]-z[:,:-4]),1),
        np.sum(abs(z)>=2.,1),np.std(z,1),np.mean(z[:,:5],1),
        np.mean(z,1),np.mean(z[:,6:],1),np.median(z[:,6:],1)])
    return features,loc,scale


def masked_inputs(h,field):
    """Keep the ten-slot mask separate from the last five observed values."""
    valid = np.isfinite(h)
    n = valid.sum(1)
    if h.shape[1]!=10 or np.any(n<7) or np.isinf(h).any():
        raise ValueError("invalid masked radio history")
    loc = np.nanmedian(h,1,keepdims=True)
    scale = np.maximum(.45 if field else 1.5,1.4826*np.nanmedian(abs(h-loc),1,keepdims=True))
    scale = np.maximum(scale,.5*np.nanstd(h,1,keepdims=True))
    z = np.clip((h-loc)/scale,-5.,5.)
    slots = np.where(valid,z,0.)
    order = np.argsort(~valid,axis=1,kind="stable")
    observed = np.take_along_axis(slots,order,axis=1)
    last = observed[np.arange(len(z))[:,None],n[:,None]+np.arange(-5,0)]
    k = n-1
    diff = np.where(np.arange(9)<k[:,None],np.diff(observed,axis=1),0.)
    features = [slots,valid,last,np.log1p(scale),np.log1p(np.nanmax(h,1)-np.nanmin(h,1)),
        np.nanmean(z,1),np.nanmean(np.clip(z,-1.,1.),1),np.nanmedian(z[:,:5],1),
        last.mean(1),last[:,-2:].mean(1),np.median(last[:,-3:],1),
        np.std(last,axis=1),np.std(observed[:,:4],axis=1),np.nanmax(np.diff(np.sort(z,axis=1),axis=1),1),
        np.mean(diff[:,1:]*diff[:,:-1],1),np.max(abs(diff),1),abs(diff).sum(1)/k,
        (diff>0).sum(1)/k,((diff[:,1:]*diff[:,:-1])<0).sum(1)/(k-1),np.nanstd(z,1)]
    if not field:
        features.extend([loc/100.,np.sum(h>=98.,1)/n,np.sum(h<=2.,1)/n])
    return np.column_stack(features),loc,scale


def weights(model,dimension=45,count=4):
    """Validate dimensions once when loading. Trees and networks use no pickle."""
    networks = []
    for layers in model["networks"]:
        arrays = tuple(np.asarray(w,dtype=float) for w in layers)
        shapes = [(dimension,), (dimension,), (dimension,48), (48,), (48,24), (24,), (24,1), (1,)]
        if ([a.shape for a in arrays]!=shapes or np.any(arrays[1]<=0.)
                or not all(np.isfinite(a).all() for a in arrays)):
            raise ValueError("invalid radio network")
        networks.append(arrays)
    if len(networks)!=count:
        raise ValueError("unexpected radio ensemble size")
    return networks


def estimate(features,networks,field):
    x,loc,scale = features
    preds = []
    for center,std,a,w,b,v,c,bias in networks:
        norm = np.clip((x-center)/std,-5.,5.)
        z = np.tanh(np.tanh(norm@a+w)@b+v)
        preds.append(loc+scale*(z@c+bias))
    pred = np.mean(preds,0)
    if not np.isfinite(pred).all():
        raise ValueError("non-finite radio network result")
    return pred if field else np.clip(pred,0.,100.)


def resolve(h,raw,previous,protected,model,field):
    """Common inference path for device cross-validation and live predictions."""
    if field:
        apply = ~protected & (np.ptp(h,axis=1)<=3.)
        target = field_levels(h,raw,model["weight"],model["latest"])
    else:
        # Saturated receivers, large disagreements and reliable periodic
        # signals stay on the previous forecast. Limit the correction to the
        # historical median and require agreement with the last observation.
        level = previous.mean(1,keepdims=True)
        delta = estimate(inputs(h,raw),model,False)-level
        toward = np.median(h,axis=1,keepdims=True)-level
        last = h[:,-1:]-level
        # Even before clipping to the median, leave a quarter of the distance
        # to the last measurement as a buffer against a transient reading.
        apply = (~protected & (h.min(1)>1.) & (h.max(1)<99.) & (abs(delta[:,0])<8.)
                 & ((toward*delta)[:,0]>0.) & ((last*delta)[:,0]>0.)
                 & (abs(delta[:,0])<=1.5*abs(last[:,0])))
        target = previous+np.clip(.5*delta,-abs(toward),abs(toward))
        target = np.clip(target,0.,100.)
    limit = 4. if field else 15.
    target = raw+np.clip(target-raw,-limit,limit)
    if not np.isfinite(target).all():
        raise ValueError("invalid radio prediction")
    return np.where(apply[:,None],target,previous),apply


def guarded(values,times,raw,previous,model,field,name,warnings,failures,*,masked=None,end=0):
    if len(raw[0])!=5 or raw[2] in ("duration_cycle","damped_cycle","robust_drift","repeated_cycle"):
        return previous
    try:
        if masked and 7<=len(values)<10 and np.ptp(values)>0.:
            idx = np.asarray(times,float)+9-end
            if (len(idx)!=len(values) or not np.all(idx==np.floor(idx)) or
                    idx[0]<0 or idx[-1]>9 or idx[-1]<8 or not np.all(np.diff(idx)>0)):
                return previous
            slots = np.full((1,10),np.nan)
            slots[0,idx.astype(int)] = values
            target = estimate(masked_inputs(slots,field),masked,field)[0,0]
            if not field:
                # Missing minutes remove the evidence needed to extrapolate
                # farther away from the measured central level.
                base = np.mean(raw[0])
                if (target-base)*(np.median(values)-base)<=0.:
                    return previous
            limit = 4. if field else 8.
            path = raw[0]+np.clip(target-raw[0],-limit,limit)
            return path,previous[1],"masked_"+raw[2]
        if (len(values)!=10 or times[-1] not in ((-1,0) if field else (0,))
                or not np.all(np.diff(times)==1)):
            return previous
        path,use = resolve(np.asarray(values,float)[None,:],np.asarray(raw[0])[None,:],
                           np.asarray(previous[0])[None,:],np.zeros(1,bool),model,field)
        if use[0]:
            return path[0],previous[1],"resolution_"+raw[2]
    except (KeyError,TypeError,ValueError,ArithmeticError,IndexError) as exc:
        warnings.append(f"{name}: radio correction unavailable ({exc}), retaining RC3.2 forecast")
        failures.append(name)
    return previous
