"""Receiver-invariant forecasts by voting for useful observed levels.

A model predicts the relative utility of centering a prediction at one of
several robust statistics. Only the history contributes features.
"""
import numpy as np

from .refinement import predict_gains


N_CANDIDATES = 15
PROTECTED = {"duration_cycle","repeated_cycle","robust_drift","damped_cycle"}


def describe(h,field):
    """Vectorised for batches with equal counts, even if the missing slots differ."""
    valid = np.isfinite(h)
    n = int(valid[0].sum())
    if (h.ndim!=2 or h.shape[1]!=10 or n<2 or np.isinf(h).any()
            or not np.all(valid.sum(1)==n)):
        raise ValueError("expected equally many observations in each ten-slot history")
    x = h[valid].reshape(len(h),n)
    t = np.broadcast_to(np.arange(10),h.shape)[valid].reshape(x.shape)
    loc = np.median(x,1)
    scale = np.maximum(.45 if field else 1.5,1.4826*np.median(abs(x-loc[:,None]),1))
    scale = np.maximum(scale,.5*np.std(x,1))
    z = np.clip((x-loc[:,None])/scale[:,None],-6.,6.)
    order = np.sort(z,1)
    gaps = np.diff(order,axis=1)
    jumps = np.diff(z,axis=1)
    trend = z[:,-4:].mean(1)-z[:,:4].mean(1)
    last = z[:,-1]
    m3 = np.median(z[:,-3:],1)
    t3,t4 = z[:,-3:].mean(1),z[:,-4:].mean(1)
    mu,m2 = z.mean(1),z[:,-2:].mean(1)
    trim = order[:,1:-1].mean(1) if n>2 else mu
    smooth = np.average(z,1,weights=.7**np.arange(n)[::-1])
    zero = np.zeros(len(h))
    centers = np.column_stack([mu,trim,.5*(mu+trim),.5*(t4+trim),.5*(t3+trim),
        zero,m3,t3,last,m2,smooth,.5*(trim+m3),.25*last+.75*mu,zero+.45,zero-.45])
    product = jumps[:,1:]*jumps[:,:-1]
    pad = np.pad(z,((0,0),(max(0,6-n),0)),mode="edge")
    times = np.pad(t,((0,0),(max(0,3-n),0)),mode="edge")
    features = [pad[:,-6:],np.log1p(scale),np.log1p(np.ptp(x,1))]
    if not field:
        features.extend([loc/100.,(x>=95.).mean(1),(x>=99.).mean(1),
                         (x<=5.).mean(1),(x<=1.).mean(1),(x%1==0).mean(1)])
    features.extend([(jumps==0.).mean(1),(jumps>0).mean(1),order[:,0],order[:,-1],
        order[:,1],order[:,-2],mu,m3,t3,t4,m2,smooth,trim,trend,abs(trend),
        gaps.max(1),gaps.argmax(1)/n,jumps[:,-1],abs(jumps).mean(1),
        abs(jumps/np.diff(t,axis=1)).mean(1),z.std(1),
        (product<0).mean(1) if n>2 else zero,product.mean(1) if n>2 else zero,
        z[:,:4].std(1),z[:,-4:].std(1),np.median(abs(z),1),
        abs(pad[:,-3:]-pad[:,-6:-3]).mean(1),(abs(z)>=2.).sum(1),
        abs(jumps).max(1),(z>0).mean(1),np.clip(z,-1.5,1.5).mean(1),
        valid.mean(1),times[:,-3:]])
    return np.column_stack(features),loc,scale,centers


def estimate(gain,loc,scale,centers,params):
    if gain.shape!=(len(loc),N_CANDIDATES+1) or not np.isfinite(gain).all():
        raise ValueError("invalid utility outputs")
    logits = gain[:,1:]
    weights = np.exp((logits-logits.max(1,keepdims=True))/params["temperature"])
    vote = (weights*centers).sum(1)/weights.sum(1)
    mix = params["mix"]
    return loc+scale*((1.-mix)*vote+mix*gain[:,0]/.32)


def validate_trees(trees,dimension,outputs):
    if not trees or len(trees)>128:
        raise ValueError("invalid tree count")
    for tree in trees:
        # Track the first index beyond each subtree. Require both children
        # to be complete and reject orphaned nodes.
        ends = [0]*len(tree)
        for i in range(len(tree)-1,-1,-1):
            node = tree[i]
            if (not node or type(node[0]) is not int or
                    not all(type(v) in (int,float) and -np.inf<v<np.inf for v in node)):
                raise ValueError("invalid tree node")
            if node[0]==-1:
                if len(node)!=1+outputs:
                    raise ValueError("invalid utility leaf")
                ends[i] = i+1
            elif (len(node)==3 and 0<=node[0]<dimension and type(node[2]) is int
                  and i+1<node[2]<len(tree) and ends[i+1]==node[2]):
                ends[i] = ends[node[2]]
            else:
                raise ValueError("invalid utility split")
        if not ends or ends[0]!=len(tree):
            raise ValueError("incomplete tree")


def validate(model,field):
    dim = describe(np.ones((1,10)),field)[0].shape[1]
    validate_trees(model["trees"],dim,N_CANDIDATES+1)
    for group in ("full","partial","short"):
        p = model[group]
        if not (.001<=p["temperature"]<=.2 and 0<=p["mix"]<=1.):
            raise ValueError("invalid utility weights")
        if not (0<=p["weight"]<=1. and 0<p["limit"]<=(4. if field else 15.)):
            raise ValueError("invalid utility limit")


def guarded(values,times,raw,previous,model,field,name,warnings,failures,end=0):
    n = len(values)
    if n<(4 if field else 2) or n>10 or len(raw[0])!=5 or raw[2] in PROTECTED:
        return previous
    try:
        indices = np.asarray(times,float)+9-end
        if (len(indices)!=n or not np.all(indices==np.floor(indices))
                or indices[0]<0 or indices[-1]>9 or not np.all(np.diff(indices)>0)
                or np.ptp(values)==0.):
            return previous
        group = "full" if n==10 else "partial" if n>=7 else "short"
        policy = model[group]
        if policy["weight"]<=0.:
            return previous
        slots = np.full((1,10),np.nan)
        slots[0,indices.astype(int)] = values
        x,loc,scale,centers = describe(slots,field)
        gains = predict_gains(x[0],model["trees"])
        target = estimate(gains[None],loc,scale,centers,policy)[0]
        observed = slots[0,np.isfinite(slots[0])]
        if n>=7:
            # A lone impulse at the cutoff should not shift the level forecast.
            center = np.median(observed[:-1])
            mad = np.median(abs(observed[:-1]-center))
            if abs(observed[-1]-center)>max(3. if field else 10.,6.*mad):
                return previous
        if not field:
            # Abstain on a disagreement of a full scoring tier. Preserve
            # recovered carriers near a boundary and locally supported levels.
            base = float(np.mean(previous[0]))
            if abs(target-base)>=5.:
                return previous
            if n>=7:
                last = observed[-1]
                saturated = (loc[0]>=90. and last>=90.) or (loc[0]<=10. and last<=10.)
                if saturated or (abs(base-last)<=1. and abs(target-last)>1.):
                    return previous
        cap = policy["limit"]
        path = raw[0]+np.clip(target-raw[0],-cap,cap)
        result = previous[0]+policy["weight"]*(path-previous[0])
        if not np.isfinite(result).all():
            raise ValueError("invalid utility prediction")
        if not field:
            result = np.clip(result,0.,100.)
        return result,previous[1],"utility_"+raw[2]
    except (KeyError,TypeError,ValueError,ArithmeticError,IndexError) as exc:
        warnings.append(f"{name}: utility model unavailable ({exc}), retaining RC3.3 forecast")
        failures.append(name)
        return previous
