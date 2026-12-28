"""Train expected score and robust residuals for complete and partial histories."""
import argparse
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.ensemble import ExtraTreesRegressor

from ctp3.engines.utility import describe, estimate, validate
from ctp3.engines.refinement import predict_gains
from train_motion import serialize
from train_selectors import read_json,write_json,sha256_file
from train_periodic import RC33

SEED = 1880


def read_rows(cache,days,field,receiver=0):
    m = read_json(cache/"manifest.json")
    if not m.get("partial_history") or m["stride"]!=3:
        raise ValueError("expected a three-minute stride with natural gaps")
    pieces = []
    for day in days:
        name = f"day{day}.npz"
        if sha256_file(cache/name)!=m["files"][name]["sha256"]:
            raise ValueError("receiver cache changed")
        with np.load(cache/name,allow_pickle=False) as z:
            a = z["rows"]
        if (a.shape[1]!=22 or not np.all(a[:,0]==day) or np.isinf(a).any()
                or not np.isfinite(a[:,:7]).all() or not np.isfinite(a[:,17:]).all()):
            raise ValueError("invalid receiver observations")
        use = a[:,2]==int(not field)
        if receiver:
            use &= a[:,1]==receiver
        pieces.append(a[use])
    return np.vstack(pieces)


def features(h,field):
    n = np.isfinite(h).sum(1)
    if n.min()<2 or n.max()>10:
        raise ValueError("at least two minutes are required")
    result = None
    for length in np.unique(n):
        mask = n==length
        values = describe(h[mask],field)
        if result is None:
            result = [np.empty((len(h),*v.shape[1:])) for v in values]
        for arr,v in zip(result,values):
            arr[mask] = v
    return result


def targets(h,y,field):
    x,loc,scale,centers = features(h,field)
    if not field:
        y = y.mean(1,keepdims=True)
    # Smooth the official tiers. Use the mean future duty for each source,
    # and separate per-minute errors for field level.
    bins = ((3.,.5,.5),(6.,.75,.5)) if field else ((3.,.5,.4),(5.,.6,.4),(10.,1.1,.2))
    utility = np.zeros_like(centers)
    levels = loc[:,None]+centers*scale[:,None]
    if not field:
        levels = np.clip(levels,0.,100.)
    for point in y.T:
        err = abs(levels-point[:,None])
        for threshold,width,weight in bins:
            utility += weight*expit((threshold-err)/width)
        utility -= (.05 if field else .025)*np.minimum(err,14.)
    utility /= y.shape[1]
    shift = np.clip((y.mean(1)-loc)/scale,-2.,2.)
    return x,np.column_stack([.32*shift,utility-utility[:,:1]])


def sample_weight(rows):
    # Keep a large receiver or many overlapping bands from dominating.
    _,idx,n = np.unique(rows[:,[0,1,3]],axis=0,return_inverse=True,return_counts=True)
    return len(rows)/(n[idx]*len(n))


def fit(rows,field,workers,noise=None):
    if not set(np.unique(rows[:,0]))<={27,28}:
        raise ValueError("expected training dates only")
    n = np.isfinite(rows[:,7:17]).sum(1)
    rows = rows[n>=2]
    full = n[n>=2]==10
    if full.sum()<500 or (~full).sum()<500:
        raise ValueError("insufficient training samples")
    rng = np.random.default_rng(SEED)
    x,y,w = [],[],[]
    def add(a,h,weight):
        inp,t = targets(h,a[:,17:],field)
        x.append(inp)
        y.append(t)
        w.append(weight*sample_weight(a))
    add(rows,rows[:,7:17],1.)
    clean = rows[full]
    # The same output is shared by all views. Only the history is perturbed.
    for mode in ("stale","missing"):
        h = clean[:,7:17].copy()
        if mode=="stale":
            h[:,-1] = np.nan
        else:
            h[np.arange(len(h))[:,None],rng.random((len(h),9)).argsort(1)[:,:2]] = np.nan
        add(clean,h,.55)
    if noise is not None:
        add(rows,augment(rows[:,7:17],field,noise,rng),.45)
    forest = ExtraTreesRegressor(n_estimators=48,max_depth=9,min_samples_leaf=32,
                                max_features=.7,random_state=217,n_jobs=workers)
    forest.fit(np.vstack(x),np.vstack(y),sample_weight=np.concatenate(w))
    return forest,dict(windows=len(rows),complete=int(full.sum()),partial=int((~full).sum()),
                       augmented=int(sum(map(len,w))-len(rows)),seed=SEED)


def save_model(forest,params,example,field):
    trees = [serialize(t.tree_) for t in forest.estimators_]
    for tree in trees:
        for node in tree:
            if node[0]==-1:
                node[1:] = [round(v,7) for v in node[1:]]
    out = dict(**params,trees=trees)
    validate(out,field)
    x = features(example,field)[0]
    np.testing.assert_allclose([predict_gains(t,trees) for t in x],
                               forest.predict(x),rtol=0,atol=1.e-7)
    return out



def load_noise(aux,day=None,dates=None):
    """Separate nuisance distributions. Keep receiver labels independent of IQ."""
    with np.load(aux/"iq.npz",allow_pickle=False) as z:
        owner = z["owner"]
        use = z["train"][owner]
        if day is not None:
            if day not in (27,28) or dates is None or len(dates)!=len(z["train"]):
                raise ValueError("unverified IQ split")
            use &= dates[owner]==day
        kind = z["is_wav"][owner[use]]
        iq = z["values"][use]
        paired = iq[:,[0,2]].copy()
        ids = owner[use]
        for recording in np.unique(ids):
            sel = ids==recording
            paired[sel] -= np.median(paired[sel],axis=0)
    with np.load(aux/"shr.npz",allow_pickle=False) as z:
        a = z["rows"]
        if not set(np.unique(a[:,0]))<={27,28}:
            raise ValueError("unexpected sweep date")
        if day is not None:
            a = a[a[:,0]==day]
        counts = dict(iq_train=int(use.sum()),iq_excluded=int((~use).sum()),
                      iq_sources=len(np.unique(ids)),sweep_files=int(z["used"]),
                      sweep_seen=int(z["total"]),sweep_pairs=len(a))
    groups = [paired[kind],paired[~kind],a[:,2:]]
    if any(not len(g) or not np.isfinite(g).all() for g in groups):
        raise ValueError("missing or invalid fluctuation data")
    return groups,counts


def augment(h,field,noise,rng):
    # Sample a source type uniformly and alter one or two *observed* minutes.
    # Activity is converted into a bounded disturbance in percentage points.
    corrupt = h.copy()
    order = np.where(np.isfinite(h),rng.random(h.shape),np.inf).argsort(1)
    for slot in range(2):
        source = rng.integers(len(noise),size=len(h))
        if slot:
            source[rng.random(len(h))<.65] = -1
        for k,dist in enumerate(noise):
            pos = np.flatnonzero(source==k)
            jitter = dist[rng.integers(len(dist),size=len(pos)),int(not field)]
            delta = np.clip(jitter,-6.,6.) if field else np.clip(jitter*100.,-15.,15.)
            corrupt[pos,order[pos,slot]] += delta*rng.choice([-1,1],size=len(pos))
    return corrupt if field else np.clip(corrupt,0.,100.)


def policy(field):
    # Tuned on reciprocal date and receiver splits of days 27/28.
    def rule(temp,mix,limit):
        return dict(temperature=temp,mix=mix,limit=limit,weight=1.)
    if field:
        return dict(full=rule(.02,.35,4.),partial=rule(.02,.35,4.),short=rule(.008,.35,4.))
    return dict(full=rule(.008,0.,15.),partial=rule(.012,.35,8.),short=rule(.02,.7,8.))


def train(cache,out,workers,receiver,aux):
    import sklearn
    noise,details = (None,None) if aux is None else load_noise(aux)
    if receiver and noise is not None:
        raise ValueError("leave-one-receiver-out training excludes external perturbations")
    out.mkdir(parents=True,exist_ok=False)
    manifest = read_json(cache/"manifest.json")
    days = [27,28]
    info = dict(reference=sha256_file(RC33),days=days,receiver=receiver,
                data={str(d):manifest["files"][f"day{d}.npz"]["sha256"] for d in days},
                numpy=np.__version__,sklearn=sklearn.__version__,extra=details)
    models = {}
    for task in ("field","occupancy"):
        field = task=="field"
        rows = read_rows(cache,days,field,receiver)
        forest,meta = fit(rows,field,workers,noise)
        h = rows[:,7:17]
        valid = h[np.isfinite(h).sum(1)>=2]
        model = save_model(forest,policy(field),valid[::max(1,len(valid)//450)],field)
        models[task] = model
        info[task] = dict(meta,excluded_single=len(h)-len(valid))
        print(task,info[task],flush=True)
    write_json(out/"radio.json",models)
    info["sha256"] = sha256_file(out/"radio.json")
    write_json(out/"training.json",info)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=6)
    ap.add_argument("--receiver",type=int,choices=[0,1,2],default=0)
    ap.add_argument("--aux",type=Path,help="optional training-only IQ and sweep features")
    train(**vars(ap.parse_args()))
