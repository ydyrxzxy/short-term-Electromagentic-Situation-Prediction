"""Learn tradeoffs between alternative futures, with validation by whole history."""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from prepare_ambiguity import RC32, FIRST_SEED
from train_selectors import read_json,write_json,sha256_file
from train_motion import serialize
from ctp3.engines.ambiguity import ACTIONS,proposals
from ctp3.engines.refinement import predict_gains


def credits(paths,truth):
    # Match competition interpolation, including the prediction at t=0.
    t = np.arange(300)
    j = t//5
    paths = np.round(paths,3)
    curve = paths[:,j]+(paths[:,j+1]-paths[:,j])*(t%5)[None,:,None]/5.
    err = np.linalg.norm(curve[None]-truth[:,None],axis=-1)
    return np.clip((300.-err)/200.,0.,1.).mean(-1)


def examples(path):
    with np.load(path,allow_pickle=False) as z:
        d = dict(z)
    start = 0
    result = []
    for i,end in enumerate(d["ends"]):
        hist = d["history"][start:end]
        start = end
        base,ref = d["base"][i],d["reference"][i]
        opt = proposals(hist[:,0],hist[:,1:],ref,base,d["method"][i],50.)
        if opt is None or opt[2] is not None:
            continue
        x,paths,_ = opt
        score = credits(np.concatenate([paths,base[None],ref[None]]),d["truth"][i])
        result.append((x,score))
    return result


def collect(cache,out,workers):
    meta = read_json(cache/"manifest.json")
    if meta["seed"]!=FIRST_SEED or meta["reference"]!=sha256_file(RC32):
        raise ValueError("reference or training stream mismatch")
    if out.exists():
        raise FileExistsError(out)
    files = []
    for name,digest in sorted(meta["shards"].items()):
        if sha256_file(cache/name)!=digest:
            raise ValueError("training shard changed")
        files.append(cache/name)
    rows = []
    with Pool(workers) as pool:
        for group in pool.imap(examples,files):
            rows.extend(group)
    if len(rows)<1000:
        raise ValueError("insufficient ambiguous examples")
    features,scores = map(np.stack,zip(*rows))
    np.savez(out,features=features,scores=scores,seed=meta["seed"],count=meta["count"],
             reference=meta["reference"])
    print(len(rows),np.round(5*scores.mean(0),4),flush=True)


def fit(data,out):
    from sklearn.ensemble import ExtraTreesRegressor
    if out.exists():
        raise FileExistsError(out)
    with np.load(data,allow_pickle=False) as z:
        x,s = z["features"],z["scores"]
        ref,count,seed = str(z["reference"]),int(z["count"]),int(z["seed"])
    if ref!=sha256_file(RC32) or seed!=FIRST_SEED:
        raise ValueError("unexpected training cache")
    if not (np.isfinite(x).all() and np.isfinite(s).all() and len(x)>=1000):
        raise ValueError("invalid training cache")
    # Use a fifth of the histories only to select the utility tradeoff.
    hold = np.arange(len(x))%5==0
    # Count each lost point against V1 twice. An average gain alone would
    # otherwise hide large losses on plausible stationary futures.
    utility = s+np.minimum(0.,s-s[:,:,[-1]])
    relative = utility[:,:,:-2]-utility[:,:,[-2]]
    est = ExtraTreesRegressor(n_estimators=48,max_depth=9,min_samples_leaf=18,
                              max_features=.8,random_state=638,n_jobs=1)
    est.fit(x[~hold],relative[~hold].reshape((~hold).sum(),-1))
    changes = est.predict(x[hold]).reshape(-1,4,len(ACTIONS))
    checks = s[hold]
    center = x[~hold].mean(0)
    scale = np.maximum(.24,x[~hold].std(0))
    supported = np.max(abs((x[hold]-center)/scale),axis=1)<=4
    # Check both sides of each median, including noisy and short departures.
    groups = [np.ones(hold.sum(),bool)]
    for index in (9,12):
        low = x[hold,index]<np.median(x[~hold,index])
        if low.any() and not low.all():
            groups.extend((low,~low))
    ids = np.arange(len(checks))
    # Precompute the expected cost for all actions. Keep calibration history
    # groups intact even when the selected action is the previous path.
    delta = checks[:,:,:-1]-checks[:,:,[-1]]
    fallout = -np.minimum(0.,delta)
    sample_weights = np.stack([g/g.sum() for g in groups])
    def evaluate(weights,margin):
        utility = np.einsum("nka,k->na",changes,weights)
        action = np.where((utility.max(1)>margin)&supported,utility.argmax(1),len(ACTIONS))
        strata = sample_weights@delta[ids,:,action]
        improvement = strata[0]
        downside = fallout[ids,:,action].mean(0)
        realized = improvement+checks[:,:,-1].mean(0)
        value = (.35*improvement.min()+.35*improvement.mean()
                 +.30*strata.min(axis=1).mean()-.15*downside.max())
        return value,realized,improvement,downside
    trials = []
    for coast in range(1,9):
        for stop in range(1,7):
            for reverse in range(1,7):
                static = 16-coast-stop-reverse
                if not 2<=static<=9:
                    continue
                weights = np.array([coast,stop,reverse,static])/16.
                for margin in (.0,.01,.025):
                    score,realized,improvement,downside = evaluate(weights,margin)
                    trials.append((score,weights,margin,realized,improvement,downside))
    _,weights,margin,realized,change,downside = max(trials,key=lambda a:a[0])
    if np.min(change)<=0:
        raise ValueError("insufficient calibration gain across futures")
    print("selection",weights,margin,"validation",realized*5,"vs v1",change*5,flush=True)
    y = np.einsum("nka,k->na",relative,weights)
    est.fit(x,y)
    trees = [serialize(t.tree_) for t in est.estimators_]
    np.testing.assert_allclose([predict_gains(row,trees) for row in x[:1024]],
                               est.predict(x[:1024]),rtol=0,atol=1.e-9)
    model = dict(actions=list(ACTIONS),center=x.mean(0).tolist(),scale=np.maximum(.24,x.std(0)).tolist(),
                 margin=margin,trees=trees)
    report = dict(reference=ref,seed=seed,count=count,accepted=len(x),calibration=int(hold.sum()),
                  weights=weights.tolist(),margin=margin,calibration_scores=(5*realized).tolist(),
                  calibration_downside=(5*downside).tolist(),
                  calibration_gain_v1=(5*change).tolist())
    write_json(out,dict(model=model,training=report))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=8)
    args = ap.parse_args()
    if args.cache:
        collect(args.cache,args.data,args.workers)
    fit(args.data,args.out)
