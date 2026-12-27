"""Train and calibrate radio estimators on Aug 27 and 28 only."""
import argparse
from pathlib import Path
import json
from multiprocessing import Pool

import numpy as np
from train_motion import serialize
from train_selectors import read_json,write_json,sha256_file,credit
from prepare_receiver import RC31
from ctp3.engines.receiver import describe,alternatives
from ctp3.engines.refinement import predict_gains


def data(cache,days,field):
    m = read_json(cache/"manifest.json")
    if sha256_file(RC31)!=m["reference"]:
        raise ValueError("reference changed")
    rows,refs = [],[]
    for day in days:
        name = f"day{day}.npz"
        if sha256_file(cache/name)!=m["files"][name]["cache"]:
            raise ValueError("changed training data")
        with np.load(cache/name,allow_pickle=False) as z:
            r,b = z["rows"],z["refs"]
        if not (np.all(r[:,0]==day) and np.isfinite(r).all() and np.isfinite(b).all()):
            raise ValueError("invalid receiver data")
        take = r[:,2]==int(not field)
        rows.append(r[take])
        refs.append(b[take])
    return np.vstack(rows),np.vstack(refs)


def labels(rows,field):
    task = "field" if field else "occupancy"
    x,mid,scale,centers = describe(rows[:,7:17],field)
    y = rows[:,17:]
    if not field:
        y = np.broadcast_to(y.mean(1,keepdims=True),y.shape)
    target = np.clip((y-mid[:,None])/scale[:,None],-2.5,2.5)
    target = .45*target+.55*target.mean(1,keepdims=True)
    err = abs(centers[:,:,None]*scale[:,None,None]+mid[:,None,None]-y[:,None,:])
    val = .6*credit(task,err)+.2*(credit(task,err+.6)+credit(task,err-.6))
    val -= (.045 if field else .02)*np.minimum(err,10.)
    utility = val.mean(2)
    return x,np.column_stack([target*.24,utility-utility[:,:1]])


def fit(rows,field):
    from sklearn.ensemble import ExtraTreesRegressor
    x,target = labels(rows,field)
    # Balance the observed day, receiver and representation groups.
    _,idx,n = np.unique(rows[:,[0,1,3]],axis=0,return_inverse=True,return_counts=True)
    weights = len(rows)/(n[idx]*len(n))
    forest = ExtraTreesRegressor(n_estimators=48,max_depth=9,max_features=.8,
                   min_samples_leaf=34,random_state=652,n_jobs=1)
    forest.fit(x,target,sample_weight=weights)
    return forest


def export(forest,rows,field):
    trees = [serialize(t.tree_) for t in forest.estimators_]
    for tree in trees:
        for node in tree:
            if node[0]==-1:
                node[1:6] = [v/.24 for v in node[1:6]]
    x = describe(rows[:512,7:17],field)[0]
    expected = forest.predict(x)
    expected[:,:5] /= .24
    np.testing.assert_allclose([predict_gains(t,trees) for t in x],expected,rtol=0,atol=1.e-9)
    return trees


def predict(forest,rows,field):
    x,mid,scale,centers = describe(rows[:,7:17],field)
    gains = forest.predict(x)
    gains[:,:5] /= .24
    return alternatives(mid,scale,centers,gains,field),gains


def performance(paths,truth,field):
    e = paths-truth
    if not field:
        e = e.mean(-1,keepdims=True)
    e = abs(e)
    score = credit("field" if field else "occupancy",e).mean(-1)*(10 if field else 5)
    return np.stack([score,e.mean(-1)],axis=-1)


def summarize(p):
    return dict(n=len(p),score=p[:,:,0].mean(0).tolist(),mae=p[:,:,1].mean(0).tolist(),
                wins=int(np.sum(p[:,-1,0]>p[:,-2,0]+1.e-8)),
                losses=int(np.sum(p[:,-1,0]<p[:,-2,0]-1.e-8)))


def fold(args):
    cache,field,day,rx,cross = args
    rows,refs = data(cache,[27,28],field)
    source = (rows[:,1]!=rx) if cross else (rows[:,1]==rx)
    train = (rows[:,0]!=day)&source&(refs[:,-1]==0)
    test = (rows[:,0]==day)&(rows[:,1]==rx)
    f = fit(rows[train],field)
    rows,refs = rows[test],refs[test]
    raw = refs[:,:5]
    alt,gains = predict(f,rows,field)
    veto = refs[:,-1]>0
    if not field:
        veto |= gains[:,5:].max(1)<.005
    alt[veto] = raw[veto,None,:]
    truth = rows[:,17:]
    base = performance(raw,truth,field)
    result = {}
    for limit in ((.5,1.5,4.) if field else (1.,3.,7.,15.)):
        delta = np.clip(alt-raw[:,None,:],-limit,limit)
        for weight in (.5,1.):
            changes = performance(raw[:,None,:]+weight*delta,truth[:,None,:],field)-base[:,None,:]
            groups = [rows[:,3]==0]
            if not field:
                groups.append(rows[:,3]==1)
            result[limit,weight] = np.array([changes[g].mean(0) for g in groups])
    print("fold",field,day,rx,int(train.sum()),len(rows),flush=True)
    return result


def select(folds,field):
    candidates = []
    for limit,weight in folds[0]:
        stats = np.concatenate([f[limit,weight] for f in folds])
        for i in range(stats.shape[1]):
            score,mae = stats[:,i].T
            utility = score-(.5 if field else .08)*mae
            quality = .7*utility.mean()+.3*utility.min()
            candidates.append((quality,dict(choice=i,weight=weight,limit=limit),stats[:,i].tolist()))
    return max(candidates,key=lambda c:c[0])


def train(cache,out,workers):
    import sklearn
    out.mkdir(parents=True,exist_ok=False)
    info = {"sklearn":sklearn.__version__,"numpy":np.__version__,"reference":sha256_file(RC31),
            "folds":[[d,r] for d in (27,28) for r in (1,2)]}
    with Pool(workers) as pool:
        folds = pool.map(fold,[(cache,a,d,r,True) for a in (True,False) for d,r in info["folds"]])
    models = {}
    for field,task in ((True,"field"),(False,"occupancy")):
        rows,refs = data(cache,[27,28],field)
        active = refs[:,-1]==0
        value,params,scores = select(folds[:4] if field else folds[4:],field)
        print(task,params,"gain",np.round(scores,5),flush=True)
        if value<=0:
            raise ValueError("no stable improvement over short-window reference")
        info[task] = dict(selection=params,utility=value,change=scores,windows=len(rows),fitted=int(active.sum()))
        forest = fit(rows[active],field)
        models[task] = dict(**params,trees=export(forest,rows,field))
    path = out/"receiver_models.json"
    path.write_bytes(json.dumps(models,separators=(",",":"),allow_nan=False).replace("]],[[","]],\n[[").encode())
    info["sha256"] = sha256_file(path)
    write_json(out/"training.json",info)
    print(info["sha256"],flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=4)
    train(**vars(ap.parse_args()))
