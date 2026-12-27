"""RC3.3 short-window models. Fit only on days 27 and 28."""
import argparse
import json
from pathlib import Path
from multiprocessing import Pool

import numpy as np

from ctp3.engines.resolution import field_levels,inputs,masked_inputs,weights
from train_receiver import data,performance
from train_selectors import sha256_file,write_json
from prepare_ambiguity import RC32

SEEDS = tuple(range(548,552))


def calibrate(h,raw,y,groups):
    """Choose the narrow-range blend by worst and average day/device gains."""
    base = performance(raw,y,True)
    trials = []
    for latest in (1.,.75,.5):
        for weight in (.25,.375,.5):
            change = performance(field_levels(h,raw,weight,latest),y,True)-base
            stats = np.array([change[groups==g].mean(0) for g in np.unique(groups)])
            gain = stats[:,0]-.5*stats[:,1]
            value = .7*gain.mean()+.3*gain.min()
            trials.append((value,dict(latest=latest,weight=weight),stats.tolist()))
    return max(trials,key=lambda a:a[0])


def fit_field(rows,refs):
    mask = (refs[:,-1]==0)&(np.ptp(rows[:,7:17],axis=1)<=3.)
    if mask.sum()<500:
        raise ValueError("too few quiet windows")
    rows,refs = rows[mask],refs[mask]
    value,params,diff = calibrate(rows[:,7:17],refs[:,:5],rows[:,17:],10*rows[:,0]+rows[:,1])
    if value<=0:
        raise ValueError("no stable gain for the field correction")
    return params,dict(used=len(rows),parameters=params,utility=value,change=diff)


def mask(h,seed):
    """Simulate absent minutes without leaking the deleted readings."""
    rng = np.random.default_rng(seed)
    modes = rng.integers(0,4,len(h))
    columns = rng.random(h.shape).argsort(1)
    history = h.copy()
    for j in (0,1):
        idx = np.flatnonzero(modes>j)
        history[idx,columns[idx,j]] = np.nan
    history[(modes==0)|(modes==3),-1] = np.nan
    return history


def learn(job):
    """Two tanh hidden layers. Adam optimizes Huber and smoothed score losses."""
    from scipy.special import expit
    h,raw,y,seed,field = job
    x,loc,scale = (inputs(h,raw) if raw is not None else
                   masked_inputs(mask(h,seed),field))
    center = x.mean(0)
    std = x.std(0).clip(.15)
    x = np.clip((x-center)/std,-5,5).astype("f")
    target = (y if field else y.mean(1,keepdims=True)).astype("f")
    loc,scale = loc.astype("f"),scale.astype("f")
    rng = np.random.default_rng(seed)
    layers = []
    for dim,size in ((x.shape[1],48),(48,24),(24,1)):
        init = (.1 if size==1 else .9)/np.sqrt(dim)
        layers.extend([rng.normal(0.,init,(dim,size)).astype("f"),np.zeros(size,"f")])
    ma,va = [0]*len(layers),[0]*len(layers)
    it = 0
    epochs = 16 if raw is not None else 14
    bins = ((3.,.55,.5),(6.,.8,.5)) if field else ((3.,.85,.4),(5.,.95,.4),(10.,1.2,.2))
    for epoch in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0,len(x),512):
            ids = order[start:start+512]
            q,s = x[ids],scale[ids]
            a,w,b,v,c,bias = layers
            z1 = np.tanh(q@a+w)
            z2 = np.tanh(z1@b+v)
            err = (z2@c+bias)*s+loc[ids]-target[ids]
            e = abs(err)
            slope = np.clip(err/s,-.7,.7)
            reward = np.zeros_like(err)
            for level,delta,wt in bins:
                g = expit((level-e)/delta)
                reward += (wt/delta)*g*(1-g)
            slope += np.sign(err)*reward*np.minimum(s,3. if field else 10.)*(1 if field else 4)
            dc = slope.mean(1,keepdims=True)/len(ids)
            db = (dc@c.T)*(1.-z2*z2)
            da = (db@b.T)*(1.-z1*z1)
            grads = [q.T@da,da.sum(0),z1.T@db,db.sum(0),z2.T@dc,dc.sum(0)]
            it += 1
            rate = .003*(.1+.9*(1.-epoch/epochs))*np.sqrt(1.-.999**it)/(1.-.9**it)
            for j,g in enumerate(grads):
                ma[j] = .9*ma[j]+.1*g
                va[j] = .999*va[j]+.001*g*g
                layers[j] -= rate*ma[j]/(np.sqrt(va[j])+1.e-7)
    return [a.tolist() for a in [center,std,*layers]]


def fit_networks(rows,refs,workers,*,masked=False,field=False):
    use = np.ones(len(rows),bool) if masked else refs[:,-1]==0
    if use.sum()<500:
        raise ValueError("too few radio windows")
    arr = (rows[use,7:17],None if masked else refs[use,:5],rows[use,17:])
    seeds = tuple(range(899,903)) if masked else SEEDS
    if masked and not field:
        seeds += tuple(range(1800,1804))
    jobs = [(*arr,seed,field) for seed in seeds]
    if workers>1:
        with Pool(min(workers,len(jobs))) as pool:
            nets = pool.map(learn,jobs)
    else:
        nets = list(map(learn,jobs))
    result = dict(networks=nets)
    weights(result,42 if field else 45,len(seeds))
    return result,dict(used=int(use.sum()),seeds=list(seeds),epochs=14 if masked else 16)


def train(cache,out,workers):
    if out.exists():
        raise FileExistsError(out)
    models = {}
    info = dict(reference=sha256_file(RC32),numpy=np.__version__,days=[27,28])
    for task in ("field","occupancy"):
        rows,refs = data(cache,info["days"],task=="field")
        if task=="field":
            result,meta = fit_field(rows,refs)
        else:
            result,meta = fit_networks(rows,refs,workers)
        key = "masked_"+task
        models[key],info[key] = fit_networks(rows,refs,workers,masked=True,field=task=="field")
        models[task] = result
        info[task] = dict(windows=len(rows),**meta)
        print(task,info[task],flush=True)
    out.mkdir(parents=True,exist_ok=False)
    path = out/"radio.json"
    path.write_bytes(json.dumps(models,separators=(",",":"),allow_nan=False).encode())
    write_json(out/"training.json",dict(sha256=sha256_file(path),**info))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=4)
    train(**vars(ap.parse_args()))
