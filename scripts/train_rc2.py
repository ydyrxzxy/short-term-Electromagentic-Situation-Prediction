"""Train a short-term trajectory correction against frozen V1.1 RC1."""
import argparse
from collections import Counter
import json
from multiprocessing import Pool
from pathlib import Path
import shutil

import numpy as np

from train_selectors import (CONFIG, TrackEngine, data_groups, history, load_config,
                             read_json, sha256_file, write_json)
from train_v11 import perturb
from train_motion import serialize, simulate
from train_v1 import TRAIN, scores
from ctp3.engines.near_term import ACTIONS, END
from ctp3.engines.refinement import predict_gains

REFERENCE = CONFIG.with_name("challenger_v11.json")
FIRST_SEED = 21000000


def setup():
    global rc1
    rc1 = load_config(REFERENCE)
    if not rc1.get("refinement.loaded") or rc1.get("near_term.loaded"):
        raise ValueError("verified RC1 required")


def rows(key, sequences, observed, cut):
    ds = history(key, observed, cut)
    if not ds.tracks:
        return
    log = {}
    result = TrackEngine(ds,rc1).predict(ds.origin_utc,near_log=log)
    if result["warnings"]:
        raise ValueError(result["warnings"])
    for name,(anchor,base,options) in log.items():
        seq = sequences[name]
        target = seq[(seq[:,0] >= cut) & (seq[:,0] < cut+END*5)].copy()
        target[:,0] -= cut
        if (len(target) < 50 or target[0,0] > 10 or target[-1,0] < 80
                or np.max(np.diff(target[:,0])) > 15):
            continue
        features,paths,enabled,_ = options
        old = scores(anchor[None],base,target)
        labels = []
        for path in paths:
            delta = scores(anchor[None],path,target)-old
            labels.append(delta.mean() - .35*np.maximum(-delta,0).mean())
        yield name,features,labels,enabled


def maneuvers(seed):
    """Nonuniform velocity, temporary stops, curved motion and burst errors."""
    rng = np.random.default_rng(seed)
    t = np.arange(900.)
    knots = np.arange(0,951,50)
    speed = np.interp(t,knots,rng.uniform(1,17,len(knots)))
    if rng.random()<.45:
        start = rng.integers(480,650)
        speed[start:start+rng.integers(10,100)] = 0
    intervals = int(rng.choice([30,60,90,150]))
    angular = np.repeat(rng.uniform(-.045,.045,900//intervals), intervals)
    heading = np.cumsum(angular)+rng.uniform(-np.pi,np.pi)
    truth = np.cumsum(speed[:,None]*np.column_stack([np.cos(heading),np.sin(heading)]),axis=0)
    idx = np.arange(0,600,rng.choice([1,2,3,5]))
    idx = idx[rng.random(len(idx))>.15]
    measured = truth[idx]+rng.normal(0,rng.uniform(.1,10),(len(idx),2))
    if rng.random()<.5:
        foreign = truth[0]+rng.normal(0,500,2)
        wrong = rng.random(len(idx))<rng.uniform(.05,.3)
        measured[wrong] = foreign+rng.normal(0,4,(wrong.sum(),2))
    return np.vstack([np.column_stack([idx,measured]),np.column_stack([t[600:],truth[600:]])])


def simulation(i):
    seed = FIRST_SEED+i
    seq = (maneuvers(seed) if i%3 == 0
           else simulate(seed,TRAIN[i%len(TRAIN)]))
    rng = np.random.default_rng(seed+1000000)
    obs = perturb(seq[seq[:,0]<600],rng,rng.choice(4,p=[.7,.14,.04,.12]))
    return next(rows("28_0855",{"sim":seq},{"sim":obs},600),None)


def train(data,run,out,count,workers):
    import sklearn
    from sklearn.ensemble import ExtraTreesRegressor
    if not 1000 <= count <= 100000:
        raise ValueError("expected 1000 to 100000 simulations")
    setup()
    original = read_json(run/"split.json")
    if sha256_file(REFERENCE) != original["config_sha256"]:
        raise ValueError("RC1 profile differs from the training manifest")
    for f,digest in original["inputs"].items():
        if sha256_file(data/f) != digest:
            raise ValueError(f"changed input {f}")
    out.mkdir(parents=True,exist_ok=False)
    rng = np.random.default_rng(202)
    items,ids = [],[]
    for _,key,part,_,_,seqs in data_groups(data):
        if part != "train" or not seqs:
            continue
        for cut in range(180,811,30):
            for mode in range(4):
                obs = {}
                for k, a in seqs.items():
                    # Express corruption windows in seconds from this history's start.
                    start = max(0,cut-600)
                    past = a[(a[:,0]>=start) & (a[:,0]<cut)].copy()
                    past[:,0] -= start
                    obs[k] = perturb(past,rng,mode)
                    obs[k][:,0] += start
                for name,*record in rows(key,seqs,obs,cut):
                    ids.append((key,name))
                    items.append(record)
    groups = Counter(ids)
    print("real series",len(groups),"windows",len(ids),flush=True)
    with Pool(workers,initializer=setup) as pool:
        for i, row in enumerate(pool.imap(simulation,range(count),chunksize=10),1):
            if row is not None:
                items.append(row[1:])
            if i%1000 == 0:
                print("simulated",i,"usable",len(items)-len(ids),flush=True)
    nsim = len(items)-len(ids)
    if not groups or nsim < 100:
        raise ValueError("insufficient training examples")
    weights = [nsim*.25/len(groups)/groups[k] for k in ids] + [1.]*nsim
    x,y,enabled = map(np.array,zip(*items))
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("invalid row")
    forest = ExtraTreesRegressor(n_estimators=64,max_depth=9,min_samples_leaf=12,
                                 max_features=.8,n_jobs=1,random_state=202)
    forest.fit(x,y,sample_weight=weights)
    model = dict(actions=list(ACTIONS),center=x.mean(0).tolist(),scale=np.maximum(x.std(0),.25).tolist(),
                 margin=.065,trees=[serialize(t.tree_) for t in forest.estimators_])
    path = out/"rc2_near.json"
    path.write_bytes(json.dumps(model,allow_nan=False,separators=(",",":")).replace("]],[[","]],\n[[").encode())
    restored = read_json(path)
    np.testing.assert_allclose([predict_gains(row,restored["trees"]) for row in x],
                               forest.predict(x),rtol=0,atol=1.e-9)
    cfg = read_json(REFERENCE)
    for key in ("selectors","refinement"):
        filename = cfg[key]["file"]
        shutil.copyfile(REFERENCE.with_name(filename),out/filename)
    cfg.update(engine_version="ctp3-1.1.0-rc2",near_term=dict(file=path.name,sha256=sha256_file(path)))
    config = out/"challenger_rc2.json"
    write_json(config,cfg)
    meta = dict(inputs=original["inputs"],reference=sha256_file(REFERENCE),
                config_sha256=sha256_file(config),near_term=sha256_file(path),
                first_seed=FIRST_SEED,simulated=count,simulated_eligible=nsim,
                real_series=len(groups),real_examples=len(ids),
                eligible_by_action=dict(zip(ACTIONS,enabled.sum(0).tolist())),
                sklearn=sklearn.__version__,numpy=np.__version__)
    write_json(out/"split.json",meta)
    print("trained",meta,flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data","run","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--workers",type=int,default=6)
    ap.add_argument("--count",type=int,default=24000)
    train(**vars(ap.parse_args()))
