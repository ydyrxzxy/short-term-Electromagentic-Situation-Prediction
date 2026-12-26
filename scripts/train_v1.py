"""Fit per-horizon gains on historical windows and independent simulated routes."""
import argparse
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from train_selectors import (CONFIG, TrackEngine, credit, history, load_config, read_json,
                             sha256_file, write_json, data_groups, track_distance)
from train_motion import FAMILIES, NOVEL, RECOVERY, serialize, simulate
from ctp3.engines.adaptive import BANDS, H, candidates, forecast
from ctp3.engines.selection import forest_gain

TRAIN = FAMILIES + RECOVERY
TEST = tuple(dict.fromkeys(TRAIN + NOVEL))


def records(key, tracks, cutoff):
    ds = history(key,tracks,cutoff)
    log = {}
    TrackEngine(ds,load_config(CONFIG)).predict(ds.origin_utc,candidate_log=log)
    for name, (_,paths,t,xy) in log.items():
        points = tracks[name]
        target = points[(points[:,0]>=cutoff)&(points[:,0]<cutoff+300)].copy()
        if len(target):
            target[:,0] -= cutoff
            yield name, t, xy, paths["baseline"], target


def scores(xy, path, target):
    points = np.column_stack([np.r_[0,H],np.vstack([xy[-1],path]).round(3)])
    return credit("track",track_distance(points,target))


def example(record):
    name,t,p,base,target = record
    _,_,opts = candidates(t,p,base,50)
    if opts is None:
        return None
    x,paths = opts
    score = np.stack([scores(p,path,target) for path in paths])
    gains = []
    for lo,hi in zip(BANDS,BANDS[1:]):
        mask = (target[:,0]>=lo)&(target[:,0]<hi)
        if mask.sum()< (hi-lo)/2:
            return None
        gains.extend((score[1:,mask]-score[0,mask]).mean(axis=1))
    return x,gains


def sim_record(seed, families):
    family = families[seed%len(families)]
    record = next(records("28_0855",{"simulation":simulate(seed,family)},600))
    return family,record


def train_sim(seed):
    return example(sim_record(seed,TRAIN)[1])


def initialize(model):
    global weights
    weights = model


def check_sim(seed):
    family,(_,t,p,base,target) = sim_record(seed, TEST)
    alt,_ = forecast(t,p,base,50,weights)
    rule,_ = forecast(t,p,base,50,None)
    return family,[5*scores(p,path,target).mean() for path in (base,rule,alt)]


def main(data,run,out,count,workers):
    import sklearn
    from sklearn.ensemble import ExtraTreesRegressor
    if not 100<=count<=100000:
        raise ValueError("invalid simulation count")
    manifest = read_json(run/"split.json")
    for f,digest in manifest["inputs"].items():
        if sha256_file(data/f)!=digest:
            raise ValueError(f"unexpected input {f}")
    out.mkdir(parents=True,exist_ok=False)
    rows, ids = [], []
    for label,key,part,_,_,tracks in data_groups(data):
        if part!="train":
            continue
        for cut in range(360,601,30):
            for record in records(key,tracks,cut):
                row = example(record)
                if row is not None:
                    rows.append(row)
                    ids.append((key,record[0]))
    counts = Counter(ids)
    print("Training: real series, cuts",len(counts),len(ids),flush=True)
    with Pool(workers) as pool:
        for i,row in enumerate(pool.imap(train_sim,range(2000000,2000000+count),chunksize=10),1):
            if row is not None:
                rows.append(row)
            if i%2000==0:
                print(i,"simulated",len(rows),"eligible",flush=True)
    nsim = len(rows)-len(ids)
    w = [nsim*.25/len(counts)/counts[k] for k in ids] + [1.]*nsim
    x,y = map(np.array,zip(*rows))
    clf = ExtraTreesRegressor(n_estimators=32,max_depth=7,min_samples_leaf=18,
                              max_features=.85,random_state=100)
    clf.fit(x,y,sample_weight=w)
    model = dict(center=x.mean(0).tolist(),scale=np.maximum(.12,x.std(0)).tolist(),margin=.09,
                 trees=[serialize(tree.tree_) for tree in clf.estimators_])
    for f,v in zip(x[::17],clf.predict(x[::17])):
        np.testing.assert_allclose(forest_gain(f.astype(np.float32),model["trees"]),v,atol=1.e-9)
    cfg=read_json(CONFIG)
    cfg.update(engine_version="ctp3-1.0.0-performance")
    cfg["track"].update(adaptive=True, gain_model=model)
    write_json(out/"experimental.json",cfg)
    manifest.update(config_sha256=sha256_file(out/"experimental.json"),real_series=len(counts),
                    cuts=len(ids),simulated=count,eligible=nsim,sklearn=sklearn.__version__)
    write_json(out/"split.json",manifest)
    print("model saved",flush=True)
    result = {k:[] for k in TEST}
    with Pool(workers,initializer=initialize,initargs=(model,)) as pool:
        for k,row in pool.imap(check_sim,range(3000000,3000000+200*len(TEST)),chunksize=10):
            result[k].append(row)
    result["all"]=sum(result.values(),[])
    report = {}
    for k,rows in result.items():
        a=np.array(rows)
        report[k]=dict(n=len(a),baseline=a[:,0].mean(),rule=a[:,1].mean(),trained=a[:,2].mean(),
                       wins=int((a[:,2]>a[:,0]).sum()),losses=int((a[:,2]<a[:,0]).sum()))
        print(k,len(rows),a.mean(0).round(4))
    write_json(out/"synthetic.json",report)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for opt in ("data","run","out"):
        ap.add_argument("--"+opt,type=Path,required=True)
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--count",type=int,default=14000)
    main(**vars(ap.parse_args()))
