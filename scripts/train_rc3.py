"""Fit recovery against the actual frozen RC2 forecast after historical outages."""
import argparse
from collections import Counter
import json
from multiprocessing import Pool
from pathlib import Path
import shutil

import numpy as np

from prepare_rc3 import REFERENCE
from train_motion import serialize
from train_selectors import read_json, write_json, sha256_file
from train_v1 import scores
from ctp3.engines.recovery import ACTIONS, proposals
from ctp3.engines.refinement import predict_gains


def examples(file):
    rows = []
    with np.load(file,allow_pickle=False) as stored:
        data = dict(stored)
    i = j = 0
    for k,(end,stop) in enumerate(zip(data["past_end"],data["truth_end"])):
        past = data["past"][i:end]
        target = data["truth"][j:stop]
        i,j = end, stop
        base = data["base"][k]
        opts = proposals(past[:,0],past[:,1:],base[0],base[1:],data["basis"][k],50.)
        if opts is None:
            continue
        x,paths,active = opts
        old = scores(base[:1],base[1:],target)
        y = np.zeros(len(ACTIONS))
        for index in np.flatnonzero(active):
            path = paths[index]
            delta = scores(path[:1],path[1:],target)-old
            y[index] = delta.mean()-.45*np.maximum(-delta,0).mean()
        rows.append((x,y,active,str(data["group"][k])))
    return rows


def train(cache,out,workers,snapshot=None):
    import sklearn
    from sklearn.ensemble import ExtraTreesRegressor
    info = read_json(cache/"manifest.json")
    if info["reference"] != sha256_file(REFERENCE):
        raise ValueError("reference changed")
    for file,digest in info["shards"].items():
        if sha256_file(cache/file)!=digest:
            raise ValueError("cache changed")
    files = sorted(cache/name for name in info["shards"] if name.startswith("sim_"))
    real = examples(cache/"train.npz")
    groups = Counter(r[3] for r in real)
    print("real",len(real),len(groups),flush=True)
    rows = list(real)
    with Pool(workers) as pool:
        for batch in pool.imap(examples,files):
            rows.extend(batch)
    n = len(rows)-len(real)
    if n<100 or not groups:
        raise ValueError("insufficient examples")
    weight = [n*.25/len(groups)/groups[r[3]] for r in real]+[1.]*n
    x,y,enabled = [np.stack(v) for v in list(zip(*rows))[:3]]
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite data")
    print("fit",x.shape,"active",enabled.sum(0),flush=True)
    forest = ExtraTreesRegressor(n_estimators=64,max_depth=10,min_samples_leaf=10,
                                 max_features=.8,n_jobs=1,random_state=411)
    forest.fit(x,y,sample_weight=weight)
    # Sparse action features jump from zero to log(distance) when enabled.
    # Preserve meaningful domain checks without rejecting rare periodic routes.
    scale = np.maximum(.25,x.std(0))
    scale[19:22] = np.maximum(scale[19:22],1.7)
    scale[26:32] = np.maximum(scale[26:32],2.3)
    model = dict(actions=list(ACTIONS),center=x.mean(0).tolist(),scale=scale.tolist(),
                 margin=.075,trees=[serialize(t.tree_) for t in forest.estimators_])
    out.mkdir(parents=True,exist_ok=False)
    path = out/"rc3_recovery.json"
    path.write_bytes(json.dumps(model,allow_nan=False,separators=(",",":")).replace("]],[[","]],\n[[").encode())
    restored = read_json(path)
    np.testing.assert_allclose([predict_gains(row,restored["trees"]) for row in x],
                               forest.predict(x),rtol=0,atol=1.e-9)
    cfg = read_json(REFERENCE)
    for key in ("selectors","refinement","near_term"):
        filename = cfg[key]["file"]
        shutil.copyfile(REFERENCE.with_name(filename),out/filename)
    cfg.update(engine_version="ctp3-1.1.0-rc3",recovery=dict(file=path.name,sha256=sha256_file(path)))
    if snapshot is not None:
        calibration = read_json(snapshot)
        if calibration["selected_weight"] != 0.:
            raise ValueError("unsupported snapshot weight; re-evaluate the occupancy policy")
        cfg["occupancy"]["independent_snapshots"] = True
        info["snapshot_source"] = calibration["source_sha256"]
    config = out/"challenger_rc3.json"
    write_json(config,cfg)
    info.pop("shards")
    info.update(config_sha256=sha256_file(config),recovery=sha256_file(path),
                real_series=len(groups),real_examples=len(real),simulated_eligible=n,
                eligible_by_action=dict(zip(ACTIONS,enabled.sum(0).tolist())),
                sklearn=sklearn.__version__,numpy=np.__version__)
    write_json(out/"split.json",info)
    print("trained",info,flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for opt in ("cache","out"):
        ap.add_argument("--"+opt,type=Path,required=True)
    ap.add_argument("--workers",type=int,default=8)
    ap.add_argument("--snapshot",type=Path)
    train(**vars(ap.parse_args()))
