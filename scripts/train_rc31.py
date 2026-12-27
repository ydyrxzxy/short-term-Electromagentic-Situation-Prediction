"""Learn paired score gains over RC3, then assemble the candidate profile."""
import argparse
from collections import Counter,defaultdict
import json
from multiprocessing import Pool
from pathlib import Path
import shutil

import numpy as np

from prepare_rc31 import REFERENCE, CONFLICT_SEED, VARIED_SEED
from train_motion import serialize
from train_selectors import read_json,write_json,sha256_file
from train_v1 import scores
from ctp3.engines.correction import proposals
from ctp3.engines.refinement import predict_gains


def examples(file):
    with np.load(file,allow_pickle=False) as stored:
        data = dict(stored)
    rows = []
    i=j=0
    for k,(end,stop) in enumerate(zip(data["past_end"],data["truth_end"])):
        past = data["past"][i:end]
        truth = data["truth"][j:stop]
        i,j=end,stop
        base = data["base"][k]
        options = proposals(past[:,0],past[:,1:],base[0],base[1:],data["basis"][k],50.)
        if options is None:
            continue
        kind,x,paths,active = options
        old = scores(base[:1],base[1:],truth)
        y = np.zeros(len(paths))
        for idx in np.flatnonzero(active):
            delta = scores(paths[idx,:1],paths[idx,1:],truth)-old
            y[idx] = delta.mean()-.40*np.maximum(-delta,0).mean()
        rows.append((kind,x,y,str(data["group"][k]) if file.name=="train.npz" else None))
    return rows


def fit(rows):
    from sklearn.ensemble import ExtraTreesRegressor
    models,stats = {},{}
    for kind,items in rows.items():
        x,y = [np.stack(v) for v in list(zip(*items))[:2]]
        groups = Counter(r[2] for r in items if r[2] is not None)
        n = sum(r[2] is None for r in items)
        weights = [1. if k is None else .18*n/len(groups)/groups[k] for _,_,k in items]
        if not np.isfinite(x).all() or not np.isfinite(y).all() or n<300:
            raise ValueError("insufficient or invalid training data")
        forest = ExtraTreesRegressor(n_estimators=48,max_depth=9,min_samples_leaf=10,
                                     max_features=.85,n_jobs=1,random_state=743)
        forest.fit(x,y.ravel() if kind=="site" else y,sample_weight=weights)
        scale = np.maximum(.25,x.std(0))
        if kind=="site":
            scale[-3:] = np.maximum(scale[-3:],2.)
        model = dict(center=x.mean(0).tolist(),scale=scale.tolist(),
                     margin=.05 if kind=="turn" else .07,
                     trees=[serialize(t.tree_) for t in forest.estimators_])
        np.testing.assert_allclose([predict_gains(row,model["trees"]) for row in x],
                                   forest.predict(x).reshape(y.shape),rtol=0,atol=1.e-9)
        models[kind] = model
        stats[kind] = dict(real_windows=len(x)-n,real_series=len(groups),simulated=n)
        print(kind,stats[kind],flush=True)
    if set(models)!={"turn","site"}:
        raise ValueError("missing motion group")
    return models,stats


def train(cache,radio,out,workers,conflicts,varied):
    import sklearn
    manifest = read_json(cache/"manifest.json")
    info = read_json(radio/"report.json")
    if not sha256_file(REFERENCE)==manifest["reference"]==info["reference"]:
        raise ValueError("reference mismatch")
    for name,digest in manifest["shards"].items():
        if sha256_file(cache/name)!=digest:
            raise ValueError("shard changed")
    if sha256_file(radio/"calibration.json")!=info["sha256"]:
        raise ValueError("radio artifact changed")
    rows = defaultdict(list)
    files = [cache/name for name in sorted(manifest.pop("shards"))]
    for label,directory,seed in (("conflicts",conflicts,CONFLICT_SEED),("varied",varied,VARIED_SEED)):
        extra = read_json(directory/"manifest.json")
        if extra["reference"]!=manifest["reference"] or extra["first_seed"]!=seed:
            raise ValueError("RC3 reference or sample stream mismatch")
        for name,digest in sorted(extra.pop("shards").items()):
            if sha256_file(directory/name)!=digest:
                raise ValueError("extra shard changed")
            files.append(directory/name)
        manifest[label] = extra
    with Pool(workers) as pool:
        for batch in pool.imap(examples,files):
            for kind,x,y,group in batch:
                rows[kind].append((x,y,group))
    models,stats = fit(rows)
    out.mkdir(exist_ok=False,parents=True)
    models["radio"] = read_json(radio/"calibration.json")
    path = out/"rc31_models.json"
    path.write_bytes(json.dumps(models,allow_nan=False,separators=(",",":")).replace("]],[[","]],\n[[").encode())
    cfg = read_json(REFERENCE)
    for key in ("selectors","refinement","near_term","recovery"):
        file = cfg[key]["file"]
        shutil.copyfile(REFERENCE.with_name(file),out/file)
    cfg.update(engine_version="ctp3-1.1.0-rc3.1",correction=dict(file=path.name,sha256=sha256_file(path)))
    config = out/"challenger_rc31.json"
    write_json(config,cfg)
    manifest.update(config_sha256=sha256_file(config),correction=sha256_file(path),
                    calibration=info["sha256"],stats=stats,sklearn=sklearn.__version__,numpy=np.__version__)
    write_json(out/"split.json",manifest)
    print("trained",manifest["correction"])


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("cache","radio","out","conflicts","varied"):
        ap.add_argument("--"+k,type=Path,required=True)
    ap.add_argument("--workers",type=int,default=8)
    train(**vars(ap.parse_args()))
