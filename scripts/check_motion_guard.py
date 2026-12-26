"""Compare a history-only safeguard against the identical guard with frozen trees."""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from train_motion import FAMILIES, NOVEL, RECOVERY, simulate
from train_selectors import (CONFIG, TrackEngine, credit, history, load_config,
                             read_json, sha256_file, track_distance, write_json)
from ctp3.engines.selection import guarded_motion, select
from validate_selectors import validate


def setup(selector):
    global model
    model = selector


def compare_simulation(job):
    seed, family = job
    series = simulate(seed, family)
    ds = history("28_0855", {"sim":series}, 600)
    cfg = load_config(CONFIG)
    cfg.set("track.selector", {"extended":True, "recovery":True})
    log = {}
    TrackEngine(ds,cfg).predict(ds.origin_utc,candidate_log=log)
    features, paths, t, xy = log["sim"]
    target = series[series[:,0]>=600].copy()
    target[:,0] -= 600
    choices = (features,paths)
    options = [paths["baseline"], select(choices,model)[0],
               guarded_motion(t,xy,choices,{"rule_only":True})[0],
               guarded_motion(t,xy,choices,model)[0]]
    result = []
    for path in options:
        predicted = np.column_stack([np.arange(0,301,5),np.vstack([xy[-1],path]).round(3)])
        d = track_distance(predicted,target)
        result.append(credit("track",d).mean()*5)
    return family, result


def compare(data, run, out, workers):
    manifest = read_json(run/"split.json")
    if sha256_file(run/"experimental.json") != manifest["config_sha256"]:
        raise ValueError("parent model changed")
    config = read_json(run/"experimental.json")
    model = config["track"]["selector"]
    if not model.get("recovery"):
        raise ValueError("expected a recovery model")
    model["guarded"] = True
    out.mkdir(parents=True,exist_ok=False)
    for name, selector in [("rule",{"rule_only":True,"guarded":True}), ("combined",model)]:
        folder = out/name
        cfg = read_json(CONFIG)
        cfg["track"]["selector"] = selector
        cfg["engine_version"] = "ctp3-0.8.1-experimental-"+name
        write_json(folder/"experimental.json",cfg)
        write_json(folder/"split.json",dict(manifest,parent=manifest["config_sha256"],
                   config_sha256=sha256_file(folder/"experimental.json")))
        print(name,flush=True)
        validate(data,folder,folder/"validation")
    test = tuple(dict.fromkeys(FAMILIES+NOVEL+RECOVERY))
    scores = {k:[] for k in test}
    jobs = [(1000000+i,test[i%len(test)]) for i in range(200*len(test))]
    with Pool(workers,initializer=setup,initargs=(model,)) as pool:
        for family, item in pool.imap(compare_simulation,jobs,chunksize=12):
            scores[family].append(item)
    scores["all"] = sum(scores.values(),[])
    report = {}
    for family, rows in scores.items():
        s = np.array(rows)
        report[family] = dict(n=len(s),baseline=s[:,0].mean(),forest=s[:,1].mean(),
                              rule=s[:,2].mean(),combined=s[:,3].mean(),
                              wins=int((s[:,3]>s[:,0]).sum()),losses=int((s[:,3]<s[:,0]).sum()))
        print(family,len(s),s.mean(0).round(4))
    write_json(out/"synthetic.json",report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data","run","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--workers",type=int,default=4)
    compare(**vars(ap.parse_args()))
