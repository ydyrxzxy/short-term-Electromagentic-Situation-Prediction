"""Measure independent device transfer and frozen dual-receiver accuracy on day 29."""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from train_receiver import data,fit,fold,select,predict,performance,summarize
from train_selectors import read_json,sha256_file,write_json
from ctp3.engines.receiver import forecast


def audit(args):
    cache,model,field,source = args
    task = "field" if field else "occupancy"
    if source:
        # Neither the fit nor tuning sees a single row from the target receiver.
        scores = [fold((cache,field,d,source,False)) for d in (27,28)]
        _,params,_ = select(scores,field)
        train,base = data(cache,[27,28],field)
        use = (train[:,1]==source)&(base[:,-1]==0)
        forest = fit(train[use],field)
    else:
        meta = read_json(model/"training.json")
        weights = model/"receiver_models.json"
        if sha256_file(weights)!=meta["sha256"]:
            raise ValueError("unverified receiver weights")
        fitted = read_json(weights)[task]
        params = meta[task]["selection"]
    rows,refs = data(cache,[29],field)
    if source:
        take = rows[:,1]!=source
        rows,refs = rows[take],refs[take]
    raw = refs[:,:5]
    if source:
        paths,gains = predict(forest,rows,field)
        delta = paths[:,params["choice"]]-raw
        candidate = raw+params["weight"]*np.clip(delta,-params["limit"],params["limit"])
        veto = refs[:,-1]>0
        if not field:
            veto |= gains[:,5:].max(1)<.005
        candidate[veto] = raw[veto]
    else:
        times = np.arange(-9,1)
        def run(r,b):
            original = (b[:5],1.,"robust_drift" if b[-1] else "ordinary")
            return forecast(r[7:17],times,original,original,fitted,field)[0]
        candidate = np.stack([run(r,b) for r,b in zip(rows,refs)])
    result = performance(np.stack([raw,refs[:,5:10],refs[:,10:15],candidate],axis=1),
                         rows[:,None,17:],field)
    groups = {}
    for rx in sorted(set(rows[:,1].astype(int))):
        for band in range(1 if field else 2):
            mask = (rows[:,1]==rx)&(rows[:,3]==band)
            name = f"rx{rx}_"+("band" if band else "channel")
            # Use disjoint windows for primary estimates, retain dense windows for sensitivity.
            groups[name] = dict(all=summarize(result[mask]),
                                disjoint=summarize(result[mask&(rows[:,6]%15==0)]))
            print(task,source,name,np.round(groups[name]["disjoint"]["score"],5),
                  np.round(groups[name]["disjoint"]["mae"],5),flush=True)
    return f"{task}_{source}",dict(training_receiver=source or "both",selection=params,groups=groups)


def verify(cache,model,out,workers):
    if out.exists():
        raise FileExistsError(out)
    with Pool(workers) as pool:
        checks = dict(pool.map(audit,[(cache,model,field,source)
             for field in (True,False) for source in (0,1,2)]))
    write_json(out,dict(columns=["untrained","v1","rc31","candidate"],
            day=29,training=read_json(model/"training.json"),checks=checks))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("cache","model","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--workers",type=int,default=6)
    verify(**vars(ap.parse_args()))
