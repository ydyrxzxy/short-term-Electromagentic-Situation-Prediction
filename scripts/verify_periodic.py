"""Compare three frozen track engines on the same fresh synthetic histories."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import verify_v11 as v
from train_periodic import RC33
from train_selectors import write_json, sha256_file


SUITES = [
    ("simulation",v.TEST,1000),
    ("transfer",v.TRANSFER,2000),
    ("gaps",tuple(f"outage_{n}" for n in range(60,241,60)),2000),
    ("challenge",v.CHALLENGE,1000),
    ("bends",v.BENDS,2000),
    ("conflicts",v.CONFLICTS,3000),
    ("departures",v.DEPARTURES,3000),
]


def setup(candidate):
    previous,new = v.load_pair(candidate,RC33)
    baseline,_ = v.load_pair(candidate,v.REFERENCE)
    if not new.get("utility.loaded"):
        raise ValueError("missing utility model")
    v.configs = baseline,previous,new


def summary(rows):
    scores = np.array(rows)
    delta = scores[:,2]-scores[:,1]
    return dict(n=len(scores),score=scores.mean(0).tolist(),
                p10=np.percentile(scores,10,axis=0).tolist(),
                wins=int((delta>1.e-8).sum()),losses=int((delta< -1.e-8).sum()),
                wins_v1=int((scores[:,2]>scores[:,0]+1.e-8).sum()),
                losses_v1=int((scores[:,2]<scores[:,0]-1.e-8).sum()))


def run(candidate,out,workers,stream=0):
    if out.exists():
        raise FileExistsError(out)
    setup(candidate)
    motion = v.configs[-1].get("track.drift_model")
    digest = sha256(json.dumps(motion,sort_keys=True).encode()).hexdigest()
    label = "match" if v.configs[-1].get("service.competition") else "rc34"
    results = dict(columns=["v1","rc33",label],rc33=sha256_file(RC33),motion=digest,suites={},
                   candidate=v.sha256_file(candidate))
    groups = defaultdict(list)
    with Pool(workers,initializer=setup,initargs=(candidate,)) as pool:
        for k,(case,families,repeats) in enumerate(SUITES):
            seed = 341000000+1000000*k+100000*stream
            jobs = [(seed+i,families[i%len(families)]) for i in range(repeats*len(families))]
            rows = []
            for family,values in pool.imap(v.example,jobs,chunksize=20):
                groups[family].append(values)
                rows.append(values)
            result = dict(seed=seed,**summary(rows))
            results["suites"][case] = result
            print(case,result,flush=True)
    results["families"] = {k:summary(group) for k,group in groups.items()}
    results["all"] = summary(sum(groups.values(),[]))
    print(results["all"])
    write_json(out,results)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=12)
    ap.add_argument("--stream",type=int,default=0,choices=range(10),help="disjoint seed block")
    run(**vars(ap.parse_args()))
