"""Calibrate cross-source borrowing on proxy bands with frozen date partitions."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np

from ctp3.engines.occupancy import snapshot_prior
from ctp3.engines.short_window import duty_forecast
from train_selectors import credit, write_json, sha256_file

WEIGHTS = np.arange(0.,1.01,.125)


def batches(data, size, shuffle):
    # Group by time and bandwidth only. The frequency order defines adjacent
    # bands in one test; shuffled groups check sensitivity to this assumption.
    rng = np.random.default_rng(117)
    for (key,width),records in sorted(data.items()):
        rows = np.array(sorted(records))
        if shuffle:
            rng.shuffle(rows)
        for i in range(0,len(rows),size):
            part = rows[i:i+size]
            if len(part)<5:
                continue
            x,y = part[:,1],part[:,2]
            prior = snapshot_prior(x)
            base = np.array([duty_forecast([a],prior=prior)[0][0] for a in x])
            errors = abs(x[:,None]+(base-x)[:,None]*WEIGHTS-y[:,None])
            yield key,width,errors


def fit(data):
    # Each training day has equal veto power, regardless of sample count.
    daily = {}
    for day in ("27","28"):
        train = {k:v for k,v in data.items() if k[0].startswith(day)}
        rows = [e for size in (5,8,12) for _,_,e in batches(train,size,False)]
        daily[day] = np.mean(credit("occupancy",np.vstack(rows)),axis=0)*5
    gains = np.array([scores-scores[-1] for scores in daily.values()])
    index = int(np.argmax(gains.min(0)))
    return index,daily


def evaluate(data, size, shuffle, index):
    rows = list(batches(data,size,shuffle))
    def summary(series):
        e = np.vstack(series)
        score = credit("occupancy",e)*5
        diff = score[:,index]-score[:,-1]
        return dict(n=len(e),rc2=score[:,-1].mean(),candidate=score[:,index].mean(),
                    persistence=score[:,0].mean(),wins=int((diff>0).sum()),losses=int((diff<0).sum()),
                    mae=[e[:,-1].mean(),e[:,index].mean()])
    return dict(pooled=summary([r[2] for r in rows]),
                by_width={w:summary([e for _,k,e in rows if w==k]) for w in sorted(set(r[1] for r in rows))},
                by_trial={t:summary([e for k,_,e in rows if t==k]) for t in sorted(set(r[0] for r in rows))})


def run(source,out):
    if out.exists():
        raise FileExistsError(out)
    data = defaultdict(list)
    with source.open(encoding="utf8") as file:
        rows = csv.reader(file)
        next(rows)
        for key,width,center,x,y in rows:
            if key[:2] not in ("27","28","29") or not (0<=float(x)<=100 and 0<=float(y)<=100):
                raise ValueError("invalid proxy window")
            data[key,width].append((int(center),float(x),float(y)))
    train = {k:v for k,v in data.items() if k[0][:2] in ("27","28")}
    test = {k:v for k,v in data.items() if k[0][:2]=="29"}
    index,daily = fit(train)
    report = dict(source_sha256=sha256_file(source),train=sum(map(len,train.values())),
                  test=sum(map(len,test.values())),weights=WEIGHTS.tolist(),
                  training_scores={k:v.tolist() for k,v in daily.items()},
                  selected_weight=float(WEIGHTS[index]),checks={})
    print(report["selected_weight"],daily)
    for size in (5,8,12):
        for shuffled in (False,True):
            key = ("shuffled_" if shuffled else "adjacent_")+str(size)
            check = evaluate(test,size,shuffled,index)
            report["checks"][key] = check
            print(key,check["pooled"])
    write_json(out,report)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for opt in ("source","out"):
        ap.add_argument("--"+opt,type=Path,required=True)
    run(**vars(ap.parse_args()))
