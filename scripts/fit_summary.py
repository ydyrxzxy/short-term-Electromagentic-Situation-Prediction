"""Evaluate an empirical conditional prior for a single occupancy percentage."""
from pathlib import Path
import argparse
import csv
import numpy as np
from train_selectors import credit, write_json, data_groups, sha256_file


def fit_summary(x, y):
    # Learn a bounded shift (percentage points) for each integer level.
    # Kernel-weighted bin scores with shrinkage toward zero at sparse levels.
    shifts = np.arange(-2.,2.01,.25)
    scores = credit("occupancy",abs(x[:,None]+shifts-y[:,None]))
    delta = scores-scores[:,8:9]
    weights = np.exp(-.5*((np.arange(101)[:,None]-x)/3.)**2)
    gains = (weights @ delta)/(weights.sum(axis=1,keepdims=True)+100.)
    return np.where(gains.max(axis=1)>.005,shifts[gains.argmax(axis=1)],0.)


def check(x,y,shift):
    adjusted = np.clip(x+np.interp(x,np.arange(101),shift),0,100)
    before=credit("occupancy",abs(x-y))
    after=credit("occupancy",abs(adjusted-y))
    return dict(n=len(x), baseline=5*before.mean(), trained=5*after.mean(),
                wins=int((after>before).sum()),losses=int((after<before).sum()),
                mae_before=abs(x-y).mean(),mae_after=abs(adjusted-y).mean())


def main(radio,data,out):
    records=[]
    with radio.open() as f:
        for key,rx,hz,bw,task,*values in csv.reader(f):
            if task=="occupancy":
                y=np.array(values,float)
                records.append((int(key[:2]),y[:10].mean(),y[10:].mean()))
    days,x,y=np.array(records).T
    hold=days==29
    offsets=fit_summary(x[~hold],y[~hold])
    channels=check(x[hold],y[hold],offsets)
    source=[]
    for label,key,_,_,occ,_ in data_groups(data):
        for values in occ.values():
            if np.isfinite(values[:10]).any() and np.isfinite(values[10:]).all():
                source.append((int(key[:2]),np.nanmean(values[:10]),values[10:].mean()))
    day,s,t=np.array(source).T
    result=dict(source=sha256_file(radio),offsets=offsets.tolist(),train=int((~hold).sum()),
                channel29=channels,per_source=check(s,t,offsets),
                per_source29=check(s[day==29],t[day==29],offsets))
    if out.exists():
        raise FileExistsError(out)
    write_json(out,result)
    print(channels,result["per_source"],result["per_source29"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("radio","data","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    main(**vars(ap.parse_args()))
