"""Cross-fit relative level corrections by date and compare receiver domains."""
import csv
import argparse
from pathlib import Path

import numpy as np

from ctp3.engines.calibration import quiet_level,level_features
from ctp3.engines.short_window import field_forecast
from train_selectors import credit,write_json,sha256_file


def robust_fit(x,target):
    # Five related horizons. Shrink deviations from the mean correction.
    y = .45*target+.55*target.mean(1,keepdims=True)
    w = np.ones(len(x))
    for _ in range(10):
        gram = x.T@(w[:,None]*x)+np.eye(x.shape[1])*8.
        coef = np.linalg.solve(gram,x.T@(w[:,None]*y))
        w = np.minimum(1.,.6/np.maximum(1.e-9,abs(x@coef-y).mean(1)))
    return coef


def select(rows):
    day,fm,x,target = map(np.asarray,zip(*rows))
    def models(mask):
        return np.stack([robust_fit(x[mask],target[mask]),
                         robust_fit(x[mask & fm],target[mask & fm])])
    oof = np.zeros((len(day),2,5))
    for d in ("27","28"):
        oof[day==d] = np.einsum("nf,mfh->nmh",x[day==d],models(day!=d))
    choices = []
    for a in range(9):
        for b in range(9-a):
            weights = np.array([a,b])/8.
            correction = np.einsum("nmh,m->nh",oof,weights)
            e = abs(np.clip(correction,-.75,.75)-target)
            value = credit("field",e)-.05*np.minimum(e,6.)
            baseline = credit("field",abs(target))-.05*np.minimum(abs(target),6.)
            gain = value-baseline
            # Equal time folds, equal influence for the full channel set and
            # the broadcast subset used as the scheduled field proxy.
            folds = [gain[(day==d)&mask].mean() for d in ("27","28")
                     for mask in (fm,np.ones(len(fm),bool))]
            utility = .7*np.mean(folds)+.3*min(folds)
            choices.append((utility,weights,folds))
    utility,weights,folds = max(choices,key=lambda item:item[0])
    coef = np.einsum("mfh,m->fh",models(np.ones(len(day),bool)),weights)
    return coef,dict(training=len(x),broadcast=int(fm.sum()),weights=weights.tolist(),
                     gains=list(map(float,folds)),utility=float(utility))


def train(radio,out):
    if out.exists():
        raise FileExistsError(out)
    groups = {"quiet":[], "active":[]}
    for key,_,hz,_,kind,*raw in csv.reader(radio.open(encoding="utf8")):
        if kind!="field" or key[:2] not in ("27","28"):
            continue
        y = np.array(raw,float)
        original = field_forecast(y[:10])
        if original[2]!="robust_level":
            continue
        x = level_features(y[:10],original[0])
        group = "quiet" if quiet_level(y[:10]) else "active"
        groups[group].append((key[:2],87500000<=int(hz)<=108000000,x,y[10:]-original[0]))
    result = dict(source=sha256_file(radio),report={},models={})
    for group,rows in groups.items():
        coef,metrics = select(rows)
        result["models"][group] = coef.tolist()
        result["report"][group] = metrics
        print(group,metrics)
    write_json(out,result)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--radio",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    train(**vars(ap.parse_args()))
