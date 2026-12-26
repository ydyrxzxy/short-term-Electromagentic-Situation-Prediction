"""Train on Aug 27/28, evaluate once on Aug 29. No device or frequency identifiers in X."""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from train_motion import serialize
from train_selectors import credit, sha256_file, write_json
from ctp3.engines.short_window import field_forecast, duty_forecast
from ctp3.engines.radio import radio_choices, predict_radio


def train(source, out):
    out.mkdir(parents=True,exist_ok=False)
    report = {"source_sha256":sha256_file(source)}
    models = {}
    for task in ("field","occupancy"):
        items = []
        with source.open(encoding="utf-8") as stream:
            rows = csv.reader(stream)
            next(rows)
            for key,rx,hz,bw,kind,*values in rows:
                if kind != task:
                    continue
                y = np.array(values,float)
                past = y[:10]
                original = (field_forecast if kind=="field" else duty_forecast)(past)
                x, paths = radio_choices(task,past,original[0])
                err = paths-y[10:]
                if task=="occupancy":
                    err = err.mean(axis=1,keepdims=True)
                utility = credit(task,abs(err)).mean(axis=1)
                items.append((key,rx,past,original,x,utility,y[10:]))
        train_rows = [r for r in items if r[0][:2] in ("27","28")]
        test_rows = [r for r in items if r[0][:2]=="29"]
        x = np.stack([r[4] for r in train_rows])
        scores = np.stack([r[5] for r in train_rows])
        clf = ExtraTreesRegressor(n_estimators=32, max_depth=7, min_samples_leaf=24,
                                  max_features=.85, random_state=100)
        clf.fit(x,scores[:,1:]-scores[:,:1])
        model = dict(center=x.mean(0).tolist(),scale=np.maximum(.1,x.std(0)).tolist(),
                     margin=.004 if task=="field" else .015,
                     trees=[serialize(tree.tree_) for tree in clf.estimators_])
        models[task] = model
        results = []
        for key,rx,past,original,features,score,truth in test_rows:
            alt,_,method = predict_radio(task,past,np.arange(-9,1),original,model)
            e = alt-truth
            if task=="occupancy":
                e = e.mean(keepdims=True)
            results.append((key,rx,score[0],credit(task,abs(e)).mean(),int(method.startswith("radio_"))))
        def stats(group):
            a = np.array([r[2:] for r in group],float)
            weight = 10 if task=="field" else 5
            return dict(n=len(a),baseline=a[:,0].mean()*weight, trained=a[:,1].mean()*weight,
                        changed=int(a[:,2].sum()), wins=int((a[:,1]>a[:,0]).sum()),
                        losses=int((a[:,1]<a[:,0]).sum()))
        report[task] = dict(train=len(x), train_groups=len(set(r[0] for r in train_rows)),
                            day29=stats(results),by_trial={k:stats([r for r in results if r[0]==k])
                            for k in sorted(set(r[0] for r in results))})
        print(task,len(x),report[task]["day29"],flush=True)
    write_json(out/"models.json",models)
    write_json(out/"metrics.json",report)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for opt in ("source","out"):
        ap.add_argument("--"+opt,type=Path,required=True)
    train(**vars(ap.parse_args()))
