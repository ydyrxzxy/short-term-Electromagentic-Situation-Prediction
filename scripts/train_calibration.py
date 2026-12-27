"""Fit score differences on days 27 and 28. Evaluate day 29 separately."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np

from ctp3.engines.calibration import occupancy_options,calibrate
from ctp3.engines.radio import predict_radio
from ctp3.engines.refinement import predict_gains
from ctp3.engines.short_window import field_forecast,duty_forecast
from train_motion import serialize
from train_selectors import credit,load_config,CONFIG,sha256_file,write_json,read_json

REFERENCE = CONFIG.with_name("challenger_rc3.json")


def rows(radio,bands):
    for filename,n in ((radio,5),(bands,3)):
        with filename.open(encoding="utf8") as stream:
            reader = csv.reader(stream)
            next(reader)
            for row in reader:
                key = row[0]
                if key[:2] not in ("27","28","29"):
                    raise ValueError("unknown date")
                y = np.array(row[n:],float)
                if len(y)!=15:
                    raise ValueError("expected 10+5 minutes")
                if np.isfinite(y).all():
                    yield key,("channel" if n==5 else "band"),(row[4] if n==5 else "occupancy"),y


def baseline(cfg,task,history):
    if task=="field":
        return field_forecast(history)
    original = duty_forecast(history)
    return predict_radio(task,history,np.arange(-9,1),original,cfg.get("occupancy.radio_model"))


def errors(task,paths,truth):
    residual = paths-truth
    if task=="occupancy":
        residual = residual.mean(1,keepdims=True)
    return abs(residual)


def train(radio,bands,out,levels):
    import sklearn
    from sklearn.ensemble import ExtraTreesRegressor
    out.mkdir(parents=True,exist_ok=False)
    cfg = load_config(REFERENCE)
    if not cfg.get("recovery.loaded"):
        raise ValueError("verified RC3 required")
    levels = read_json(levels)
    if levels["source"]!=sha256_file(radio):
        raise ValueError("level calibration data changed")
    groups = defaultdict(list)
    for key,source,task,seq in rows(radio,bands):
        hist = seq[:10]
        original = baseline(cfg,task,hist)
        if task=="field" or key[:2]=="29":
            groups[task].append((key,source,seq,original,None,None))
            continue
        x,p = occupancy_options(hist,original[0])
        change = (p-p[0]).mean(1,keepdims=True)
        bounded = np.clip(p[0]+np.clip(change,-1.,1.),0,100)
        e = errors(task,bounded,seq[10:])
        # Smooth the grading thresholds and use absolute errors to distinguish ties.
        jitter = np.arange(-4,5)*.2
        soft = credit(task,np.maximum(e[:,:,None]+jitter,0)).mean(2)
        value = .55*credit(task,e)+.45*soft-.02*np.minimum(10,e)
        delta = value[1:]-value[0]
        y = (delta-.1*np.maximum(-delta,0)).mean(1)
        groups[task].append((key,source,seq,original,x,y))
    report = dict(reference=sha256_file(REFERENCE),channel_sha256=sha256_file(radio),
                  band_sha256=sha256_file(bands),sklearn=sklearn.__version__,numpy=np.__version__)
    models = {}
    for task,items in groups.items():
        train = [r for r in items if r[0][:2] in ("27","28")]
        def fit(source):
            x,y = [np.stack([r[i] for r in train if r[1]==source]) for i in (4,5)]
            forest = ExtraTreesRegressor(n_estimators=40,max_depth=8,min_samples_leaf=24,
                                         max_features=.8,n_jobs=1,random_state=602)
            forest.fit(x,y)
            fitted = dict(center=x.mean(0).tolist(),scale=np.maximum(.25,x.std(0)).tolist(),
                          limit=1.,margin=.004,
                          trees=[serialize(t.tree_) for t in forest.estimators_])
            np.testing.assert_allclose([predict_gains(row,fitted["trees"]) for row in x],
                                       forest.predict(x),rtol=0,atol=1.e-9)
            return fitted
        if task=="occupancy":
            model = fit("channel")
            model["peer"] = fit("band")
        else:
            model = dict(limit=.75,levels=levels["models"])
            report["cross_fit"] = levels["report"]
        models[task] = model
        held = defaultdict(list)
        for key,source,seq,original,_,_ in items:
            if key[:2]!="29":
                continue
            alt = calibrate(task,seq[:10],np.arange(-9,1),original,model)[0]
            error = errors(task,np.stack([original[0],alt]),seq[10:])
            held[source].append((key,error))
        def stats(rows):
            a = np.stack([r[1] for r in rows])
            score = credit(task,a).mean(2)*(10 if task=="field" else 5)
            delta = score[:,1]-score[:,0]
            return dict(n=len(a),score=score.mean(0).tolist(),mae=a.mean((0,2)).tolist(),
                        wins=int((delta>1.e-8).sum()),losses=int((delta< -1.e-8).sum()))
        report[task] = dict(training=len(train),train_trials=len(set(r[0] for r in train)),
                            day29={s:stats(v) for s,v in held.items()},
                            trials={s:{k:stats([r for r in v if r[0]==k])
                                    for k in sorted(set(r[0] for r in v))} for s,v in held.items()})
        print(task,len(train),report[task]["day29"],flush=True)
    path = out/"calibration.json"
    path.write_bytes(json.dumps(models,allow_nan=False,separators=(",",":")).replace("]],[[","]],\n[[").encode())
    report["sha256"] = sha256_file(path)
    write_json(out/"report.json",report)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for opt in ("radio","bands","out","levels"):
        ap.add_argument("--"+opt,type=Path,required=True)
    train(**vars(ap.parse_args()))
