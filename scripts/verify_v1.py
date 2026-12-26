"""Evaluate a frozen deployment profile, including its guarded inference path."""
import argparse
import csv
from collections import defaultdict
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from train_selectors import (CONFIG, START, credit, data_groups, history, read_json, sha256_file,
                             write_json, load_config, TrackEngine)
from train_v1 import TEST, scores
from train_motion import simulate
from ctp3.engines.radio import predict_radio
from ctp3.engines.short_window import duty_forecast, field_forecast


def setup(path):
    global config, reference
    config = load_config(path)
    reference = load_config(CONFIG)


def synthetic(i):
    family = TEST[i%len(TEST)]
    obs = simulate(5000000+i,family)
    target = obs[obs[:,0]>=600].copy()
    target[:,0]-=600
    ds = history("28_0855",{"sim":obs},600)
    values = []
    for cfg in (reference,config):
        result = TrackEngine(ds,cfg).predict(ds.origin_utc)
        if result["warnings"]:
            raise ValueError(result["warnings"])
        track = result["tracks"][0]
        start = track.get("origin_estimate",track["last_observed"])
        xy = np.array([[p["east_m"],p["north_m"]] for p in [start,*track["points"]]])
        if xy.shape!=(61,2) or not np.isfinite(xy).all():
            raise ValueError("invalid trajectory")
        values.append(5*scores(xy[:1],xy[1:],target).mean())
    return family,values


def stats(rows):
    a = np.array(rows)
    return dict(n=len(a),baseline=a[:,0].mean(),candidate=a[:,1].mean(),
                wins=int((a[:,1]>a[:,0]+1.e-8).sum()),losses=int((a[:,1]<a[:,0]-1.e-8).sum()),
                p10=np.percentile(a,10,axis=0).tolist())


def radio_check(path, cfg):
    summary = {}
    for task in ("field","occupancy"):
        records = defaultdict(list)
        model = cfg.get(task+".radio_model")
        with path.open() as f:
            for trial,rx,hz,bw,kind,*values in csv.reader(f):
                if trial[:2]!="29" or kind!=task:
                    continue
                y = np.array(values,float)
                base = (field_forecast if kind=="field" else duty_forecast)(y[:10])
                alt = predict_radio(task,y[:10],np.arange(-9,1),base,model) if model else base
                delta = np.stack([base[0],alt[0]]) - y[10:]
                if task=="occupancy":
                    delta=delta.mean(axis=1,keepdims=True)
                points = credit(task,abs(delta)).mean(axis=1)*(10 if task=="field" else 5)
                records[trial].append(points)
        summary[task] = {k:stats(v) for k,v in records.items()}
        summary[task]["all"] = stats(sum(records.values(),[]))
    return summary


def audit(root,data):
    # Audit missing targets after validation only. Never create a target list
    # for inference from the future. Check both RTK files, including discarded fixes.
    gaps = []
    for label,key,part,_,_,tracks in data_groups(data):
        for name,seq in tracks.items():
            if not np.any(seq[:,0]<600):
                gaps.append(dict(dataset=label,trial=key,device=name,points=len(seq),
                                 first_s=int(seq[:,0].min()-600),raw_rows=0,in_area=0))
    missing = defaultdict(list)
    for gap in gaps:
        missing[gap["device"]].append(gap)
    files = sorted((root/"数据源3").rglob("*.csv"))
    for file in files:
        with file.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["device_code"] not in missing:
                    continue
                stamp = datetime.strptime(row["report_time"],"%d/%m/%Y %H:%M:%S")
                for gap in missing[row["device_code"]]:
                    if 0 <= (stamp-START[gap["trial"]]).total_seconds() < 600:
                        gap["raw_rows"] += 1
                        if 113.45<float(row["longitude"])<113.57 and 31.79<float(row["latitude"])<31.91:
                            gap["in_area"] += 1
    return dict(files=len(files),missing=gaps)


def main(config_path, radio, root, data, output, workers, seed_offset=0):
    if output.exists():
        raise FileExistsError(output)
    cfg=load_config(config_path)
    if seed_offset < 0:
        raise ValueError("seed offset must be nonnegative")
    result=dict(profile=sha256_file(config_path),audit=audit(root,data),radio=radio_check(radio,cfg),
                first_seed=5000000+seed_offset)
    print("gaps", result["audit"],flush=True)
    for name,rows in result["radio"].items():
        print(name,rows["all"],flush=True)
    items=defaultdict(list)
    with Pool(workers,initializer=setup,initargs=(config_path,)) as pool:
        for family,values in pool.imap(synthetic,range(seed_offset,seed_offset+200*len(TEST)),chunksize=10):
            items[family].append(values)
    items["all"]=sum(items.values(),[])
    result["motion"]={k:stats(v) for k,v in items.items()}
    print("motion",result["motion"]["all"])
    write_json(output,result)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("config-path","radio","root","data","output"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--seed-offset",type=int,default=0)
    main(**vars(ap.parse_args()))
