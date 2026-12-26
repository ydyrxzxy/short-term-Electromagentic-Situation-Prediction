"""Offline competition-schema rehearsal. All labels are local proxies."""
import argparse
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import json

import numpy as np

from train_selectors import CONFIG, data_groups, write_json, track_distance
from validate_selectors import compare, report
from ctp3.service import run_predict


def make_package(folder, fields, occ, tracks, detail):
    # A deterministic format fixture. Select five complete historical series
    # without consulting any future values. No physical grid mapping is implied.
    ids = sorted(k for k,v in fields.items() if np.isfinite(v[:10]).all())[:5]
    grids = [dict(grid_id=k,values=fields[k][:10].tolist()) for k in ids]
    levels = {k:v[:10] for k,v in occ.items() if np.isfinite(v[:10]).any()}
    channels = [dict(source_id=k,occupancy=np.nanmean(v)) for k,v in levels.items()]
    rows = []
    for k, seq in tracks.items():
        points = [dict(t=int(t),x=x,y=y) for t,x,y in seq if t<600]
        if points:
            rows.append(dict(source_id=k,points=points))
    if len(ids)<5 or not channels or not rows:
        return None
    write_json(folder/"field.json",dict(grids=grids))
    write_json(folder/"occupancy.json",dict(channel=channels))
    write_json(folder/"track.json",dict(tracks=rows))
    if detail:
        series={k:[v if np.isfinite(v) else None for v in values] for k,values in levels.items()}
        write_json(folder/"occupancy_minutes.json",dict(sources=series))
    return {k:fields[k] for k in ids}


def run_case(folder, cfg):
    start = perf_counter()
    dest = folder/cfg.stem
    run = run_predict(folder/"history",dest,config_path=cfg)
    elapsed = perf_counter()-start
    # Some real source histories have missing minutes. The documented aggregate
    # fallback is expected there. Numerical or model failures invalidate a run.
    faults = set(run["manifest"]["runtime_fallbacks"]) - {"occupancy_minutes"}
    if run["manifest"]["disabled_models"] or faults:
        raise RuntimeError("model failure during rehearsal")
    with ZipFile(dest/"task3.zip") as z:
        field={r["grid_id"]:r["values"] for r in json.loads(z.read("pred_field.json"))["grids"]}
        occ={r["source_id"]:r["occupancy"] for r in json.loads(z.read("pred_occupancy.json"))["channel"]}
        tracks={}
        for row in json.loads(z.read("pred_track.json"))["tracks"]:
            tracks[row["source_id"]]=np.array([[p["t"]-600,p["x"],p["y"]] for p in row["points"]])
    return (field,occ,tracks),elapsed


def rehearse(data, output, reference=CONFIG, candidate=CONFIG.with_name("official_pipeline.json")):
    output.mkdir(parents=True,exist_ok=False)
    groups = list(data_groups(data))
    result = {}
    for name in ("summary","minutes"):
        pooled, times, cases = [], [], {}
        for label,key,part,fields,occ,tracks in groups:
            if label!="trials":
                continue
            folder=output/name/key
            selected=make_package(folder/"history",fields,occ,tracks,name=="minutes")
            if selected is None:
                continue
            old,_=run_case(folder,reference)
            new,elapsed=run_case(folder,candidate)
            times.append(elapsed)
            rows=list(compare(key,selected,occ,tracks,(old,new)))
            pooled.extend(rows)
            cases[key]=report(rows)
        values=report(pooled)
        result[name]=dict(pooled=values,by_case=cases,service_p95_s=np.percentile(times,95))
        print(name,len(cases),{k:[d[v]["score"] for v in ("baseline","trained")] for k,d in values.items()})
    write_json(output/"metrics.json",result)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("data","output"):
        ap.add_argument("--"+name,type=Path,required=True)
    rehearse(**vars(ap.parse_args()))
