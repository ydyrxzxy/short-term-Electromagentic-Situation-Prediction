"""Paired proxy evaluation of the actual serialized forecasts, including missing targets."""
import argparse
from collections import Counter
from datetime import timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from train_selectors import (CONFIG, TASKS, data_groups, history, track_distance,
                             read_json, write_json, sha256_file, load_config)
from replay_trials import metrics
from ctp3.engines import FieldEngine, OccupancyEngine, TrackEngine
from ctp3.io import write_csv
from ctp3.schema import FieldRecord, OccupancyRecord, TargetCell
from ctp3.submission import _export_official
from ctp3.timeutil import to_iso


def inputs(key, fields, occ, tracks):
    ds = history(key, tracks, 600)
    ds.field_unit, ds.field_unit_status = "dBμV", "uncalibrated"
    stamps = [ds.origin_utc + timedelta(minutes=m-9) for m in range(10)]
    for name, values in fields.items():
        if not np.isfinite(values[:10]).all():
            continue
        ds.target_cells.append(TargetCell(name, 0, 0))
        for ts, v in zip(stamps, values[:10]):
            ds.field.append(FieldRecord(ts, name, 0, 0, v, ds.field_unit, v, ds.field_unit))
    for name, values in occ.items():
        for ts, v in zip(stamps, values[:10]):
            if np.isfinite(v):
                ds.occupancy.append(OccupancyRecord(ts, name, name, 0, 1, v))
    return ds.validate()


def forecast(ds, cfg, out):
    origin = ds.origin_utc
    field = FieldEngine(ds, cfg).predict(origin)["blocks"]
    duty = OccupancyEngine(ds, cfg).predict(origin)["blocks"]
    result = TrackEngine(ds, cfg).predict(origin)
    if result["diagnostics"].get("runtime_fallbacks"):
        raise ValueError(result["warnings"])
    tracks = result["tracks"]
    usage = Counter([t["basis"] for t in tracks] +
                    [c["basis"] for blocks,k in [(field,"cells"),(duty,"sources")]
                     for b in blocks[:1] for c in b[k]])
    pred = dict(origin_utc=to_iso(origin), track=tracks, field=field, occupancy=duty,
                field_unit=ds.field_unit, unit_status=ds.field_unit_status,
                input_style=dict(time_mode="numeric", numeric_base_utc=to_iso(origin)))
    # Some replay windows have RTK only. Serialize with the same strict boundary
    # as the competition without manufacturing missing sections for package checks.
    _export_official(pred, out, cfg=cfg, tz=ZoneInfo("UTC"), tz_name="UTC",
                     evaluation_id=None, source_manifest=None, source_diagnostics=None)
    f = {r["grid_id"]: r["values"] for r in read_json(out/"pred_field.json")["grids"]}
    o = {r["source_id"]: r["occupancy"] for r in read_json(out/"pred_occupancy.json")["channel"]}
    t = {}
    for row in read_json(out/"pred_track.json")["tracks"]:
        points = np.array([[p["t"], p["x"], p["y"]] for p in row["points"]])
        if not np.array_equal(points[:, 0], np.arange(0,301,5)):
            raise ValueError("wrong serialized time grid")
        t[row["source_id"]] = points
    return (f, o, t), usage


def compare(key, fields, occ, tracks, pair):
    for name, y in fields.items():
        if np.isfinite(y[:10]).all():
            for j, v in enumerate(y[10:]):
                if np.isfinite(v):
                    yield [key,"field",name,j+1,*[abs(p[0][name][j]-v) for p in pair],abs(y[9]-v)]
    for name, y in occ.items():
        if np.isfinite(y[10:]).all():
            v = y[10:].mean()
            mean = np.nanmean(y[:10]) if np.isfinite(y[:10]).any() else np.inf
            yield [key,"occupancy",name,5,*[abs(p[1].get(name,np.inf)-v) for p in pair],abs(mean-v)]
    for name, pts in tracks.items():
        past = pts[pts[:, 0]<600]
        target = pts[(pts[:,0]>=600) & (pts[:,0]<900)].copy()
        target[:,0] -= 600
        ds = [track_distance(p[2][name], target) if name in p[2] else np.full(len(target),np.inf)
              for p in pair]
        hold = np.linalg.norm(target[:,1:] - (past[-1,1:] if len(past) else np.inf), axis=1)
        for sec, d0, d1, simple in zip(target[:,0], *ds, hold):
            yield [key,"track",name,int(sec),d0,d1,simple]


def report(rows):
    result = {}
    for task, weight in zip(TASKS, (10,5,5)):
        chosen = [r for r in rows if r[1] == task]
        if not chosen:
            continue
        detail = {}
        for column, label in enumerate(("baseline","trained","simple"), 4):
            info = metrics(chosen, task, column)
            info["score"] = round(weight * info["score_fraction"], 5)
            if task == "track":
                info["over_300m"] = sum(300 < float(r[column]) < np.inf for r in chosen)
            detail[label] = info
        result[task] = detail
    return result


def validate(data, run, out):
    manifest = read_json(run/"split.json")
    if sha256_file(run/"experimental.json") != manifest["config_sha256"]:
        raise ValueError("selector weights changed after fit")
    for name, digest in manifest["inputs"].items():
        if sha256_file(data/name) != digest:
            raise ValueError(f"input changed: {name}")
    configs = [load_config(p) for p in (CONFIG, run/"experimental.json")]
    evaluate_pair(data, configs, out)


def evaluate_pair(data, configs, out):
    out.mkdir(parents=True, exist_ok=False)
    all_rows, usage = [], {}
    for label, key, part, fields, occ, tracks in data_groups(data):
        ds = inputs(key, fields, occ, tracks)
        folder = out/label/key
        base, _ = forecast(ds, configs[0], folder/"baseline")
        fitted, counts = forecast(ds, configs[1], folder/"trained")
        usage[f"{label}/{key}"] = dict(counts)
        all_rows.extend(r+[label,part] for r in compare(key, fields, occ, tracks, (base,fitted)))
    write_csv(out/"errors.csv", ["trial","task","source","offset","baseline","trained","simple",
                                "dataset","partition"], all_rows)
    summaries = {}
    for value in ("train","date","device","device_date","original","other","other_plan","trials"):
        rows = [r for r in all_rows if value in r[-2:] and r[0] != "27_1900"]
        summaries[value] = report(rows)
        print(value, {k:[v[m]["score"] for m in ("baseline","trained","simple")]
                      for k,v in summaries[value].items()})
    write_json(out/"metrics.json", summaries)
    write_json(out/"usage.json", usage)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("data","run","out"):
        ap.add_argument("--"+arg, type=Path, required=True)
    validate(**vars(ap.parse_args()))
