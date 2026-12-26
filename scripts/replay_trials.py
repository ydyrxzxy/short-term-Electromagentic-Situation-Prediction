"""Replay Suizhou trials with a strict 600 s cutoff and 300 s holdout."""
import argparse
import csv
from collections import defaultdict
from datetime import timedelta, timezone
from pathlib import Path
import sys

import numpy as np
from suizhou_samples import TRIALS, STARTS, ROOT

sys.path.insert(0, str(ROOT / "src"))
from ctp3.io import write_json, write_csv
from ctp3.service import run_predict
from ctp3.timeutil import parse_time, to_iso

CONFIG = ROOT / "configs" / "real_pipeline.json"
SITES = {"1": ("G78_75", 785., 755.), "2": ("G18_35", 185., 355.)}


def samples(folder):
    levels = defaultdict(lambda: np.full(15, np.nan))
    duty = defaultdict(lambda: np.zeros((15, 2)))
    tracks = defaultdict(list)
    with (folder / "radio.csv").open() as f:
        for row in csv.DictReader(f):
            trial, rx = row["trial"], row["receiver"]
            m, hz, bw = int(row["minute"]), int(row["hz"]), int(row["bw"])
            if 87_500_000 <= hz <= 108_000_000:
                levels[trial, rx, hz, bw][m] = float(row["level"])
            if not row["occupancy"]:
                continue
            for source, mhz in TRIALS[trial].items():
                half_width = 4_000_000 if source in {"comm", "radar"} else 100_000
                if abs(hz - mhz * 1e6) < half_width:
                    n = int(row["valid"])
                    duty[trial, source][m] += [n * float(row["occupancy"]), n]
    with (folder / "rtk.csv").open() as f:
        for row in csv.DictReader(f):
            tracks[row["trial"], row["device"]].append(
                (int(row["second"]), float(row["x"]), float(row["y"])))
    return levels, duty, tracks


def split(key, data, history):
    levels, duty, tracks = data
    start = STARTS[key].replace(tzinfo=timezone(timedelta(hours=8)))
    def stamp(sec):
        return to_iso(start + timedelta(seconds=sec))

    history.mkdir(parents=True, exist_ok=False)
    field_rows, occ_rows, track_rows, cells = [], [], [], []
    truth = {"field": {}, "occupancy": {}, "track": {}}
    baseline = {task: {} for task in truth}
    for (trial, rx, hz, bw), v in levels.items():
        if trial != key or not np.isfinite(v[:10]).all():
            continue
        # Each continuous receiver/channel pair is evaluated separately.
        grid, x, y = SITES[rx]
        label = f"{grid}:{hz}:{bw}"
        cells.append({"cell_id": label, "east_m": x, "north_m": y})
        for i, value in enumerate(v[:10]):
            field_rows.append([stamp((i+1)*60), label, x, y, value, "dBμV", rx, hz])
        truth["field"][label] = v[10:]
        baseline["field"][label] = v[9]
    for (trial, source), pairs in duty.items():
        if trial != key:
            continue
        v = np.divide(pairs[:,0], pairs[:,1], out=np.full(15, np.nan), where=pairs[:,1]>0)
        if np.isfinite(v[:10]).any():
            for i, value in enumerate(v[:10]):
                if np.isfinite(value):
                    occ_rows.append([stamp((i+1)*60), source, source, TRIALS[key][source]*1e6, value, 60])
            baseline["occupancy"][source] = float(np.nanmean(v[:10]))
        if np.isfinite(v[10:]).all():
            truth["occupancy"][source] = v[10:].mean()
    for (trial, device), pts in tracks.items():
        if trial != key:
            continue
        pts = np.array(pts)
        hist, future = pts[pts[:,0]<600], pts[pts[:,0]>=600]
        if len(hist):
            baseline["track"][device] = hist[-1,1:]
            for sec, x, y in hist:
                track_rows.append([device, stamp(int(sec)), x, y, device, 1])
        if len(future):
            truth["track"][device] = future
    write_csv(history/"field.csv", ["snapshot_utc","cell_id","east_m","north_m","value","unit",
                                   "receiver_id","frequency_hz"], field_rows)
    write_csv(history/"occupancy.csv", ["t_utc","source_id","channel_id","center_hz",
                                        "occupancy_pct","window_s"], occ_rows)
    write_csv(history/"track.csv", ["trajectory_id","t_utc","east_m","north_m","source_id",
                                   "is_target"], track_rows)
    write_json(history/"manifest.json", {
        "name": key, "field_unit": "dBμV", "field_unit_status": "uncalibrated",
        "target_cells": cells, "prediction_origin_utc": stamp(600),
        "files": {task: [task+".csv"] for task in truth}})
    return truth, baseline


def track_errors(track, origin, future, cutoff):
    """Interpolate the replay path at every reference second, including missing tracks."""
    if not track:
        return np.full(len(future), np.inf)
    points = [track.get("origin_estimate", track["last_observed"]), *track["points"]]
    times = [(parse_time(pt["t_utc"]) - origin).total_seconds() for pt in points]
    xy = np.column_stack([np.interp(future[:, 0] - cutoff, times, [pt[c] for pt in points])
                          for c in ("east_m", "north_m")])
    return np.linalg.norm(future[:, 1:] - xy, axis=1)


def evaluate(key, truth, base, p):
    levels, occ = defaultdict(list), defaultdict(list)
    for block in p["field"]:
        for c in block["cells"]:
            levels[c["cell_id"]].append(c["p50"])
    for block in p["occupancy"]:
        for c in block["sources"]:
            occ[c["source"]].append(c["pct"])
    row = []
    for label, values in truth["field"].items():
        for k, value in enumerate(values):
            if np.isfinite(value):
                row.append([key,"field",label,k+1,abs(levels[label][k]-value),
                            abs(base["field"][label]-value)])
    for source, value in truth["occupancy"].items():
        if source in occ:
            row.append([key,"occupancy",source,5,abs(np.mean(occ[source])-value),
                        abs(base["occupancy"][source]-value)])
        else:
            row.append([key,"occupancy",source,5,np.inf,np.inf])
    origin = parse_time(p["origin_utc"])
    tracks = {t["trajectory_id"]: t for t in p["track"]}
    for device, future in truth["track"].items():
        dist = track_errors(tracks.get(device), origin, future, 600)
        before = np.linalg.norm(future[:,1:] - base["track"].get(device, np.inf), axis=1)
        for sec, d, b in zip(future[:,0]-600, dist, before):
            row.append([key,"track",device,int(sec),d,b])
    return row


def metrics(rows, task, column):
    subset = [r for r in rows if r[1] == task]
    if not subset:
        return {}
    d = np.array([r[column] for r in subset])
    valid = d[np.isfinite(d)]
    if task == "field":
        score = np.select([d<=3, d<=6], [1.,.5], 0.)
    elif task == "occupancy":
        score = np.select([d<3-1e-9, d<5-1e-9, d<10-1e-9], [1.,.6,.2], 0.)
    else:
        score = np.clip((300-d)/200,0,1)
    groups = defaultdict(list)
    for r, s in zip(subset, score):
        groups[r[0]+":"+r[2]].append(s)
    ratio = (np.mean([round(float(np.mean(g)),2) for g in groups.values()])
             if task == "track" else np.mean(score))
    return {"points": len(d), "series": len(groups), "missing": int(len(d)-len(valid)),
            "mae_observed": round(float(valid.mean()),4) if len(valid) else None,
            "full_rate": round(float(np.mean(score==1)),5), "score_fraction": round(float(ratio),5)}


def proxy_scores(rows):
    """Return local 10/5/5 estimates only for windows with all three proxies."""
    result = {}
    for task, weight in (("field", 10), ("occupancy", 5), ("track", 5)):
        stats = metrics(rows, task, 4)
        result[task] = round(weight * stats["score_fraction"], 5) if stats else None
    result["total"] = round(sum(result.values()), 5) if None not in result.values() else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"data"/"trials")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = samples(args.data)
    rows = []
    report = {"note": "Receiver channel levels and carrier-matched device occupancy are proxies. RTK is horizontal.",
              "splits": {}}
    for key in TRIALS:
        directory = args.out / key
        truth, base = split(key, data, directory/"history")
        result = run_predict(directory/"history", directory/"prediction", config_path=CONFIG)
        if result["diagnostics"]["parse"]["dropped_rows"]:
            raise ValueError(result["diagnostics"]["parse"])
        rows.extend(evaluate(key, truth, base, result["predictions"]))
    for split_name, subset in [("scheduled", [r for r in rows if r[0] != "27_1900"]),
                               ("evening_check", [r for r in rows if r[0] == "27_1900"]),
                               ("all", rows)]:
        report["splits"][split_name] = {task: {"forecast": metrics(subset,task,4),
                                             "persistence": metrics(subset,task,5)}
                                        for task in ("field","occupancy","track")}
    report["planned_carriers"] = sum(len(v) for v in TRIALS.values())
    report["complete_carriers"] = len([r for r in rows if r[1]=="occupancy"])
    by_trial = {key: proxy_scores([row for row in rows if row[0] == key]) for key in TRIALS}
    totals = [s["total"] for s in by_trial.values() if s["total"] is not None]
    report["local_proxy"] = {
        "scheduled_pooled": proxy_scores([row for row in rows if row[0] != "27_1900"]),
        "all_pooled": proxy_scores(rows),
        "by_trial": by_trial,
        "complete_trials": len(totals),
        "at_least_19": sum(s >= 19 for s in totals),
        "mean_complete": round(float(np.mean(totals)), 5) if totals else None,
        "lowest_complete": min(totals, default=None),
    }
    write_csv(args.out/"errors.csv", ["trial","task","series","offset","error","persistence"], rows)
    write_json(args.out/"metrics.json", report)
    print(report)


if __name__ == "__main__":
    main()
