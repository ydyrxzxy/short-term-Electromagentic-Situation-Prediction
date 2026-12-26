"""Fit on Aug 27-28 only. Replay Aug 29 and other devices with frozen weights."""
import argparse
import csv
from collections import Counter, defaultdict
from datetime import timedelta, timezone
from pathlib import Path

import numpy as np

from replay_trials import ROOT, STARTS, TRIALS, samples
from track_replay import extra_windows
from ctp3.config import load_config
from ctp3.engines.selection import temporal_choices
from ctp3.engines.short_window import field_forecast, duty_forecast
from ctp3.engines.track import TrackEngine
from ctp3.io import read_json, write_json, sha256_file
from ctp3.schema import CanonicalDataset, TrackRecord


TASKS = ("field", "occupancy", "track")
DEVICES = {"33", "42", "43", "52", "54"}
EXTERNAL = {"45", "46", "47", "48", "49", "53"}
CONFIG = ROOT / "configs/official_pipeline.json"
START = {**STARTS, **extra_windows()}


def load_tracks(path):
    grouped = defaultdict(list)
    with path.open(encoding="utf-8-sig") as handle:
        for r in csv.DictReader(handle):
            grouped[r["trial"], r["device"]].append((int(r["second"]), float(r["x"]), float(r["y"])))
    return grouped


def partition(key, external):
    held_date = START[key].day == 29
    if external:
        return "device_date" if held_date else "device"
    return "date" if held_date else "train"


def data_groups(root):
    levels, duty, tracks = samples(root / "trials")
    streams = [("trials", tracks), ("original", load_tracks(root/"original/rtk.csv")),
               ("other_plan", load_tracks(root/"other_plan/rtk.csv")),
               ("other", load_tracks(root/"other/rtk.csv"))]
    keys = sorted(START, key=START.get)
    if any(START[b] - START[a] < timedelta(seconds=900) for a, b in zip(keys, keys[1:])):
        raise ValueError("overlapping trial windows")
    for label, sequences in streams:
        external = label.startswith("other")
        grouped = defaultdict(dict)
        for (trial, device), points in sequences.items():
            if device not in (EXTERNAL if external else DEVICES):
                raise ValueError(f"unexpected device in {label}")
            if (trial in TRIALS) != (label in {"trials", "other_plan"}):
                raise ValueError(f"unexpected trial in {label}")
            grouped[trial][device] = np.array(sorted(points))
        for key in sorted(set(grouped) | (set(TRIALS) if label == "trials" else set())):
            fields, occ = {}, {}
            if label == "trials":
                fields = {str((rx, hz, bw)): y for (k, rx, hz, bw), y in levels.items() if k == key}
                for (k, src), a in duty.items():
                    if k == key:
                        occ[src] = np.divide(a[:, 0], a[:, 1], out=np.full(15, np.nan), where=a[:, 1]>0)
            yield label, key, partition(key, external), fields, occ, grouped[key]


def history(key, tracks, cutoff):
    start = START[key].replace(tzinfo=timezone(timedelta(hours=8)))
    origin = start + timedelta(seconds=cutoff)
    ds = CanonicalDataset(origin_utc=origin)
    for device, points in tracks.items():
        for sec, x, y in points[(points[:, 0] >= 0) & (points[:, 0] < cutoff)]:
            ds.tracks.append(TrackRecord(device, start + timedelta(seconds=float(sec)), x, y,
                                         source_id=device))
    return ds


def track_distance(points, target):
    t = points[:, 0]
    if np.any(np.diff(t) <= 0) or t[0] != 0 or t[-1] != 300:
        raise ValueError("expected forecast with strict origin and 300 s endpoint")
    xy = np.column_stack([np.interp(target[:, 0], t, col) for col in points[:, 1:3].T])
    return np.linalg.norm(xy - target[:, 1:3], axis=1)


def credit(task, error):
    if task == "track":
        return np.clip((300-error)/200, 0, 1)
    if task == "field":
        return np.select([error <= 3, error <= 6], [1., .5], 0.)
    return np.select([error < 3-1e-9, error < 5-1e-9, error < 10-1e-9], [1., .6, .2], 0.)


def examples(key, fields, occ, tracks, minute, *, extended=False, recovery=False):
    for task, series in (("field", fields), ("occupancy", occ)):
        for name, seq in series.items():
            past, target = seq[:minute], seq[minute:minute+5]
            ix = np.flatnonzero(np.isfinite(past))
            if task == "field":
                if len(ix) != minute or not np.isfinite(target).any():
                    continue
                base = field_forecast(past)[0]
                def errors(path):
                    return abs(path-target)[np.isfinite(target)]
            else:
                if len(ix) < 4 or not np.isfinite(target).all():
                    continue
                base = duty_forecast(past[ix], times=ix+1-minute)[0]
                def errors(path):
                    return np.array([abs(path.mean()-target.mean())])
            x, paths = temporal_choices(task, past[ix], base)
            scores = [credit(task, errors(p)).mean() for p in paths.values()]
            yield task, name, x, paths, scores

    cutoff = minute * 60
    ds = history(key, tracks, cutoff)
    log = {}
    cfg = load_config(CONFIG)
    if extended:
        cfg.set("track.selector", {"extended": True, "recovery": recovery})
    result = TrackEngine(ds, cfg).predict(ds.origin_utc, candidate_log=log)
    for row in result["tracks"]:
        name = row["trajectory_id"]
        points = tracks[name]
        target = points[(points[:, 0] >= cutoff) & (points[:, 0] < cutoff+300)].copy()
        if not len(target):
            continue
        target[:, 0] -= cutoff
        x, paths, _, _ = log[name]
        anchor = paths["hold"][0]
        scores = []
        for path in paths.values():
            xy = np.vstack([anchor, path]).round(3)
            d = track_distance(np.column_stack([np.arange(0, 301, 5), xy]), target)
            scores.append(credit("track", d).mean())
        yield "track", name, x, paths, scores


def fit(rows, penalty=12.):
    # Repeated cuts of the same series share one unit of weight.
    counts = Counter(row[0] for row in rows)
    w = np.array([1/counts[row[0]] for row in rows])
    x = np.stack([row[1] for row in rows])
    y = np.array([row[3] for row in rows])
    center = np.average(x, weights=w, axis=0)
    scale = np.maximum(.1, np.sqrt(np.average((x-center)**2, weights=w, axis=0)))
    design = np.column_stack([np.ones(len(x)), (x-center)/scale])
    gram = design.T * w
    reg = np.diag([0.] + [penalty]*x.shape[1])
    coef = np.linalg.solve(gram @ design + reg, gram @ (y[:, 1:]-y[:, :1]))
    return dict(names=list(rows[0][2])[1:], center=center.tolist(), scale=scale.tolist(),
                weights=coef.tolist(), margin=.025, series=len(counts), cuts=len(rows),
                penalty=penalty)


def train(groups, out):
    rows = defaultdict(list)
    for label, key, part, fields, occ, tracks in groups:
        if part != "train":
            continue
        for minute in range(6, 11):
            for task, name, x, paths, scores in examples(key, fields, occ, tracks, minute):
                rows[task].append(((key, name), x, list(paths), scores))
    config = read_json(CONFIG)
    for task in TASKS:
        model = fit(rows[task])
        config[task]["selector"] = model
        print(task, model["series"], "series,", model["cuts"], "rolling examples", flush=True)
    config["engine_version"] = "ctp3-0.8.1-experimental-ridge"
    write_json(out/"experimental.json", config)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    groups = list(data_groups(args.data))
    train(groups, args.out)
    paths = [args.data/name/"rtk.csv" for name in ("trials","other","original","other_plan")]
    paths.append(args.data/"trials/radio.csv")
    write_json(args.out/"split.json", dict(
        inputs={str(p.relative_to(args.data)): sha256_file(p) for p in paths},
        groups=[dict(dataset=label, trial=k, partition=part, devices=sorted(tracks))
                for label,k,part,_,_,tracks in groups],
        config_sha256=sha256_file(args.out/"experimental.json"), numpy=np.__version__))


if __name__ == "__main__":
    main()
