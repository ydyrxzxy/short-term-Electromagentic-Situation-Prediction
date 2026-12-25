"""Replay fixed non-overlapping Suizhou windows through the configured TrackEngine."""
import argparse
import csv
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from replay_trials import metrics, track_errors, write_csv, write_json
from ctp3 import __version__
from suizhou_samples import ROOT, STARTS, extract_rtk
from ctp3.config import load_config
from ctp3.engines.track import TrackEngine
from ctp3.schema import CanonicalDataset, TrackRecord


def extra_windows():
    windows = {}
    for day in (27, 28, 29):
        for minute in range(0, 1440, 15):
            start = datetime(2026, 8, day) + timedelta(minutes=minute)
            if all(abs(start - other) >= timedelta(minutes=15) for other in STARTS.values()):
                windows[start.strftime("%d_%H%M")] = start
    return windows


def replay(data, starts, config, output):
    sequences = defaultdict(lambda: defaultdict(list))
    with data.open(encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            sequences[row["trial"]][row["device"]].append(
                (int(row["second"]), float(row["x"]), float(row["y"])))
    rows, details = [], []
    for key, devices in sorted(sequences.items()):
        start = starts[key].replace(tzinfo=timezone(timedelta(hours=8)))
        origin = start + timedelta(seconds=600)
        history = CanonicalDataset(origin_utc=origin)
        last = {}
        for device, points in devices.items():
            for sec, x, y in sorted(points):
                if 0 <= sec < 600:
                    history.tracks.append(TrackRecord(device, start + timedelta(seconds=sec),
                                                      x, y, source_id=device))
                    last[device] = (x, y)
        result = TrackEngine(history, config).predict(origin)
        write_json(output / key / "predictions.json", result)
        predictions = {t["trajectory_id"]: t for t in result["tracks"]}
        for device, points in devices.items():
            future = np.array([p for p in points if 600 <= p[0] < 900])
            if not len(future):
                continue
            prediction = predictions.get(device)
            distances = track_errors(prediction, origin, future, 600)
            before = np.linalg.norm(future[:,1:] - last.get(device, np.inf), axis=1)
            subset = [[key, "track", device, int(sec-600), error, base]
                      for sec, error, base in zip(future[:,0], distances, before)]
            rows.extend(subset)
            info = metrics(subset, "track", 4)
            method = prediction["basis"] if prediction else ("stale" if device in last else "no_history")
            details.append([key, device, method, int(future[:, 0].min()-600),
                            len(subset), info["score_fraction"], info["mae_observed"]])
    report = {"version": __version__, "forecast": metrics(rows, "track", 4),
              "last_fix": metrics(rows, "track", 5),
              "no_history_tracks": sum(d[2] == "no_history" for d in details),
              "over_300m": sum(1 for row in rows if 300 < row[4] < np.inf),
              "windows": len({row[0] for row in rows}),
              "bands": {f"{lo}-{hi}": metrics([r for r in rows if lo <= r[3] < hi], "track", 4)
                        for lo, hi in [(0, 30), (30, 120), (120, 300)]}}
    write_csv(output / "tracks.csv", ["trial", "device", "method", "first_offset",
                                      "points", "score", "mae"], details)
    write_csv(output / "errors.csv", ["trial","task","series","offset","error","persistence"], rows)
    write_json(output / "metrics.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(r"F:\随州电磁态势实验数据"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, help="Reuse previously extracted extra-window rtk.csv")
    parser.add_argument("--include-conflicts", action="store_true", help="Keep multiple historical fixes per second")
    parser.add_argument("--other-devices", action="store_true", help="Replay six additional receivers separately")
    parser.add_argument("--scheduled", action="store_true", help="Use the nine scheduled acquisition windows")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/official_pipeline.json")
    args = parser.parse_args()
    if args.data and (args.include_conflicts or args.other_devices):
        parser.error("extraction options cannot be combined with --data")
    windows = ({key: start for key, start in STARTS.items() if key != "27_1900"}
               if args.scheduled else extra_windows())
    args.out.mkdir(parents=True, exist_ok=False)
    if args.data is None:
        devices = {"45", "46", "47", "48", "49", "53"} if args.other_devices else None
        extract_rtk(args.root, args.out, windows, include_history_conflicts=args.include_conflicts,
                    devices=devices)
    print(replay(args.data or args.out / "rtk.csv", windows, load_config(args.config), args.out))
