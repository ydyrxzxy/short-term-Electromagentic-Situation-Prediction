"""Offline extraction of disjoint 10+5 minute trials, local clock UTC+8."""
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
import argparse
import csv
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baseline"))
from source4 import frames

# Transmitter turn-on times and nominal carriers (MHz), from the collection
# plan. No reference power, duty cycle, or future coordinates are provided.
# Additional evening window is reserved for checking the frozen predictor.
TRIALS = {
    "27_1710": {},
    "27_1900": {},
    "28_0855": {"vehicle": 700, "radar": 1550, "comm": 1500},
    "28_1015": {"station": 500, "vehicle": 600, "radar": 1860, "comm": 1800},
    "28_1445": {"station": 850, "vehicle": 800, "radar": 3460, "comm": 3400, "sim": 3300},
    "28_1605": {"station": 1000, "vehicle": 678, "radar": 3460, "comm": 3400, "sim": 4500},
    "28_1655": {"station": 576, "vehicle": 456, "radar": 2420, "comm": 2480, "sim": 3900},
    "29_0830": {"station": 782, "vehicle": 456, "radar": 3400, "comm": 3440},
    "29_0915": {"station": 649, "vehicle": 678, "radar": 5730, "comm": 5770},
    "29_0955": {"station": 765, "vehicle": 890, "radar": 3400, "comm": 3440},
}
STARTS = {k: datetime.strptime("202608" + k, "%Y%m%d_%H%M") for k in TRIALS}


def trial_at(t, starts=None):
    for key, start in (STARTS if starts is None else starts).items():
        offset = int((t - start).total_seconds())
        if 0 <= offset < 900:
            return key, offset
    return None, None


def extract_radio(root, dest):
    buckets = defaultdict(lambda: np.zeros((15, 4)))
    days = sorted((root / "数据源4").glob("*/*/data_*.zip"))
    days += sorted((root / "数据源4").glob("*/data_*.zip"))
    if len(days) != 3 or len(set(p.name for p in days)) != 3:
        raise ValueError("Expected the three extracted daily data_*.zip archives")
    for archive in days:
        print(archive.name, flush=True)
        for frame in frames(archive):
            t = datetime.strptime(Path(frame["file"]).stem, "%Y%m%d%H%M%S")
            trial, sec = trial_at(t)
            if trial is None:
                trial, latter = trial_at(t + timedelta(seconds=66))
                if trial is None:
                    continue
                sec = latter - 66
            for hz, bw, level, _, ms, _, pct, *_ in frame["signals"]:
                minute = (sec + ms // 1000) // 60
                if not (0 <= minute < 15):
                    continue
                row = buckets[trial, frame["device"], hz, bw][minute]
                row[0] += level / 100
                row[1] += 1
                if pct <= 100:
                    row[2] += pct
                    row[3] += 1
    with (dest / "radio.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trial", "receiver", "hz", "bw", "minute", "level", "count", "occupancy", "valid"])
        for key, series in sorted(buckets.items()):
            for m, (power, n, occ, valid) in enumerate(series):
                if n:
                    w.writerow([*key, m, power / n, int(n), occ / valid if valid else "", int(valid)])


def extract_rtk(root, dest, starts=None, *, include_history_conflicts=False, devices=None):
    if devices is None:
        devices = {"33", "42", "43", "52", "54"}
    files = list((root / "数据源3" / "0829上午").rglob("*.csv"))
    if len(files) != 1:
        raise ValueError("Expected one consolidated RTK CSV")
    samples = defaultdict(set)
    with files[0].open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            device = r["device_code"]
            if device not in devices:
                continue
            trial, sec = trial_at(datetime.strptime(r["report_time"], "%d/%m/%Y %H:%M:%S"), starts)
            if trial is None:
                continue
            lon, lat = float(r["longitude"]), float(r["latitude"])
            if 113.45 < lon < 113.57 and 31.79 < lat < 31.91:
                samples[trial, device, sec].add((lon, lat))
    # Preserve all unambiguous raw seconds, including location jumps.
    with (dest / "rtk.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trial", "device", "second", "x", "y"])
        for key, positions in sorted(samples.items()):
            if len(positions) == 1 or (include_history_conflicts and key[2] < 600):
                for lon, lat in sorted(positions):
                    w.writerow([*key, (lon - 113.507) * 111320 * np.cos(np.deg2rad(31.849)),
                                (lat - 31.849) * 111320])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(r"F:\随州电磁态势实验数据"))
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "trials")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    extract_rtk(args.root, args.out)
    extract_radio(args.root, args.out)
