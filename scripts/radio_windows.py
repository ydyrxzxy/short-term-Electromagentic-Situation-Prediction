"""Construct disjoint proxy sequences from receiver observations, not source truth."""
import argparse
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
import csv
import numpy as np

from suizhou_samples import STARTS, frames
from track_replay import extra_windows


def extract(root, output):
    windows = {**extra_windows(), **STARTS}
    by_minute = {}
    for key, start in windows.items():
        for offset in range(15):
            minute = start + timedelta(minutes=offset)
            if minute in by_minute:
                raise ValueError("overlapping time groups")
            by_minute[minute] = key, offset
    archives = sorted((root/"数据源4").rglob("data_*.zip"))
    if len(archives)!=3:
        raise ValueError("expected three daily archives")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["trial","receiver","hz","bw","task",*range(15)])
        for archive in archives:
            # A complete series must have observations in the first minute.
            # Accumulate all minutes before screening so archive order is immaterial.
            buckets = defaultdict(dict)
            for frame in frames(archive):
                start = datetime.strptime(Path(frame["file"]).stem, "%Y%m%d%H%M%S")
                minute = start.replace(second=0)
                for hz,bw,value,_,ms,_,pct,*_ in frame["signals"]:
                    instant = minute + timedelta(minutes=(start.second+ms//1000)//60)
                    if instant not in by_minute:
                        continue
                    key, index = by_minute[instant]
                    series = buckets[key,frame["device"],hz,bw]
                    row = series.setdefault(index,[0,0,0,0])
                    row[0] += value
                    row[1] += 1
                    if pct<=100:
                        row[2] += pct
                        row[3] += 1
            count = 0
            for k, series in sorted(buckets.items()):
                if len(series)!=15:
                    continue
                rows = np.array([series[m] for m in range(15)])
                writer.writerow([*k, "field", *(rows[:,0]/100/rows[:,1])])
                if rows[:,3].min()>0:
                    writer.writerow([*k, "occupancy", *(rows[:,2]/rows[:,3])])
                count += 1
            print(archive.name, count, flush=True)
            del buckets


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    extract(**vars(ap.parse_args()))
