"""Build single-receiver rolling windows. Never mix devices or dates."""
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from argparse import ArgumentParser
from multiprocessing import Pool

import numpy as np
from suizhou_samples import frames
from train_selectors import sha256_file, write_json


def extract(args):
    archive,out,stride = args[:3]
    partial = len(args)>3 and args[3]
    # Keys contain the real receiver, measurement type, frequency and bandwidth.
    # Exclude missing detections instead of treating them as zero occupancy.
    series = defaultdict(dict)
    day = datetime.strptime(archive.stem,"data_%Y%m%d").date()
    for frame in frames(archive):
        start = datetime.strptime(Path(frame["file"]).stem,"%Y%m%d%H%M%S")
        if start.date()!=day:
            raise ValueError("date mismatch")
        rx = frame["device"]
        for hz,bw,level,_,ms,_,pct,*_ in frame["signals"]:
            minute = start.hour*60+start.minute+(start.second+ms//1000)//60
            if minute>=1440:
                continue
            channel = series[rx,0,hz,bw].setdefault(minute,[0,0,0,0])
            channel[0] += level
            channel[1] += 1
            if pct<=100:
                channel[2] += pct
                channel[3] += 1
                for width in (200000,8000000):
                    bucket = ((hz+width//2)//width)*width
                    row = series[rx,1,bucket,width].setdefault(minute,[0,0,0,0])
                    row[2] += pct
                    row[3] += 1
    rows = []
    for (rx,band,hz,bw),minutes in sorted(series.items()):
        if len(minutes)<(6 if partial else 15):
            continue
        lo,hi = min(minutes),max(minutes)
        if partial:
            # Include late discoveries. Only the history may have gaps.
            lo = max(0,lo-9)
            if hi-lo<14:
                continue
        arr = np.zeros((hi-lo+1,4))
        arr[np.array(list(minutes))-lo] = list(minutes.values())
        for task in range(band,2):
            sums,counts = arr[:,2*task:2*task+2].T
            values = sums/np.maximum(1,counts)/(1 if task else 100)
            present = np.lib.stride_tricks.sliding_window_view(counts>0,15)
            if partial:
                values[counts==0] = np.nan
                full = present[:,:10].any(1) & present[:,10:].all(1)
            else:
                full = present.all(1)
            windows = np.lib.stride_tricks.sliding_window_view(values,15)
            for i in np.flatnonzero(full & ((np.arange(len(full))+lo)%stride==0)):
                rows.append((day.day,rx,task,band,hz,bw,lo+i,*windows[i]))
    if not rows:
        raise ValueError("empty receiver dataset")
    path = out/f"day{day.day}.npz"
    np.savez_compressed(path,rows=np.array(rows,float))
    print(day,len(rows),flush=True)
    return path.name,dict(rows=len(rows),sha256=sha256_file(path),source=sha256_file(archive))


def build(root,out,stride,partial=False):
    archives = sorted((root/"数据源4").rglob("data_*.zip"))
    if len(archives)!=3 or len({p.stem for p in archives})!=3 or not 1<=stride<=15:
        raise ValueError("expected three daily archives and a stride of 1 to 15 minutes")
    out.mkdir(parents=True,exist_ok=False)
    with Pool(3) as pool:
        files = dict(pool.map(extract,[(p,out,stride,partial) for p in archives]))
    meta = dict(stride=stride,files=files)
    if partial:
        meta["partial_history"] = True
    write_json(out/"manifest.json",meta)


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--stride",type=int,default=3)
    ap.add_argument("--partial",action="store_true",
                    help="also keep natural gaps in the 10-minute input, never in the target")
    build(**vars(ap.parse_args()))
