"""Recover within-record fluctuations for training corruption, never target labels."""
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import struct

import numpy as np


def sweep(path):
    with path.open("rb") as f:
        header = f.read(472)
        if len(header) < 472:
            return
        magic,_,offset,_,n,k,start,step = struct.unpack_from("<6I2d",header)
        if (magic != 174608 or offset != 472 or n < 2 or k < 16 or
                path.stat().st_size != offset+n*(48+4*k) or step<=0):
            return
        layout = np.dtype({"names":["stamp","power"],"formats":["<i8",("<f4",(k,))],
                           "offsets":[0,48],"itemsize":48+4*k})
        # Spread measurement bins across the whole sweep. Keep paired times.
        bins = np.linspace(0,k-1,min(k,256),dtype=int)
        stamps,levels = [],[]
        batch = max(1,(16*1024*1024)//layout.itemsize)
        for i in range(0,n,batch):
            block = np.fromfile(f,dtype=layout,count=min(batch,n-i))
            stamps.append(block["stamp"].copy())
            levels.append(block["power"][:,bins])
        stamps,levels = np.concatenate(stamps),np.vstack(levels)
    key = (start,step,k,n,int(stamps[0]),int(stamps[-1]))
    zone = timezone(timedelta(hours=8))
    date = datetime.fromtimestamp(stamps[0]/1000.,tz=zone)
    if (date.year,date.month,date.day) not in ((2026,8,27),(2026,8,28)):
        return
    valid = np.isfinite(levels).all(1)
    if valid.sum()<2:
        return
    levels = levels[valid]
    # Subtract each bin's median. Treat the relative activity as a perturbation
    # scale, not a calibrated occupancy percentage or an identified transmitter.
    floor = np.quantile(levels,.2,axis=1,keepdims=True)
    activated = (levels>floor+3.).mean(1)
    delta = levels-np.median(levels,axis=0)
    # Equal number of uniformly spaced frame pairs per recording.
    take = np.linspace(0,len(delta)-1,min(len(delta),512),dtype=int)
    strength = np.percentile(delta[take], [10,90],axis=1).T.ravel()
    activity = np.repeat(activated[take]-np.median(activated),2)
    return key,date.day,np.column_stack([strength,activity])


def extract(root,out):
    if out.exists():
        raise FileExistsError(out)
    seen = set()
    values = []
    total = 0
    for path in sorted(root.rglob("*.shr")):
        total += 1
        row = sweep(path)
        if row is None or row[0] in seen:
            continue
        key,d,v = row
        seen.add(key)
        values.append(np.column_stack([np.full(len(v),d),np.full(len(v),len(seen)),v]))
        print(total,d,len(v),flush=True)
    if not values:
        raise ValueError("no supported timed sweeps")
    np.savez(out,rows=np.vstack(values),total=total,used=len(seen))
    print("complete",total,len(seen))


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    extract(**vars(ap.parse_args()))
