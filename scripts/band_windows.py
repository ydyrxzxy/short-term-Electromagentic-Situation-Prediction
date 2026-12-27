"""Disjoint multi-receiver occupancy bands, including intermittent channels."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from suizhou_samples import STARTS, frames
from track_replay import extra_windows


def bands(root, output, minutes=False):
    mapping = {}
    for key,start in {**STARTS,**extra_windows()}.items():
        for i in range(15):
            minute = start+timedelta(minutes=i)
            if minute in mapping:
                raise ValueError("overlap")
            mapping[minute] = key,i
    archives = sorted((root/"数据源4").rglob("data_*.zip"))
    if len(archives)!=3:
        raise ValueError("expected three archives")
    with output.open("x",newline="") as stream:
        writer = csv.writer(stream)
        columns = list(range(15)) if minutes else ["history","target"]
        writer.writerow(["trial","width","center",*columns])
        for archive in archives:
            rows = defaultdict(lambda:np.zeros((15,2)))
            for frame in frames(archive):
                stamp = datetime.strptime(Path(frame["file"]).stem,"%Y%m%d%H%M%S")
                minute = stamp.replace(second=0)
                lookup = [mapping.get(minute+timedelta(minutes=k)) for k in range(3)]
                for hz,_,_,_,ms,_,pct,*_ in frame["signals"]:
                    offset = (stamp.second+ms//1000)//60
                    if pct>100 or not 0<=offset<len(lookup) or lookup[offset] is None:
                        continue
                    key,i = lookup[offset]
                    for width in (200000,8000000):
                        center = ((hz+width//2)//width)*width
                        row = rows[key,width,center][i]
                        row[0] += pct
                        row[1] += 1
            n = 0
            for k,r in sorted(rows.items()):
                # The aggregate input may be incomplete. Require complete truth.
                if (r[:10,1]>0).sum()<5 or not r[10:,1].all():
                    continue
                values = np.divide(r[:,0],r[:,1],out=np.full(15,np.nan),where=r[:,1]>0)
                if minutes:
                    writer.writerow([*k,*values])
                else:
                    writer.writerow([*k,np.nanmean(values[:10]),values[10:].mean()])
                n += 1
            print(archive.name,n,flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--minutes",action="store_true")
    bands(**vars(ap.parse_args()))
