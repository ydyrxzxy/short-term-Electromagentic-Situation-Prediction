"""Time real executable launches and check end-to-end consistency on the exported archives."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from ctp3.io import sha256_file,write_json


def fixture(root):
    """Ten simulated tracks at 1 Hz plus twelve channels and five grid series."""
    root.mkdir()
    rows = []
    for i in range(10):
        points = []
        for t in range(600):
            base = .021*t+.71*i
            a = .15*math.sin(t/27)
            x,y = 500+(150+10*i)*math.sin(base)+a,500+240*math.cos(base)+a
            points.append(dict(t=t,x=round(x,4),y=round(y,4),z=40+i))
        rows.append(dict(source_id=f"T{i}",points=points))
    write_json(root/"track.json",dict(tracks=rows))
    write_json(root/"field.json",dict(grids=[dict(grid_id=f"G{i}",values=[
        round(-77+i+3*math.sin(i+.79*t),3) for t in range(10)]) for i in range(5)]))
    minutes = {f"T{i}":[round(55+15*math.cos(t*.7+i),2) for t in range(10)] for i in range(12)}
    write_json(root/"occupancy.json",dict(channel=[
        dict(source_id=k,occupancy=sum(v)/10) for k,v in minutes.items()]))
    write_json(root/"occupancy_minutes.json",dict(sources=minutes))


def benchmark(exe,inputs,base,n):
    hashes = None
    timings,internal = [],[]
    for _ in range(n):
        start = perf_counter()
        p = subprocess.run([str(exe),str(inputs),"--runs-dir",str(base),"--json"],
                           cwd=base,encoding="utf-8",capture_output=True,timeout=60)
        timings.append(perf_counter()-start)
        if p.returncode:
            raise RuntimeError(p.stdout+p.stderr)
        r = json.loads(p.stdout)
        if not r["verified"] or r["profile"]!="match" or r["fallback_used"] or len(r["model_hashes"])!=8:
            raise ValueError("incomplete run")
        internal.append(r["total_s"])
        dest = Path(r["output"])
        with ZipFile(dest/"task3.zip") as z:
            if z.testzip() or len(z.namelist())!=3:
                raise ValueError("bad archive")
            current = {k:sha256(z.read(k)).hexdigest() for k in z.namelist()}
            if hashes is not None and current!=hashes:
                raise ValueError("forecast changed across fresh runs")
            hashes = current
    return dict(n=n,mean_s=sum(timings)/n,p95_s=sorted(timings)[math.ceil(.95*n)-1],
                max_s=max(timings),cold_seconds=timings,process_mean_s=sum(internal)/n,
                hashes=hashes,profile=r["version"],models=r["model_hashes"],counts=r["counts"])


def measure(exe,sample,output,repeat):
    if output.exists() or repeat<2:
        raise ValueError("new path and at least two runs required")
    exe = exe.resolve()
    with TemporaryDirectory(dir=output.parent.resolve(),prefix="现场测试 ") as tmp:
        d = Path(tmp)
        fixture(d/"中文输入")
        report = {"exe":sha256_file(exe)}
        for name,inputs in (("example",sample.resolve()),("ten_tracks",d/"中文输入")):
            result = benchmark(exe,inputs,d,repeat)
            print(name,result["counts"],result["mean_s"],result["p95_s"],result["max_s"],flush=True)
            report[name] = result
    write_json(output,report)


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    for name in ("exe","sample","output"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--repeat",type=int,default=20)
    measure(**vars(ap.parse_args()))
