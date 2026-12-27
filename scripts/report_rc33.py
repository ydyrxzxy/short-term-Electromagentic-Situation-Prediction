"""Validate paired evaluations and publish only aggregate metrics for RC3.3."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from ctp3.io import read_json,sha256_file,write_json

ROOT = Path(__file__).resolve().parents[1]
SIMULATION = ("simulation","transfer","gaps","challenge","bends","conflicts","departures")


def extract(tasks):
    return {task:{k:v[k] for k in ("baseline","trained")} for task,v in tasks.items()}


def check(ok,message):
    if not ok:
        raise ValueError(message)


def paired(root,ref,suffix,meta,version):
    result = dict(reference_config_sha256=sha256_file(ref))
    replay = read_json(root/("replay"+suffix)/"metrics.json")
    result["replay"] = {k:extract(v) for k,v in replay.items()}
    rehearsal = read_json(root/("rehearsal"+suffix)/"metrics.json")
    result["rehearsal"] = {k:dict(n=len(v["by_case"]),pooled=extract(v["pooled"]))
                           for k,v in rehearsal.items()}
    for key in (*SIMULATION,"outages","rolling","stress","repeat"):
        record = read_json(root/(key+suffix+".json"))
        if key in SIMULATION:
            check(record["candidate"]==version and record["sha256"]==meta["model"]
                  and record["suite"]==key and record["reference"]==read_json(ref)["engine_version"],
                  f"wrong profile in {key}")
        if key=="repeat":
            check(record["reference"]==result["reference_config_sha256"]
                  and record["candidate"]==meta["config"],"mismatched stress profiles")
        result[key] = record
    return result


def compare(a,b):
    for key in (*SIMULATION,"outages","rolling","stress","repeat"):
        x,y = a[key],b[key]
        if key in SIMULATION:
            check(x["seed"]==y["seed"],"different simulation seeds")
        if key=="repeat":
            check((x["count"],x["first_seed"])==(y["count"],y["first_seed"]),
                  "different stress runs")
        x,y = x.get("metrics",x),y.get("metrics",y)
        check(x.keys()==y.keys(),"different scenarios")
        for name,row in x.items():
            other = y[name]
            check(row.get("n",row.get("tracks"))==other.get("n",other.get("tracks"))
                  and abs(row["candidate"]-other["candidate"])<1.e-9,
                  f"paired candidate disagrees in {key}/{name}")
    for key in ("replay","rehearsal"):
        check(a[key].keys()==b[key].keys(),"different real windows")
        for name,tasks in a[key].items():
            other = b[key][name]
            if key=="rehearsal":
                check(tasks["n"]==other["n"],"different case counts")
                tasks,other = tasks["pooled"],other["pooled"]
            for task,record in tasks.items():
                check(record["trained"]==other[task]["trained"],f"different {task} outputs")


def report(root,out):
    if out.exists():
        raise FileExistsError(out)
    configs = ROOT/"configs"
    cfg = configs/"challenger_rc33.json"
    prev = configs/"challenger_rc32.json"
    version = read_json(cfg)["engine_version"]
    meta = read_json(root/"masked8/training.json")
    check(meta["config"]==sha256_file(cfg) and meta["reference"]==sha256_file(prev)
          and meta["model"]==sha256_file(configs/"rc33_models.json"),"mismatched release")
    audit = read_json(root/"radio_checks.json")
    stress = read_json(root/"masktest_r8.json")
    check(meta["config"]==audit["candidate"]==stress["candidate"]
          and audit["reference"]==meta["reference"] and audit["cache_sha256"]==stress["cache"],
          "mismatched receiver experiment")
    previous = read_json(ROOT/"docs/rc32_metrics.json")["same_windows"]
    for key in ("channel_sha256","band_sha256"):
        check(audit[key]==previous[key],"changed radio windows")
    for name,record in audit["paired"].items():
        for key in ("score","mae"):
            np.testing.assert_allclose(record[key][:4],previous["metrics"][name][key],
                                       rtol=0,atol=1.e-7)
    a = paired(root,configs/"official_pipeline.json","_release",meta,version)
    b = paired(root,prev,"_rc32",meta,version)
    compare(a,b)
    cells = [v for key in SIMULATION for k,v in a[key]["metrics"].items() if k!="all"]
    overview = dict(families=len(cells),count=sum(v["n"] for v in cells),
                    higher=sum(v["candidate"]>v["baseline"] for v in cells),
                    lower=sum(v["candidate"]<v["baseline"] for v in cells))
    for method in ("baseline","candidate"):
        overview[method] = sum(v["n"]*v[method] for v in cells)/overview["count"]
    print(overview)
    scope = ("Receiver-level proxies in dB and percentage points, horizontal RTK. "
             "No calibrated grid labels or official hidden scores. Day 29 excluded from "
             "fitting but inspected in development. Repeated observations are dependent.")
    write_json(out,dict(version=version,scope=scope,model=meta,simulation_overview=overview,
                        receiver=audit,radio_stress=stress,comparisons=dict(v1=a,rc32=b)))


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    report(**vars(ap.parse_args()))
