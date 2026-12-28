"""Verify released weights and matched replay results before publishing metrics."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ctp3.io import read_json,sha256_file,write_json
from report_rc33 import ROOT,check,extract


def trials(root,name):
    result = {}
    for key,record in read_json(root/(name+"_rehearsal")/"metrics.json").items():
        per_case = {}
        for window,components in record["by_case"].items():
            per_case[window] = [sum(c[k]["score"] for c in components.values())
                                for k in ("baseline","trained")]
        values = np.array(list(per_case.values()))
        result[key] = dict(n=len(values),pooled=extract(record["pooled"]),totals=per_case,
                           mean=values.mean(0).tolist(),p10=np.percentile(values,10,axis=0).tolist(),
                           minimum=values.min(0).tolist())
    return result


def paired(root,name):
    replay = read_json(root/(name+"_replay")/"metrics.json")
    result = dict(reference=sha256_file(ROOT/"configs"/(name+".json")),
                  replay={k:extract(v) for k,v in replay.items()},rehearsal=trials(root,name))
    for test in ("stress","rolling","outages"):
        result[test] = read_json(root/(name+"_"+test))
    return result


def report(root,out):
    if out.exists():
        raise FileExistsError(out)
    folder = root/"release"
    config = ROOT/"configs/challenger_rc34.json"
    weights = ROOT/"configs/rc34_models.json"
    meta = read_json(folder/"training.json")
    old = ROOT/"configs/challenger_rc33.json"
    data = read_json(config)
    check(meta["model"]==sha256_file(weights)==data["utility"]["sha256"] and
          meta["config"]==sha256_file(config) and meta["reference"]==sha256_file(old),
          "inconsistent model/configuration")
    original = read_json(old)
    for k,v in original.items():
        if k!="engine_version":
            check(data[k]==v,"RC3.3 settings or dependencies changed")
    motion = read_json(root/"motion.json")
    digest = sha256(json.dumps(read_json(weights)["drift"],sort_keys=True).encode()).hexdigest()
    check(motion["rc33"]==meta["reference"] and motion["motion"]==digest and
          motion["all"]["n"]==sum(v["n"] for v in motion["families"].values())==63000,
          "different simulator or drift model")
    cache = root/"natural/manifest.json"
    manifest = read_json(cache)
    check(manifest["partial_history"] and all(manifest["files"][f"day{d}.npz"]["sha256"]==value
          for d,value in meta["radio"]["data"].items()),"different training data")
    test = read_json(folder/"utility.json")
    a = read_json(root/"guard/final.json")
    b = read_json(root/"mixed/utility.json")
    valid = read_json(root/"ablation.json")
    check(meta["radio"]["selection_sha256"]==sha256_file(root/"ablation.json")
          and test["candidate"]==meta["config"] and test["day"]==29 and
          test["cache"]==a["cache"]==b["cache"]==valid["cache"]==sha256_file(cache),
          "mismatched evaluation split")
    treatments = {}
    for group,cases in test["groups"].items():
        task = "field" if group=="field" else "occupancy"
        use = task in meta["radio"]["augmented_tasks"]
        check(valid["metrics"][task]["add_noise"]==use,"incorrect augmentation selection")
        check(cases==(b if use else a)["groups"][group],"receiver replay mismatch")
        treatments[group] = {}
        for name,values in cases.items():
            if name=="by_minute":
                continue
            left,right = (r["groups"][group][name] for r in (a,b))
            check(left["n"]==right["n"]==values["n"] and left["score"][:2]==right["score"][:2],
                  "inconsistent paired evaluation")
            treatments[group][name] = {k:[left[k][2],right[k][2]] for k in ("score","mae")}
    v1 = paired(folder,"official_pipeline")
    prev = paired(folder,"challenger_rc33")
    for test_name in ("stress","rolling","outages"):
        for k,v in v1[test_name].items():
            check(v["candidate"]==prev[test_name][k]["candidate"],"trajectory mismatch")
    for key,tasks in v1["replay"].items():
        for name,row in tasks.items():
            check(row["trained"]==prev["replay"][key][name]["trained"],"different proxy outputs")
    for key,result in v1["rehearsal"].items():
        other = prev["rehearsal"][key]
        check(result["n"]==other["n"]==8 and all(
              val[1]==other["totals"][k][1] for k,val in result["totals"].items()),
              "different packaged outputs")
    write_json(out,dict(version=data["engine_version"],training=meta,receiver_manifest=manifest,
                        validation=valid,ablation=dict(columns=["control","mixed"],groups=treatments),
                        receiver=test,simulated=motion,vs_v1=v1,vs_rc33=prev))
    print("matched replay and model checks passed",out)


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    report(**vars(ap.parse_args()))
