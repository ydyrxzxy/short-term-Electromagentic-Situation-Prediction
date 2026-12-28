"""Package the new predictors together with a verified RC3.3 chain."""
import argparse
import json
from pathlib import Path
import shutil
from train_periodic import RC33
from train_selectors import sha256_file,read_json,write_json,load_config


def assemble(model,drift,out,augmented=None,validation=None):
    info = read_json(model/"training.json")
    motion = read_json(drift)
    if not sha256_file(RC33)==motion["training"]["reference"]==info["reference"]:
        raise ValueError("RC3.3 reference changed")
    if sha256_file(model/"radio.json")!=info["sha256"] or info["days"]!=[27,28] or info["receiver"]:
        raise ValueError("changed radio model or unexpected training dates")
    models = read_json(model/"radio.json")
    if augmented is not None or validation is not None:
        if validation is None or augmented is None:
            raise ValueError("supply both augmentation and validation")
        extra = read_json(augmented/"training.json")
        if (extra["sha256"]!=sha256_file(augmented/"radio.json") or info["extra"] or not extra["extra"]
                or any(extra[k]!=info[k] for k in ("reference","days","data","receiver"))):
            raise ValueError("incompatible augmentation experiment")
        alternative = read_json(augmented/"radio.json")
        checks = read_json(validation)
        if checks["split"]!="opposite_day":
            raise ValueError("missing cross-date validation")
        selected = []
        for task in ("field","occupancy"):
            comparison = checks["metrics"][task]
            if comparison["mixed"]>comparison["control"]:
                models[task] = alternative[task]
                info[task] = extra[task]
                selected.append(task)
        info["control_sha256"] = info.pop("sha256")
        info["augmented_sha256"] = extra["sha256"]
        info["extra"] = extra["extra"]
        info["augmented_tasks"] = selected
        info["selection_sha256"] = sha256_file(validation)
    out.mkdir(parents=True,exist_ok=False)
    models["drift"] = motion["model"]
    path = out/"rc34_models.json"
    body = json.dumps(models,separators=(",",":"),allow_nan=False).replace("]],[[","]],\n[[")
    path.write_bytes(body.encode())
    cfg = read_json(RC33)
    for key in ("selectors","refinement","near_term","recovery","correction","transfer","resolution"):
        file = cfg[key]["file"]
        shutil.copyfile(RC33.with_name(file),out/file)
    cfg.update(engine_version="ctp3-1.1.0-rc3.4",utility=dict(file=path.name,sha256=sha256_file(path)))
    candidate = out/"challenger_rc34.json"
    write_json(candidate,cfg)
    if not load_config(candidate).get("utility.loaded"):
        raise ValueError("unusable package")
    write_json(out/"training.json",dict(reference=info["reference"],model=sha256_file(path),
               config=sha256_file(candidate),radio=info,drift=motion["training"]))
    print(sha256_file(path))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("model","drift","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--augmented",type=Path)
    ap.add_argument("--validation",type=Path)
    assemble(**vars(ap.parse_args()))
