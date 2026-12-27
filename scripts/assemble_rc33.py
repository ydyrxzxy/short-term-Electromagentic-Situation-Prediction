"""Package the new predictors together with a verified RC3.2 chain."""
import argparse
import json
from pathlib import Path
import shutil
from prepare_ambiguity import RC32
from train_selectors import sha256_file,read_json,write_json,load_config


def assemble(model,ambiguity,out):
    info = read_json(model/"training.json")
    motion = read_json(ambiguity)
    if not sha256_file(RC32)==motion["training"]["reference"]==info["reference"]:
        raise ValueError("RC3.2 reference changed")
    if sha256_file(model/"radio.json")!=info["sha256"] or info["days"]!=[27,28]:
        raise ValueError("changed radio model or unexpected training dates")
    out.mkdir(parents=True,exist_ok=False)
    models = read_json(model/"radio.json")
    models["ambiguity"] = motion["model"]
    path = out/"rc33_models.json"
    body = json.dumps(models,separators=(",",":"),allow_nan=False).replace("]],[[","]],\n[[")
    path.write_bytes(body.encode())
    cfg = read_json(RC32)
    for key in ("selectors","refinement","near_term","recovery","correction","transfer"):
        file = cfg[key]["file"]
        shutil.copyfile(RC32.with_name(file),out/file)
    cfg.update(engine_version="ctp3-1.1.0-rc3.3",resolution=dict(file=path.name,sha256=sha256_file(path)))
    candidate = out/"challenger_rc33.json"
    write_json(candidate,cfg)
    if not load_config(candidate).get("resolution.loaded"):
        raise ValueError("unusable package")
    write_json(out/"training.json",dict(reference=info["reference"],model=sha256_file(path),
               config=sha256_file(candidate),radio=info,ambiguity=motion["training"]))
    print(sha256_file(path))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("model","ambiguity","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    assemble(**vars(ap.parse_args()))
