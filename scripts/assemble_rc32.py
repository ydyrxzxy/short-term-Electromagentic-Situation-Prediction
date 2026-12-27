"""Package the qualified receiver and departure estimators for RC3.2."""
import argparse
import json
from pathlib import Path
import shutil
from prepare_receiver import RC31
from train_selectors import sha256_file,read_json,write_json


def assemble(model,departure,out):
    info = read_json(model/"training.json")
    motion = read_json(departure)
    if not sha256_file(RC31)==motion["reference"]==info["reference"]:
        raise ValueError("RC3.1 reference changed")
    if sha256_file(model/"receiver_models.json")!=info["sha256"]:
        raise ValueError("changed radio model")
    out.mkdir(parents=True,exist_ok=False)
    models = read_json(model/"receiver_models.json")
    models["departure"] = motion.pop("model")
    path = out/"rc32_models.json"
    path.write_bytes(json.dumps(models,separators=(",",":"),allow_nan=False).replace("]],[[","]],\n[[").encode())
    cfg = read_json(RC31)
    for key in ("selectors","refinement","near_term","recovery","correction"):
        file = cfg[key]["file"]
        shutil.copyfile(RC31.with_name(file),out/file)
    cfg.update(engine_version="ctp3-1.1.0-rc3.2",transfer=dict(file=path.name,sha256=sha256_file(path)))
    candidate = out/"challenger_rc32.json"
    write_json(candidate,cfg)
    write_json(out/"training.json",dict(reference=info["reference"],model=sha256_file(path),
               config=sha256_file(candidate),radio=info["sha256"],departure=motion))
    print(sha256_file(path))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("model","departure","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    assemble(**vars(ap.parse_args()))
