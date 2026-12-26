"""Build frozen, opt-in experiment configurations for paired validation."""
import argparse
import json
from pathlib import Path

from train_selectors import CONFIG, read_json, sha256_file, write_json


def assemble(run, radio, out):
    manifest = read_json(run/"split.json")
    if sha256_file(run/"experimental.json") != manifest["config_sha256"]:
        raise ValueError("unexpected motion weights")
    motion = read_json(run/"experimental.json")["track"]["gain_model"]
    models = read_json(radio/"models.json")
    out.mkdir(parents=True,exist_ok=False)
    for name in ("robust","performance","radio","field","occupancy","combined","release"):
        dest = out/name
        cfg = read_json(CONFIG)
        cfg["engine_version"] = "ctp3-1.0.0-"+name
        cfg["track"].update(adaptive=True,validate_motion=True)
        cfg["occupancy"]["max_minute_age"] = 1
        if name in ("performance","combined","release"):
            cfg["track"]["gain_model"]=motion
        for task in ("field","occupancy"):
            if name in (task,"performance","radio","combined") or (name=="release" and task=="occupancy"):
                cfg[task]["radio_model"]=dict(models[task], conservative=name in ("combined","release"))
        if name=="combined":
            weights = {k:cfg[k]["radio_model"] for k in ("field","occupancy")}
            weights["track"]=motion
            compact = json.dumps(weights,separators=(",",":")).replace("]],[[","]],\n[[")
            (out/"v1_selectors.json").write_bytes(compact.encode())
        if name=="release":
            cfg["engine_version"]="ctp3-1.0.0"
        write_json(dest/"experimental.json",cfg)
        write_json(dest/"split.json",dict(manifest,config_sha256=sha256_file(dest/"experimental.json"),
                   motion_model="gain_model" in cfg["track"],
                   radio_models=[k for k in models if cfg[k].get("radio_model")]))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ("run","radio","out"):
        ap.add_argument("--"+arg,type=Path,required=True)
    assemble(**vars(ap.parse_args()))
