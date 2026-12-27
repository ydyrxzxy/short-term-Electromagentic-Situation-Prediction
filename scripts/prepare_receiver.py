"""Cache the two fixed reference profiles and the deterministic untrained estimates."""
from argparse import ArgumentParser
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from train_selectors import CONFIG,load_config,sha256_file,write_json,read_json
from ctp3.engines.short_window import field_forecast,duty_forecast
from ctp3.engines.radio import predict_radio
from ctp3.engines.calibration import calibrate

RC31 = CONFIG.with_name("challenger_rc31.json")


def setup():
    global cfg
    cfg = load_config(RC31)
    if not cfg.get("correction.loaded"):
        raise ValueError("expected verified RC3.1 weights")


def references(row):
    field = row[2]==0
    task = "field" if field else "occupancy"
    history = row[7:17]
    times = np.arange(-9,1)
    raw = field_forecast(history) if field else duty_forecast(history,times=times)
    v1 = raw if field else predict_radio(task,history,times,raw,cfg.get("occupancy.radio_model"))
    old = calibrate(task,history,times,v1,cfg.get(task+".minute_model"))
    protected = raw[2] in ("robust_drift","repeated_cycle","damped_cycle","duration_cycle")
    return np.concatenate([raw[0],v1[0],old[0],[protected]])


def prepare(data,out,workers):
    out.mkdir(parents=True,exist_ok=False)
    m = read_json(data/"manifest.json")
    setup()
    with Pool(workers,initializer=setup) as pool:
        for file,item in sorted(m["files"].items()):
            if sha256_file(data/file)!=item["sha256"]:
                raise ValueError("receiver input changed")
            with np.load(data/file,allow_pickle=False) as saved:
                rows = saved["rows"]
            refs = np.stack(pool.map(references,rows,chunksize=200))
            np.savez_compressed(out/file,rows=rows,refs=refs)
            item["cache"] = sha256_file(out/file)
            print(file,len(rows),flush=True)
    m["reference"] = sha256_file(RC31)
    write_json(out/"manifest.json",m)


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=8)
    prepare(**vars(ap.parse_args()))
