"""Repeat the RC3.1 radio checks with exactly the same channel and band windows."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from train_calibration import rows
from train_receiver import performance,summarize
from train_selectors import read_json,write_json,load_config,sha256_file
from prepare_receiver import RC31,references
from ctp3.engines.receiver import forecast


def run(radio,bands,candidate,out):
    if out.exists():
        raise FileExistsError(out)
    from prepare_receiver import setup
    setup()
    cfg = load_config(candidate)
    if not cfg.get("transfer.loaded") or cfg.get("correction.sha256")!=read_json(RC31)["correction"]["sha256"]:
        raise ValueError("expected transfer model with unchanged RC3.1 reference")
    groups = defaultdict(list)
    for key,source,task,seq in rows(radio,bands):
        if key[:2]!="29":
            continue
        field = task=="field"
        row = np.r_[0,0,int(not field),0,0,0,0,seq]
        b = references(row)
        raw = (b[:5],1.,"robust_drift" if b[-1] else "ordinary")
        result = forecast(seq[:10],np.arange(-9,1),raw,raw,cfg.get(task+".receiver_model"),field)
        paths = np.stack([b[:5],b[5:10],b[10:15],result[0]])
        groups[task+"_"+source].append((key,performance(paths,seq[10:],field)))
    report = dict(channel_sha256=sha256_file(radio),band_sha256=sha256_file(bands),
                  candidate=sha256_file(candidate),columns=["untrained","v1","rc31","candidate"],metrics={})
    for name,values in groups.items():
        by_key = defaultdict(list)
        for key,value in values:
            by_key[key].append(value)
        total = summarize(np.stack([value for _,value in values]))
        total["trials"] = {k:summarize(np.stack(v)) for k,v in sorted(by_key.items())}
        print(name,total["n"],np.round(total["score"],6),np.round(total["mae"],6),flush=True)
        report["metrics"][name] = total
    write_json(out,report)


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    for name in ("radio","bands","candidate","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    run(**vars(ap.parse_args()))
