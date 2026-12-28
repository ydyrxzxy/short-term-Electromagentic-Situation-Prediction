"""Aggregate paired measurements, without copying source measurements or track positions."""
import argparse
from pathlib import Path
import numpy as np
from ctp3.io import read_json,sha256_file,write_json
from report_rc33 import check,extract

ROOT = Path(__file__).resolve().parents[1]


def report(root,out):
    cfg = ROOT/"configs/competition_v101.json"
    fingerprint = sha256_file(cfg)
    spec = read_json(cfg)
    refs = {k:v["sha256"] for k,v in spec.items() if isinstance(v,dict) and "sha256" in v}
    for k,digest in refs.items():
        check(sha256_file(cfg.with_name(spec[k]["file"]))==digest,"weight mismatch")
    if out.exists():
        raise FileExistsError(out)
    radio = read_json(root/"final/receiver.json")
    motion = read_json(root/"final/motion.json")
    checks = read_json(root/"roundcheck.json")
    rounds = root/"rehearsal/metrics.json"
    check(fingerprint==radio["candidate"]==motion["candidate"]==checks["config"],"release mismatch")
    check(radio["columns"]==motion["columns"]==["v1","rc33","match"],"column mismatch")
    check(sum(x["n"] for x in motion["families"].values())==motion["all"]["n"]==63000,
          "incomplete simulation")
    check(checks["rehearsal"]==sha256_file(rounds),"different packaged trials")
    replay = {k:extract(v) for k,v in read_json(root/"replay/metrics.json").items()}
    rehearsal = {}
    for mode,row in read_json(rounds).items():
        records = {k:[sum(task[model]["score"] for task in tasks.values())
                      for model in ("baseline","trained")] for k,tasks in row["by_case"].items()}
        data = np.array(list(records.values()))
        check(len(records)==checks["checks"][mode]["n"]==8,"case count mismatch")
        rehearsal[mode] = dict(pooled=extract(row["pooled"]),scores=records,mean=data.mean(0).tolist(),
                               p10=np.percentile(data,10,axis=0).tolist(),worst=data.min(0).tolist())
    metrics = dict(version=spec["engine_version"],config=fingerprint,weights=refs,receiver=radio,
                   simulation=motion,reference="V1.0.0",replay=replay,rehearsal=rehearsal,
                   checks=checks["checks"])
    for group in ("stress","rolling","outages"):
        metrics[group] = read_json(root/group)
    if (root/"timings.json").exists():
        timings = read_json(root/"timings.json")
        for section in ("example","ten_tracks"):
            test = timings[section]
            check(test["models"]==refs and test["profile"]==spec["engine_version"],"different benchmark")
        metrics["windows"] = timings
        if (root/"archive_checks.json").exists():
            extra = read_json(root/"archive_checks.json")
            check(extra["sample_files"]==timings["example"]["hashes"]
                  and extra["unpacked_exe"]==timings["exe"],"different executable")
            metrics["archive"] = extra
    write_json(out,metrics)
    print("verified",out)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    report(**vars(parser.parse_args()))
