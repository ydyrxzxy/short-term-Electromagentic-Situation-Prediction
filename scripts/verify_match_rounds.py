"""Verify that the field runner exports the same bytes as the paired rehearsals."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from ctp3.competition import PREDICTIONS
from ctp3.io import read_json,write_json,sha256_file
from ctp3.matchday import run_round

CONFIGS = Path(__file__).resolve().parents[1]/"configs"


def inspect(root,out):
    if out.exists():
        raise FileExistsError(out)
    metrics = read_json(root/"metrics.json")
    checks = {}
    for mode in ("summary","minutes"):
        times = []
        for trial in sorted(metrics[mode]["by_case"]):
            d = root/mode/trial
            with TemporaryDirectory(dir=out.parent) as tmp:
                result = run_round(d/"history",tmp,CONFIGS)
                if result["profile"]!="match" or result["disabled_models"]:
                    raise ValueError("unexpected model fallback")
                with ZipFile(d/"competition_v101/task3.zip") as paired, \
                     ZipFile(Path(result["output"])/"task3.zip") as live:
                    if any(live.read(k)!=paired.read(k) for k in PREDICTIONS):
                        raise ValueError(f"different forecasts at {mode}/{trial}")
                times.append(result["total_s"])
        checks[mode] = dict(n=len(times),maximum=max(times),mean=sum(times)/len(times))
        print(mode,checks[mode],flush=True)
    write_json(out,dict(checks=checks,rehearsal=sha256_file(root/"metrics.json"),
                       config=sha256_file(CONFIGS/"competition_v101.json")))


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    inspect(**vars(ap.parse_args()))
