"""Time fresh interpreter runs and verify the exported package is reproducible."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def measure(root, history, repeat, output, profile=None):
    if repeat < 2 or output.exists():
        raise ValueError("need a new report path and at least two repetitions")
    files = ["pred_field.json","pred_occupancy.json","pred_track.json"]
    with TemporaryDirectory() as temp:
        measurements = []
        hashes = None
        for i in range(repeat):
            dest = Path(temp)/str(i)
            cmd = [sys.executable,"-X","utf8","-I","-B","engine/launch.py",
                   "--history",str(history.resolve()),
                   "--output",str(dest)]
            if profile:
                cmd.extend(["--profile",profile])
            before = perf_counter()
            result = subprocess.run(cmd,cwd=root,capture_output=True,encoding="utf-8",timeout=60)
            measurements.append(perf_counter()-before)
            if result.returncode:
                raise RuntimeError(result.stderr)
            summary = json.loads(result.stdout)
            manifest = json.loads((dest/"manifest.json").read_text(encoding="utf-8"))
            if summary["disabled_models"] or not manifest["model_hashes"].get("selectors"):
                raise ValueError("selector weights not loaded")
            if profile in ("v11", "rc2", "rc3", "rc31", "rc32") and not summary.get("refinement_loaded"):
                raise ValueError("refinement weights not loaded")
            if profile in ("rc2", "rc3", "rc31", "rc32") and not summary.get("near_term_loaded"):
                raise ValueError("near-term weights not loaded")
            if profile in ("rc3", "rc31", "rc32") and not summary.get("recovery_loaded"):
                raise ValueError("motion recovery weights not loaded")
            if profile in ("rc31","rc32") and not summary.get("correction_loaded"):
                raise ValueError("correction weights not loaded")
            if profile == "rc32" and not summary.get("transfer_loaded"):
                raise ValueError("transfer weights not loaded")
            with ZipFile(dest/"task3.zip") as archive:
                if sorted(archive.namelist()) != files or archive.testzip():
                    raise ValueError("wrong submission files")
                current = {k:hashlib.sha256(archive.read(k)).hexdigest() for k in files}
                if hashes is not None and current!=hashes:
                    raise ValueError("different predictions on identical data")
                hashes=current
                tracks=json.loads(archive.read("pred_track.json"))["tracks"]
                if any(len(r["points"])!=61 for r in tracks):
                    raise ValueError("wrong track length")
        ordered = sorted(measurements)
        report = dict(version=summary["engine_version"],n=repeat,seconds=measurements,
                      mean=sum(ordered)/repeat,p95=ordered[(95*repeat-1)//100],
                      worst=ordered[-1],hashes=hashes,model=manifest["model_hashes"])
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(report)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=ROOT)
    ap.add_argument("--profile",choices=["default","v11","rc2","rc3","rc31","rc32"])
    ap.add_argument("--history",type=Path,required=True)
    ap.add_argument("--repeat",type=int,default=20)
    ap.add_argument("--output",type=Path,required=True)
    measure(**vars(ap.parse_args()))
