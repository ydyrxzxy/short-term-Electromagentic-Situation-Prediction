"""Smoke-test a locally built Windows release and the two levels of fallback."""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from ctp3.io import sha256_file,write_json
from ctp3.official_scoring import score_official_directory
from ctp3.competition import PREDICTIONS


def invoke(exe,inputs,output,*args,success=True):
    cmd = [str(exe),str(inputs),"--json","--runs-dir",str(output),*args]
    r = subprocess.run(cmd,cwd=output,encoding="utf-8",capture_output=True,timeout=30)
    if (r.returncode==0)!=success:
        raise RuntimeError(r.stdout+r.stderr)
    return json.loads(r.stdout)


def verify(archive,sample,truth,output):
    if output.exists():
        raise FileExistsError(output)
    sample = sample.resolve()
    report = dict(archive_sha256=sha256_file(archive),sample={})
    with TemporaryDirectory(dir=output.parent.resolve(),prefix="现场自检 ") as work:
        base = Path(work)
        with ZipFile(archive) as z:
            if z.testzip() or len(z.namelist())!=len(set(z.namelist())):
                raise ValueError("invalid competition release")
            report["file_count"] = len(z.namelist())
            z.extractall(base)
        exe = base/"CTP3/CTP3.exe"
        report["unpacked_exe"] = sha256_file(exe)
        for name in ("match","default","robust","baseline"):
            r = invoke(exe,sample,base,"--profile",name)
            if not r["demo"] or r["profile"]!=name or r["fallback_used"]:
                raise RuntimeError("unexpected sample recognition or model selection")
            folder = Path(r["output"])/"official"
            score = score_official_directory(folder,truth,start=r["origin_utc"])
            report["sample"][name] = score["normalized_by_task"]
            if name=="match":
                report["sample_spans_s"] = score["sections"]["track"]["truth_span_seconds"]
                report["sample_files"] = {k:sha256_file(folder/k) for k in PREDICTIONS}
        if invoke(exe,base,base,success=False)["verified"]:
            raise ValueError("accepted missing files")
        for name in ("01_赛前自检.cmd","02_比赛预测.cmd","03_稳健备用.cmd"):
            cmd = [str(exe.with_name(name))]
            if not name.startswith("01"):
                cmd.append(str(sample))
            subprocess.run(cmd,cwd=base,input=b"\n",capture_output=True,timeout=30,check=True)
        # Only damage the newly extracted temporary copy.
        stages = []
        for file,profile in (("rc34_models.json","default"),("v1_selectors.json","robust")):
            (exe.parent/"_internal/configs"/file).write_bytes(b"{}")
            r = invoke(exe,sample,base)
            if r["profile"]!=profile or not r["fallback_used"]:
                raise RuntimeError("wrong fallback")
            stages.append(profile)
        report["automatic_fallback"] = stages
    write_json(output,report)
    print("release, commands and fallback verified",output)


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    for key in ("archive","sample","truth","output"):
        ap.add_argument("--"+key,type=Path,required=True)
    verify(**vars(ap.parse_args()))
