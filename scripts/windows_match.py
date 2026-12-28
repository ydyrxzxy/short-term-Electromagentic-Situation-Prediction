"""Build a Windows x64 onedir release with just the inference dependencies."""
from argparse import ArgumentParser
from importlib import metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZIP_DEFLATED,ZipFile

ROOT = Path(__file__).resolve().parents[1]
FILES = ("competition_v101.json","official_pipeline.json","robust_v1.json","baseline_081.json")


def build(out):
    if sys.platform!="win32" or sys.maxsize<=2**32:
        raise RuntimeError("build using 64-bit Windows Python")
    out.mkdir(exist_ok=False,parents=True)
    args = [sys.executable,"-I","-m","PyInstaller","--noconfirm","--clean","--onedir","--noupx",
            "--name","CTP3","--distpath",str(out),"--specpath",str(out/"build"),
            "--workpath",str(out/"build/work"),"--paths",str(ROOT/"src"),
            "--collect-all","tzdata","--exclude-module","torch","--exclude-module","sklearn",
            "--exclude-module","scipy","--exclude-module","matplotlib","--exclude-module","pandas"]
    configs = ROOT/"configs"
    models = set(FILES)
    for name in FILES:
        for spec in json.loads((configs/name).read_bytes()).values():
            if isinstance(spec,dict) and "file" in spec:
                models.add(spec["file"])
    for name in sorted(models):
        args.extend(["--add-data",f"{configs/name};configs"])
    for name in ("field","occupancy","track","signals"):
        args.extend(["--add-data",f"{ROOT/'data/demo_input'/name}.json;data/demo_input"])
    subprocess.run([*args,str(ROOT/"engine/matchday.py")],cwd=ROOT,check=True)
    folder = out/"CTP3"
    (folder/"input").mkdir()
    for filename,flags in (("01_赛前自检","--self-test"),("02_比赛预测",""),
                           ("03_稳健备用","--profile robust --basic")):
        # ASCII command bodies also run under legacy Windows console code pages.
        text = ('@echo off\nsetlocal\n"%~dp0CTP3.exe" '+flags+
                ' %*\nset "RC=%ERRORLEVEL%"\npause\nexit /b %RC%\n')
        (folder/(filename+".cmd")).write_text(text,encoding="ascii")
    notices = folder/"licenses"
    notices.mkdir()
    shutil.copyfile(Path(sys.base_prefix)/"LICENSE.txt",notices/"Python.txt")
    for dep in ("numpy","tzdata","pyinstaller"):
        dist = metadata.distribution(dep)
        found = []
        for file in dist.files:
            if (file.name.lower().startswith(("license","copying"))
                    and ".dist-info/" in str(file).replace(chr(92),"/")):
                found.append(file)
        if not found:
            raise ValueError(f"missing license for {dep}")
        for i,file in enumerate(found):
            shutil.copyfile(dist.locate_file(file),notices/f"{dep}-{i}.txt")
    subprocess.run([str(folder/"CTP3.exe"),"--self-test"],cwd=out,check=True)
    return folder


def package(folder):
    for name in ("outputs","input"):
        d = folder/name
        if d.exists() and list(d.iterdir()):
            raise ValueError("cannot package a used distribution")
    (folder/"现场操作.txt").write_text((ROOT/"docs/windows_match.txt").read_text(encoding="utf8"),
                                      encoding="utf-8-sig")
    target = folder.parent/"CTP3-V1.0.1-Windows-x64.zip"
    with ZipFile(target,"x",compression=ZIP_DEFLATED) as archive:
        for path in sorted(folder.rglob("*")):
            archive.write(path,path.relative_to(folder.parent).as_posix())
    with ZipFile(target) as archive:
        if archive.testzip():
            raise ValueError("archive checksum failure")
    print(target,target.stat().st_size)


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--build-only",action="store_true")
    ap.add_argument("--pack-only",action="store_true")
    args = ap.parse_args()
    folder = args.out.resolve()/"CTP3" if args.pack_only else build(args.out.resolve())
    if not args.build_only:
        package(folder)
