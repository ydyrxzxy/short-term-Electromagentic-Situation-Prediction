"""Competition entry point for the self-contained Windows distribution."""
import argparse
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
if getattr(sys,"frozen",False):
    ROOT = Path(sys.executable).resolve().parent
    ASSETS = Path(sys._MEIPASS)
else:
    ROOT = ASSETS = Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(ROOT/"src"))

from ctp3.matchday import run_round,workspace


def show(r):
    c = r["counts"]
    print(f'第三题  {r["version"]}   {r["profile"]}')
    print(f'预测时段  {r["start"]}  至  {r["end"]}')
    print(f'网格 {c["grids"]}    占用度 {c["occupancy_sources"]} 个源    '
          f'轨迹 {c["tracks"]} 条，共 {c["track_points"]} 点')
    print(f'本轮文件已检查，程序内耗时 {r["total_s"]:.3f} 秒')
    for note in r["notes"]:
        print(" ·",note)
    if r["fallback_used"]:
        print("【需要复核】本轮有回退，请查看运行摘要。")
    if r["demo"]:
        print("【演示数据】请勿提交本轮结果。")
    print("结果目录",r["output"])
    print("第三题文件",str(Path(r["output"])/"task3.zip"))
    if "combined.zip" in r["files"]:
        print("全队合并包",str(Path(r["output"])/"combined.zip"))
    print("请按平台要求提交，程序不会自动上传。")


def main(argv=None):
    parser = argparse.ArgumentParser(description="第三题离线预测。请先解压完整目录。")
    parser.add_argument("history",nargs="?",type=Path,default=ROOT/"input",help="本轮历史目录")
    parser.add_argument("--runs-dir",type=Path,default=ROOT/"outputs")
    parser.add_argument("--origin",help="明确起报时刻，与输入一致的相对秒或 ISO 时间")
    parser.add_argument("--profile",choices=("match","default","robust","baseline"),default="match")
    parser.add_argument("--basic",action="store_true",help="仅使用三份主文件，忽略所有辅助输入")
    parser.add_argument("--self-test",action="store_true",help="运行随包演示，自动清理演示输出")
    parser.add_argument("--json",action="store_true",help="打印机器可读摘要")
    args = parser.parse_args(argv)
    sample = ASSETS/"data/demo_input"
    configs = ASSETS/"configs"
    try:
        if args.self_test:
            with workspace(args.runs_dir) as temp:
                r = run_round(sample,temp,configs,example=sample,requested=args.profile)
                if r["profile"]!=args.profile or r["disabled_models"] or r["runtime_fallbacks"]:
                    raise ValueError("模型自检失败，"+"，".join(r["notes"]))
                if not r["demo"] or set(r["files"])!={"task3.zip","combined.zip"}:
                    raise ValueError("自检数据或打包不完整")
                if args.json:
                    print(json.dumps(dict(ok=True,version=r["version"],profile=r["profile"],counts=r["counts"])))
                else:
                    print("自检通过",r["version"],"模型与两种提交包可用。演示输出已隔离，不用于提交。")
            return 0
        r = run_round(args.history,args.runs_dir,configs,requested=args.profile,
                      origin=args.origin,basic=args.basic,example=sample)
        if args.json:
            print(json.dumps(r,ensure_ascii=False))
        else:
            show(r)
        return 0
    except Exception as exc:
        message = str(exc)
        if isinstance(exc,PermissionError):
            message = "无法读写所选目录，请检查文件权限或用 --runs-dir 指定可写位置。" + message
        if args.json:
            print(json.dumps(dict(verified=False,error=message),ensure_ascii=False))
        else:
            print("【本轮失败】未发布本轮提交包。请勿使用上轮结果。",file=sys.stderr)
            print(message,file=sys.stderr)
            print("请核对输入目录和起报时刻。辅助数据异常时可用 --basic 只读主文件。",file=sys.stderr)
        return 2


if __name__=="__main__":
    for stream in (sys.stdout,sys.stderr):
        if stream is not None and not stream.isatty():
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
