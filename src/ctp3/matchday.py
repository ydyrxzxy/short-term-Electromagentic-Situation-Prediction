"""Run a competition round from a frozen copy of the public inputs."""
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timedelta
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
from time import perf_counter
from uuid import uuid4
from zipfile import ZipFile

from .adapters.official_json import _NUMERIC_TZ_BASE
from .competition import PREDICTIONS
from .config import COMPETITION_PROFILES, load_config
from .io import sha256_file, write_json
from .official_scoring import _grid_map, _channel_map, _parse_track_file
from .service import run_predict
from .timeutil import parse_time

CORE = ("field.json", "occupancy.json", "track.json")
DETAIL = ("occupancy_minutes.json", "channel_samples.csv", "track_candidates.json")
STAGES = ("selectors","refinement","near_term","recovery","correction","transfer","resolution","utility")


@contextmanager
def workspace(output):
    """Create a private, same-volume scratch area. Surface permission errors immediately."""
    parent = Path(output).resolve()
    parent.mkdir(parents=True,exist_ok=True)
    path = parent/(".working_"+uuid4().hex)
    path.mkdir(mode=0o700)
    try:
        yield path
    finally:
        if path.resolve()==path and path.parent==parent and not path.is_symlink():
            shutil.rmtree(path)


def _unique(pairs):
    obj = {}
    for key,value in pairs:
        if key in obj:
            raise ValueError(f"JSON 字段重复 {key}")
        obj[key] = value
    return obj


def _bad(value):
    raise ValueError(f"无效数值 {value}")


def _read(raw,name):
    try:
        return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique, parse_constant=_bad)
    except (ValueError,UnicodeError) as exc:
        raise ValueError(f"{name} 无法读取，{exc}") from exc


def _check_inputs(files):
    field,occ,track = (files[k] for k in CORE)
    if not all(isinstance(o,dict) for o in (field,occ,track)):
        raise ValueError("三个主文件顶层均应为 JSON 对象")
    grids = _grid_map(field,"field.json")
    if len(grids)!=5 or any(len(v)!=10 for v in grids.values()):
        raise ValueError("field.json 需要 5 个不同网格，每格恰好 10 个历史值")
    for grid in [field,*field["grids"]]:
        for key in ("unit","field_unit"):
            if key in grid and str(grid[key]).strip()!="dBV/m":
                raise ValueError("场强单位与 dBV/m 不符，请上游核对标定和单位")
    channels = _channel_map(occ,"occupancy.json")
    if "channel" not in occ:
        raise ValueError("occupancy.json 缺少 channel")
    if "occupancy_minutes.json" in files:
        side = files["occupancy_minutes.json"]
        series = side.get("sources") if isinstance(side,dict) else None
        if not isinstance(series,dict) or series.keys()-channels.keys():
            raise ValueError("分钟记录的 sources 应只包含本轮已有的源编号")
    parsed = _parse_track_file(track,"track.json")
    raw_times = [p["t"] for r in track["tracks"] for p in r["points"]]
    if parsed["time_mode"]=="iso":
        zones = {datetime.fromisoformat(str(t)).tzinfo is None for t in raw_times}
        if len(zones)>1:
            raise ValueError("请统一 ISO 轨迹的时区标记")
    times = [pt[0] for row in parsed["tracks"] for pt in row["points"]]
    if max(times)-min(times)>600.000001:
        raise ValueError("轨迹覆盖超过十分钟，请检查是否混入其他轮次或未来位置")
    if parsed["coord_mode"]=="lonlat" and any(
            abs(x)>180 or abs(y)>90 for tr in parsed["tracks"] for _,x,y,_ in tr["points"]):
        raise ValueError("经纬度超出有效范围")
    identifiers = [*grids,*channels,*(t["source_id"] for t in parsed["tracks"] if t["source_id"])]
    if any(not v.strip() or v.strip()!=v for v in identifiers):
        raise ValueError("网格或源编号为空白，或首尾含有空格")
    return grids,channels,parsed,min(times),max(times)


def snapshot(history,stage,basic):
    missing = [name for name in CORE if not (history/name).is_file()]
    if missing:
        raise ValueError("缺少本轮文件 " + "、".join(missing))
    stage.mkdir()
    names = list(CORE)
    if not basic:
        extras = [n for n in DETAIL if (history/n).is_file()]
        if set(DETAIL[:2]).issubset(extras):
            raise ValueError("两种分钟记录同时存在，请只保留其中一种")
        names.extend(extras)
    hashes,files,notes = {},{},[]
    if basic:
        notes.append("已选择仅使用三份主文件")
    for name in names:
        raw = (history/name).read_bytes()
        hashes[name] = sha256(raw).hexdigest()
        if name.endswith(".json"):
            files[name] = _read(raw,name)
        (stage/name).write_bytes(raw)
    try:
        info = _check_inputs(files)
    except (TypeError,AttributeError,KeyError,IndexError) as exc:
        raise ValueError(f"主文件结构错误，请核对 grids、channel、tracks 和 points，{exc}") from exc
    if not basic and (history/"signals.json").is_file():
        raw = (history/"signals.json").read_bytes()
        try:
            obj = _read(raw,"signals.json")
            if not isinstance(obj,dict) or not isinstance(obj.get("signals"),list):
                raise ValueError("signals.json 缺少 signals 列表")
        except ValueError as exc:
            notes.append(f"仅生成第三题提交包，{exc}")
        else:
            (stage/"signals.json").write_bytes(raw)
            hashes["signals.json"] = sha256(raw).hexdigest()
    if any((history/n).is_file() for n in PREDICTIONS):
        notes.append("输入目录中的旧预测文件已忽略")
    return info,hashes,notes


def profile(configs,requested,notes):
    """Use a complete chain or a known fallback. Do not mix partial releases."""
    choices = {"match":("match","default","robust"), "default":("default","robust"),
               "robust":("robust",),"baseline":("baseline",)}
    for name in choices[requested]:
        path = configs/COMPETITION_PROFILES[name]
        try:
            cfg = load_config(path)
            if not cfg.get("submission.strict") or cfg.get("submission.profile")!="official":
                raise ValueError("需要严格的第三题配置")
            required = STAGES if name=="match" else ("selectors",) if name=="default" else ()
            missing = [s for s in required if not cfg.get(s+".loaded")]
            if missing:
                raise ValueError("权重不可用 " + ",".join(missing))
            return cfg,name
        except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
            notes.append(f"{name} 加载失败，{exc}")
    raise ValueError("没有可用的预测配置，" + "，".join(notes))


def _cutoff(text,mode):
    if text is None:
        return None
    if mode=="numeric":
        offset = float(text)
        if not math.isfinite(offset):
            raise ValueError("起报秒数应为有限数值")
        return _NUMERIC_TZ_BASE+timedelta(seconds=offset)
    return parse_time(text)


def verify_package(stage,dest,info,origin):
    """Check the actual ZIP payload, including the first timestamp and grid IDs."""
    grids,channels,old,first,last = info
    files = {}
    for filename in ("task3.zip","combined.zip"):
        required = set(PREDICTIONS)
        if filename=="combined.zip":
            if not (stage/"signals.json").exists():
                continue
            required.update([*CORE,"signals.json"])
        with ZipFile(dest/filename) as z:
            if sorted(z.namelist())!=sorted(required) or z.testzip():
                raise ValueError(f"{filename} 文件列表或 CRC 异常")
            for name in required:
                data = z.read(name)
                local = dest/"official"/name if name in PREDICTIONS else stage/name
                if data!=local.read_bytes():
                    raise ValueError(f"{filename} 中的 {name} 与本轮文件不一致")
                if name in PREDICTIONS:
                    files[name] = _read(data,name)
    field = _grid_map(files[PREDICTIONS[0]],"pred_field.json")
    occ = _channel_map(files[PREDICTIONS[1]],"pred_occupancy.json")
    raw = files[PREDICTIONS[2]]
    track = _parse_track_file(raw,"pred_track.json")
    if field.keys()!=grids.keys() or any(len(v)!=5 for v in field.values()) or occ.keys()!=channels.keys():
        raise ValueError("预测网格、源编号或分钟数量不匹配")
    if any(track[k]!=old[k] for k in ("coord_mode","time_mode")) or (
            Counter(v["source_id"] for v in track["tracks"])!=Counter(v["source_id"] for v in old["tracks"])):
        raise ValueError("预测轨迹的编号、坐标或时间格式不一致")
    start = parse_time(origin)
    numeric = old["time_mode"]=="numeric"
    stamp = (start-_NUMERIC_TZ_BASE).total_seconds() if numeric else start.timestamp()
    if last>stamp+1.e-6 or first<stamp-600.000001:
        raise ValueError("起报时刻与本轮十分钟历史不匹配")
    for row,original in zip(track["tracks"],raw["tracks"]):
        if len(row["points"])!=61 or any(abs(p[0]-stamp-i*5)>1.e-6 for i,p in enumerate(row["points"])):
            raise ValueError("轨迹起报边界或五秒间隔错误")
        if [p["t"] for p in original["points"]]!=sorted(
                [p["t"] for p in original["points"]],key=lambda v:float(v) if numeric else parse_time(v)):
            raise ValueError("预测轨迹时刻未按顺序排列")
    times = raw["tracks"][0]["points"]
    return times[0]["t"],times[-1]["t"]


def run_round(history,output,configs,*,requested="match",origin=None,basic=False,example=None):
    started = perf_counter()
    history,output = Path(history).resolve(),Path(output).resolve()
    tag = datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+uuid4().hex[:8]
    with workspace(output) as temp:
        stage,dest = temp/"inputs",temp/"results"
        info,hashes,notes = snapshot(history,stage,basic)
        cutoff = _cutoff(origin,info[2]["time_mode"])
        if cutoff is not None:
            limit = ((cutoff-_NUMERIC_TZ_BASE).total_seconds()
                     if info[2]["time_mode"]=="numeric" else cutoff.timestamp())
            if info[4]>limit+1.e-6 or info[3]<limit-600.000001:
                raise ValueError("轨迹存在起报后的位置或超出十分钟窗口，请核对 --origin")
        demo = example is not None and all(
            (example/k).is_file() and sha256_file(example/k)==hashes[k] for k in CORE)
        if demo:
            notes.append("演示输入，禁止用于提交")
        cfg,selected = profile(configs,requested,notes)
        loaded = perf_counter()
        result = run_predict(stage,dest,config=cfg,origin=cutoff)
        ended = perf_counter()
        pred,manifest = result["predictions"],result["manifest"]
        start,stop = verify_package(stage,dest,info,pred["origin_utc"])
        if any(sha256_file(history/name)!=digest for name,digest in hashes.items()):
            raise ValueError("运行时输入发生变化，请等待上游写完本轮文件后再运行")
        if not any(n in hashes for n in DETAIL[:2]):
            notes.append("仅有汇总占用度，缺少分钟变化信息")
        if origin is None and info[2]["time_mode"]=="iso" and info[4]-info[3]<590:
            notes.append("轨迹跨度不足 590 秒，请核对起报时刻，必要时使用 --origin")
        notes.append("请确认上游场强已标定为 dBV/m，程序按输入尺度预测")
        if "signals.json" in hashes:
            notes.append("七文件包包含上游原文件，仍需相应任务负责人核验")
        if manifest["runtime_fallbacks"]:
            notes.append("存在逐项回退，请核对 runtime_fallbacks")
        if selected!=requested:
            notes.append(f"已自动切换至 {selected}")
        fallback = bool(selected!=requested or manifest["fallback_used"] or manifest["runtime_fallbacks"])
        review = demo or fallback or bool(manifest["disabled_models"])
        folder = output/(("demo_" if demo else "review_" if review else "round_")+tag)
        report = dict(verified=True,demo=demo,requested=requested,profile=selected,
                      version=pred["engine_version"],start=start,end=stop,origin_utc=pred["origin_utc"],
                      input_dir=str(history),input_sha256=hashes,counts=result["official_submission"]["counts"],
                      model_hashes=manifest["model_hashes"],fallback_used=fallback,
                      runtime_fallbacks=manifest["runtime_fallbacks"],disabled_models=manifest["disabled_models"],
                      notes=notes,warnings=pred["warnings"],output=str(folder),
                      files={p.name:sha256_file(p) for p in dest.glob("*.zip")},
                      load_s=round(loaded-started,4),predict_export_s=round(ended-loaded,4),
                      total_s=round(perf_counter()-started,4))
        write_json(dest/"运行摘要.json",report)
        dest.rename(folder)
        return report
