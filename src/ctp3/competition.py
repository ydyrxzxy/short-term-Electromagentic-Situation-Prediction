"""Contest delivery and optional 10 m map. No access to future labels."""
from pathlib import Path
from collections import Counter
from zipfile import ZIP_DEFLATED, ZipFile
import json
import numpy as np

from .io import read_json
from .official_scoring import _channel_map, _grid_map, _parse_track_file

PREDICTIONS = ("pred_field.json", "pred_occupancy.json", "pred_track.json")


def pack(directory: Path, history: Path, expected_tracks: int):
    """Check the bytes just written and package only the public task files."""
    grids = _grid_map(read_json(directory/PREDICTIONS[0]), "submission")
    channels = _channel_map(read_json(directory/PREDICTIONS[1]), "submission")
    forecast = _parse_track_file(read_json(directory/PREDICTIONS[2]), "submission")
    original = _parse_track_file(read_json(history/"track.json"), "history")
    tracks = forecast["tracks"]
    if (any(forecast[key] != original[key] for key in ("time_mode", "coord_mode"))
            or Counter(t["source_id"] for t in tracks) != Counter(t["source_id"] for t in original["tracks"])):
        raise ValueError("track identifiers or coordinate/time format mismatch")
    if (len(grids) != 5 or any(len(v) != 5 for v in grids.values())
            or grids.keys() != _grid_map(read_json(history/"field.json"), "history").keys()):
        raise ValueError("grid ID or forecast length mismatch")
    if channels.keys() != _channel_map(read_json(history/"occupancy.json"), "history").keys():
        raise ValueError("source list mismatch")
    if len(tracks) != expected_tracks or any(
        len(t["points"]) != 61 or any(abs(pt[0]-t["points"][0][0]-5*i)>1.e-6
                                      for i,pt in enumerate(t["points"])) for t in tracks):
        raise ValueError("missing track or incomplete five-minute forecast")
    root = directory.parent
    with ZipFile(root/"task3.zip", "x", compression=ZIP_DEFLATED) as z:
        for name in PREDICTIONS:
            z.write(directory/name, name)
    if (history/"signals.json").is_file():
        with ZipFile(root/"combined.zip", "x", compression=ZIP_DEFLATED) as z:
            for name in ("field.json", "occupancy.json", "track.json", "signals.json"):
                z.write(history/name, name)
            for name in PREDICTIONS:
                z.write(directory/name, name)


def field_map(path, blocks, cells):
    """IDW display only. No implicit spatial locations from the order of grid IDs."""
    lookup = {c.cell_id: (c.east_m, c.north_m) for c in cells}
    ids = [c["cell_id"] for c in blocks[0]["cells"]]
    if not set(ids).issubset(lookup):
        return False
    xy = np.array([lookup[i] for i in ids])
    if (len(set(map(tuple, xy))) != len(ids) or not np.isfinite(xy).all()
            or np.any(xy < 0) or np.any(xy >= 1000)):
        raise ValueError("map requires distinct local coordinates in [0, 1000) m")
    y, x = np.mgrid[995:0:-10, 5:1000:10]
    d2 = (x[..., None]-xy[:,0])**2 + (y[..., None]-xy[:,1])**2
    w = 1. / np.maximum(d2, 1e-8)
    w /= w.sum(axis=2, keepdims=True)
    values = [{c["cell_id"]: c["p50"] for c in b["cells"]} for b in blocks]
    maps = [(w @ [v[i] for i in ids]).round(3).tolist() for v in values]
    html = """<!doctype html><html lang="zh"><meta charset="utf-8">
<title>未来五分钟网格场强</title>
<style>body{margin:3vh auto;max-width:660px;color:#18364a;font:16px system-ui}
canvas{width:100%;image-rendering:pixelated}input{width:65%}
p{line-height:1.6}b{float:right}small{display:block;margin:12px 0}</style>
<h2>未来五分钟网格场强</h2>
<p>向上为北，每格 10 m。颜色按五个时刻统一映射。由指定网格反距离插值，未测位置仅供参考。</p>
<input type="range" min="1" max="5" value="1" id="slider"><b id="minute"></b>
<small id="scale"></small><canvas width="100" height="100" id="map"></canvas>
<p id="readout">移动鼠标查看网格中心坐标和预测值。</p>
<script>const frames=__DATA__,flat=frames.flat(2),lo=Math.min(...flat),hi=Math.max(...flat);
const ctx=map.getContext("2d");
scale.textContent="深蓝至黄色   "+lo+" ～ "+hi+"（输入场强单位）";
function draw(){minute.textContent="预测第 "+slider.value+" 分钟";
frames[slider.value-1].forEach((row,j)=>row.forEach((v,i)=>{
let a=(v-lo)/(hi-lo||1);ctx.fillStyle="hsl("+(210-160*a)+" 76% "+(24+36*a)+"%)";
ctx.fillRect(i,j,1,1)}))}
map.onmousemove=e=>{let i=Math.min(99,Math.floor(e.offsetX/map.clientWidth*100)),
j=Math.min(99,Math.floor(e.offsetY/map.clientHeight*100));
readout.textContent="东 "+(5+10*i)+" m　北 "+(995-10*j)+" m　场强 "+frames[slider.value-1][j][i]};
slider.oninput=draw;draw();</script></html>"""
    Path(path).write_text(html.replace("__DATA__", json.dumps(maps)), encoding="utf-8")
    return True
