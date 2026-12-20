"""T7源4接收机广播频段观测。保留时间、测点、频率及报告带宽。"""
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import math
import shutil
import subprocess
import tempfile
import zipfile

import numpy as np

from dataset import SESSIONS, TZ, epoch
from source4 import frames

# 本地评测的固定西南角，非组委会指定原点。
WEST, SOUTH = 113.503, 31.848
BAND = (87_500_000, 108_000_000)
LABEL = 'receiver_level_change_db'
SPLITS = ('train',)*5 + ('val',)*2 + ('test',)*3


def nested_archives(root, temp):
    directory = Path(root) / '数据源4'
    for outer in sorted(directory.iterdir()):
        if outer.name.startswith('.') or outer.suffix.lower() not in ('.zip', '.rar'):
            continue
        digest = sha256(outer.read_bytes()).hexdigest()
        if outer.suffix.lower() == '.rar':
            names = subprocess.check_output(['bsdtar', '-tf', str(outer)], text=True).splitlines()
        else:
            with zipfile.ZipFile(outer) as z:
                names = z.namelist()
        for member in names:
            name = Path(member).name
            if not name.startswith('data_') or not name.endswith('.zip'):
                continue
            dest = Path(temp) / name
            with dest.open('wb') as out:
                if outer.suffix.lower() == '.rar':
                    subprocess.run(['bsdtar', '-xOf', str(outer), member], stdout=out, check=True)
                else:
                    with zipfile.ZipFile(outer) as z, z.open(member) as src:
                        shutil.copyfileobj(src, out)
            yield dest, dict(archive=outer.name, sha256=digest, member=member)


def grid_id(lon, lat):
    x = math.floor((lon-WEST)*111320*math.cos(math.radians(SOUTH))/10)
    y = math.floor((lat-SOUTH)*111320/10)
    if 0 <= x < 100 and 0 <= y < 100:
        return f'G{x:02d}_{y:02d}'


def rebuild(root, step):
    if step <= 0 or 60 % step:
        raise ValueError('桶长须整除60秒')
    rounds = [(name, epoch(start), epoch(end), split)
              for (name,start,end,_),split in zip(SESSIONS,SPLITS)]
    bins = defaultdict(lambda: defaultdict(list))
    counts, time_offsets = Counter(), Counter()
    sources = []
    with tempfile.TemporaryDirectory() as temp:
        for path, provenance in nested_archives(root, temp):
            sources.append(provenance)
            for frame in frames(path):
                counts['frames'] += 1
                name = Path(frame['file']).stem
                timestamp = datetime.strptime(name,'%Y%m%d%H%M%S').replace(tzinfo=TZ).timestamp()
                shift = frame['timestamp'] - timestamp
                time_offsets[shift] += 1
                if shift not in (0,28800):
                    raise ValueError(f'{name} 帧时间与文件名的差异未识别')
                lon, lat = frame['longitude'],frame['latitude']
                grid = grid_id(lon,lat)
                if grid is None:
                    counts['outside_area_frames'] += 1
                    continue
                site = (frame['device'],lon,lat,grid)
                for hz,bw,level,_,offset_ms,*_ in frame['signals']:
                    if not BAND[0] <= hz <= BAND[1]:
                        continue
                    t = timestamp + offset_ms/1000
                    for session,start,end,_ in rounds:
                        if start <= t < end:
                            key = (session,site,hz,bw)
                            bins[key][int((t-start)//step)].append(level)
                            counts['used_signal_rows'] += 1
                            break
    if len({s['member'] for s in sources}) != 3 or not bins:
        raise ValueError('未读齐T7源4三个日期包或无有效测量')
    sessions = {name:(start,end,split) for name,start,end,split in rounds}
    series = []
    for (session,site,hz,bw), buckets in sorted(bins.items()):
        start,end,split = sessions[session]
        times = np.arange(start+step,end+1,step,dtype=np.int64)
        values = np.zeros((len(times),1),dtype=np.float32)
        mask = np.zeros_like(values,dtype=bool)
        for i, readings in buckets.items():
            values[i,0] = np.median(readings)*0.01
            mask[i,0] = True
        device,lon,lat,grid = site
        series.append(dict(task='field',session=session,split=split,entity=f'RX{device}',site_xy_deg=[lon,lat],
                           grid_id=grid,frequency_hz=hz,bandwidth_hz=bw,unit='dBμV',label_kind='receiver_level_dbuv',
                           time_semantics='bucket_end',bucket_seconds=step,times=times,values=values,mask=mask))
    audit = dict(sources=sources,counts=dict(counts),timestamp_offset_counts=dict(time_offsets),
                 origin_lon_lat=[WEST,SOUTH],grid_size_m=10,frequency_band_hz=BAND,
                 label='同测点、同设备、同报告频率及带宽的桶内电平中位数',
                 rounds={name:split for name,_,_,split in rounds})
    return series,audit
