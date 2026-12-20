"""读取源4定频测向实测记录。单位和观测缺口由原文件保留。"""
from pathlib import Path
from collections import Counter, defaultdict
import json
import struct
import zipfile
import numpy as np

HEADER = struct.Struct('<5iiihQH')
SIGNAL = struct.Struct('<QIhHHHBBBB')


def frames(archive):
    with zipfile.ZipFile(archive) as handle:
        for member in handle.namelist():
            if not member.lower().endswith('.dp'):
                continue
            content = handle.read(member)
            offset = 0
            while offset < len(content):
                if len(content) - offset < HEADER.size:
                    raise ValueError(f'{member}: 截断帧头')
                sync, size, function, device, task, lon, lat, altitude, timestamp, count = HEADER.unpack_from(content, offset)
                if sync != 0xabac or size != HEADER.size + count * SIGNAL.size + 4:
                    raise ValueError(f'{member}: 未识别的帧结构，长度{size}，信号数{count}')
                if offset + size > len(content) or struct.unpack_from('<I', content, offset + size - 4)[0] != 0xacab:
                    raise ValueError(f'{member}: 截断帧或尾标志错误')
                signals = [SIGNAL.unpack_from(content, offset + HEADER.size + i * SIGNAL.size) for i in range(count)]
                yield dict(file=member, device=device, task=task, function=function,
                           longitude=lon / 1e6, latitude=lat / 1e6, altitude=altitude / 10,
                           timestamp=timestamp / 1000, signals=signals)
                offset += size


def audit(directory, output):
    result = {'archives': [], 'measurement_unit': 'dBμV',
              'occupancy_unit': 'percent', 'occupancy_reference_window': '协议未定义统计窗口长度',
              'coordinate_layout': '实测文件为int32×2，协议表写double，与文件长度不一致；按全帧长度及尾标识逐帧验证',
              'missing_detection_semantics': '仅记录被设备检出的信号，缺行不能自动解释为未占用'}
    for archive in sorted(Path(directory).rglob('data*.zip')):
        count = 0
        observations = 0
        devices = defaultdict(set)
        frequencies = Counter()
        occupancy = Counter()
        positions = defaultdict(set)
        for frame in frames(archive):
            count += 1
            devices[frame['device']].add(frame['timestamp'])
            positions[frame['device']].add((frame['longitude'], frame['latitude']))
            for signal in frame['signals']:
                observations += 1
                frequencies[signal[0]] += 1
                occupancy[signal[6]] += 1
        coverage = {}
        for device, timestamps in devices.items():
            times = np.array(sorted(timestamps))
            gaps = np.diff(times)
            coverage[str(device)] = dict(frames=len(times), start=float(times[0]), end=float(times[-1]),
                median_frame_gap_seconds=float(np.median(gaps)) if len(gaps) else None,
                gaps_over_5_seconds=int((gaps > 5).sum()), positions=sorted(positions[device]))
        result['archives'].append(dict(path=str(archive), frames=count, signal_observations=observations,
            distinct_frequencies=len(frequencies), occupancy_histogram=dict(occupancy), out_of_range_occupancy=sum(v for k,v in occupancy.items() if k>100), devices=coverage))
        print(archive.name, count, observations, flush=True)
    Path(output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    audit(Path(__file__).parent / '数据审计/源4', Path(__file__).parent / '数据审计/source4_audit.json')
