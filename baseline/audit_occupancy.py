"""只读检查T7原始采集记录的时间覆盖与标签证据。输出一份离线审计TXT。"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from io import BytesIO
from pathlib import Path
import mmap
import re
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from zipfile import ZipFile
import numpy as np

from dataset import DEFAULT_DATA, ROOT, shr_header
from receiver_data import nested_archives
from source4 import frames


def broadcast_band_forecast(history):
    """民用广播全频带的持续性基线。输入须是连续60秒、逐秒汇总后的频带比例。"""
    x = np.asarray(history, dtype=float)
    if x.shape != (60,) or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError('需要60个完整的逐秒全频带占用比例，范围为0至1')
    return float(x.mean())


def broadcast_backtest(directory):
    """按文件回放广播带扫频记录。起报仅依赖历史，缺任一未来秒则只记录覆盖。"""
    rows = []
    seen = set()
    counts = Counter()
    for path in sorted(directory.rglob('*.shr')):
        if path.name.startswith('.'):
            continue
        try:
            frames, start, step, length = shr_header(path)
        except ValueError:
            counts['unsupported'] += 1
            continue
        if step <= 0 or start > 87.5e6 or start + (length - 1) * step < 108e6:
            continue
        frequencies = start + np.arange(length) * step
        selected = (frequencies >= 87.5e6) & (frequencies <= 108e6)
        if not selected.any():
            continue
        # 只对整个广播频带生成一个统计量。不同文件的收发配置不默认相同。
        lo, hi = np.flatnonzero(selected)[[0, -1]]
        power = np.ascontiguousarray(frames['power'][:, lo:hi + 1])
        times = np.ascontiguousarray(frames['time'])
        digest = hashlib.sha256(times.tobytes())
        digest.update(frequencies[selected].tobytes())
        digest.update(memoryview(power))
        if digest.digest() in seen:
            continue
        seen.add(digest.digest())
        counts['files'] += 1
        counts['sweeps'] += len(times)
        good = np.isfinite(power).all(axis=1)
        if not np.any(good):
            continue
        power = power[good]
        threshold = np.quantile(power, .2, axis=1) + 3
        fractions = (power > threshold[:, None]).mean(axis=1)
        seconds, index = np.unique(times[good] // 1000, return_inverse=True)
        values = np.bincount(index, weights=fractions) / np.bincount(index)
        observed = dict(zip(seconds.tolist(), values.tolist()))
        for cutoff in range(int(seconds[0]) + 60, int(seconds[-1]) + 2, 60):
            history = [observed.get(t) for t in range(cutoff - 60, cutoff)]
            if None in history:
                continue
            forecast = broadcast_band_forecast(history)
            future = [observed[t] for t in range(cutoff, cutoff + 300) if t in observed]
            truth = float(np.mean(future)) if len(future) == 300 else None
            rows.append((path.name, cutoff, forecast, len(future), truth))
    return counts, rows


def wav_coverage(directory):
    durations, times = [], []
    by_dir = defaultdict(float)
    for path in sorted(directory.rglob('*.iq.wav')):
        if path.name.startswith('._'):
            continue
        with path.open('rb') as f:
            head = f.read(408)
            if head[:4] != b'RIFF' or head[8:16] != b'WAVEfmt ' or head[400:404] != b'trig':
                raise ValueError(f'不能识别WAV结构：{path.name}')
            encoding, channels, rate, _, block, bits = struct.unpack_from('<HHIIHH', head, 20)
            f.seek(408 + int.from_bytes(head[404:408], 'little'))
            kind, length = struct.unpack('<4sI', f.read(8))
            if (encoding,channels,block,bits)!=(1,2,4,16) or kind!=b'data' or length%block or f.tell()+length>path.stat().st_size:
                raise ValueError(f'波形块未通过长度检查：{path.name}')
        duration = length / (block*rate)
        stamp = re.search(r'(\d{8}_\d{6})', path.name)
        t = datetime.strptime(stamp[1], '%Y%m%d_%H%M%S').timestamp()
        durations.append(duration)
        by_dir[path.parent] += duration
        # 对文件名秒级时间作宽松合并，仅用于检查时间相邻性，不能证明连续采样。
        times.append((t-1,t+1+duration))
    runs = []
    for start, end in sorted(times):
        if runs and start<=runs[-1][1]:
            runs[-1][1] = max(runs[-1][1], end)
        else:
            runs.append([start,end])
    return len(times),max(durations),max(by_dir.values()),max(b-a for a,b in runs)


def text_spans(directory):
    pattern = re.compile(rb'\[(\d{4}-\d{2}-\d{2} \d\d:\d\d:\d\d\.\d+)\]')
    spans=[]
    for path in sorted(directory.rglob('*.txt')):
        if path.name.startswith('._'):
            continue
        with path.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as buf:
            times=[datetime.fromisoformat(m[1].decode()) for m in pattern.finditer(buf)]
        spans.append((len(times),(max(times)-min(times)).total_seconds() if times else None))
    return spans


def source1(directory):
    lengths = []
    for path in directory.rglob('*.xml'):
        if path.name.startswith('._') or not path.stat().st_size:
            continue
        fields={e.tag:e.text for e in ET.parse(path).iter()}
        payload=path.with_suffix('.iq')
        if payload.is_file() and payload.stat().st_size==4*int(fields['SampleCount']):
            lengths.append(int(fields['SampleCount']) / float(fields['SampleRate']))
    shr_spans=[]
    failures=0
    for path in directory.rglob('*.shr'):
        if path.name.startswith('._'):
            continue
        try:
            data,*_=shr_header(path)
        except ValueError:
            failures+=1
            continue
        shr_spans.append((int(data['time'][-1])-int(data['time'][0]))/1000)
    return lengths,shr_spans,failures


def station_sheet_headers(payload):
    ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with ZipFile(BytesIO(payload)) as book:
        strings = []
        if 'xl/sharedStrings.xml' in book.namelist():
            strings = [''.join(t.text or '' for t in e.findall('.//s:t', ns))
                       for e in ET.fromstring(book.read('xl/sharedStrings.xml'))]
        for name in book.namelist():
            if not re.fullmatch(r'xl/worksheets/sheet\d+\.xml', name):
                continue
            row = ET.fromstring(book.read(name)).find('.//s:sheetData/s:row', ns)
            fields = []
            if row is not None:
                for cell in row.findall('s:c', ns):
                    value = cell.findtext('s:v', '', ns)
                    if value and cell.get('t') == 's':
                        value = strings[int(value)]
                    elif cell.get('t') == 'inlineStr':
                        value = ''.join(t.text or '' for t in cell.findall('.//s:t', ns))
                    if value:
                        fields.append(value)
            yield fields


DAILY_ZIP_NAMES = {f'data_202608{day}.zip' for day in (27, 28, 29)}


def daily_copies(directory):
    copies = sorted(directory.rglob('data_*.zip'))
    if Counter(path.name for path in copies) != Counter({name: 1 for name in DAILY_ZIP_NAMES}):
        raise ValueError(f'本地副本需含8月27、28、29日各一个唯一日期包：{directory}')
    for path in copies:
        yield path, None


def ancillary_files(directory, extracted):
    """逐个读取台站表和SQL，保留现场采集环境现有的外层ZIP/RAR格式。"""
    suffixes = ('.sql', '.xlsx')
    if extracted:
        for path in sorted(directory.rglob('*')):
            if path.suffix.lower() in suffixes and not path.name.startswith(('.', '~$')):
                yield path.suffix.lower(), path.read_bytes()
        return
    for path in sorted(directory.iterdir()):
        if path.name.startswith('.'):
            continue
        if path.suffix.lower() == '.rar':
            names = subprocess.check_output(['bsdtar', '-tf', str(path)], text=True).splitlines()
            for name in names:
                if name.lower().endswith(suffixes):
                    yield Path(name).suffix.lower(), subprocess.check_output(['bsdtar', '-xOf', str(path), name])
        elif path.suffix.lower() == '.zip':
            with ZipFile(path) as z:
                for name in z.namelist():
                    if name.lower().endswith(suffixes):
                        yield Path(name).suffix.lower(), z.read(name)


def source4(root, on_frame=None, *, daily_copy_dir=None):
    """核查接收档案，在每个完整帧上执行可选读者；返回原有的五项审计结果。"""
    root = Path(root)
    local = daily_copy_dir is not None
    directory = Path(daily_copy_dir).expanduser().resolve() if local else root / '数据源4'
    if not directory.is_dir():
        raise FileNotFoundError(f'源4目录不可用：{directory}')
    sizes = Counter()
    sizes.update(archive_sha256={}, daily_sha256={}, daily_paths={},
                 input_mode='local_daily_copies' if local else 't7_outer_archives')
    previous = {}
    if local:
        manifest = ROOT / '数据审计' / 'source4_audit.json'
        audit = json.loads(manifest.read_text(encoding='utf8'))['archives']
        previous = {Path(item['path']).name: item for item in audit}
        if set(previous) != DAILY_ZIP_NAMES or len(audit) != len(DAILY_ZIP_NAMES):
            raise ValueError('历史统计未包含三个唯一日期包，无法复核本地副本')
    members = set()
    with tempfile.TemporaryDirectory() as temp:
        inputs = daily_copies(directory) if local else nested_archives(root, temp)
        for path, provenance in inputs:
            name = path.name
            if name in sizes['daily_sha256']:
                raise ValueError(f'源4日期包重名：{name}')
            sizes['daily_sha256'][name] = hashlib.sha256(path.read_bytes()).hexdigest()
            if provenance is None:
                sizes['daily_paths'][name] = str(path)
            else:
                archive = provenance['archive']
                sizes['archive_sha256'][archive] = provenance['sha256']
                sizes['daily_paths'][name] = f"{directory / archive} → {provenance['member']}"
            with ZipFile(path) as z:
                failed = z.testzip()
                if failed is not None:
                    raise ValueError(f'{name}的ZIP成员CRC校验失败：{failed}')
                members.update(item.replace('\\', '/').lower() for item in z.namelist() if not item.endswith('/'))
            frame_count = 0
            histogram = Counter()
            for frame in frames(path):
                frame_count += 1
                histogram.update(signal[6] for signal in frame['signals'])
                if on_frame is not None:
                    on_frame(frame)
            row_count = sum(histogram.values())
            bad_count = sum(count for occupy, count in histogram.items() if occupy > 100)
            if local:
                ref = previous[name]
                expected = {int(k): v for k, v in ref['occupancy_histogram'].items()}
                if (frame_count, row_count, bad_count, dict(histogram)) != (
                        ref['frames'], ref['signal_observations'], ref['out_of_range_occupancy'], expected):
                    raise ValueError(f'{name}的帧数、信号条数、越界条数或占用读数直方图与历史审计不符')
            sizes.update(daily_archives=1, frames=frame_count, signals=row_count, bad=bad_count)
    sizes['verification'] = ('三个本地日期ZIP全成员CRC通过；逐日帧数、检测行数、越界行数与完整占用读数直方图均与历史审计一致。'
                             '本次记录日期包SHA-256，历史外层档案SHA-256不能独立证明内包逐字节一致。'
                             if local else '读取T7外层档案，核验日期ZIP全部成员CRC；分别记录外包与日期包SHA-256。')
    refs, stat_tables, inserted = set(), set(), set()
    for suffix, raw in ancillary_files(directory, local):
        if suffix == '.xlsx':
            sizes['workbooks'] += 1
            for fields in station_sheet_headers(raw):
                sizes['sheets'] += 1
                if {'首次出现时间', '最近出现时间', '出现次数'} <= set(fields):
                    sizes['station_detection_headers'] += 1
                if any('占用' in field or 'occup' in field.lower() for field in fields):
                    sizes['occupancy_headers'] += 1
        else:
            sizes['sql'] += 1
            text = raw.decode('utf-8-sig')
            stat_tables.update(re.findall(r'CREATE\s+TABLE\s+`(biz_statisindex_[0-9]+)`', text, re.I))
            inserted.update(re.findall(r'INSERT\s+INTO\s+`(biz_statisindex_[0-9]+)`', text, re.I))
            refs.update(v.replace('\\', '/').lower() for v in re.findall(r"'([^'\r\n]+\.data)'", text, re.I))
    found = sum(any(n == ref or n.endswith('/' + ref) for n in members) for ref in refs)
    return sizes, len(stat_tables), len(inserted), len(refs), found


def plan_groups(root):
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    plan=next(root.glob('随州*采集方案*.docx'))
    with ZipFile(plan) as z:
        doc=ET.fromstring(z.read('word/document.xml'))
    for table in doc.findall('.//w:tbl',ns):
        rows=table.findall('w:tr',ns)
        cells=lambda r:[''.join(t.text or '' for t in c.findall('.//w:t',ns)) for c in r.findall('w:tc',ns)]
        if not rows or cells(rows[0])[:2]!=['固定辐射源','可移动辐射源']:
            continue
        for i,row in enumerate(rows[1:],1):
            for col,text in enumerate(cells(row)[:2]):
                if not text:
                    continue
                # 保留表中设备/设备组，不将同一格中的多台设备或RTK号伪造为单源ID。
                label=text.split('，')[0]
                if 'RTK42、对讲机' in text: label='无人机与对讲机（合列）'
                if 'RTK52' in text and 'RTK服务器' in text: label='两台无人机与RTK服务器（合列）'
                if '软件无线电' in text: label+='及软件无线电（合列）'
                yield f'源清单第{i}行/{("固定","可移动")[col]} {label}'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-root',type=Path,default=Path(DEFAULT_DATA))
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    root=args.data_root
    wav=wav_coverage(root/'数据源2')
    spans=text_spans(root/'数据源2')
    iq,shr,bad=source1(root/'数据源1')
    sizes,tables,inserts,refs,found=source4(root)
    groups=list(plan_groups(root))
    if not groups:
        raise ValueError('未读到采集方案源清单')
    lines=['单源占用度｜原始数据证据核查',str(root),'',
           '本报告为数据时长与标签证据审计。本轮没有建立可训练的逐源300秒真值窗口。逐个物理发射源实际有多少合格窗口尚未核定。',
           '下表按采集方案的非空源条目列出。条目可能合列设备，未核实独立发射源时不拆分。',
           '窗口数记为“未核定”表示尚无独立身份与完整300秒监测状态的配对结果。未知时段未赋值。',
           '采集方案条目 | 实际合格窗口数 | 预测占用度 | 实测占用度 | 绝对百分点差 | <3 / <5 / <10个百分点']
    lines += [f'{g} | 未核定 | — | — | — | — / — / —' for g in groups]
    lines += ['', '复核证据',
              f'源1：{len(iq)}份XML与IQ按样本数和文件长度配对，单文件最长{max(iq):.3f}秒（按XML SampleRate）。解析{len(shr)}个标准SHR头，其中{sum(x>=300 for x in shr)}个首末扫频时间跨度达到300秒。另有{bad}份非常规文件头，未纳入此项统计。首末跨度不能证明每一时刻均在观测同一源。',
              f'源2：{wav[0]}份IQ/WAV，依据真实波形字节数和采样率，最长单文件{wav[1]:.3f}秒，同一采集子目录累计最大{wav[2]:.3f}秒。按文件名作为起点、前后各放宽1秒、跨目录合并所得最长相连区间为{wav[3]:.3f}秒。该合并依赖文件名时间语义。',
              '源2三个文本：时间标记数/首末标记跨度（秒）='+str(spans)+'。跨度不等于连续采样时长。',
              f'源4：从原始压缩包解出{sizes["sql"]}份SQL和三个日期包。检出帧{sizes["frames"]}，信号行{sizes["signals"]}，其中occupy超过协议上限100的有{sizes["bad"]}行。协议未给出可据以连续拼接的占用率统计窗口；无信号行不能证明源关闭。',
              f'SQL里找到{tables}张统计索引表定义，有INSERT记录的表数为{inserts}。SQL引用了{refs}个不同的.data文件路径，在三个日期包内匹配到{found}个。任务起止字段可辅助核对接收机状态，但单独不能证明发射源逐秒开关。',
              'RTK及定位记录可佐证设备活动或身份。设备在场、计划发射、检出信号和连续可判断发射状态分别属于不同证据。',
              '核查属于证据审计，没有执行逐目标信号归因，不宣称逐个实际发射机的候选窗口已经穷举。训练、留出测试均未执行，无新权重。']
    counts, rows = broadcast_backtest(root/'数据源1')
    lines += ['', '民用广播频段整体占用预测（离线对照）',
              '范围87.5–108 MHz。每次完整扫频取广播带功率第20百分位加3 dB作实验门限，计算带内超过门限的频点比例。同一秒的有效扫频取均值。该门限是本地实验约定。',
              '使用此前连续60个有效秒的均值预测随后300秒的整体平均值，每60秒起报。未来300秒各秒至少有一次有效扫频才计算基准。不同文件独立回放，重复广播带记录去重。',
              f"可解析且覆盖整带的独立记录{counts['files']}份、{counts['sweeps']}帧，{counts['unsupported']}份非常规文件头排除。起报{len(rows)}次，未来300秒可完整对照{sum(r[-1] is not None for r in rows)}次。",
              '原始文件 | 起报Unix秒 | 预测的五分钟整体占用度 | 未来有效秒/300 | 实测五分钟整体占用度 | 绝对误差（百分点）']
    for name, cutoff, prediction, coverage, truth in rows:
        reference = '— | —' if truth is None else f'{truth:.3%} | {abs(prediction-truth)*100:.3f}'
        lines.append(f'{name} | {cutoff} | {prediction:.3%} | {coverage}/300 | {reference}')
    path=args.output or ROOT/f'占用度窗口核查_{datetime.now():%Y%m%d_%H%M%S_%f}.txt'
    path.write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(path)
if __name__=='__main__':
    main()
