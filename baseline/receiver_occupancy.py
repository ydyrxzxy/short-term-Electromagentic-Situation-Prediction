"""接收端 occupy 的五分钟留出回放。按有效检测行求均值，保留缺测。"""
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import os
import tempfile

import numpy as np
import torch
from torch import nn

from audit_occupancy import plan_groups, source1, source4, text_spans, wav_coverage
from dataset import DEFAULT_DATA, ROOT, SESSIONS, TZ, epoch
from receiver_data import BAND, SPLITS
from runtime import print_test_result
from whitepaper import whitepaper_metrics

WINDOW = 300
LABEL = 'receiver_valid_row_occupy_mean_percent'
# 占用标签始终是有效检测行的均值。宽频段覆盖所有上报频率；
# 频段边界属于本地回放配置，并随权重保存。
BAND_EDGES = (300_000_000, 1_000_000_000, 3_000_000_000)
BAND_IDS = ('below_300mhz', '300mhz_to_1ghz', '1ghz_to_3ghz', '3ghz_and_above')
SCOPES = ('全频接收记录', '广播频段同频同带宽', '低于300 MHz', '300 MHz至不足1 GHz',
          '1 GHz至不足3 GHz', '3 GHz及以上')
ROUNDS = [(name, int(epoch(begin)), int(epoch(end)), split)
          for (name, begin, end, _), split in zip(SESSIONS, SPLITS)]


def history_features(sums, counts):
    """每秒的百分数之和与有效记录数。所有特征只依赖起报前的300秒。"""
    sums = np.asarray(sums, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    if sums.shape != (WINDOW,) or counts.shape != sums.shape:
        raise ValueError('需要前300秒各秒的有效占用读数之和及记录条数')
    if (not np.isfinite(counts).all() or not np.isfinite(sums).all() or
            np.any(counts < 0) or np.any(counts != np.floor(counts)) or
            np.any(sums < 0) or np.any(sums > 100 * counts) or not counts.any()):
        raise ValueError('无可用历史，或百分数之和、记录数不符合取值范围')
    mean = sums.sum() / counts.sum()
    features = [mean, np.count_nonzero(counts) / WINDOW, np.log1p(counts.sum())]
    for block_sum, block_count in zip(sums.reshape(5, 60), counts.reshape(5, 60)):
        n = block_count.sum()
        # 空分钟的偏差取中性值，其观测比例为零，不会产生0%占用标签。
        features.extend([block_sum.sum() / n - mean if n else 0., np.count_nonzero(block_count) / 60])
    return np.asarray(features)


class ReceiverOccupancyModel(nn.Module):
    """各接收端统计口径分别拟合岭回归，修正历史均值，输出百分数。"""
    def __init__(self, scope_count=2):
        super().__init__()
        self.register_buffer('centers', torch.zeros(scope_count, 13, dtype=torch.float64))
        self.register_buffer('scales', torch.ones_like(self.centers))
        self.register_buffer('weights', torch.zeros_like(self.centers))
        self.register_buffer('intercepts', torch.zeros(scope_count, dtype=torch.float64))

    def forward(self, features, scope):
        return (features[:, 0] + self.intercepts[scope] +
                (((features - self.centers[scope]) / self.scales[scope]) *
                 self.weights[scope]).sum(dim=1)).clamp(0, 100)


@dataclass
class Sample:
    session: str
    split: str
    cutoff: int
    device: int
    scope: int
    hz: int
    bandwidth: int
    history_seconds: int
    history_rows: int
    features: np.ndarray | None
    future_seconds: int
    future_rows: int
    truth: float | None

def read_windows(root, version=2):
    if version not in (1, 2):
        raise ValueError('无法识别接收端占用度权重的分组版本')
    starts = [r[1] for r in ROUNDS]
    series = defaultdict(dict)
    devices = set()
    frequencies = defaultdict(set)

    def record(frame):
        device = frame['device']
        devices.add(device)
        t = int(datetime.strptime(Path(frame['file']).stem, '%Y%m%d%H%M%S').replace(tzinfo=TZ).timestamp())
        if frame['timestamp'] - t not in (0, 28800):
            raise ValueError('帧时间和本地文件名时间的差值未识别')
        for hz, bw, _, _, offset_ms, _, occupy, *_ in frame['signals']:
            if occupy > 100:
                continue
            second = t + offset_ms // 1000
            i = bisect_right(starts, second) - 1
            if i < 0 or second >= ROUNDS[i][2]:
                continue
            offset = second - starts[i]
            keys = [(i, device, 0, 0, 0)]
            if version == 2:
                scope = 2 + bisect_right(BAND_EDGES, hz)
                keys.append((i, device, scope, 0, 0))
                frequencies[scope].add(hz)
            if BAND[0] <= hz <= BAND[1]:
                keys.append((i, device, 1, hz, bw))
            for key in keys:
                bucket = series[key].setdefault(offset, [0, 0])
                bucket[0] += occupy
                bucket[1] += 1

    root = Path(root)
    copy_dir = None
    if not (root/'数据源4').is_dir():
        if root.resolve() == Path(DEFAULT_DATA).resolve():
            copy_dir = ROOT/'数据审计'/'源4'
        elif root.is_dir() and any(root.rglob('data_20260829.zip')):
            copy_dir = root
    sizes, tables, inserts, refs, found = source4(root, on_frame=record, daily_copy_dir=copy_dir)
    if sizes['daily_archives'] != 3 or not series:
        raise ValueError('T7的三个日期包未读齐，或指定轮次没有接收记录')
    samples, scheduled = [], Counter()
    # 全频和固定宽频段的计划窗口与未来数据是否出现无关。
    for i in range(len(ROUNDS)):
        for device in devices:
            series.setdefault((i, device, 0, 0, 0), {})
            if version == 2:
                for scope in range(2, len(SCOPES)):
                    series.setdefault((i, device, scope, 0, 0), {})
    for (i, device, scope, hz, bw), timeline in sorted(series.items()):
        name, start, end, split = ROUNDS[i]
        raw = np.zeros((end - start, 2), dtype=np.int64)
        for offset, values in timeline.items():
            raw[offset] = values
        for begin in range(0, len(raw) - 2 * WINDOW + 1, 2 * WINDOW):
            scheduled[(split, scope)] += 1
            hist, future = np.split(raw[begin:begin + 2 * WINDOW], 2)
            hrows, frows = int(hist[:, 1].sum()), int(future[:, 1].sum())
            samples.append(Sample(name, split, start + begin + WINDOW, device, scope, hz, bw,
                int(np.count_nonzero(hist[:, 1])), hrows, history_features(*hist.T) if hrows else None,
                int(np.count_nonzero(future[:, 1])), frows,
                float(future[:, 0].sum() / frows) if frows else None))
    audit = dict(sizes=dict(sizes), tables=tables, inserts=inserts, refs=refs, found=found,
                 distinct_frequencies_by_band={SCOPES[k]:len(v) for k,v in sorted(frequencies.items())})
    return samples, scheduled, audit


def source_evidence(root, audit):
    if audit['sizes'].get('input_mode') == 'local_daily_copies':
        return ['【数据来源与逐源结果】', '从本机保留的T7源4三个原始日期包副本读取检测行。',
                audit['sizes']['verification'],
                '单源5分钟基准沿用此前核查结论：台站表27处标注未核实出可评分的单源窗口。'
                '本次不使用源1/2的替代标签；本次未从硬盘重新审计源1至3。']
    lengths, spans, unsupported = source1(root/'数据源1')
    wav = wav_coverage(root/'数据源2')
    text = text_spans(root/'数据源2')
    groups = list(plan_groups(root))
    if not groups:
        raise ValueError('未能读取采集方案的源清单')
    rtk = []
    for p in sorted((root/'数据源3').rglob('*.csv')):
        if p.name.startswith('.'):
            continue
        with p.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.reader(f)
            fields = next(reader)
            if 'device_code' not in fields or 'report_time' not in fields:
                raise ValueError(f'RTK记录结构变化：{p.name}')
            rtk.append(f'{p.name}（{sum(1 for _ in reader)}行）')
    sizes = audit['sizes']
    # 本次只核实可审计的基准。若外置统计文件或数据库记录出现，不能沿用本批数据的结论。
    pending_reference = bool(audit['inserts'] or audit['found'] or audit['sizes'].get('occupancy_headers'))
    verified = '待复核新增基准' if pending_reference else '0 个已核实'
    lines = ['【白皮书逐源结果】',
             '按采集方案非空条目列出本次能核实的数量。多台设备合列的条目无法拆到物理单源。实际存在多少窗口仍未知。',
             '清单条目 | 已确认身份且后300秒监测完整的10分钟窗口数 | 预测 | 实际基准 | 绝对误差 | <3/<5/<10个百分点']
    lines.extend(f'{g} | {verified} | — | — | — | 未判定' for g in groups)
    lines += [f'源1：{len(lengths)}份IQ与非空XML配对，最长{max(lengths):.3f}秒。{len(spans)}份标准SHR中首末跨度≥300秒的有{sum(x >= 300 for x in spans)}份。另有{unsupported}份非常规SHR，未配对IQ及这两份SHR未核定逐源覆盖。',
              f'源2：{wav[0]}份IQ/WAV，基于波形块长度的单文件时长上界{wav[1]:.3f}秒；单目录累计最多{wav[2]:.3f}秒。文件名时间前后放宽1秒后，跨目录最长相连跨度{wav[3]:.3f}秒。3份文本首末时间跨度（秒）为{[s for _, s in text]}。',
              '源3：' + '、'.join(rtk) + '。RTK记录位置和轨迹状态，不能由设备在场推断持续发射。录屏未逐帧核验发射状态。',
              f"源4：重读{sizes['daily_archives']}个日期包、{sizes['frames']}帧、{sizes['signals']}条检测记录，排除{sizes['bad']}条越界occupy。单条有接收机编号、检出时间和读数，缺少物理发射源编号及可连续拼接的统计区间。",
              f"源4两份SQL中统计索引表定义{audit['tables']}张，有插入记录的表{audit['inserts']}张；{audit['refs']}个引用的.data路径，在日期包内找到{audit['found']}个。",
              f"源4的{sizes['workbooks']}份台站工作簿含{sizes['sheets']}个工作表，{sizes['station_detection_headers']}张主表记录首次出现、最近出现和出现次数。出现时间之间的沉默或漏检未标明；含占用度字样的表头有{sizes.get('occupancy_headers',0)}张。",
              '上述数量仅计入有独立身份和监测覆盖依据的基准窗口；未知开关状态的时间保留为空。']
    return lines


def training_arrays(rows):
    x = torch.from_numpy(np.stack([s.features for s in rows]))
    y = torch.tensor([s.truth for s in rows], dtype=torch.float64)
    return x, y


def fit_model(samples):
    model = ReceiverOccupancyModel(len(SCOPES))
    choices = []
    for scope in range(len(SCOPES)):
        rows = [s for s in samples if s.scope == scope and s.features is not None and s.truth is not None]
        train = [s for s in rows if s.split == 'train']
        val = [s for s in rows if s.split == 'val']
        if not train or not val:
            choices.append(dict(scope=SCOPES[scope], train=len(train), val=len(val), strength=None, val_mae=None))
            continue
        x, y = training_arrays(train)
        vx, vy = training_arrays(val)
        model.centers[scope] = x.mean(dim=0)
        model.scales[scope] = x.std(dim=0, unbiased=False).clamp_min(1e-8)
        z = (x - model.centers[scope]) / model.scales[scope]
        residual = y - x[:, 0]
        intercept = residual.mean()
        best = float('inf')
        for strength in (0.01, 0.1, 1., 10., 100.):
            weights = torch.linalg.solve(z.T @ z / len(x) + strength * torch.eye(x.shape[1], dtype=x.dtype),
                                         z.T @ (residual - intercept) / len(x))
            model.weights[scope] = weights
            model.intercepts[scope] = intercept
            mae = (model(vx, scope) - vy).abs().mean().item()
            if mae < best:
                best, chosen, best_weights = mae, strength, weights.clone()
        model.weights[scope] = best_weights
        choices.append(dict(scope=SCOPES[scope], train=len(train), val=len(val), strength=chosen, val_mae=best))
    return model, choices


def display(value):
    return '—' if value is None else f'{value:.4f}'


def average(values):
    return float(np.mean(values)) if values else None


def scope_definition(config):
    version = config.get('grouping_version', 1)
    if version == 1:
        return SCOPES[:2]
    if (version == 2 and config.get('band_edges_hz') == list(BAND_EDGES)
            and config.get('band_ids') == list(BAND_IDS)
            and config.get('scope_labels') == list(SCOPES)):
        return SCOPES
    raise ValueError('权重所记录的接收端分组定义不兼容')


def evaluate(model, samples, scheduled, split, config):
    labels = scope_definition(config)
    trained = set(config.get('trained_scopes', range(len(labels))))
    lines = [f'【接收端占用度，{split} 留出回放】',
             '每轮从起点切不重叠的10分钟窗口，舍弃轮末不足10分钟的片段。前300秒输入；后300秒有效检测行的occupy等权均值为对照。',
             '前后覆盖率各为有有效读数的不同整秒数/300。真实0%参与均值。缺历史则预测为空，缺未来则观测均值、误差为空。']
    if len(labels) > 2:
        lines += ['每台接收机分别统计全频、四个不重叠的宽频段、以及87.5–108 MHz内的同频同带宽通道。'
                  '台站表标注所涉及的实测信号按实际报告频率计入宽频段；没有单独拟合标注设备的信道。',
                  '宽频段边界为300 MHz、1 GHz、3 GHz，边界值归入右侧。全频和广播通道与宽频段可能共用同一行读数，各口径分别报告。']
    report_header = len(lines)
    summaries, windows = [], []
    for scope in (0, *range(2, len(labels)), 1):
        label = labels[scope]
        rows = [s for s in samples if s.split == split and s.scope == scope]
        errors, baseline_errors, detail = [], [], []
        complete_errors, complete_baselines = [], []
        count_predicted = 0
        for s in rows:
            baseline = None if s.features is None else float(s.features[0])
            estimate = error = None
            if s.features is not None and scope in trained:
                estimate = model(torch.from_numpy(s.features)[None], scope).item()
                count_predicted += 1
                if s.truth is not None:
                    error = abs(estimate - s.truth)
                    errors.append(error)
                    baseline_errors.append(abs(baseline - s.truth))
                    if s.future_seconds == WINDOW:
                        complete_errors.append(error)
                        complete_baselines.append(baseline_errors[-1])
            stamp = datetime.fromtimestamp(s.cutoff, TZ).strftime('%m-%d %H:%M:%S')
            group = f'{s.hz}/{s.bandwidth} Hz' if scope == 1 else label
            windows.append(dict(session=s.session, receiver_id=s.device, group=group, scope=scope,
                                cutoff_unix_s=s.cutoff, history_seconds=s.history_seconds, history_rows=s.history_rows,
                                history_coverage=s.history_seconds/WINDOW, future_seconds=s.future_seconds,
                                future_rows=s.future_rows, future_coverage=s.future_seconds/WINDOW,
                                prediction_percent=estimate, observed_mean_percent=s.truth,
                                absolute_error_pp=error, baseline_percent=baseline))
            detail.append(f'{s.session} | {stamp} | RX{s.device} | {group} | '
                          f'{s.history_seconds}/{s.history_rows} | {s.history_seconds/WINDOW:.2%} | '
                          f'{s.future_seconds}/{s.future_rows} | {s.future_seconds/WINDOW:.2%} | '
                          f'{display(estimate)} | {display(s.truth)} | {display(error)} | {display(baseline)}')
        mae, base = average(errors), average(baseline_errors)
        complete_mae, complete_base = average(complete_errors), average(complete_baselines)
        planned = scheduled[split, scope]
        summaries.append(dict(scope=label, scheduled=planned, forecast=count_predicted, paired=len(errors),
                              mae_pp=mae, persistence_mae_pp=base, future_all_seconds=len(complete_errors),
                              future_all_seconds_mae_pp=complete_mae, future_all_seconds_baseline_pp=complete_base,
                              future_coverage=average([s.future_seconds/WINDOW for s in rows])))
        lines.extend([f'{label}：候选{planned}窗，已预测{count_predicted}窗，可比{len(errors)}窗，'
                      f'有预测但未来无读数{count_predicted-len(errors)}窗。',
                      f'模型/沿用前五分钟均值的MAE（百分点）：{display(mae)} / {display(base)}',
                      f'可比窗口中，后300秒每秒都有读数{len(complete_errors)}窗，'
                      f'模型/基线MAE（百分点）：{display(complete_mae)} / {display(complete_base)}',
                      '轮次 | 起报(UTC+8) | 接收机 | 分组 | 前段秒数/条数 | 前段覆盖率 | '
                      '后段秒数/条数 | 后段覆盖率 | 预测% | 有效观测均值% | 误差百分点 | 历史均值%', *detail])
    overview = ['分组汇总（覆盖率按该分组全部候选窗等权）',
                '统计范围 | 候选窗 | 已预测 | 可比窗 | 平均后段覆盖率 | 模型MAE百分点 | 历史均值基线MAE百分点']
    for entry in summaries:
        coverage = entry['future_coverage']
        percentage = '—' if coverage is None else f'{coverage:.2%}'
        overview.append(f"{entry['scope']} | {entry['scheduled']} | {entry['forecast']} | {entry['paired']} | "
                        f"{percentage} | {display(entry['mae_pp'])} | {display(entry['persistence_mae_pp'])}")
    lines[report_header:report_header] = overview
    return dict(status='completed' if any(s['paired'] for s in summaries) else 'no_valid_test_windows',
                split=split, evaluation_scope='receiver_occupy', receiver_lines=lines,
                scope_metrics=summaries, windows=windows, whitepaper_metrics=whitepaper_metrics('occupancy'))


def fit(options, report, report_path, save_progress):
    root = Path(options.data_root).expanduser().resolve()
    samples, scheduled, audit = read_windows(root)
    evidence = source_evidence(root, audit)
    model, choices = fit_model(samples)
    sessions = {name: split for name, _, _, split in ROUNDS}
    trained = [i for i, choice in enumerate(choices) if choice['strength'] is not None]
    if not trained:
        raise ValueError('所有接收端分组均缺少可比的训练或验证窗口')
    config = dict(architecture='receiver_occupy', task='occupancy', data=str(root), history=300, horizon=300,
                  step=1, grouping_version=2, scope_labels=list(SCOPES), band_edges_hz=list(BAND_EDGES),
                  band_ids=list(BAND_IDS), trained_scopes=trained)
    checkpoint = ROOT/'weights'/f'occupancy_{datetime.now():%Y%m%d_%H%M%S_%f}_receiver_occupy.pt'
    checkpoint.parent.mkdir(exist_ok=True)
    training_lines = ['采集轮次：'+'，'.join(f'{n}={s}' for n,s in sessions.items()),
                      '接收端模型按前五个单分钟的读数和缺测情况修正前五分钟均值，岭回归参数只在训练轮次拟合，惩罚强度按独立验证轮次MAE选择。']
    training_lines.append('纳入各宽频段的不同实测报告频率数（全部划分轮次）：' +
                          '，'.join(f'{name} {count:,}种' for name,count in audit['distinct_frequencies_by_band'].items()))
    for c in choices:
        counts = f"{c['scope']}：训练{c['train']}窗，验证{c['val']}窗"
        if c['strength'] is None:
            training_lines.append(counts + '，未拟合。')
        else:
            training_lines.append(counts + f"，岭惩罚{c['strength']:g}，验证MAE {c['val_mae']:.4f}个百分点。")
    saved = dict(config=config, label_kinds=[LABEL], state_dict=model.state_dict(), run_report=str(report_path),
                 training_sessions=[n for n, split in sessions.items() if split=='train'],
                 sessions=sessions, daily_sha256=audit['sizes']['daily_sha256'],
                 source_evidence=evidence, training_summary=training_lines)
    with tempfile.NamedTemporaryFile(dir=checkpoint.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        torch.save(saved, temp)
        os.replace(temp, checkpoint)
    finally:
        temp.unlink(missing_ok=True)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict'])
    result = evaluate(model, samples, scheduled, 'test', config)
    result['receiver_lines'] = evidence + training_lines + result['receiver_lines']
    report.update(status='completed', training_target=LABEL, checkpoint=str(checkpoint), data_audit=audit,
                  fit_details=choices, tests=[result])
    if save_progress:
        save_progress()
    print_test_result('occupancy', report)
    return report


def test_checkpoint(saved, root, split):
    root = Path(root)
    config = saved['config']
    labels = scope_definition(config)
    samples, scheduled, audit = read_windows(root, config.get('grouping_version', 1))
    if 'daily_sha256' in saved:
        expected, actual = saved['daily_sha256'], audit['sizes']['daily_sha256']
    else:
        expected, actual = saved['source4_sha256'], audit['sizes']['archive_sha256']
        if not actual:
            raise ValueError('旧权重只记录了T7外层档案的摘要；复测此旧权重需提供原始外包。')
    if not expected or expected != actual:
        raise ValueError('日期包与本次权重的采集档案不匹配')
    if set(saved['training_sessions']) & {s.session for s in samples if s.split == split}:
        raise ValueError('回放轮次与训练轮次重叠')
    if saved['sessions'] != {n: s for n, _, _, s in ROUNDS}:
        raise ValueError('当前采集轮次划分与权重不匹配')
    model = ReceiverOccupancyModel(len(labels))
    model.load_state_dict(saved['state_dict'])
    result = evaluate(model, samples, scheduled, split, config)
    result['receiver_lines'] = source_evidence(root, audit) + saved.get('training_summary', []) + result['receiver_lines']
    return result
