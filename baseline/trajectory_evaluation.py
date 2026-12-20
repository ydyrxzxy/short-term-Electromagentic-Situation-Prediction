"""使用原始RTK时刻评估当前二维模型的实际预测窗口。"""
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import csv
import numpy as np
from dataset import DEFAULT_DATA, TZ
from metrics import official_trajectory_score
from whitepaper import REQUIREMENTS, RULE_ISSUES


def evaluate_raw_trajectory(dataset, predictions, data_root=DEFAULT_DATA):
    paths = sorted((Path(data_root) / '数据源3/0829上午').rglob('*.csv'))
    if not paths:
        raise FileNotFoundError('原始RTK未连接，无法进行原始时刻评估')
    records = defaultdict(lambda: defaultdict(set))
    with paths[0].open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            timestamp = datetime.strptime(row['report_time'], '%d/%m/%Y %H:%M:%S').replace(tzinfo=TZ).timestamp()
            lon, lat = float(row['longitude']), float(row['latitude'])
            if 113.45 < lon < 113.57 and 31.79 < lat < 31.91:
                records[row['device_code']][timestamp].add((lon, lat))
    tracks = []
    windows = []
    conflicts = 0
    for index, (series_id, stop) in enumerate(dataset.samples):
        sequence = dataset.series[series_id]
        entity = sequence['entity']
        start = float(sequence['times'][stop])
        end = start + dataset.horizon
        points = [(t, next(iter(value))) for t, value in sorted(records[entity].items())
                  if start <= t < end and len(value) == 1]
        conflicts += sum(start <= t < end and len(value) != 1 for t,value in records[entity].items())
        if not points:
            continue
        times, coordinates = zip(*points)
        xy = (np.asarray(coordinates) - sequence['origin']) * sequence['coordinate_scale']
        # 旧模型训练目标为桶内中位数，将输出定位在桶中心是本地评估约定。
        predicted_times = start + (np.arange(dataset.nf) + .5) * dataset.step
        truth = [dict(id=entity, times=list(times), positions=xy.tolist())]
        prediction = [dict(id=entity, times=predicted_times.tolist(), positions=predictions[index].tolist())]
        result = official_trajectory_score(prediction, truth)
        track = result['per_track'][0]
        track.update(window_start=start, window_end=end, session=sequence['session'])
        tracks.append(track)
        windows.append(dict(entity=entity, start=start, end=end,
                            normalized_track_score=result['per_truth_track'][0] / .5,
                            truth_points=len(times)))
    return dict(status='evaluated_offline_2d', requirement=REQUIREMENTS['trajectory'][0],
                rule_issue=RULE_ISSUES['trajectory'], definition_version=2,
                official_acceptance='not_established', per_track=tracks, windows=windows,
                truth_reference=str(paths[0]), conflicting_timestamp_occurrences_excluded=conflicts,
                scope_note='按实际配置的未来窗口计算二维距离；输出定位在桶中心。窗口可能重叠，不跨窗口合算比赛总分。高度基准及正式区间仍待核实。')
