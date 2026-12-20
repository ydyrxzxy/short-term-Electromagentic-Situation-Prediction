"""独立离线评估，支持合并输入或先保存预测、后提供实测基准。"""
import argparse
from datetime import datetime
import json
from pathlib import Path

from runtime import new_run_report, read_run_report, save_run_report
from whitepaper import whitepaper_metrics


TASKS = ('trajectory', 'field', 'occupancy')
ALIGNMENT = {
    'field': ('quantity', 'unit', 'grid_size_m', 'grid_ids', 'minutes'),
    'occupancy': ('source_ids', 'prediction_interval', 'window_seconds'),
    'trajectory': ('unit', 'coordinate_reference', 'prediction_interval'),
}


def load_tasks(path):
    with path.open(encoding='utf-8') as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not data or set(data).difference(TASKS):
        raise ValueError('输入至少需要包含一项已知任务')
    if any(not isinstance(item, dict) for item in data.values()):
        raise ValueError('每个任务必须提供一个JSON对象')
    return data


def pair_submission(task, prediction, reference, prediction_path, reference_path):
    if 'truth' in prediction or 'observed_intervals' in prediction or 'prediction' in reference:
        raise ValueError('预测文件只能提供预测，基准文件只能提供实测值')
    interval_reference = task == 'occupancy' and 'observed_intervals' in reference
    if 'prediction' not in prediction or ('truth' not in reference and not interval_reference):
        raise ValueError('缺少prediction或truth数据')
    if not isinstance(prediction.get('evaluation_id'), str) or not prediction['evaluation_id'].strip():
        raise ValueError('缺少标识同一轮次及预测窗口的evaluation_id')
    if task == 'occupancy':
        for key in ('reference_kind', 'valid_duration_seconds', 'truth_reference'):
            if key in prediction and key not in reference:
                raise ValueError(f'实测信息{key}须来自独立基准文件')
        # 按实测清单的身份对齐，未提交的源保留缺失，不能错配下一行或补为0%。
        ids = prediction.get('source_ids')
        expected = reference.get('source_ids')
        for values in (ids, expected):
            if not isinstance(values, list) or any(type(v) not in (int, str) or
                    (isinstance(v, str) and not v.strip()) for v in values):
                raise ValueError('source_ids须为整数或非空字符串列表')
            if len(set(values)) != len(values):
                raise ValueError('source_ids有重复，无法唯一配对')
        if not isinstance(prediction['prediction'],list) or len(prediction['prediction']) != len(ids):
            raise ValueError('每个提交编号须有对应的预测值或null')
        if set(ids) - set(expected):
            raise ValueError('提交的源编号不在实测清单中')
        predicted = dict(zip(ids, prediction['prediction']))
        prediction = dict(prediction, source_ids=expected, prediction=[predicted.get(i) for i in expected])
    for key in ('evaluation_id', 'label_kind', *ALIGNMENT[task]):
        if key == 'label_kind' and task == 'trajectory':
            continue
        if key not in prediction or key not in reference or prediction[key] != reference[key]:
            raise ValueError(f'预测与实测基准的{key}缺失或不一致')
    for key in prediction.keys() & reference.keys():
        if prediction[key] != reference[key]:
            raise ValueError(f'两份文件的{key}存在冲突')
    item = {**prediction, **reference}
    item.setdefault('truth_reference', str(reference_path.resolve()))
    item.setdefault('prediction_reference', str(prediction_path.resolve()))
    return item


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--input', type=Path, help='含预测和真值的原有JSON')
    mode.add_argument('--prediction', type=Path, help='已保存的预测JSON，配合 --reference')
    parser.add_argument('--reference', type=Path, help='独立实测基准JSON')
    parser.add_argument('--run-report', type=Path, help='写入指定训练汇总，省略时创建一份独立测试TXT')
    args = parser.parse_args()
    if bool(args.prediction) != bool(args.reference):
        parser.error('--prediction和--reference须同时使用')
    primary_path = args.prediction or args.input
    try:
        data = load_tasks(primary_path)
        reference = load_tasks(args.reference) if args.reference else None
        if reference is not None and set(data) != set(reference):
            raise ValueError('两份文件的任务集合不一致')
    except (OSError, ValueError) as error:
        parser.error(str(error))
    sources = {'input': str(primary_path.resolve())}
    if args.reference:
        sources['reference'] = str(args.reference.resolve())
    if args.run_report:
        path, report = args.run_report, read_run_report(args.run_report)
    else:
        path, report = new_run_report(sources, 'external_submission')
    entry = dict(timestamp=datetime.now().isoformat(timespec='seconds'), **sources,
                 scope='external_submission_not_attributed_to_checkpoint', tasks={})
    failures = []
    for task in TASKS:
        try:
            item = data.get(task)
            if item is not None and reference is not None:
                item = pair_submission(task, item, reference[task], primary_path, args.reference)
            result = whitepaper_metrics(task, item)
            if item is None:
                result['reason'] = '本次未提供该任务的预测与基准'
        except (ValueError, TypeError, KeyError) as error:
            result = whitepaper_metrics(task)
            result.update(status='invalid_input', reason=str(error))
            failures.append(task)
        entry['tasks'][task] = result
    report.setdefault('external_evaluations', []).append(entry)
    save_run_report(path, report)
    print(path)
    if failures:
        raise SystemExit('输入核验失败：' + ', '.join(failures))


if __name__ == '__main__':
    main()
