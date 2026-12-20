"""第三题原文要求、逐项误差与报告。数据声明不等于官方认证。"""
import numpy as np
from metrics import official_field_score, official_occupancy_score, official_trajectory_score

REQUIREMENTS = {
 'field': ('第6页：区域场强按10m×10m网格；指定5网格提交第1、2、3、4、5分钟场强；逐网格逐时刻误差≤3dB、≤6dB分别对应0.2、0.1分，否则0。第8—9页：电场强度E，dBV/m或V/m。',
           '本次没有可配对的指定五格场强预测与独立实测E。'),
 'occupancy': ('第6页：预测5分钟内频谱占用度；每个辐射源与实际基准占用度比较；误差严格小于3%、5%、10%分别对应0.5、0.3、0.1分，否则0。',
               '本次没有可配对的逐源预测与该源完整5分钟的基准占用度。'),
 'trajectory': ('第4、7页：仅在规定未来区间匹配和评分；明确源编号则对应，否则按同时刻平均距离一对一匹配；预测插值至每个真值时间戳，逐点距离≤100m得1、100—300m线性、>300m或缺失得0；每轨迹点分和除以真值点数，保留2位后乘0.5，总分上限5。',
                '本次没有可配对的规定预测区间内提交轨迹与带原始时间戳的真实轨迹。'),
}
RULE_ISSUES = {
 'field': '原文同时写5次（第1至5分钟）与每网格10分钟、总10分；保留25点误差，禁止倍乘2或擅增5次。',
 'occupancy': '按本次用户确认采用占用率绝对百分点差，严格比较3、5、10；若组委会另发公式，以其说明为准。',
 'trajectory': '第三题未明确预测区间长度及距离采用二维或三维；须使用本次指定区间及坐标依据，不默认300秒或二维为官方要求。',
}


def _text(inputs,key):
    value=inputs.get(key)
    if not isinstance(value,str) or not value.strip():raise ValueError(f'缺少{key}：需要可追溯的说明或文件位置')
    return value


def _interval(inputs):
    interval=np.asarray(inputs['prediction_interval'],dtype=float)
    if interval.shape!=(2,) or not np.isfinite(interval).all() or interval[0]>=interval[1]:
        raise ValueError('prediction_interval须为有效预测起止时间')
    return interval.tolist()


def occupancy_reference_from_intervals(inputs):
    """从已标注的监测区间计算离线实测比例。空档和显式未知均保留为缺测。"""
    start, end = _interval(inputs)
    if end-start != 300 or inputs.get('window_seconds') != 300:
        raise ValueError('占用度基准需要同一段300秒窗口')
    source_ids = inputs['source_ids']
    intervals = inputs['observed_intervals']
    if not isinstance(intervals,list) or len(intervals) != len(source_ids):
        raise ValueError('每个基准源都需要一组独立标注的监测区间')
    from decimal import Decimal
    truth, durations = [], []
    for group in intervals:
        if not isinstance(group,list):
            raise ValueError('监测区间须按源提供为列表')
        previous = Decimal(str(start))
        valid = busy = Decimal(0)
        for sample in group:
            if not isinstance(sample,list) or len(sample) != 3:
                raise ValueError('每个观测区间须给出起点、终点及布尔状态或null')
            left, right, active = sample
            if any(type(t) not in (int,float) or not np.isfinite(t) for t in (left,right)):
                raise ValueError('区间时间必须为有限秒数')
            if active is not None and type(active) is not bool:
                raise ValueError('状态须为true、false或null')
            left, right = Decimal(str(left)), Decimal(str(right))
            if not previous <= left < right <= Decimal(str(end)):
                raise ValueError('区间必须有序、无重叠且在评测窗口内')
            previous = right
            if active is not None:
                valid += right-left
                if active:
                    busy += right-left
        durations.append(float(valid))
        truth.append(float(busy/300) if valid == 300 else None)
    return truth, durations


def whitepaper_metrics(task,inputs=None):
    requirement,reason=REQUIREMENTS[task]
    base={'status':'not_evaluated','requirement':requirement,'reason':reason,
          'rule_issue':RULE_ISSUES[task],'official_acceptance':'not_established','definition_version':2}
    if inputs is None:return base
    # 以下为防止单位/对象偷换的本地校验字段，不是新增比赛指标。
    provenance={key:_text(inputs,key) for key in ('truth_reference','prediction_reference')}
    prediction=inputs['prediction']
    from_intervals=task=='occupancy' and 'observed_intervals' in inputs
    if from_intervals:
        if any(k in inputs for k in ('truth','valid_duration_seconds','reference_kind')):
            raise ValueError('逐段实测记录与预先计算的占用率基准只能选一种')
        truth,durations=occupancy_reference_from_intervals(inputs)
        inputs=dict(inputs,valid_duration_seconds=durations)
    else:
        truth=inputs['truth']
    if task=='field':
        if inputs.get('quantity')!='electric_field_strength':raise ValueError('必须是电场强度，接收电平不可作为场强')
        if inputs.get('label_kind')!='calibrated_field':raise ValueError('场强不能使用代理标签')
        _text(inputs,'calibration_reference')
        if inputs.get('grid_size_m')!=[10,10]:raise ValueError('平面网格必须为10m×10m')
        if inputs.get('minutes')!=[1,2,3,4,5]:raise ValueError('只接受原文明确的第1至5分钟，不自动改采样时刻')
        ids=inputs['grid_ids']
        if len(ids)!=5 or len(set(ids))!=5:raise ValueError('需要5个不同的指定网格ID')
        _text(inputs,'designated_grids_reference')
        unit=inputs['unit'];p=np.asarray(prediction,dtype=float);y=np.asarray(truth,dtype=float)
        if unit=='V/m':
            if np.any(p[np.isfinite(p)]<=0) or np.any(y<=0):raise ValueError('V/m场强须为正值才能计算对数误差')
            p=20*np.log10(p);y=20*np.log10(y)
        elif unit!='dBV/m':raise ValueError('电场强度单位为dBV/m或V/m；不接受dBm、dBμV接收电平')
        result=official_field_score(p,y);result['per_grid_minute']=[]
        for i,grid in enumerate(ids):
            for j,minute in enumerate(inputs['minutes']):
                value=float(p[i,j]) if np.isfinite(p[i,j]) else None
                e=abs(value-float(y[i,j])) if value is not None else None
                result['per_grid_minute'].append(dict(grid_id=grid,minute=minute,prediction_dbv_m=value,
                    truth_dbv_m=float(y[i,j]),absolute_error_db=e,
                    excess_over_3db=max(0.,e-3) if e is not None else None,
                    excess_over_6db=max(0.,e-6) if e is not None else None,
                    point_score=.2 if e is not None and e<=3 else .1 if e is not None and e<=6 else 0.))
        result['status']='evaluated_with_rule_conflict'
    elif task=='occupancy':
        if inputs.get('label_kind')!='source_occupancy':raise ValueError('需要逐辐射源占用标签，不接受频格代理标签')
        start,end=_interval(inputs)
        if end-start!=300 or inputs.get('window_seconds')!=300:raise ValueError('占用率须覆盖同一个完整300秒预测区间')
        ids=inputs['source_ids']
        if not ids or len(ids)!=len(set(ids)) or np.shape(truth)!=(len(ids),):raise ValueError('源ID须唯一并与逐源数组一一对应')
        direct=inputs.get('reference_kind')=='organizer_full_window_fraction'
        if 'valid_duration_seconds' in inputs or not direct:
            coverage=np.asarray(inputs.get('valid_duration_seconds'),dtype=float)
            if coverage.shape!=(len(ids),) or (not from_intervals and not np.all(coverage==300)):
                raise ValueError('不能用有观测片段代替完整300秒占用度真值')
        _text(inputs,'source_identity_reference');_text(inputs,'occupancy_definition_reference')
        definition=inputs.get('error_definition','absolute_percentage_points')
        inputs=dict(inputs)
        if definition=='absolute_percentage_points':
            inputs.setdefault('error_definition_reference','用户在本会话指定按百分比点数比较')
        if definition is not None:_text(inputs,'error_definition_reference')
        result=official_occupancy_score(prediction,truth,definition,allow_missing_truth=from_intervals)
        result['per_source_error']=[dict(source_id=source,prediction_fraction=float(p) if p is not None and np.isfinite(p) else None,truth_fraction=float(y) if y is not None else None,
            absolute_error_percentage_points=e,relative_error_percent=r,whitepaper_error=selected,
            point_score=score,strict_thresholds=[3,5,10],
            below_thresholds=[selected<t for t in (3,5,10)] if selected is not None else None)
            for source,p,y,e,r,selected,score in zip(ids,prediction,truth,
                result['absolute_error_percentage_points'],result['relative_error_percent'],result['selected_error'],result['per_source'])]
        if 'valid_duration_seconds' in inputs:
            for row,seconds in zip(result['per_source_error'],coverage):
                row['valid_duration_seconds']=float(seconds)
        if not definition:result['status']='definition_unresolved'
        elif any(y is None for y in truth):result['status']='incomplete_reference'
        elif any(p is None for p in prediction):result['status']='incomplete_predictions'
        elif any(e is None for e in result['selected_error']):result['status']='undefined_error'
        else:result['status']='evaluated'
        result['prediction_interval']=[start,end]
        if definition:result['error_definition_reference']=inputs['error_definition_reference']
    else:
        start,end=_interval(inputs)
        if inputs.get('unit')!='m':raise ValueError('距离须先转换到同一米制坐标；不能将经纬度直接作为米')
        _text(inputs,'coordinate_reference');_text(inputs,'prediction_interval_reference')
        if inputs.get('truth_sampling')!='original_timestamps':raise ValueError('须使用原始真值时间戳，时间桶中位数不可冒充瞬时真值')
        for track in prediction+truth:
            if any(not start<=t<=end for t in track['times']):raise ValueError('匹配和评分仅允许本次指定预测区间内的数据')
        result=official_trajectory_score(prediction,truth)
        result.update(status='evaluated',prediction_interval=[start,end],coordinate_reference=inputs['coordinate_reference'])
    result.update(requirement=requirement,rule_issue=RULE_ISSUES[task],provenance=provenance,
                  evaluation_scope='provided_submission_and_truth',official_acceptance='not_established',definition_version=2)
    result['input_metadata']={key:value for key,value in inputs.items() if key not in ('prediction','truth')}
    return result


def report_lines(task,test):
    result=test.get('whitepaper_metrics') or whitepaper_metrics(task)
    if result.get('definition_version')!=2 and result['status'] not in ('not_evaluated','invalid_input'):
        result=whitepaper_metrics(task)
        result.update(status='legacy_definition_invalid',reason='旧评估定义未经本轮核验，不能沿用旧分数；原始记录保留在JSON。')
    lines=[f"  白皮书指标：{REQUIREMENTS[task][0]}",f"  原文边界：{RULE_ISSUES[task]}"]
    if result['status'] in ('not_evaluated','invalid_input','legacy_definition_invalid'):
        lines.append(f"  对应结果：未评估；是否达标/差距：无法判断。原因：{result['reason']}")
        return lines
    if result.get('scope_note'):lines.append('  评测范围：'+result['scope_note'])
    lines.append(f"  计算状态：{result['status']}；仅对所提供提交和真值负责，不代表整套系统通过验收。")
    if task=='field':
        for r in result['per_grid_minute']:
            lines.append(f"  网格{r['grid_id']} 第{r['minute']}分钟：预测{_display(r['prediction_dbv_m'],'dBV/m')}，实测{_display(r['truth_dbv_m'],'dBV/m')}，误差{_display(r['absolute_error_db'],'dB')}；超过3dB阈值{_display(r['excess_over_3db'],'dB')}，超过6dB阈值{_display(r['excess_over_6db'],'dB')}。")
    elif task=='occupancy':
        for r in result['per_source_error']:
            prediction = r['prediction_fraction']
            truth = r['truth_fraction']
            forecast = '缺失' if prediction is None else f'{prediction*100:.4f}%'
            measured='缺少完整5分钟基准' if truth is None else f'{truth*100:.4f}%'
            lines.append(f"  源{r['source_id']}：预测占用度 {forecast}，实测占用度 {measured}，"
                         f"绝对误差 {_display(r['absolute_error_percentage_points'],'个百分点')}。")
            if 'valid_duration_seconds' in r:
                lines.append(f"    有效监测 {r['valid_duration_seconds']:g}/300 秒。")
            flags = r['below_thresholds']
            if flags is None:
                lines.append('    严格低于3 / 5 / 10：均未判定（缺少可用误差或比较口径）。')
            else:
                unit = '个百分点' if result['error_definition']=='absolute_percentage_points' else '%（相对误差）'
                comparisons = [f"<{t}{unit}：{'是' if flag else '否'}" for t,flag in zip((3,5,10),flags)]
                lines.append('    '+'，'.join(comparisons)+f"。依据：{result['error_definition_reference']}。")
    elif result['status']=='evaluated_offline_2d':
        total = missing = 0
        distance_sum = 0.0
        for track in result['per_track']:
            for point in track['points']:
                total += 1
                if point['distance_m'] is None:
                    missing += 1
                else:
                    distance_sum += point['distance_m']
        paired = total - missing
        mean_distance = distance_sum / paired if paired else None
        lines.append(f'  按测试窗口计数：真值点 {total}，可比较 {paired}，缺少预测 {missing}。')
        lines.append(f'  可比较点平均二维距离：{_display(mean_distance,"米")}。逐时间戳的距离与缺失标记见本文件完整记录。')
    else:
        for track in result['per_track']:
            lines.append(f"  轨迹{track['truth_id']} 窗口{track.get('window_start','—')}：平均距离{_display(track['mean_distance_m'],'米')}，≤100米 {track['within_100m']}点，100—300米 {track['between_100_and_300m']}点，>300米 {track['over_300m']}点，缺失 {track['missing']}点。")
            for point in track['points']:
                lines.append(f"    真值时间戳{point['timestamp']}：距离误差{_display(point['distance_m'],'米')}，点分{point['point_score']:.4f}。")
    return lines


def _display(value,unit):
    return '缺失/未定义' if value is None else f'{value:.6f} {unit}'
