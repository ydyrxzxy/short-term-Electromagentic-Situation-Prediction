"""目标核验；仅检查声明与数据结构，不认证数据的真实性。"""
from whitepaper import REQUIREMENTS, RULE_ISSUES
TARGETS = {'trajectory':'规定未来区间内辐射源的带时间戳位置轨迹',
           'field':'区域10m×10m网格的电场强度E，第1至5分钟',
           'occupancy':'每个辐射源未来完整5分钟的频谱占用度'}
LABEL_NAMES = {'rtk_xy':'RTK二维5秒时间桶中位数',
 'receiver_level_change_db':'固定接收测点的电平变化量（dB）',
 'receiver_power_proxy':'SHR接收电平代理值（不是电场强度E）',
 'frequency_bin_observed_proxy':'有观测片段的频格占用比例（不是逐源占用度）',
 'calibrated_field':'已声明标定的电场强度', 'source_occupancy':'已声明关联到辐射源的时间占用度',
 'source_trajectory':'已声明对应辐射源的瞬时位置'}


def assess_sequences(sequences,task):
    seq=[s for s in sequences if s['task']==task]
    kinds=sorted({s['label_kind'] for s in seq});issues=[]
    if not seq:issues.append('没有该任务的序列')
    expected={'field':'calibrated_field','occupancy':'source_occupancy','trajectory':'source_trajectory'}[task]
    if set(kinds)!={expected}:issues.append(f'当前标签{kinds}不是目标标签{expected}；禁止改标签名称来替代实际转换')
    for s in seq:
        if s['label_kind']!=expected:continue
        if not s.get('truth_reference'):issues.append('缺标签的原始记录/生成依据')
        if task=='field':
            if s.get('unit')!='dBV/m':issues.append('训练场强须事先从物理电场强度统一为dBV/m，不能使用接收电平')
            if s.get('grid_size_m')!=[10,10] or not s.get('grid_id'):issues.append('缺10m×10m网格位置与编号')
            if not s.get('calibration_reference'):issues.append('缺电场强度标定依据')
        else:
            if not s.get('source_identity_reference'):issues.append('缺设备/信号与辐射源身份的对应依据')
            if task=='occupancy':
                if s.get('unit')!='fraction' or not s.get('occupancy_definition_reference'):issues.append('缺逐源时间占用定义或单位错误')
                if s.get('time_semantics')!='interval_end':issues.append('占用桶须以区间终点标记，避免预测区间提前一桶')
            else:
                if s.get('unit')!='m' or not s.get('coordinate_reference'):issues.append('缺统一米制坐标依据')
                if s.get('time_semantics')!='instant':issues.append('时间桶中位数不可充作瞬时位置真值')
                if not s.get('coordinate_dimension_reference'):issues.append('须注明采用该坐标维度的依据')
    return {'target':TARGETS[task],'actual_labels':kinds,
            'actual_label_descriptions':[LABEL_NAMES.get(k,'未知标签：'+k) for k in kinds],
            'target_contract_valid':not issues,
            'training_target_valid':not issues or (task=='trajectory' and set(kinds)=={'rtk_xy'}),
            'issues':sorted(set(issues)),
            'requirement':REQUIREMENTS[task][0],'rule_issue':RULE_ISSUES[task],
            'system_acceptance':'not_established'}


def checkpoint_target(task,kinds):
    return {'target':TARGETS[task],'actual_label_descriptions':[LABEL_NAMES.get(k,k) for k in kinds],
            'whitepaper_acceptance':'not_established',
            'warning':'按实际标签解释输出；禁止把接收电平、频格比例、时间桶改名为白皮书结果。'}
