"""给定各格历史量值，按固定链路假设回加其自己的历史锚点。"""
import numpy as np


def forecast_grids(predictor, *, times, frequency_hz, bandwidth_hz, unit, grids):
    config = predictor.config
    if config.get('architecture') != 'receiver_delta':
        raise ValueError('五格接口需要receiver_delta权重')
    if not (87_500_000 <= frequency_hz <= 108_000_000 and
            np.isfinite(bandwidth_hz) and bandwidth_hz > 0):
        raise ValueError('当前权重只在87.5–108 MHz验证；须指定共同频率与正带宽')
    unit = unit.replace('µ','μ')
    if unit not in ('V/m','dBV/m','dBμV/m','dBμV'):
        raise ValueError('请明确区分电场强度单位与接收电平dBμV')
    ts = np.asarray(times,dtype=np.float64)
    count = config['history']//config['step']
    if ts.ndim!=1 or len(ts)<count or not np.isfinite(ts).all() or not np.allclose(
            np.diff(ts),config['step'],rtol=0,atol=1e-6):
        raise ValueError(f'需至少{count}个等间距的桶末时间戳，间隔{config["step"]}秒')
    if not isinstance(grids,list) or not 1<=len(grids)<=5:
        raise ValueError('每个预报时刻接受1至5个历史测点，比赛提交需5个')
    ids, cells, predictions, changes, anchors = [], [], [], [], []
    for grid in grids:
        name, cell = grid['grid_id'], grid['cell']
        if not isinstance(name,str) or not name.strip() or name in ids:
            raise ValueError('网格编号须为非空且唯一的字符串')
        if (not isinstance(cell,(tuple,list)) or len(cell)!=2 or
                any(type(v) is not int or not 0<=v<100 for v in cell) or list(cell) in cells):
            raise ValueError('网格位置须为唯一的[x,y]，每轴0至99的整数')
        values=np.asarray(grid['values'],dtype=np.float64)
        mask=np.asarray(grid.get('mask',np.isfinite(values)))
        if values.shape!=ts.shape or mask.shape!=ts.shape or mask.dtype!=np.bool_:
            raise ValueError(f'{name}的values和布尔mask须与times等长')
        if np.isinf(values).any():
            raise ValueError('历史数据不可含无穷大')
        valid=values[mask]
        if not np.isfinite(valid).all() or (unit=='V/m' and (valid<=0).any()):
            raise ValueError(f'{name}存在无效读数，线性场强需为正值')
        log_values=np.zeros_like(values)
        if unit=='V/m':
            log_values[mask]=20*np.log10(valid)
        else:
            log_values[mask]=valid-(120. if unit=='dBμV/m' else 0.)
        anchor=float(log_values[-1])
        # 先在双精度中作差。历史整体平移不改变训练时使用的特征。
        rel=(log_values[-count:]-anchor)[:,None]
        res=predictor.predict(rel,ts[-count:],mask[-count:,None],frequency_hz=frequency_hz,entity=name)
        change=np.asarray(res['prediction'])
        ids.append(name); cells.append(list(cell)); anchors.append(anchor)
        changes.append(change.tolist()); predictions.append((anchor+change).tolist())
    is_field=unit!='dBμV'
    result = dict(quantity='electric_field_strength' if is_field else 'receiver_level',
                input_unit=unit,unit='dBV/m' if is_field else 'dBμV',grid_size_m=[10,10],
                grid_ids=ids,cells=cells,minutes=[1,2,3,4,5],frequency_hz=frequency_hz,
                bandwidth_hz=bandwidth_hz,anchor_time=float(ts[-1]),times=res['times'],
                anchor=anchors,change_db=changes,prediction=predictions,
                assumption='同一网格与频带内，接收电平到场强的dB修正在历史与预测区间恒定',
                grid_count=len(ids),official_accuracy='尚无独立实测评测')
    if is_field:
        with np.errstate(over='ignore',under='ignore'):
            linear=np.power(10.,np.asarray(predictions)/20.)
        if not np.isfinite(linear).all() or (linear<=0).any():
            raise ValueError('预测值超出V/m可表达范围，请核实输入单位及读数')
        result['prediction_v_m']=linear.tolist()
    return result


def field_submission(result, evaluation_id, history_calibration_reference):
    """保存五格场强预测，赛后可与同一轮次的独立实测文件交给score.py。"""
    if result.get('quantity') != 'electric_field_strength' or result.get('grid_count') != 5:
        raise ValueError('五格场强提交需要五个指定格各自的历史场强')
    if not evaluation_id.strip() or not history_calibration_reference.strip():
        raise ValueError('请提供轮次及预测窗口标识，以及历史场强的标定来源')
    keys = ('quantity', 'grid_size_m', 'grid_ids', 'cells', 'minutes', 'times',
            'anchor_time', 'frequency_hz', 'bandwidth_hz')
    submission = {key: result[key] for key in keys}
    linear = result['input_unit'] == 'V/m'
    submission.update(evaluation_id=evaluation_id, label_kind='calibrated_field',
                      history_calibration_reference=history_calibration_reference,
                      unit='V/m' if linear else 'dBV/m',
                      prediction=result['prediction_v_m'] if linear else result['prediction'])
    return {'field': submission}
