"""训练、测试共用评估和结果留存。"""
from datetime import datetime
from pathlib import Path
import json
import random
import platform
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from dataset import ROOT
from metrics import evaluate
from whitepaper import report_lines, whitepaper_metrics
from compliance import LABEL_NAMES

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)

def device_for(name):
    if name=='auto':return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)

def write_report(kind,task,report):
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    path=ROOT/f'{kind}_{task}_{stamp}.txt'
    report.update(pytorch=torch.__version__,python=platform.python_version(),report_path=str(path))
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(str(path));return path

def evaluate_loader(model,dataset,device,batch_size=128):
    if not len(dataset):return {'status':'no_valid_windows','samples':0},None
    predictions=[];targets=[];masks=[];anchors=[];velocities=[];extras={}
    model.eval();start=time.perf_counter()
    with torch.no_grad():
        for b in DataLoader(dataset,batch_size=batch_size,shuffle=False):
            if hasattr(model,'algorithm'):
                result=model.algorithm(b['x'].to(device),b['anchor'].to(device),b['velocity'].to(device),details=True)
                out=result['prediction']
                for key in ('lower','upper','candidates','probability'):
                    if key in result:extras.setdefault(key,[]).append(result[key].cpu().numpy())
            else:
                out=model(b['x'].to(device),b['anchor'].to(device),b['velocity'].to(device))
            predictions.append(out.cpu().numpy());targets.append(b['y'].numpy());masks.append(b['mask'].numpy())
            anchors.append(b['anchor'].numpy());velocities.append(b['velocity'].numpy())
    p,y,m=map(np.concatenate,(predictions,targets,masks));anchor=np.concatenate(anchors);velocity=np.concatenate(velocities)
    kinds=[dataset.series[sid]['label_kind'] for sid,_ in dataset.samples]
    metrics=evaluate(p,y,m,dataset.task,dataset.step,kinds)
    metrics['evaluation_seconds']=time.perf_counter()-start
    persistence=np.broadcast_to(anchor[:,None,:],y.shape)
    metrics['persistence_baseline']=evaluate(persistence,y,m,dataset.task,dataset.step,kinds)
    if dataset.task=='trajectory':
        lead=np.arange(1,y.shape[1]+1)*dataset.step
        cv=anchor[:,None,:]+velocity[:,None,:]*lead[None,:,None]
        metrics['constant_velocity_baseline']=evaluate(cv,y,m,dataset.task,dataset.step,kinds)
    metrics['parameter_count']=sum(parameter.numel() for parameter in model.parameters())
    if 'lower' in extras:
        lower=np.concatenate(extras['lower']);upper=np.concatenate(extras['upper'])
        metrics['interval_10_90_coverage']=float(((y>=lower)&(y<=upper))[m].mean())
        metrics['interval_10_90_mean_width']=float((upper-lower)[m].mean())
    if dataset.task=='occupancy':
        metrics['brier_error']=float(((p-y)**2)[m].mean())
    if 'candidates' in extras:
        candidates=np.concatenate(extras['candidates'])
        distance=np.linalg.norm(candidates-y[:,None],axis=-1)
        point_mask=m.all(-1)
        candidate_ade=(distance*point_mask[:,None]).sum(-1)/np.maximum(point_mask.sum(-1,keepdims=True),1)
        metrics['oracle_min_candidate_ade_m']=float(candidate_ade.min(-1).mean())
        metrics['oracle_note']='使用未来真值挑选候选，仅诊断候选覆盖，不能作为提交成绩'
    metrics['sessions']=sorted({s['session'] for s in dataset.series})
    return metrics,{'prediction':p,'target':y,'mask':m}

REPORT_MARKER = '\n===== 完整运行记录 JSON =====\n'
TASK_NAMES = {'trajectory':'白皮书目标：轨迹预测','field':'白皮书目标：网格电场强度预测','occupancy':'白皮书目标：逐辐射源占用度预测'}

def new_run_report(arguments, kind='train'):
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    prefix='训练测试结果' if kind=='train' else '独立测试结果'
    path=ROOT/f'{prefix}_{stamp}.txt'
    report={'format_version':2,'created_at':datetime.now().isoformat(timespec='seconds'),
            'kind':kind,'arguments':arguments,'pytorch':torch.__version__,
            'python':platform.python_version(),'tasks':{}}
    save_run_report(path,report)
    return path,report

def _test_result_lines(task, test, number):
    """TXT和终端共用同一份测试结果。"""
    lines = []
    label=f"测试第{number}次（{test.get('split','test')}）：{test.get('status','未知')}"
    if test.get('evaluation_scope')=='receiver_occupy':
        lines.append(label+'（接收端实测记录均值）')
        lines.extend(test['receiver_lines'])
    else:
        lines.append(_metric_line(label+'（实验指标）',test.get('metrics',{})))
    if test.get('evaluation_scope')=='receiver_change_db':
        m=test['metrics']
        grids=test['selected_grids']
        lines.append(f'本地10米实测网格：{len(grids)}/5，'+ '、'.join(grids))
        minutes = m['by_minute']
        if len(minutes) == 5 and all(row['valid'] for row in minutes):
            model_mae = sum(row['model_mae_db'] for row in minutes) / 5
            baseline_mae = sum(row['persistence_mae_db'] for row in minutes) / 5
            lines.append(f'第1至5分钟接收电平变化量MAE（等权平均） {model_mae:.4f} dB，'
                         f'维持最后读数基线 {baseline_mae:.4f} dB。')
        lines.append(f"轮次：{', '.join(m['rounds'])}。候选窗{m['scheduled_windows']}，可起报{m['samples']}。")
        lines.append('覆盖率分母为该范围可起报的窗口数，分子为该分钟有实测值的窗口数；未来缺测不填零。')
        if test.get('heatmap'):
            lines.append(f"测试热力图：{test['heatmap']['file']}（同频同起报时刻，T7接收电平dBμV）")
            lines.append(f"选格：实测候选{len(test['available_grids'])}格，种子{test['grid_seed']}，不放回抽样，最多5格。")
        if m['scheduled_windows']:
            lines.append('若以全部候选窗为分母，1–5分钟可比比例依次为：'+'，'.join(f"{r['valid']/m['scheduled_windows']:.2%}" for r in m['by_minute']))
        for group,rows in [('全部测点',m['by_minute']),*m['by_grid'].items()]:
            lines.append(f'{group}｜分钟  有效/可起报  覆盖率  模型变化量MAE(dB)  维持最后读数MAE(dB)  基线减模型(dB)')
            for r in rows:
                vals=['—' if r[k] is None else f'{r[k]:.4f}' for k in ('model_mae_db','persistence_mae_db','improvement_db')]
                lines.append(f"  {r['minute']}   {r['valid']}/{r['eligible']}   {r['coverage']:.2%}   "+'   '.join(vals))
    if task in TASK_NAMES:
        lines.extend(report_lines(task,test))
    if test.get('external_whitepaper_metrics'):
        lines.append('  外部提交独立评估（未验证由本次权重生成，不计作当前模型结果）：')
        lines.extend(report_lines(task,{'whitepaper_metrics':test['external_whitepaper_metrics']}))
    if test.get('error'):lines.append(f"测试错误：{test['error']}")
    return lines


def print_test_result(task, item):
    tests = item["tests"]
    lines = _test_result_lines(task, tests[-1], len(tests))
    print("\n".join([f"【{TASK_NAMES.get(task, task)}】", *lines]), flush=True)


def save_run_report(path,report):
    """同一次运行始终更新同一文件，原子替换避免半写入。"""
    import os
    import tempfile
    path=Path(path)
    lines=['电磁态势预测——本次训练与测试汇总',f"创建时间：{report['created_at']}",
           '运行完成不代表白皮书验收通过。先看实际训练目标，再看逐项白皮书对照。',
           '接收电平误差不是电场强度误差；频格观测比例差不是逐源5分钟占用误差。',
           '区域要求：1km×1km×200m、平面10m×10m、网格场强热力分布及未来变化；当前时序缓存测试不能验收全域空间输出。',
           '数据范围要求：第2页多节点同一时段10分钟IQ、测向/地理/源参数/历史态势；第8—9页1.5MHz—18GHz及原始记录。当前适配未覆盖全部格式。','']
    for task,item in report['tasks'].items():
        lines.append(f"【{TASK_NAMES.get(task,task)}】")
        if item.get('training_target')=='receiver_valid_row_occupy_mean_percent':
            lines.append('接收端模型已训练；白皮书逐源模型缺少已核实的基准窗口。')
        else:
            lines.append(f"训练状态：{item.get('status','未执行')}；最佳轮次：{item.get('best_epoch','—')}")
        if item.get('status')=='awaiting_labels':lines.append('未训练原因：'+item['reason'])
        if item.get('training_target')=='receiver_change_db':
            audit=item['data_audit']
            selection=item.get('training_grid_selection')
            if selection:
                lines.append(f"训练网格：从{len(selection['candidates'])}个有训练窗口的格子不放回抽取"
                             f"{len(selection['selected'])}格（{', '.join(selection['selected'])}），"
                             f"种子{selection['seed']}，合格窗口{selection['windows']}个。")
            lines.append('本次目标：同一接收机、实测位置、频率和报告带宽的接收电平变化量（dB）。')
            lines.append('频段87.5–108 MHz。以5个分钟时距分别对照同一张观测掩码。绝对电场强度未评估。')
            lines.append('数据来自T7源4三个日期包；桶标签为实测电平中位数，时间戳为桶结束时刻。')
            lines.append('轮次划分：'+'，'.join(f'{k}={v}' for k,v in audit['rounds'].items()))
        if item.get('checkpoint'):lines.append(f"权重：{item['checkpoint']}")
        if item.get('error'):lines.append(f"错误：{item['error']}")
        kinds=item.get('target_audit',{}).get('actual_labels') or item.get('training_metrics',{}).get('label_kinds',[])
        if kinds:lines.append('实际训练标签：'+'；'.join(LABEL_NAMES.get(k,k) for k in kinds))
        if item.get('target_audit',{}).get('issues'):lines.append('目标差距：'+'；'.join(item['target_audit']['issues']))
        for label,key in [('训练集','training_metrics'),('验证集','validation_metrics')]:
            if key in item:lines.append(_metric_line(label,item[key]))
        if item.get('grid_transfer_check'):
            check=item['grid_transfer_check']
            lines.append('五格接口验证：'+check['interface']['verified'])
            for fold in check['folds']:
                lines.append(f"训练和验证仅用{fold['training_grid']}；独立测试仅用{fold['test_grid']}，测试窗{fold['test_windows']}。")
                lines.append('  第1至5分钟模型/基线 MAE（dB）：'+'，'.join(f"{r['model_mae_db']:.3f}/{r['persistence_mae_db']:.3f}" for r in fold['by_minute']))
        tests=item.get('tests',[])
        if not tests:
            lines.append('独立测试：尚未执行。训练指标不能充作白皮书测试结果。')
            lines.extend(report_lines(task,{}))
        else:
            lines.extend(_test_result_lines(task, tests[-1], len(tests)))
        lines.append('')
    for evaluation in report.get('external_evaluations',[])[-1:]:
        lines.append('【最新外部提交评估：不归属于任何权重的已验证预测】')
        lines.append(f"输入文件：{evaluation['input']}")
        if evaluation.get('reference'):lines.append(f"实测基准文件：{evaluation['reference']}")
        for task,result in evaluation['tasks'].items():
            lines.append(TASK_NAMES[task]);lines.extend(report_lines(task,{'whitepaper_metrics':result}))
    lines.append('下方完整记录保留每轮loss、每次历史测试、基线、配置与错误详情；旧记录中的暂定评分不是有效白皮书结论。')
    content='\n'.join(lines)+REPORT_MARKER+json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)
    with tempfile.NamedTemporaryFile('w',encoding='utf-8',dir=path.parent,delete=False) as f:
        temporary=Path(f.name)
        f.write(content)
    os.replace(temporary,path)

def _metric_line(label,metrics):
    keys={'samples':'样本数','ade_m':'平均位置误差','fde_m':'终点误差','mae':'MAE',
          'observed_window_mae_percentage_points':'已观测桶比例差（百分点）','target_coverage':'有效覆盖率'}
    values=[]
    for key,title in keys.items():
        value=metrics.get(key)
        if value is not None:values.append(f'{title}={value:.4f}' if isinstance(value,float) else f'{title}={value}')
    return label+'：'+('，'.join(values) or metrics.get('status','无有效指标'))

def read_run_report(path):
    content=Path(path).read_text(encoding='utf-8')
    return json.loads(content.split(REPORT_MARKER,1)[1])
