"""默认测试最近一次训练的全部权重，将完整指标追加到同一份TXT。"""
import argparse
import json
from datetime import datetime
from pathlib import Path
import traceback
import torch
from dataset import ROOT,read_sequences,ForecastDataset
from model import model_from_config
from whitepaper import whitepaper_metrics
from compliance import assess_sequences
from runtime import device_for,evaluate_loader,new_run_report,print_test_result,read_run_report,save_run_report

def evaluate_checkpoint(path,data,split,device):
    saved=torch.load(path,map_location=device,weights_only=False)
    c=saved['config'];task=c['task']
    source=data or c.get('data')
    if not source:raise ValueError('权重未记录数据路径，请传 --data')
    source=Path(source).expanduser()
    if not source.is_absolute() and not source.exists():source=ROOT/source
    if c.get('architecture')=='receiver_occupy':
        from receiver_occupancy import test_checkpoint
        return test_checkpoint(saved,source,split)
    if c.get('architecture')=='receiver_delta':
        from receiver_experiment import test_receiver
        return test_receiver(saved,source,split,device)
    seq=read_sequences(source)
    ds=ForecastDataset(seq,task,split,c['history'],c['horizon'],c['step'],c['stride'])
    overlap=set(saved['training_sessions']) & {s['session'] for s in ds.series}
    if overlap:raise ValueError(f'测试轮次和训练轮次重叠: {overlap}')
    model=model_from_config(c).to(device);model.load_state_dict(saved['state_dict'])
    metrics,arrays=evaluate_loader(model,ds,device)
    comparison=whitepaper_metrics(task)
    if task=='trajectory' and arrays is not None:
        from trajectory_evaluation import evaluate_raw_trajectory
        try:
            comparison=evaluate_raw_trajectory(ds,arrays['prediction'],c.get('data_root') or '/Volumes/T7 Shield/随州电磁态势实验数据')
        except (FileNotFoundError,KeyError,ValueError) as error:
            comparison['reason']=str(error)
    return {'status':'completed' if len(ds) else 'no_valid_test_windows','metrics':metrics,'model_config':c,'data':str(source),
            'evaluation_scope':'cached_window_diagnostics','target_audit':assess_sequences(seq,task),
            'whitepaper_metrics':comparison}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',help='仅测试一个指定权重；默认测试最近一次训练的全部权重')
    p.add_argument('--run-report',help='指定需要追加测试结果的训练汇总TXT')
    p.add_argument('--data',help='覆盖权重内记录的数据路径')
    p.add_argument('--whitepaper-input',type=Path,help='独立评估外部提交JSON；不冒充当前权重的预测结果')
    p.add_argument('--split',choices=['test','val'],default='test')
    p.add_argument('--device',default='auto')
    a=p.parse_args();torch.set_num_threads(4)
    if a.checkpoint and a.run_report:p.error('--checkpoint与--run-report请选择一种')
    if a.checkpoint:
        checkpoint=Path(a.checkpoint).expanduser().resolve()
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        task=saved['config']['task'];existing=saved.get('run_report')
        if not existing or not Path(existing).is_file():
            for candidate in sorted(ROOT.glob('训练测试结果_*.txt'),reverse=True):
                recorded=read_run_report(candidate)['tasks'].get(task,{}).get('checkpoint')
                if recorded and Path(recorded).resolve()==checkpoint:
                    existing=str(candidate)
                    break
        if existing and Path(existing).is_file():
            report_path=Path(existing);report=read_run_report(report_path)
            recorded=report['tasks'].get(task,{}).get('checkpoint')
            if not recorded or Path(recorded).resolve()!=checkpoint:
                raise ValueError('权重与汇总文件记录不一致')
        else:
            report_path,report=new_run_report(vars(a).copy(),'test')
            report['tasks'][task]={'status':'外部或历史训练权重','checkpoint':str(checkpoint)}
        targets={task:checkpoint}
    else:
        if a.run_report:
            report_path = Path(a.run_report).expanduser().resolve()
            report = read_run_report(report_path)
        else:
            for report_path in sorted(ROOT.glob('训练测试结果_*.txt'), reverse=True):
                report = read_run_report(report_path)
                if any(item.get('status') == 'completed' and item.get('checkpoint')
                       for item in report['tasks'].values()):
                    break
            else:
                p.error('尚无完成训练的权重，可用 --checkpoint 指定已有权重')
        targets={task:Path(item['checkpoint']) for task,item in report['tasks'].items() if item.get('status')=='completed' and item.get('checkpoint')}
        for task,item in report['tasks'].items():
            if task not in targets:
                reason = item.get('reason') or item.get('error') or '没有可测试的权重'
                print(f'{task} 未测试：{reason}',flush=True)
        if not targets:p.error('该次训练没有成功完成的任务权重')
    whitepaper_inputs={}
    if a.whitepaper_input:
        with a.whitepaper_input.open(encoding='utf-8') as handle:
            whitepaper_inputs=json.load(handle)
        if not isinstance(whitepaper_inputs,dict) or set(whitepaper_inputs)-set(targets):
            p.error('--whitepaper-input 必须为当前待评估任务的JSON对象')
    failures=[]
    for task,checkpoint in targets.items():
        result={'timestamp':datetime.now().isoformat(timespec='seconds'),'checkpoint':str(checkpoint),'split':a.split,'status':'started'}
        report['tasks'][task].setdefault('tests',[]).append(result)
        save_run_report(report_path,report)
        try:
            result.update(evaluate_checkpoint(checkpoint,a.data,a.split,device_for(a.device)))
            if result['status']!='completed':failures.append(task)
        except Exception as error:
            result.update(status='failed',error=str(error),traceback=traceback.format_exc());failures.append(task)
        try:
            result.setdefault('whitepaper_metrics',whitepaper_metrics(task))
            if task in whitepaper_inputs:
                result['external_whitepaper_metrics']=whitepaper_metrics(task,whitepaper_inputs[task])
                result['whitepaper_input']=str(a.whitepaper_input.resolve())
        except (ValueError,TypeError,KeyError) as error:
            result['external_whitepaper_metrics']=whitepaper_metrics(task)
            result['external_whitepaper_metrics'].update(status='invalid_input',reason=str(error))
            if task not in failures:failures.append(task)
        finally:
            save_run_report(report_path,report)
            print_test_result(task,report['tasks'][task])
    print(f'训练与测试结果：{report_path}',flush=True)
    if failures:raise SystemExit(f'以下任务测试未完成：{", ".join(failures)}')
if __name__=='__main__':main()
