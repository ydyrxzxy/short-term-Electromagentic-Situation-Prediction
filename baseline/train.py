"""按轮次隔离训练/验证，权重和每次运行指标持久化。"""
import argparse
from pathlib import Path
import os
import traceback
import torch
from torch.utils.data import DataLoader
from dataset import ROOT,DEFAULT_DATA,ForecastDataset,read_sequences
from prepare import prepare_data
from model import model_from_config
from compliance import assess_sequences
from runtime import seed_all,device_for,evaluate_loader,new_run_report,save_run_report

class UnavailableTrainingTarget(ValueError):
    """缓存已读取，但监督标签不能用于指定目标。"""


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--task',choices=['all','trajectory','field','occupancy'],default='all',
                   help='默认依次训练全部三个任务')
    p.add_argument('--data',default=None,help='可选数据缓存路径，默认自动选择代码同级缓存')
    p.add_argument('--data-root',default=DEFAULT_DATA,help='缓存缺失时读取的原始数据目录')
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--hidden',type=int,default=128)
    p.add_argument('--architecture',choices=['v2','legacy','receiver_delta'],default='v2')
    p.add_argument('--train-grid-count',type=int,help='固定测点场强分支的训练抽格上限；默认使用所有合格格子')
    p.add_argument('--min-epochs',type=int,default=15)
    p.add_argument('--history',type=int,default=None,help='历史秒数；T7接收端occupy默认300，其余任务默认60')
    p.add_argument('--horizon',type=int,default=300)
    p.add_argument('--step',type=int,default=5)
    p.add_argument('--stride',type=int,default=30)
    p.add_argument('--lr',type=float,default=0.0003)
    p.add_argument('--patience',type=int,default=12)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='auto')
    p.add_argument('--experimental',action='store_true',help='明确复现旧代理任务；不构成白皮书任务训练')
    a=p.parse_args()
    tasks=('trajectory','field','occupancy') if a.task=='all' else (a.task,)
    failures=[]
    unavailable=[]
    report_path,run_report=new_run_report(vars(a).copy())
    print(f'本次全部训练与测试统一记录：{report_path}',flush=True)
    for task in tasks:
        options=argparse.Namespace(**vars(a))
        options.task=task
        if options.history is None:
            raw_occupy = task=='occupancy' and options.data is None and not options.experimental and options.architecture=='v2'
            options.history = 300 if raw_occupy else 60
        print(f'\n开始训练 {task}',flush=True)
        task_report={'arguments':vars(options).copy(),'status':'started'}
        run_report['tasks'][task]=task_report
        try:
            train_task(options,task_report,report_path,lambda:save_run_report(report_path,run_report))
        except UnavailableTrainingTarget as error:
            unavailable.append(task)
            print(f'{task} 等待目标标签：{error}',flush=True)
        except Exception as error:
            failures.append(task)
            print(f'{task} 训练失败：{error}，详细原因已保存到TXT。',flush=True)
        finally:
            save_run_report(report_path,run_report)
    print(f'汇总结果：{report_path}',flush=True)
    if unavailable:
        print('因标签不足未训练：'+', '.join(unavailable),flush=True)
    if failures or unavailable:
        raise SystemExit(1 if failures else 2)

def train_task(a,report=None,report_path=None,save_progress=None):
    if report is None:report={'arguments':vars(a).copy(),'status':'started'}
    try:
        if a.epochs<1:raise ValueError('epochs必须大于0')
        if a.step<=0 or a.history<2*a.step or a.horizon<a.step or a.stride<a.step:
            raise ValueError('step须为正，history至少2步，horizon和stride至少1步')
        if any(value%a.step for value in (a.history,a.horizon,a.stride)):
            raise ValueError('history、horizon和stride必须是step的整数倍')
        if getattr(a,'architecture',None)=='receiver_delta' and a.task!='field':
            raise ValueError('receiver_delta仅适用于field')
        if (a.task=='occupancy' and a.data is None and not getattr(a,'experimental',False)
                and getattr(a,'architecture','v2')=='v2'):
            if a.history!=300 or a.horizon!=300:
                raise ValueError('T7接收端占用度回放需要前300秒和后300秒')
            from receiver_occupancy import fit
            return fit(a,report,report_path,save_progress)
        if a.task=='field' and (getattr(a,'architecture',None)=='receiver_delta' or
                (a.data is None and not getattr(a,'experimental',False) and a.architecture=='v2')):
            from receiver_experiment import fit
            return fit(a,report,report_path,save_progress)
        if a.data is None:
            mode='trajectory' if a.task=='trajectory' else 'spectra'
            suffix='' if a.step==5 else f'_step{a.step}'
            cache=ROOT/f'data_{mode}{suffix}.npz'
            if not cache.is_file():
                print(f'生成数据缓存：{cache}',flush=True)
                prepare_data(a.data_root,mode,a.step,cache)
            a.data=str(cache)
        else:
            a.data=str(Path(a.data).expanduser().resolve())
        report['arguments']=vars(a).copy()
        print(f'使用数据：{a.data}',flush=True)
        torch.set_num_threads(4);seed_all(a.seed);device=device_for(a.device)
        seq=read_sequences(a.data)
        contract=assess_sequences(seq,a.task)
        report['target_audit']=contract
        if not contract['training_target_valid'] and not getattr(a,'experimental',False):
            raise UnavailableTrainingTarget('白皮书目标核验未通过：'+'；'.join(contract['issues'])+
                '。已停止训练，未改用其他目标。旧代理实验仅能显式指定 --experimental 复现。')
        if getattr(a,'experimental',False):print('【实验复现】实际目标：'+'；'.join(contract['actual_label_descriptions']),flush=True)
        if not getattr(a,'experimental',False) and a.task in ('field','occupancy') and a.horizon!=300:
            raise ValueError('场强第1至5分钟、占用完整5分钟要求不能通过缩短预测时长替代')
        ds={split:ForecastDataset(seq,a.task,split,a.history,a.horizon,a.step,a.stride) for split in ('train','val')}
        report['windows']={k:len(v) for k,v in ds.items()}
        if not len(ds['train']) or not len(ds['val']):
            raise ValueError('训练或验证没有有效窗口。请检查数据审计；不能为了凑窗口擅自缩短白皮书要求的预测时长。')
        model=model_from_config(vars(a)).to(device)
        report['parameter_count']=sum(p.numel() for p in model.parameters())
        optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,patience=4,factor=.5,min_lr=1e-6)
        loader=DataLoader(ds['train'],batch_size=a.batch_size,shuffle=True)
        best=float('inf');stale=0;history=[]
        report['epochs']=history
        from datetime import datetime
        checkpoint=ROOT/'weights'/f'{a.task}_{datetime.now():%Y%m%d_%H%M%S_%f}_{a.architecture}.pt'
        checkpoint.parent.mkdir(exist_ok=True)
        for ep in range(1,a.epochs+1):
            model.train();total=0;count=0
            for b in loader:
                b={k:v.to(device) if torch.is_tensor(v) else v for k,v in b.items()}
                if a.architecture=='v2':
                    loss=model.training_loss(b)
                else:
                    out=model(b['x'],b['anchor'],b['velocity'])
                    scale=100 if a.task=='trajectory' else (20 if a.task=='field' else 1)
                    loss=torch.nn.functional.smooth_l1_loss(out/scale,b['y']/scale,reduction='none')[b['mask']].mean()
                if not torch.isfinite(loss):raise ValueError('训练loss非有限值')
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
                total+=loss.item()*len(b['x']);count+=len(b['x'])
            metrics,_=evaluate_loader(model,ds['val'],device,a.batch_size)
            score=metrics['ade_m'] if a.task=='trajectory' else metrics['mae']
            if a.task=='occupancy':score=metrics['observed_window_mae_percentage_points']
            scheduler.step(score)
            row={'epoch':ep,'train_loss':total/count,'learning_rate':optimizer.param_groups[0]['lr'],'validation_selection_metric':score}
            history.append(row);print(row,flush=True)
            if score<best:
                best=score;stale=0
                payload={'state_dict':model.state_dict(),'config':vars(a),'best_epoch':ep,
                    'target_audit':contract,
                    'label_kinds':sorted({s['label_kind'] for s in ds['train'].series}),
                    'run_report':str(report_path) if report_path else None,
                    'training_sessions':sorted({s['session'] for s in ds['train'].series})}
                temp=checkpoint.with_suffix('.tmp');torch.save(payload,temp);os.replace(temp,checkpoint)
                report.update(checkpoint=str(checkpoint),best_epoch=ep)
            else:stale+=1
            if save_progress:save_progress()
            if stale>=a.patience and ep>=a.min_epochs:
                print(f'早停：验证指标{stale}轮未改善，最佳值{best:.6f}',flush=True)
                break
        saved=torch.load(checkpoint,map_location=device,weights_only=False)
        model.load_state_dict(saved['state_dict'])
        report.update(status='completed',checkpoint=str(checkpoint),best_epoch=saved['best_epoch'],epochs=history,
            training_metrics=evaluate_loader(model,ds['train'],device)[0],
            validation_metrics=evaluate_loader(model,ds['val'],device)[0])
    except UnavailableTrainingTarget as e:
        report.update(status='awaiting_labels',reason=str(e))
        raise
    except Exception as e:
        report.update(status='failed',error=str(e),traceback=traceback.format_exc())
        raise
    finally:
        if save_progress:save_progress()
    return report
if __name__=='__main__':main()
