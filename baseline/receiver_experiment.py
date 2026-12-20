"""固定接收测点的变化量训练与留出轮次评估。"""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import ROOT, ReceiverChangeDataset, read_sequences
from model import model_from_config
from runtime import device_for, print_test_result, seed_all


def make_dataset(series, split, config, grids=None):
    return ReceiverChangeDataset(series,split,config['history'],config['step'],config['stride'],grids)


@torch.inference_mode()
def evaluate(model, ds, device, batch_size):
    model.eval()
    grids = sorted({s['grid_id'] for s in ds.series})
    results = {key:np.zeros((5,3)) for key in grids}
    populations = dict.fromkeys(grids,0)
    for x,y,mask,index in DataLoader(ds,batch_size=batch_size,shuffle=False):
        pred = model(x.to(device)).cpu().numpy()
        if not np.isfinite(pred).all():
            raise ValueError('变化量输出包含非有限值')
        y,mask = y.numpy(),mask.numpy()
        names = np.array([ds.series[i]['grid_id'] for i in index.tolist()])
        for grid in np.unique(names):
            idx = names==grid
            valid = mask[idx]
            populations[grid] += int(idx.sum())
            results[grid][:,0] += valid.sum(axis=0)
            results[grid][:,1] += (np.abs(pred[idx]-y[idx])*valid).sum(axis=0,dtype=np.float64)
            results[grid][:,2] += (np.abs(y[idx])*valid).sum(axis=0,dtype=np.float64)

    def rows(sums, population):
        return [dict(minute=i+1,valid=int(n),eligible=population,coverage=n/population if population else 0.,
                     model_mae_db=a/n if n else None,persistence_mae_db=b/n if n else None,
                     improvement_db=(b-a)/n if n else None) for i,(n,a,b) in enumerate(sums)]
    total = sum(results.values(),np.zeros((5,3)))
    return dict(samples=len(ds),scheduled_windows=ds.scheduled,
                rounds=sorted({s['session'] for s in ds.series}),
                by_minute=rows(total,len(ds)),by_grid={g:rows(results[g],populations[g]) for g in grids})


def test_receiver(saved, source, split, device, *, make_plot=True):
    path = Path(source)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=saved['cache_sha256']:
        raise ValueError('测点缓存与权重训练时的缓存不同，拒绝混用划分')
    seq = read_sequences(path)
    config = saved['config']
    ds = make_dataset(seq,split,config)
    available = sorted({ds.series[index]['grid_id'] for index,_ in ds.samples})
    seed = config.get('seed',42)
    grids = sorted(np.random.default_rng(seed).choice(available,min(5,len(available)),replace=False).tolist())
    if set(grids) != {s['grid_id'] for s in ds.series}:
        ds = make_dataset(seq,split,config,grids)
    if set(saved['training_sessions']) & {s['session'] for s in ds.series}:
        raise ValueError('训练和评估轮次重合')
    model = model_from_config(config).to(device)
    model.load_state_dict(saved['state_dict'])
    metrics = evaluate(model,ds,device,256)
    from field_heatmap import test_snapshot
    from predict import Predictor
    stem = Path(saved.get('run_report') or 'receiver_delta').stem
    picture = ROOT/'测试热力图'/f'{stem}_{split}.png'
    snapshot = test_snapshot(Predictor.from_saved(saved,device),ds,seed,picture) if make_plot else None
    from whitepaper import whitepaper_metrics
    wp = whitepaper_metrics('field')
    wp['reason'] = '当前权重输出既有测点接收电平变化量（dB）。指定网格的绝对电场强度及对应实测基准尚未核验。'
    return dict(status='completed' if any(r['valid'] for r in metrics['by_minute']) else 'no_valid_test_windows',
                metrics=metrics,selected_grids=grids,grid_seed=seed,available_grids=available,heatmap=snapshot,evaluation_scope='receiver_change_db',
                whitepaper_metrics=wp,model_config=config,data=str(path))


def fit(args, report, report_path, save_progress, *, weight_dir=None, make_plot=True):
    from prepare import prepare_data
    path = Path(args.data).resolve() if args.data else ROOT/f"data_field_delta{'' if args.step==5 else '_step'+str(args.step)}.npz"
    if not path.is_file():
        prepare_data(args.data_root,'field_delta',args.step,path)
    config = dict(vars(args),data=str(path),architecture='receiver_delta')
    if config['horizon']!=300:
        raise ValueError('变化量任务固定输出第1至5分钟')
    if min(args.batch_size,args.epochs,args.patience,args.hidden)<1:
        raise ValueError('训练设置必须为正数')
    seq = read_sequences(path)
    tr = make_dataset(seq,'train',config)
    candidates = sorted({tr.series[i]['grid_id'] for i,_ in tr.samples})
    limit = config.get('train_grid_count')
    if limit is not None and limit < 1:
        raise ValueError('训练抽格上限必须大于0')
    n = len(candidates) if limit is None else min(limit,len(candidates))
    selected = sorted(np.random.default_rng(args.seed).choice(candidates,n,replace=False).tolist())
    config['training_grids'] = selected
    if n < len(candidates):
        tr = make_dataset(seq,'train',config,selected)
    report['training_grid_selection'] = dict(candidates=candidates,selected=selected,seed=args.seed,
                                              requested_limit=limit,windows=len(tr))
    va = make_dataset(seq,'val',config)
    if not len(tr) or not len(va):
        raise ValueError('训练或验证缺少可用历史窗口')
    with np.load(path,allow_pickle=False) as f:
        audit = json.loads(str(f['audit']))
    report.update(arguments=config,data_audit=audit,training_target='receiver_change_db',epochs=[])
    torch.set_num_threads(4)
    seed_all(args.seed)
    device = device_for(args.device)
    model = model_from_config(config).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    loader = DataLoader(tr,batch_size=args.batch_size,shuffle=True)
    best,stale = float('inf'),0
    checkpoint = (weight_dir or ROOT/'weights')/f"field_{datetime.now():%Y%m%d_%H%M%S_%f}_receiver_delta.pt"
    checkpoint.parent.mkdir(exist_ok=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    for ep in range(1,args.epochs+1):
        model.train()
        total,count = 0.,0
        for x,y,mask,_ in loader:
            x,y,mask = x.to(device),y.to(device),mask.to(device)
            opt.zero_grad()
            # 五个时距直接监督，未检出或未观测的目标不参与损失。
            error = torch.nn.functional.smooth_l1_loss(model(x)[mask],y[mask])
            if not torch.isfinite(error):
                raise ValueError('非有限训练损失')
            error.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            n = int(mask.sum())
            total += error.item()*n
            count += n
        v = evaluate(model,va,device,256)
        maes = [r['model_mae_db'] for r in v['by_minute']]
        if None in maes:
            raise ValueError('验证轮次未覆盖全部五个时距，无法据此选权重')
        score = float(np.mean(maes))
        report['epochs'].append(dict(epoch=ep,train_huber=total/count,val_five_minute_macro_mae_db=score))
        if score < best:
            best,stale = score,0
            payload=dict(state_dict=model.state_dict(),config=config,best_epoch=ep,cache_sha256=digest,
                         label_kinds=['receiver_level_change_db'],run_report=str(report_path),
                         training_sessions=sorted({s['session'] for s in tr.series}))
            temp=checkpoint.with_suffix('.tmp')
            torch.save(payload,temp)
            os.replace(temp,checkpoint)
            report.update(checkpoint=str(checkpoint),best_epoch=ep)
        else:
            stale += 1
        print(f'第{ep}轮 验证五时距平均MAE={score:.4f} dB',flush=True)
        if save_progress:
            save_progress()
        if ep>=args.min_epochs and stale>=args.patience:
            break
    saved = torch.load(checkpoint,map_location=device,weights_only=False)
    model.load_state_dict(saved['state_dict'])
    report.update(status='completed',training_metrics=evaluate(model,tr,device,256),
                  validation_metrics=evaluate(model,va,device,256))
    # 先确定最佳权重，再首次打开留出集作指标对照。
    result=test_receiver(saved,path,'test',device,make_plot=make_plot)
    result.update(split='test',checkpoint=str(checkpoint),timestamp=datetime.now().isoformat(timespec='seconds'))
    report.setdefault('tests',[]).append(result)
    print_test_result('field',report)
    if result['status']!='completed':
        raise ValueError('留出集没有可对照的实测值')
    return report
