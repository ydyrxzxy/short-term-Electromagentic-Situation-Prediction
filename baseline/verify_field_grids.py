"""用T7缓存核验新格迁移与五格锚点运算，结果追加到同一训练报告。"""
import argparse
import copy
import json
import tempfile
from pathlib import Path
from argparse import Namespace
import numpy as np

from dataset import ROOT,read_sequences,save_sequences,ReceiverChangeDataset
from field_grids import forecast_grids
from predict import Predictor
from receiver_experiment import fit
from runtime import read_run_report,save_run_report


def verify_interface(seq,config,checkpoint):
    ds=ReceiverChangeDataset(seq,'test',config['history'],config['step'],config['stride'])
    sid,t=ds.samples[0]
    s=ds.series[sid]
    h=slice(t-ds.history_steps+1,t+1)
    mask=s['mask'][h,0].tolist()
    levels=s['values'][h,0].astype(float)
    # 五个接口槽使用同一实测历史的不同常数偏移，均为单位/形状测试，不作为五处实测。
    grids=[dict(cell=[i,i],grid_id=f'check{i}',values=(levels+i-120).tolist(),mask=mask) for i in range(5)]
    common=dict(times=s['times'][h].tolist(),frequency_hz=s['frequency_hz'],bandwidth_hz=s['bandwidth_hz'])
    model=Predictor(checkpoint)
    a=forecast_grids(model,**common,unit='dBV/m',grids=grids)
    linear=copy.deepcopy(grids)
    for g in linear:
        g['values']=(10**(np.array(g['values'])/20)).tolist()
    b=forecast_grids(model,**common,unit='V/m',grids=linear)
    shape=np.array(a['prediction']).shape
    assert shape==(5,5) and a['times']==[common['times'][-1]+60*i for i in range(1,6)]
    np.testing.assert_allclose(a['prediction'],b['prediction'],atol=1e-6,rtol=0)
    np.testing.assert_allclose(np.diff(a['prediction'],axis=0),1.,atol=1e-6,rtol=0)
    return dict(shape=list(shape),verified='同一T7历史加常数的五槽测试，V/m与dBV/m结果一致；未增加实测地点')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-report',type=Path,required=True)
    a=p.parse_args()
    report=read_run_report(a.run_report)
    item=report['tasks']['field']
    original=item['arguments']
    cache=ROOT/Path(original['data']).name
    seq=read_sequences(cache)
    with np.load(cache,allow_pickle=False) as f:
        provenance=json.loads(str(f['audit']))
    grids=sorted({s['grid_id'] for s in seq})
    if len(grids)!=2:
        raise ValueError('这项双向交叉检验针对T7的两个实测格')
    interface=verify_interface(seq,original,ROOT/'weights'/Path(item['checkpoint']).name)
    folds=[]
    with tempfile.TemporaryDirectory() as tmp:
        directory=Path(tmp)
        for test_grid in grids:
            fold=[s for s in seq if (s['grid_id']==test_grid)==(s['split']=='test')]
            cache_path=directory/'fold.npz'
            save_sequences(cache_path,fold,provenance)
            cfg=Namespace(**dict(original,data=str(cache_path)))
            sub={}
            fit(cfg,sub,directory/'fold.txt',None,weight_dir=directory,make_plot=False)
            metrics=sub['tests'][0]['metrics']
            folds.append(dict(training_grid=next(g for g in grids if g!=test_grid),test_grid=test_grid,
                              best_epoch=sub['best_epoch'],training_windows=sub['training_metrics']['samples'],
                              validation_windows=sub['validation_metrics']['samples'],test_windows=metrics['samples'],
                              by_minute=metrics['by_minute']))
    item['grid_transfer_check']=dict(interface=interface,folds=folds)
    save_run_report(a.run_report,report)
    print(f'五格接口和双向留一格评估已写入 {a.run_report}')

if __name__=='__main__':
    main()
