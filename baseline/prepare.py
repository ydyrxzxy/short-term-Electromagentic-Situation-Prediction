"""原始数据转换，缓存和审计文件位于代码同级。"""
import argparse
import json
from pathlib import Path
from dataset import ROOT,DEFAULT_DATA,load_rtk,load_spectra,save_sequences

def prepare_data(data_root, mode, step, output):
    if not Path(data_root).is_dir():
        raise FileNotFoundError(f'原始数据目录不可用，请连接T7或指定 --data-root：{data_root}')
    seq=[];audit=[]
    if mode in ('trajectory','all'):seq.extend(load_rtk(data_root,step))
    if mode in ('spectra','all'):
        spectral,audit=load_spectra(data_root,step);seq.extend(spectral)
    if mode=='field_delta':
        from receiver_data import rebuild
        seq,audit=rebuild(data_root,step)
    if not seq:
        raise ValueError(f'{data_root} 中没有可用的 {mode} 数据')
    out=Path(output)
    save_sequences(out,seq,audit)
    report={'output':str(out),'sequences':len(seq),'step_seconds':step,'files':audit}
    audit_dir=ROOT/'数据审计'
    audit_dir.mkdir(exist_ok=True)
    (audit_dir/f'{out.stem}_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='files'},ensure_ascii=False),flush=True)
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-root',default=DEFAULT_DATA)
    p.add_argument('--mode',choices=['trajectory','spectra','field_delta','all'],default='all')
    p.add_argument('--step',type=int,default=5)
    p.add_argument('--output',type=str,default=None)
    a=p.parse_args()
    out=ROOT/(a.output or f'data_{a.mode}.npz')
    prepare_data(a.data_root,a.mode,a.step,out)
if __name__=='__main__':main()
