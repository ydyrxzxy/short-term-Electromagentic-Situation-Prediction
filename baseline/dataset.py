"""实测数据适配和严格按实验轮次划分的预测数据集。"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
from collections import defaultdict
import csv
import hashlib
import json
import struct
import os
import tempfile
import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = '/Volumes/T7 Shield/随州电磁态势实验数据'
TZ = timezone(timedelta(hours=8))
# 以实验轮次为单位划分，所有设备、信道共用划分。包括背景和撤收阶段。
SESSIONS = [
 ('0827_pm','2026-08-27 16:50','2026-08-27 17:35','train'),
 ('0827_evening','2026-08-27 18:35','2026-08-27 19:40','train'),
 ('0828_am1','2026-08-28 08:45','2026-08-28 09:20','train'),
 ('0828_am2','2026-08-28 10:05','2026-08-28 10:50','val'),
 ('0828_pm1','2026-08-28 14:35','2026-08-28 15:10','test'),
 ('0828_pm2','2026-08-28 15:55','2026-08-28 16:30','train'),
 ('0828_pm3','2026-08-28 16:45','2026-08-28 17:20','val'),
 ('0829_am1','2026-08-29 08:20','2026-08-29 08:55','test'),
 ('0829_am2','2026-08-29 09:05','2026-08-29 09:40','test'),
 ('0829_am3','2026-08-29 09:45','2026-08-29 10:20','test')]

def epoch(s):
    return datetime.fromisoformat(s).replace(tzinfo=TZ).timestamp()

def load_rtk(root, step=5, devices=('33','42','43','52','54')):
    paths = list((Path(root)/'数据源3/0829上午').rglob('*.csv'))
    if not paths:
        paths = list((Path(root)/'数据源3').glob('*.csv'))
    if not paths:
        raise ValueError('未找到 RTK CSV')
    records = defaultdict(lambda: defaultdict(set))
    with paths[0].open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            if r['device_code'] not in devices:
                continue
            t = datetime.strptime(r['report_time'], '%d/%m/%Y %H:%M:%S').replace(tzinfo=TZ).timestamp()
            lon, lat = float(r['longitude']), float(r['latitude'])
            if 113.45 < lon < 113.57 and 31.79 < lat < 31.91:
                records[r['device_code']][t].add((lon,lat))
    sequences = []
    origin = np.array([113.507,31.849])
    scale = np.array([111320*np.cos(np.deg2rad(origin[1])),111320])
    for name,start,end,split in SESSIONS:
        begin, finish = epoch(start),epoch(end)
        times = np.arange(begin,finish,step)
        for device, rows in records.items():
            bins = defaultdict(list)
            for t, coords in rows.items():
                if begin <= t < finish and len(coords)==1:
                    bins[int((t-begin)//step)].append(next(iter(coords)))
            values = np.zeros((len(times),2),np.float32)
            mask = np.zeros_like(values,dtype=bool)
            for i, coords in bins.items():
                values[i] = (np.median(coords,axis=0)-origin)*scale
                mask[i] = True
            if mask.any():
                sequences.append(dict(task='trajectory',session=name,split=split,entity=device,
                    times=times,values=values,mask=mask,unit='m',label_kind='rtk_xy',
                    origin=origin.tolist(),coordinate_scale=scale.tolist(),frequency_hz=0.0,
                    time_semantics='bucket_start',bucket_seconds=step,aggregation='median',
                    truth_reference=str(paths[0]),target_scope='experimental'))
    return sequences

def shr_header(path):
    with path.open('rb') as f:
        raw=f.read(472)
    if len(raw)<472:
        raise ValueError('文件头不完整')
    magic,unused,offset,unused2,n,k,start,delta=struct.unpack_from('<6I2d',raw)
    if magic!=174608 or offset!=472 or n<1 or k<1:
        raise ValueError('不支持或损坏的 SHR 文件头')
    stride=48+4*k
    if path.stat().st_size != offset+n*stride:
        raise ValueError('SHR 长度与帧数不一致')
    dtype=np.dtype({'names':['time','power'],'formats':['<i8',('<f4',(k,))],
                    'offsets':[0,48],'itemsize':stride})
    return np.memmap(path,mode='r',offset=offset,dtype=dtype,shape=(n,)),start,delta,k

def load_spectra(root,step=5,channel_hz=1e6):
    """SHR 代理任务。1 MHz 统一实验频格，非正式逐源/分频段信道标签。
    每个文件每秒最多取一帧，降低 IO；覆盖率仅代表抽样观测覆盖。
    以同一帧全带频点的20%分位估计噪声，属于可复现的启发式代理标签。
    """
    bins=defaultdict(list)
    seen=set(); audit=[]
    for p in sorted((Path(root)/'数据源1').rglob('*.shr')):
        try:
            frames,start,delta,k=shr_header(p)
            # 已核实完全重复的录波用结构指纹排除，保留审计路径。
            fingerprint=(p.name,p.stat().st_size,int(frames['time'][0]),int(frames['time'][-1]),start,delta)
            if fingerprint in seen:
                audit.append({'file':str(p),'status':'duplicate'});continue
            seen.add(fingerprint)
            secs=frames['time']//1000
            indices=np.flatnonzero(np.r_[True,np.diff(secs)!=0])
            freq=start+np.arange(k)*delta
            channel=(freq//channel_hz).astype(np.int64)
            unique,first,counts=np.unique(channel,return_index=True,return_counts=True)
            targets=np.array([60,100,435.7,456,500,576,600,678,700,782,800,841,850,890,910,1000,1500,1550,1600,1800,1860,2400,2420,2428,2465,2480,2500,3000,3300,3400,3440,3460,3900,4500,5730,5770])*1e6
            selected_channels=np.min(abs((unique[:,None]+.5)*channel_hz-targets[None,:]),axis=1)<=3e6
            selected=0
            for j in indices:
                # SHR 时间为 Unix 毫秒，直接与带时区实验时间比较。
                t=float(frames['time'][j])/1000
                matches=[s for s in SESSIONS if epoch(s[1])<=t<epoch(s[2])]
                if not matches:continue
                s=matches[0]; slot=int((t-epoch(s[1]))//step)
                power=np.asarray(frames['power'][j])
                if not np.isfinite(power).all():continue
                noise=float(np.quantile(power,0.2)); occupied=power>noise+3
                # 频格内平均线性功率转换回对数，保留设备原始量纲。
                lin=np.power(10.0,np.clip(power,-200,100)/10)
                levels=10*np.log10(np.maximum(np.add.reduceat(lin,first)/counts,1e-20))
                occupancy=np.add.reduceat(occupied.astype(float),first)/counts
                for ch,lev,occ in zip(unique[selected_channels],levels[selected_channels],occupancy[selected_channels]):
                    bins[(s[0],int(ch),slot)].append((float(lev),float(occ)))
                selected+=1
            audit.append({'file':str(p),'status':'ok','frames_sampled':selected,
                          'frequency_start_hz':start,'frequency_step_hz':delta})
        except (ValueError,OSError,struct.error) as e:
            audit.append({'file':str(p),'status':'excluded','reason':str(e)})
    grouped=defaultdict(dict)
    for (session,ch,slot),v in bins.items():
        grouped[(session,ch)][slot]=np.mean(v,axis=0)
    sequences=[]
    for (name,ch),rows in grouped.items():
        _,start,end,split=next(s for s in SESSIONS if s[0]==name)
        times=np.arange(epoch(start),epoch(end),step)
        for col,task,unit,kind in [(0,'field','device_log_power','receiver_power_proxy'),
                                   (1,'occupancy','fraction','frequency_bin_observed_proxy')]:
            values=np.zeros((len(times),1),np.float32);mask=np.zeros_like(values,dtype=bool)
            for slot,v in rows.items():values[slot,0]=v[col];mask[slot,0]=True
            sequences.append(dict(task=task,session=name,split=split,entity=f'ch{ch}',times=times,
                values=values,mask=mask,unit=unit,label_kind=kind,frequency_hz=(ch+0.5)*channel_hz,
                time_semantics='bucket_start',bucket_seconds=step,target_scope='experimental'))
    return sequences,audit

def save_sequences(path,sequences,audit=None):
    arrays={};meta=[]
    for i,s in enumerate(sequences):
        meta.append({k:v for k,v in s.items() if k not in ('times','values','mask')})
        for k in ('times','values','mask'):arrays[f'{i}_{k}']=s[k]
    arrays['metadata']=np.array(json.dumps(meta,ensure_ascii=False))
    arrays['audit']=np.array(json.dumps(audit or [],ensure_ascii=False))
    path=Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix=".npz",delete=False) as f:
        temporary=Path(f.name)
        try:
            np.savez_compressed(f,**arrays)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary,path)

def read_sequences(path):
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z['metadata']))
        for i,s in enumerate(meta):
            for k in ('times','values','mask'):s[k]=z[f'{i}_{k}'].copy()
    session_splits=defaultdict(set)
    for s in meta:session_splits[s['session']].add(s['split'])
    if any(len(v)>1 for v in session_splits.values()):raise ValueError('同一实验轮次出现在不同split')
    for s in meta:
        v,m,t=s['values'],s['mask'],s['times']
        if v.ndim!=2 or v.shape!=m.shape or t.ndim!=1 or len(t)!=len(v) or np.any(t[1:] <= t[:-1]) or not np.isfinite(t).all():
            raise ValueError('序列维度或时间戳不合法')
        if m.dtype!=np.bool_:raise ValueError('有效掩码须为布尔值，不能把数值数组当有效掩码')
        if not np.isfinite(v[m.astype(bool)]).all():raise ValueError('有效位置存在非有限值')
        if s['task']=='occupancy' and np.any((v[m]<0)|(v[m]>1)):raise ValueError('占用标签须在0至1，不允许训练时静默截断')
        s['values']=np.where(m,v,0).astype(np.float32)
    return meta

class ForecastDataset(Dataset):
    def __init__(self,sequences,task,split,history=60,horizon=300,step=5,stride=30):
        if step<=0 or history<2*step or horizon<step or stride<step:
            raise ValueError('step须为正，history至少2步，horizon和stride至少1步')
        if history%step or horizon%step or stride%step:raise ValueError('时间参数须为 step 的整数倍')
        self.history,self.horizon,self.step=history,horizon,step
        self.nh,self.nf=history//step,horizon//step
        self.task=task;self.samples=[];self.series=[]
        for seq in sequences:
            if seq['task']!=task or seq['split']!=split:continue
            dim=2 if task=='trajectory' else 1
            if seq['values'].shape[1]!=dim:raise ValueError(f'当前{task}网络需要{dim}维；禁止静默丢弃高度或其他坐标')
            if len(seq['times'])>1 and not np.allclose(np.diff(seq['times']),step):
                raise ValueError('序列采样间隔与 --step 不符')
            idx=len(self.series);self.series.append(seq)
            for stop in range(self.nh,len(seq['values'])-self.nf+1,stride//step):
                past=seq['mask'][stop-self.nh:stop].all(axis=1)
                future=seq['mask'][stop:stop+self.nf].all(axis=1)
                # 轨迹完整窗口，频谱允许缺测，但必须存在有效未来监督。
                valid=(past.all() and future.all()) if task=='trajectory' else (past.mean()>=0.5 and past[-1] and future.sum()>=3)
                if task=='occupancy' and seq['label_kind']=='source_occupancy':valid=valid and future.all()
                if valid:self.samples.append((idx,stop))
    def __len__(self):return len(self.samples)
    def __getitem__(self,index):
        sid,stop=self.samples[index];s=self.series[sid]
        x=s['values'][stop-self.nh:stop].copy();m=s['mask'][stop-self.nh:stop].copy()
        anchor=x[-1].copy();scale=100.0 if self.task=='trajectory' else (20.0 if self.task=='field' else 1.0)
        # 输入仅用历史填充，未来缺测始终由 mask 排除。
        # 前导缺测使用已知历史末点作为输入填充值，mask仍为false；并非实测标签。
        last=anchor.copy()
        for i in range(len(x)):
            if m[i].all():last=x[i].copy()
            else:x[i]=last
        velocity=(x[-1]-x[max(0,len(x)-4)])/(min(3,len(x)-1)*self.step)
        normalized=(x-anchor)/scale
        delta=np.vstack([np.zeros_like(x[0]),np.diff(x,axis=0)])/scale
        age=np.zeros((len(x),1),np.float32)
        for i in range(1,len(x)):age[i,0]=0 if m[i].all() else age[i-1,0]+self.step/self.history
        freq=np.full((len(x),1),s.get('frequency_hz',0)/6e9,np.float32)
        features=np.concatenate([normalized,delta,m.astype(np.float32),age,freq],axis=1)
        return {'x':torch.tensor(features),'y':torch.tensor(s['values'][stop:stop+self.nf]),
                'mask':torch.tensor(s['mask'][stop:stop+self.nf]),'anchor':torch.tensor(anchor),
                'velocity':torch.tensor(velocity),'index':index}


class ReceiverChangeDataset(Dataset):
    """历史独立生成窗口。测试分母包括符合起报条件但未来全部缺测的窗口。"""
    def __init__(self, sequences, split, history=60, step=5, stride=30, grids=None):
        if min(step,stride,history)<=0 or 60%step or history%step or stride%step:
            raise ValueError('分钟、历史长度与步长必须对齐')
        self.series = [s for s in sequences if s['split']==split and
                       (grids is None or s['grid_id'] in grids)]
        self.samples = []
        self.history_steps = history//step
        self.offsets = np.arange(1,6)*60//step
        self.scheduled = 0
        for i,s in enumerate(self.series):
            if (s['label_kind']!='receiver_level_dbuv' or s['unit']!='dBμV' or
                    s['time_semantics']!='bucket_end' or s['bucket_seconds']!=step or
                    not np.all(np.diff(s['times'])==step)):
                raise ValueError('需要用prepare.py --mode field_delta生成测点电平缓存')
            valid = s['mask'][:,0]
            for t in range(self.history_steps-1,len(valid)-self.offsets[-1],stride//step):
                self.scheduled += 1
                past = valid[t-self.history_steps+1:t+1]
                if past[-1] and past.mean() >= .5:
                    if split!='train' or valid[t+self.offsets].any():
                        self.samples.append((i,t))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self,index):
        i,t = self.samples[index]
        s = self.series[i]
        history = slice(t-self.history_steps+1,t+1)
        level = s['values'][:,0]
        mask = s['mask'][:,0]
        # 无观测时变化输入填0，同时明确给出掩码。
        x = np.stack((np.where(mask[history],level[history]-level[t],0),mask[history]),axis=-1)
        future = t+self.offsets
        return (torch.from_numpy(x.astype(np.float32)),torch.from_numpy(level[future]-level[t]),
                torch.from_numpy(mask[future]),i)
