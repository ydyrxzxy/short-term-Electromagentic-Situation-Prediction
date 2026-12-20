"""软件调用接口，输入历史序列，返回未来值和时间戳。"""
import argparse
import json
import numpy as np
import torch
from dataset import ForecastDataset
from model import model_from_config
from compliance import checkpoint_target
from runtime import device_for

class Predictor:
    def __init__(self,checkpoint,device='cpu'):
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        self._load(saved,device)

    @classmethod
    def from_saved(cls,saved,device):
        obj=cls.__new__(cls)
        obj._load(saved,device)
        return obj

    def _load(self,saved,device):
        self.device=device_for(device)
        self.config=saved['config'];c=self.config
        self.label_kinds=saved['label_kinds']
        self.target_audit=saved.get('target_audit') or checkpoint_target(c['task'],self.label_kinds)
        self.model=model_from_config(c).to(self.device)
        self.model.load_state_dict(saved['state_dict']);self.model.eval()

    def predict_request(self, request):
        if self.config.get('architecture')=='receiver_occupy':
            from receiver_occupancy import BAND_IDS, history_features, scope_definition
            from receiver_data import BAND
            scope=request['scope']
            if scope == 'receiver_all_records':
                scope_index = 0
            elif scope == 'fm_channel':
                scope_index = 1
            elif scope == 'receiver_band' and request.get('band_id') in BAND_IDS:
                scope_index = 2 + BAND_IDS.index(request['band_id'])
            else:
                raise ValueError('需要全频接收记录、广播通道或已定义的接收宽频段')
            scopes = scope_definition(self.config)
            if scope_index not in self.config.get('trained_scopes', range(len(scopes))):
                raise ValueError('该权重没有此分组的训练参数')
            if not isinstance(request.get('receiver_id'), (str, int)) or not str(request['receiver_id']).strip():
                raise ValueError('请标明上报占用记录的接收机')
            if scope=='fm_channel' and not (BAND[0]<=request['frequency_hz']<=BAND[1] and request['bandwidth_hz']>0):
                raise ValueError('广播通道需要87.5–108 MHz内的频率和正数带宽')
            cutoff=float(request['cutoff_unix_s'])
            if not np.isfinite(cutoff) or not cutoff.is_integer():
                raise ValueError('cutoff_unix_s须是整秒')
            x=history_features(request['occupy_sum_percent_by_second'],request['valid_rows_by_second'])
            with torch.inference_mode():
                estimate=self.model(torch.from_numpy(x)[None].to(self.device),scope_index).item()
            result=dict(receiver_id=request['receiver_id'],scope=scope,prediction_percent=estimate,
                        interval_unix_s=[cutoff,cutoff+300],quantity=self.label_kinds[0])
            if scope=='fm_channel':
                result.update(frequency_hz=request['frequency_hz'],bandwidth_hz=request['bandwidth_hz'])
            if scope=='receiver_band':
                result.update(band_id=request['band_id'], band_label=scopes[scope_index])
            return result
        if 'grids' in request:
            from field_grids import forecast_grids
            return forecast_grids(self, **request)
        return self.predict(**request)

    def predict(self,values,times,mask=None,frequency_hz=0,entity='query',return_details=False):
        if self.config.get('architecture')=='receiver_occupy':
            raise ValueError('接收端occupy使用predict_request，传入前300秒逐秒的有效读数之和和记录数')
        c=self.config;nh=c['history']//c['step'];nf=c['horizon']//c['step']
        x=np.asarray(values,dtype=np.float32);times=np.asarray(times,dtype=np.float64)
        dim=2 if c['task']=='trajectory' else 1
        if x.shape!=(nh,dim) or times.shape!=(nh,):raise ValueError(f'需要历史形状 {(nh,dim)} 和对应时间戳')
        m=np.isfinite(x) if mask is None else np.asarray(mask,dtype=bool)
        if m.shape!=x.shape or not m[-1].all():raise ValueError('mask维度错误或最后一帧缺失')
        if not np.isfinite(times).all() or not np.allclose(np.diff(times),c['step']):raise ValueError('时间间隔与模型配置不符')
        if not np.isfinite(x[m]).all():raise ValueError('有效输入有非有限值')
        if c['task']=='occupancy' and np.any((x[m]<0)|(x[m]>1)):raise ValueError('占用输入须为0至1，不自动截断')
        if c.get('architecture')=='receiver_delta':
            if m.mean()<.5:
                raise ValueError('历史窗口至少需要一半时间桶有实测值')
            if frequency_hz and not 87_500_000<=frequency_hz<=108_000_000:
                raise ValueError('该变化量权重的训练范围为87.5–108 MHz')
            h=np.stack((np.where(m[:,0],x[:,0]-x[-1,0],0),m[:,0]),axis=-1)
            with torch.inference_mode():
                delta=self.model(torch.from_numpy(h.astype(np.float32))[None].to(self.device))[0].cpu().tolist()
            return dict(entity=entity,quantity='receiver_level_change',unit='dB',
                        anchor_time=float(times[-1]),times=(times[-1]+np.arange(1,6)*60).tolist(),
                        prediction=delta,time_semantics='bucket_end',whitepaper_acceptance='not_established')
        future=times[-1]+np.arange(1,nf+1)*c['step']
        seq=dict(task=c['task'],split='inference',session='inference',entity=entity,
            values=np.vstack([np.nan_to_num(x),np.zeros((nf,dim),np.float32)]),
            mask=np.vstack([m,np.zeros((nf,dim),bool)]),times=np.r_[times,future],
            frequency_hz=frequency_hz,label_kind='inference')
        ds=ForecastDataset([],c['task'],'inference',c['history'],c['horizon'],c['step'],c['stride'])
        ds.series=[seq];ds.samples=[(0,nh)];b=ds[0]
        with torch.no_grad():
            result=self.model(b['x'][None].to(self.device),b['anchor'][None].to(self.device),b['velocity'][None].to(self.device))[0].cpu().numpy()
        response={'entity':entity,'times':future.tolist(),'prediction':result.tolist(),
                  'task':c['task'],'training_label_kinds':self.label_kinds,
                  'target_audit':self.target_audit,'whitepaper_acceptance':'not_established'}
        # 旧缓存时间为桶起点；它们不是这些时间戳上的瞬时场强/位置。
        bucket=bool(set(self.label_kinds)&{'rtk_xy','receiver_power_proxy','frequency_bin_observed_proxy'})
        response['time_semantics']='bucket_start' if bucket else 'see_training_metadata'
        if bucket:
            response['prediction_intervals']=[[float(t),float(t+c['step'])] for t in future]
            response['available_after']=float(times[-1]+c['step'])
        if return_details and hasattr(self.model,'algorithm'):
            with torch.no_grad():
                details=self.model.algorithm(b['x'][None].to(self.device),b['anchor'][None].to(self.device),b['velocity'][None].to(self.device),details=True)
            response['details']={k:v[0].cpu().tolist() for k,v in details.items() if k not in ('prediction','correction_velocity')}
        return response

class OverallPredictor:
    """统一软件调用。输入为task到历史参数列表的映射，逐对象保留entity。"""
    def __init__(self,checkpoints,device='cpu'):
        self.predictors={task:Predictor(path,device) for task,path in checkpoints.items()}
        for task,predictor in self.predictors.items():
            if task!=predictor.config['task']:raise ValueError('权重任务与键名不匹配')
    def predict(self,histories):
        output={}
        for task,items in histories.items():
            if task not in self.predictors:raise ValueError(f'没有加载{task}权重')
            output[task]=[self.predictors[task].predict_request(item) for item in items]
        return output

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    p.add_argument('--heatmap',help='保存网格预测的PNG热力图')
    p.add_argument('--submission', help='另存五格场强预测，供score.py --prediction使用')
    p.add_argument('--evaluation-id', help='实测文件使用的轮次及预测窗口标识')
    p.add_argument('--history-calibration-reference', help='输入的历史场强标定来源')
    a=p.parse_args()
    with open(a.input,encoding='utf-8') as f:data=json.load(f)
    predictor=Predictor(a.checkpoint)
    if a.heatmap and 'grids' not in data:
        p.error('--heatmap需要各格历史输入')
    if a.submission and not (a.evaluation_id and a.history_calibration_reference):
        p.error('--submission需要--evaluation-id和--history-calibration-reference')
    result=predictor.predict_request(data)
    if a.submission:
        from field_grids import field_submission
        submission=field_submission(result,a.evaluation_id,a.history_calibration_reference)
        with open(a.submission,'w',encoding='utf-8') as f:
            json.dump(submission,f,ensure_ascii=False,indent=2,allow_nan=False)
    if a.heatmap:
        from field_heatmap import draw_maps
        draw_maps(result,a.heatmap)
    with open(a.output,'w',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
if __name__=='__main__':main()
