"""三项独立算法的统一入口，并提供显式物理条件下的联动场强计算。"""
import torch
from torch import nn
from model1 import FieldModel
from model2 import OccupancyModel
from model3 import TrajectoryModel

class ForecastModel(nn.Module):
    def __init__(self,task,hidden=128,step=5,horizon=300):
        super().__init__()
        models={'field':FieldModel,'occupancy':OccupancyModel,'trajectory':TrajectoryModel}
        self.task=task
        self.algorithm=models[task](hidden,step,horizon)
    def forward(self,x,anchor,velocity):
        return self.algorithm(x,anchor,velocity)
    def training_loss(self,batch):
        result=self.algorithm(batch['x'],batch['anchor'],batch['velocity'],details=True)
        return self.algorithm.loss(result,batch)

class OverallModel(nn.Module):
    def __init__(self,hidden=128,step=5,horizon=300):
        super().__init__()
        self.configuration={'hidden':hidden,'step':step,'horizon':horizon}
        self.model1=FieldModel(hidden,step,horizon)
        self.model2=OccupancyModel(hidden,step,horizon)
        self.model3=TrajectoryModel(hidden,step,horizon)
    def forward(self,batches):
        result={}
        for task,module in [('field',self.model1),('occupancy',self.model2),('trajectory',self.model3)]:
            if task in batches:
                b=batches[task]
                result[task]=module(b['x'],b['anchor'],b['velocity'],details=True)
        return result
    def load_task_weights(self,paths):
        for task,path in paths.items():
            saved=torch.load(path,map_location='cpu',weights_only=False)
            c=saved['config']
            if c.get('architecture')!='v2' or c['task']!=task:raise ValueError('总体模型要求任务匹配的v2权重')
            if any(c[key]!=value for key,value in self.configuration.items()):
                raise ValueError('总体模型宽度、采样间隔或预测时长与权重不一致')
            module={'field':self.model1,'occupancy':self.model2,'trajectory':self.model3}[task]
            state={k.removeprefix('algorithm.'):v for k,v in saved['state_dict'].items()}
            module.load_state_dict(state)
    def coupled_field(self,query_positions,trajectory_candidates,trajectory_probability,activity,
                      reference_level,exponent,background):
        """同源同频同时间已关联张量，候选[B,R,K,H,3]、概率[B,R,K]。
        概率传播保留多路线能量贡献，二维轨迹须由调用方提供可信高度。
        reference_level/exponent/activity 为[B,H,R]；背景[B,H,Q]。
        此方法无需未来真值，输入均为历史估计或其他分支预测。
        """
        b,r,k,h,d=trajectory_candidates.shape
        if d!=3:raise ValueError('场强传播需要统一三维坐标和可信高度')
        positions=trajectory_candidates.permute(0,3,1,2,4).reshape(b,h,r*k,3)
        probabilities=trajectory_probability[:,None].expand(-1,h,-1,-1)
        active=(activity[:,:,:,None]*probabilities).reshape(b,h,r*k)
        level=reference_level[:,:,:,None].expand(-1,-1,-1,k).reshape(b,h,r*k)
        n=exponent[:,:,:,None].expand(-1,-1,-1,k).reshape(b,h,r*k)
        return self.model1.source_field(query_positions,positions,active,level,n,background)

def model_from_config(config):
    if config.get('architecture')=='receiver_occupy':
        from receiver_occupancy import ReceiverOccupancyModel, scope_definition
        return ReceiverOccupancyModel(len(scope_definition(config)))
    if config.get('architecture')=='receiver_delta':
        from model1 import ReceiverChangeModel
        return ReceiverChangeModel(config['hidden'])
    if config.get('architecture','legacy')=='legacy':
        from legacy_model import ForecastModel as LegacyModel
        return LegacyModel(config['task'],config['hidden'],config['step'],config['horizon'])
    return ForecastModel(config['task'],config['hidden'],config['step'],config['horizon'])
