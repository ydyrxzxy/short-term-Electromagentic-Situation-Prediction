"""占用度子模型：历史时序特征控制开/关转移，约束未来占用率。"""
import torch
from torch import nn
from torch.nn import functional as F
from model_common import TemporalEncoder,HorizonDecoder,masked_mean

class OccupancyModel(nn.Module):
    def __init__(self,width=128,step=5,horizon=300):
        super().__init__()
        self.encoder=TemporalEncoder(7,width)
        self.decoder=HorizonDecoder(width,step,horizon)
        self.transitions=nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,2))
    def forward(self,x,anchor,velocity,details=False):
        valid=x[:,:,2]>.5
        observed=(x[:,:,:1]+anchor[:,None,:]).clamp(0,1)
        # 估计历史连续开启/关闭时长，缺测时重置，避免把空档当状态持续。
        duration=torch.zeros_like(observed);run=torch.zeros_like(anchor)
        for i in range(x.shape[1]):
            same=(observed[:,i]>=.5)==(observed[:,max(i-1,0)]>=.5)
            run=torch.where(same & valid[:,i,None],run+1,torch.zeros_like(run))
            duration[:,i]=run/x.shape[1]
        memory=self.encoder(torch.cat([x,observed,duration],-1),valid)
        transition=torch.sigmoid(self.transitions(self.decoder(memory,valid)))
        p=anchor.clamp(0,1);future=[]
        for i in range(transition.shape[1]):
            turn_on=transition[:,i,:1];turn_off=transition[:,i,1:]
            p=p*(1-turn_off)+(1-p)*turn_on
            future.append(p)
        prediction=torch.stack(future,1)
        result={'prediction':prediction,'window_occupancy':prediction.mean(1),'transitions':transition}
        return result if details else prediction
    def loss(self,result,batch):
        y=batch['y'];m=batch['mask'];p=result['prediction']
        if ((y[m]<0)|(y[m]>1)).any():raise ValueError('占用标签超出0至1，不能静默截断标签')
        loss=masked_mean(F.binary_cross_entropy(p.clamp(1e-6,1-1e-6),y,reduction='none'),m)
        count=m.sum(1).clamp_min(1)
        # 对齐同一组已观测未来时刻，避免使用缺测的0作为答案。
        mean_error=((p*m).sum(1)-(y*m).sum(1))/count
        loss=loss+2*mean_error.abs().mean()
        adjacent=m[:,1:] & m[:,:-1]
        loss=loss+.2*masked_mean(abs(torch.diff(p,dim=1)-torch.diff(y,dim=1)),adjacent)
        return loss
