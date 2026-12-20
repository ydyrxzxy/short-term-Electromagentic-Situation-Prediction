"""小样本、多步、缺测感知 GRU 残差预测器。"""
import torch
from torch import nn

class ForecastModel(nn.Module):
    def __init__(self,task,hidden=32,step=5,horizon=300):
        super().__init__()
        self.task,self.step,self.horizon=task,step,horizon
        self.dim=2 if task=='trajectory' else 1
        self.encoder=nn.GRU(3*self.dim+2,hidden,batch_first=True)
        self.decoder=nn.Sequential(nn.Linear(hidden+2*self.dim+2,hidden),nn.SiLU(),
                                   nn.Linear(hidden,self.dim))
        nn.init.zeros_(self.decoder[-1].weight);nn.init.zeros_(self.decoder[-1].bias)
        self.register_buffer('lead',torch.arange(1,horizon//step+1,dtype=torch.float32)*step)
    def forward(self,x,anchor,velocity):
        _,state=self.encoder(x)
        n=len(self.lead);t=self.lead[None,:,None].expand(len(x),n,1)/self.horizon
        a=anchor[:,None,:].expand(-1,n,-1)
        v=velocity[:,None,:].expand(-1,n,-1)
        scale=100.0 if self.task=='trajectory' else (20.0 if self.task=='field' else 1.0)
        context=state[-1][:,None,:].expand(-1,n,-1)
        features=torch.cat([context,a/scale,v*self.step/scale,t,t*t],dim=-1)
        residual=self.decoder(features)*scale
        # 以保持预测为初始输出，残差学习运动和幅值变化，防止五分钟匀速外推失控。
        if self.task=='occupancy':
            return torch.sigmoid(torch.logit(a.clamp(0.01,0.99))+residual)
        return a+residual
