"""历史时序编码和直接多时距解码。只接收预测起点以前的观测。"""
import math
import torch
from torch import nn

class TemporalEncoder(nn.Module):
    def __init__(self,features,width=128,layers=3):
        super().__init__()
        if width%4:raise ValueError('hidden需要是4的倍数')
        self.project=nn.Linear(features,width)
        self.local=nn.ModuleList([nn.Conv1d(width,width,3,padding=d,dilation=d) for d in (1,2,4)])
        layer=nn.TransformerEncoderLayer(width,4,4*width,.1,batch_first=True,norm_first=True,activation='gelu')
        self.attention=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(width)
    def forward(self,x,valid):
        length=x.shape[1]
        position=torch.arange(length,device=x.device,dtype=x.dtype)[:,None]
        rate=torch.exp(torch.arange(0,self.project.out_features,2,device=x.device,dtype=x.dtype)*(-math.log(10000)/self.project.out_features))
        encoding=torch.zeros(length,self.project.out_features,device=x.device,dtype=x.dtype)
        encoding[:,0::2]=torch.sin(position*rate);encoding[:,1::2]=torch.cos(position*rate)
        h=self.project(x)+encoding
        for conv in self.local:
            h=h+torch.nn.functional.gelu(conv(h.transpose(1,2)).transpose(1,2))/3
        return self.norm(self.attention(h,src_key_padding_mask=~valid))

class HorizonDecoder(nn.Module):
    def __init__(self,width,step,horizon):
        super().__init__()
        self.register_buffer('seconds',torch.arange(1,horizon//step+1,dtype=torch.float32)*step)
        self.horizon=horizon
        self.query=nn.Sequential(nn.Linear(4,width),nn.GELU(),nn.Linear(width,width))
        self.cross=nn.MultiheadAttention(width,4,dropout=.1,batch_first=True)
        self.norm=nn.LayerNorm(width)
    def forward(self,memory,valid):
        t=self.seconds/self.horizon
        features=torch.stack([t,t*t,torch.sin(2*torch.pi*t),torch.cos(2*torch.pi*t)],-1)
        q=self.query(features)[None].expand(memory.shape[0],-1,-1)
        h,_=self.cross(q,memory,memory,key_padding_mask=~valid,need_weights=False)
        return self.norm(q+h)

def masked_mean(value,mask):
    mask=mask.to(value.dtype)
    return (value*mask).sum()/mask.sum().clamp_min(1)
