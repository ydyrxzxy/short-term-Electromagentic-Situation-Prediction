"""场强子模型：分位数时序预测 + 距离约束空间查询 + 可选辐射源传播贡献。"""
import torch
from torch import nn
from torch.nn import functional as F
from model_common import TemporalEncoder,HorizonDecoder,masked_mean

class FieldModel(nn.Module):
    def __init__(self,width=128,step=5,horizon=300):
        super().__init__()
        self.encoder=TemporalEncoder(6,width)
        self.decoder=HorizonDecoder(width,step,horizon)
        self.quantiles=nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,3))
        # 只修正局部几何插值，残差限幅；此空间头需用独立测点监督训练。
        self.spatial_residual=nn.Sequential(nn.Linear(6,width),nn.GELU(),nn.Linear(width,1))
        nn.init.zeros_(self.spatial_residual[-1].weight);nn.init.zeros_(self.spatial_residual[-1].bias)
    def forward(self,x,anchor,velocity,details=False):
        valid=x[:,:,2]>.5
        absolute=(x[:,:,:1]*20+anchor[:,None,:])/100
        memory=self.encoder(torch.cat([x,absolute],-1),valid)
        raw=self.quantiles(self.decoder(memory,valid))
        median=anchor[:,None,:]+20*raw[:,:,:1]
        lower=median-20*F.softplus(raw[:,:,1:2])
        upper=median+20*F.softplus(raw[:,:,2:3])
        result={'prediction':median,'lower':lower,'upper':upper}
        return result if details else median
    def loss(self,result,batch):
        y=batch['y'];m=batch['mask'];p=result['prediction']
        loss=masked_mean(F.smooth_l1_loss(p/20,y/20,reduction='none'),m)
        for key,q in [('lower',.1),('prediction',.5),('upper',.9)]:
            delta=(y-result[key])/20
            loss=loss+.2*masked_mean(torch.maximum(q*delta,(q-1)*delta),m)
        # 有真实观测的相邻时刻约束变化幅度，允许真实开关造成跳变。
        adjacent=m[:,1:] & m[:,:-1]
        loss=loss+.1*masked_mean(abs(torch.diff(p,dim=1)-torch.diff(y,dim=1))/20,adjacent)
        return loss
    def query_grid(self,station_values,station_positions,query_positions,station_valid):
        """[B,H,S], [B,S,3], [B,Q,3], [B,H,S] -> [B,H,Q]。
        station_values须同频段同量纲。采用距离先验加有界学习残差。
        """
        distance=torch.cdist(query_positions,station_positions).clamp_min(1)
        valid=station_valid.bool()
        if not valid.any(-1).all():raise ValueError('至少一个时距没有有效监测点，不能生成空间图')
        weights=distance[:,None,:,:].pow(-2)*valid[:,:,None,:]
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-9)
        base=(weights*station_values[:,:,None,:]).sum(-1)
        nearest=distance[:,None].masked_fill(~valid[:,:,None,:],float('inf')).min(-1).values
        spread=(weights*(station_values[:,:,None,:]-base[:,:,:,None]).square()).sum(-1).sqrt()
        q=query_positions[:,None].expand(-1,station_values.shape[1],-1,-1)/1000
        features=torch.cat([q,base[:,:,:,None]/100,nearest[:,:,:,None]/1000,spread[:,:,:,None]/20],-1)
        result=base+6*torch.tanh(self.spatial_residual(features).squeeze(-1))
        return {'prediction':result,'nearest_sensor_m':nearest,'sensor_disagreement_db':spread}
    def spatial_loss(self,station_values,station_positions,query_positions,station_valid,target,target_valid):
        result=self.query_grid(station_values,station_positions,query_positions,station_valid)
        return masked_mean(F.smooth_l1_loss(result['prediction']/20,target/20,reduction='none'),target_valid)
    @staticmethod
    def source_field(query_positions,source_positions,active_probability,reference_level,exponent,background):
        """位置[B,H,R,3]，活动/参考电平/指数[B,H,R]；输出功率域等效场强。
        reference_level必须为统一频段在1m处的同量纲参考量，背景[B,H,Q]。
        各源按非相干能量相加，指数为功率距离衰减指数。
        """
        distance=torch.linalg.vector_norm(query_positions[:,None,:,None,:]-source_positions[:,:,None,:,:],dim=-1).clamp_min(1)
        level=reference_level[:,:,None,:]-10*exponent[:,:,None,:]*torch.log10(distance)
        energy=(10**(level/10))*active_probability[:,:,None,:].clamp(0,1)
        return 10*torch.log10((energy.sum(-1)+10**(background/10)).clamp_min(1e-20))


class ReceiverChangeModel(nn.Module):
    """五个预报时距共享历史编码，输出与最后一个有效电平之差（dB）。"""
    def __init__(self, width=64):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv1d(2,width,3,padding=1),nn.GELU(),
                                     nn.Conv1d(width,width,3,dilation=2,padding=2),nn.GELU())
        self.head = nn.Sequential(nn.Linear(width*2+4,width),nn.GELU(),nn.Dropout(.1),nn.Linear(width,5))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, history):
        valid = history[:,:,1]
        delta = history[:,:,0]/10
        h = self.encoder(torch.stack((delta,valid),dim=1))
        count = valid.sum(dim=1).clamp_min(1)
        mean = delta.sum(dim=1)/count
        recent = delta[:,-3:].sum(dim=1)/valid[:,-3:].sum(dim=1).clamp_min(1)
        spread = (((delta-mean[:,None]).square()*valid).sum(dim=1)/count).sqrt()
        stats = torch.stack((mean,recent,spread,valid.mean(dim=1)),dim=1)
        pooled = (h*valid[:,None,:]).sum(dim=2)/count[:,None]
        return 10*self.head(torch.cat((pooled,h[:,:,-1],stats),dim=1))
