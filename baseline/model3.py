"""轨迹子模型：历史运动编码、五种运动候选、受约束残差与路线概率。"""
import torch
from torch import nn
from torch.nn import functional as F
from model_common import TemporalEncoder,HorizonDecoder,masked_mean

class TrajectoryModel(nn.Module):
    def __init__(self,width=128,step=5,horizon=300):
        super().__init__()
        self.step=step;self.horizon=horizon
        self.encoder=TemporalEncoder(8,width)
        self.decoder=HorizonDecoder(width,step,horizon)
        self.mode_logits=nn.Linear(width,5)
        self.motion=nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,10))
        nn.init.zeros_(self.motion[-1].weight);nn.init.zeros_(self.motion[-1].bias)
        self.turn_rate=nn.Linear(width,1)
    def forward(self,x,anchor,velocity,details=False):
        valid=x[:,:,4:6].all(-1)
        memory=self.encoder(x,valid)
        context=(memory*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        features=self.decoder(memory,valid)
        t=self.decoder.seconds[None,:,None]
        # 异常速度限幅是可配置化前的工程先验，范围为0—40m/s。
        speed=torch.linalg.vector_norm(velocity,dim=-1,keepdim=True)
        v=velocity*torch.clamp(40/speed.clamp_min(1e-6),max=1)
        straight=v[:,None,:]*t
        damped=v[:,None,:]*60*(1-torch.exp(-t/60))
        rate=.005+.075*torch.sigmoid(self.turn_rate(context))
        angle=rate[:,None,:]*t
        turn_x=torch.sin(angle)/rate[:,None,:]
        turn_y=(1-torch.cos(angle))/rate[:,None,:]
        left=torch.cat([v[:,None,:1]*turn_x-v[:,None,1:]*turn_y,
                        v[:,None,:1]*turn_y+v[:,None,1:]*turn_x],-1)
        right=torch.cat([v[:,None,:1]*turn_x+v[:,None,1:]*turn_y,
                        -v[:,None,:1]*turn_y+v[:,None,1:]*turn_x],-1)
        base=torch.stack([torch.zeros_like(straight),damped,straight,left,right],1)
        # 学习每步速度修正，限制每秒修正为±3m，积分得到连续位置。
        correction=3*torch.tanh(self.motion(features).reshape(len(x),-1,5,2)).permute(0,2,1,3)
        displacement=base+torch.cumsum(correction*self.step,dim=2)
        candidates=anchor[:,None,None,:]+displacement
        probability=torch.softmax(self.mode_logits(context),-1)
        # 选择一条完整路线，避免平均互相冲突路线产生不存在的中间路线。
        choice=probability.argmax(-1)
        selected=candidates[torch.arange(len(x),device=x.device),choice]
        result={'prediction':selected,'candidates':candidates,'probability':probability,
                'correction_velocity':correction}
        return result if details else selected
    def loss(self,result,batch):
        candidates=result['candidates'];target=batch['y'];mask=batch['mask'].all(-1)
        error=torch.linalg.vector_norm((candidates-target[:,None])/100,dim=-1)
        per_mode=(error*mask[:,None]).sum(-1)/mask.sum(-1,keepdim=True).clamp_min(1)
        winner=per_mode.detach().argmin(-1)
        best=candidates[torch.arange(len(target),device=target.device),winner]
        loss=masked_mean(F.smooth_l1_loss(best/100,target/100,reduction='none'),batch['mask'])
        loss=loss+.3*F.nll_loss(torch.log(result['probability'].clamp_min(1e-8)),winner)
        # 同时训练概率混合，所有候选均接收梯度，减轻只训练一个候选的塌缩。
        loss=loss-.1*torch.logsumexp(torch.log(result['probability'].clamp_min(1e-8))-per_mode,dim=1).mean()
        selected=best[:,-1];loss=loss+.2*masked_mean(abs(selected-target[:,-1])/100,batch['mask'][:,-1])
        acceleration=torch.diff(result['correction_velocity'],dim=2)/self.step
        return loss+.02*acceleration.square().mean()
