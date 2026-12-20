"""验证独立模型梯度、物理计算、空间不变性和旧权重兼容。"""
import torch
from torch.utils.data import DataLoader
from dataset import ROOT,read_sequences,ForecastDataset
from model import ForecastModel,OverallModel,model_from_config
from model1 import FieldModel

def main():
    torch.set_num_threads(4);torch.manual_seed(7)
    batches={}
    for task in ('field','occupancy','trajectory'):
        cache='data_trajectory.npz' if task=='trajectory' else 'data_spectra.npz'
        ds=ForecastDataset(read_sequences(ROOT/cache),task,'train')
        batch=next(iter(DataLoader(ds,batch_size=4)))
        model=ForecastModel(task)
        loss=model.training_loss(batch);loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        model.eval()
        with torch.no_grad():
            output=model(batch['x'],batch['anchor'],batch['velocity'])
        assert output.shape==batch['y'].shape and torch.isfinite(output).all()
        if task=='occupancy':assert ((output>=0)&(output<=1)).all()
        print(task,'parameters',sum(p.numel() for p in model.parameters()),'loss',loss.item())
        batches[task]=batch
    overall=OverallModel().eval()
    with torch.no_grad():outputs=overall(batches)
    assert set(outputs)==set(batches)
    field=overall.model1
    values=torch.tensor([[[-40.,-60.]]]);sensors=torch.tensor([[[0.,0.,0.],[100.,0.,0.]]])
    queries=torch.tensor([[[50.,0.,0.]]]);mask=torch.ones_like(values,dtype=torch.bool)
    original=field.query_grid(values,sensors,queries,mask)['prediction']
    permuted=field.query_grid(values.flip(-1),sensors.flip(1),queries,mask)['prediction']
    torch.testing.assert_close(original,permuted)
    # 一个参考1m处0dB、距离指数2的源，在10m处应衰减20dB。
    source=torch.zeros(1,1,1,3);query=torch.tensor([[[10.,0.,0.]]])
    power=FieldModel.source_field(query,source,torch.ones(1,1,1),torch.zeros(1,1,1),torch.full((1,1,1),2.),torch.full((1,1,1),-200.))
    torch.testing.assert_close(power,torch.full_like(power,-20.))
    # 两条完全相同的候选各50%概率，贡献之和应等于一个源。
    coupled=overall.coupled_field(query,torch.zeros(1,1,2,1,3),torch.tensor([[[.5,.5]]]),torch.ones(1,1,1),torch.zeros(1,1,1),torch.full((1,1,1),2.),torch.full((1,1,1),-200.))
    torch.testing.assert_close(coupled,power)
    paths=[p for p in (ROOT/'weights').glob('trajectory_*.pt') if not p.name.endswith('_v2.pt')]
    if paths:
        saved=torch.load(paths[0],map_location='cpu',weights_only=False)
        model_from_config(saved['config']).load_state_dict(saved['state_dict'])
    print('三分支前向/反向、总体调用、空间排列、传播距离、概率能量合成和旧权重加载通过')
if __name__=='__main__':main()
