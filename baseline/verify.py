"""针对评分边界、缺失轨迹与训练/推理一致性的回归验证。"""
from pathlib import Path
import numpy as np
import torch
from metrics import official_field_score,official_occupancy_score,official_trajectory_score
from dataset import read_sequences,ForecastDataset,ROOT
from predict import Predictor

def main():
    field=official_field_score(np.full((5,5),3.),np.zeros((5,5)))
    assert abs(field['literal_point_score_sum']-5)<1e-9
    assert field['official_total_score'] is None
    occ=official_occupancy_score([.03,.05,.1],[0.,0.,0.],error_definition='absolute_percentage_points')
    assert occ['per_source']==[.3,.1,0.]
    truth=[{'id':'a','times':[0,1,2],'positions':[[0,0],[0,0],[0,0]]}]
    pred=[{'id':'a','times':[0,2],'positions':[[100,0],[300,0]]}]
    result=official_trajectory_score(pred,truth)
    assert result['score_out_of_5']==.25
    assert official_trajectory_score([],truth)['score_out_of_5']==0
    assert official_trajectory_score(pred*2,truth)['score_out_of_5']==.25
    files=sorted((ROOT/'weights').glob('trajectory_*.pt'))
    if files:
        api=Predictor(files[-1]);c=api.config
        data=ForecastDataset(read_sequences(ROOT/'data_trajectory.npz'),'trajectory','test',c['history'],c['horizon'],c['step'],c['stride'])
        sid,stop=data.samples[0];s=data.series[sid];b=data[0];start=stop-data.nh
        result=api.predict(s['values'][start:stop],s['times'][start:stop],s['mask'][start:stop])
        with torch.no_grad():expected=api.model(b['x'][None],b['anchor'][None],b['velocity'][None])[0].numpy()
        np.testing.assert_allclose(result['prediction'],expected,rtol=1e-6,atol=1e-5)
        assert len(result['times'])==c['horizon']//c['step']
    print('评分边界、一对一匹配、缺失轨迹、推理一致性均通过')
if __name__=='__main__':main()
