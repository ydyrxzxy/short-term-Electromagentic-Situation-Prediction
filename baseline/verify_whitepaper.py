"""指标边界、防止目标替换、完整性与报告归属的独立回归检查；样例不是比赛结果。"""
import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from metrics import official_field_score,official_occupancy_score,official_trajectory_score
from whitepaper import whitepaper_metrics,report_lines
from compliance import assess_sequences
from runtime import save_run_report,read_run_report


def field_input():
    return dict(quantity='electric_field_strength',label_kind='calibrated_field',unit='dBV/m',grid_size_m=[10,10],
                minutes=[1,2,3,4,5],grid_ids=list('abcde'),prediction=[[3.]*5 for _ in range(5)],truth=[[0.]*5 for _ in range(5)],
                truth_reference='合成测试真值',prediction_reference='合成测试预测',calibration_reference='仅测试数据',designated_grids_reference='仅测试网格')


def occupancy_input():
    return dict(label_kind='source_occupancy',prediction_interval=[0,300],window_seconds=300,
                source_ids=['a','b'],valid_duration_seconds=[300,300],prediction=[.13,.25],truth=[.1,.2],
                truth_reference='合成测试真值',prediction_reference='合成测试预测',source_identity_reference='仅测试身份',
                occupancy_definition_reference='仅测试完整300秒的时间比例')


def trajectory_input():
    return dict(prediction_interval=[0,2],prediction_interval_reference='合成测试区间',unit='m',coordinate_reference='合成平面坐标',
                truth_sampling='original_timestamps',truth_reference='合成测试真值',prediction_reference='合成测试预测',
                truth=[dict(id='a',times=[0,1,2],positions=[[0,0]]*3)],
                prediction=[dict(id='a',times=[0,2],positions=[[100,0],[300,0]])])


class ContractTests(unittest.TestCase):
    def test_field_boundaries_no_rescale(self):
        p=np.full((5,5),6.);p[0]=[3.,3.000001,6.,6.000001,np.nan]
        result=official_field_score(p,np.zeros((5,5)))
        self.assertAlmostEqual(result['literal_point_score_sum'],2.4)
        self.assertEqual(result['missing_predictions'],1)
        self.assertIsNone(result['official_total_score'])
        self.assertFalse(any('rescaled' in k for k in result))

    def test_field_rows_and_unit_conversion(self):
        data=field_input();a=whitepaper_metrics('field',data)
        self.assertEqual(len(a['per_grid_minute']),25)
        self.assertEqual(a['per_grid_minute'][0]['excess_over_3db'],0)
        data['unit']='V/m';data['prediction']=(10**(np.array(data['prediction'])/20)).tolist();data['truth']=[[1.]*5 for _ in range(5)]
        b=whitepaper_metrics('field',data)
        self.assertAlmostEqual(b['per_grid_minute'][0]['absolute_error_db'],3.)

    def test_field_reject_proxy_and_wrong_grid(self):
        for key,value in [('label_kind','receiver_power_proxy'),('unit','dBm'),('grid_size_m',[100,100]),('minutes',[0,1,2,3,4]),('grid_ids',['a']*5)]:
            with self.subTest(key=key):
                data=field_input();data[key]=value
                with self.assertRaises(ValueError):whitepaper_metrics('field',data)

    def test_field_missing_truth_not_zero(self):
        data=field_input();data['truth'][0][0]=None
        with self.assertRaises(ValueError):whitepaper_metrics('field',data)

    def test_occupancy_no_assumed_definition(self):
        data=occupancy_input();data['error_definition']=None
        result=whitepaper_metrics('occupancy',data)
        self.assertEqual(result['status'],'definition_unresolved')
        self.assertIsNone(result['score_out_of_5'])
        self.assertEqual(result['per_source_error'][0]['absolute_error_percentage_points'],3)
        self.assertEqual(result['per_source_error'][0]['relative_error_percent'],30)
        self.assertIsNone(result['per_source_error'][0]['below_thresholds'])
        json.dumps(result,allow_nan=False)

    def test_occupancy_strict_decimal_boundaries(self):
        r=official_occupancy_score([.13,.15,.2],[.1,.1,.1],'absolute_percentage_points')
        self.assertEqual(r['per_source'],[.3,.1,0.])
        self.assertEqual(r['absolute_error_percentage_points'],[3.,5.,10.])

    def test_occupancy_definition_requires_reference(self):
        data=occupancy_input();data['error_definition']='relative_percent'
        with self.assertRaises(ValueError):whitepaper_metrics('occupancy',data)
        data['error_definition']='absolute_percentage_points'
        data['error_definition_reference']='测试选择：非官方确认'
        r=whitepaper_metrics('occupancy',data)
        self.assertEqual(r['per_source_error'][0]['below_thresholds'],[False,True,True])
        self.assertEqual(r['official_acceptance'],'not_established')

    def test_occupancy_coverage_and_identity(self):
        for key,value in [('valid_duration_seconds',[299,300]),('source_ids',['a','a']),('window_seconds',299),('prediction_interval',[0,299]),('label_kind','frequency_bin_observed_proxy')]:
            data=occupancy_input();data[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):whitepaper_metrics('occupancy',data)

    def test_occupancy_zero_and_missing_not_fabricated(self):
        r=official_occupancy_score([None,0],[.1,0],'relative_percent')
        self.assertEqual(r['relative_error_percent'],[None,None]);self.assertIsNone(r['score_out_of_5'])
        json.dumps(r,allow_nan=False)
        with self.assertRaises(ValueError):official_occupancy_score([1.1],[.5])

    def test_occupancy_reference_and_source_alignment(self):
        from score import pair_submission
        data=occupancy_input()
        common={k:data[k] for k in ('prediction_interval','label_kind','window_seconds')}
        common.update(evaluation_id='QA')
        submission=dict(common,source_ids=['b','a'],prediction=[.25,.13])
        reference=dict(common,source_ids=['a','b'],source_identity_reference='QA IDs',
                       occupancy_definition_reference='QA recorded on-time',
                       observed_intervals=[[[0,30,True],[30,300,False]],[[0,150,False],[150,300,None]]])
        def measure():
            item=pair_submission('occupancy',submission,reference,Path('p.json'),Path('r.json'))
            return whitepaper_metrics('occupancy',item)
        result=measure()
        a,b=result['per_source_error']
        self.assertEqual(result['status'],'incomplete_reference')
        self.assertEqual(a['truth_fraction'],.1)
        self.assertEqual(a['absolute_error_percentage_points'],3.)
        self.assertEqual(a['below_thresholds'],[False,True,True])
        self.assertIsNone(b['truth_fraction']);self.assertIsNone(b['below_thresholds'])
        self.assertIsNone(result['score_out_of_5'])
        self.assertIn('缺少完整5分钟基准','\n'.join(report_lines('occupancy',{'whitepaper_metrics':result})))
        reference['observed_intervals'][1]=[[0,200,True],[120,300,False]]
        with self.assertRaises(ValueError):measure()
        del reference['observed_intervals']
        reference.update(truth=[.1,.2],reference_kind='organizer_full_window_fraction')
        result=measure()
        self.assertEqual([r['absolute_error_percentage_points'] for r in result['per_source_error']],[3.,5.])
        submission.update(source_ids=['b'],prediction=[.25])
        self.assertEqual(measure()['status'],'incomplete_predictions')
        reference['valid_duration_seconds']=[299,300]
        with self.assertRaises(ValueError):measure()

    def test_trajectory_interpolate_and_thresholds(self):
        data=trajectory_input();r=whitepaper_metrics('trajectory',data)
        self.assertEqual([p['distance_m'] for p in r['per_track'][0]['points']],[100,200,300])
        self.assertEqual([p['point_score'] for p in r['per_track'][0]['points']],[1,.5,0])
        self.assertEqual(r['score_out_of_5'],.25)

    def test_trajectory_missing_denominator_and_duplicate(self):
        data=trajectory_input();data['prediction'][0]['times']=[1];data['prediction'][0]['positions']=[[0,0]]
        r=whitepaper_metrics('trajectory',data)
        self.assertEqual(r['per_track'][0]['missing'],2)
        self.assertEqual(r['score_out_of_5'],.165)
        self.assertEqual(official_trajectory_score([],data['truth'])['score_out_of_5'],0)
        self.assertEqual(official_trajectory_score(data['prediction']*2,data['truth'])['score_out_of_5'],.165)

    def test_trajectory_id_and_anonymous_assignment(self):
        truth=[dict(id='a',times=[1],positions=[[0,0]]),dict(id='b',times=[1],positions=[[1000,0]])]
        pred=[dict(id=None,times=[1],positions=[[1000,0]]),dict(id=None,times=[1],positions=[[0,0]])]
        r=official_trajectory_score(pred,truth)
        self.assertEqual(r['score_out_of_5'],1.)
        pred[0]['id']='a'
        r=official_trajectory_score(pred,truth)
        self.assertEqual(r['per_track'][0]['prediction_id'],'a')
        self.assertEqual(r['per_track'][0]['mean_distance_m'],1000.)

    def test_trajectory_reject_invalid_inputs(self):
        for key,value in [('truth_sampling','bucket_median'),('unit','degrees'),('prediction_interval',[1,2])]:
            data=trajectory_input();data[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):whitepaper_metrics('trajectory',data)
        data=trajectory_input();data['truth']*=2
        with self.assertRaises(ValueError):whitepaper_metrics('trajectory',data)

    def test_current_caches_fail_target_contract(self):
        from dataset import ROOT,read_sequences
        for task in ('trajectory','field','occupancy'):
            path=ROOT/('data_trajectory.npz' if task=='trajectory' else 'data_spectra.npz')
            self.assertFalse(assess_sequences(read_sequences(path),task)['target_contract_valid'])

    def test_report_retains_history_displays_latest(self):
        report=dict(created_at='TEST',tasks={'field':dict(status='completed',tests=[
            dict(status='completed',metrics={'samples':1},whitepaper_metrics=whitepaper_metrics('field')),
            dict(status='completed',metrics={'samples':2},whitepaper_metrics=whitepaper_metrics('field'))])})
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'report.txt';save_run_report(path,report)
            self.assertEqual(read_run_report(path),report)
            text=path.read_text().split('===== 完整运行记录 JSON =====')[0]
            self.assertNotIn('测试第1次',text);self.assertIn('测试第2次',text)
            self.assertIn('无法判断',text)

    def test_strict_training_stops_before_creating_weights(self):
        from argparse import Namespace
        from train import train_task
        from dataset import ROOT
        before=set((ROOT/'weights').glob('*'))
        for task in ('field','occupancy'):
            cache=ROOT/('data_trajectory.npz' if task=='trajectory' else 'data_spectra.npz')
            args=Namespace(task=task,data=str(cache),epochs=1,step=5,history=60,horizon=300,stride=30,seed=42,device='cpu',experimental=False)
            report={}
            with self.subTest(task=task),self.assertRaisesRegex(ValueError,'白皮书目标核验未通过'):
                train_task(args,report)
            self.assertFalse(report['target_audit']['target_contract_valid'])
            self.assertNotIn('checkpoint',report)
        self.assertEqual(before,set((ROOT/'weights').glob('*')))

    def test_all_requirements_always_in_report(self):
        for task in ('trajectory','field','occupancy'):
            lines='\n'.join(report_lines(task,{}))
            self.assertIn('白皮书指标',lines);self.assertIn('无法判断',lines)

if __name__=='__main__':unittest.main(verbosity=2)
