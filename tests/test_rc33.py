"""Causal routing, physical boundaries and fallbacks in the RC3.3 profile."""
import hashlib
import json
from pathlib import Path
from datetime import datetime,timedelta,timezone
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from ctp3.config import COMPETITION_PROFILES,load_config
from ctp3.engines import ambiguity,resolution
from ctp3.engines.field import FieldEngine
from ctp3.engines.occupancy import OccupancyEngine
from ctp3.schema import CanonicalDataset,FieldRecord,OccupancyRecord,TargetCell
from ctp3.engines.short_window import duty_forecast,field_forecast
from ctp3.service import run_predict

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT/"configs"
PROFILE = CONFIGS/"challenger_rc33.json"
PREVIOUS = CONFIGS/"challenger_rc32.json"


def departure(shift=(0.,0.)):
    t = np.arange(-600.,0.)
    p = np.column_stack([np.maximum(t+140.,0.)*8.,np.zeros(600)])
    p[::4] = [0.,1250.]
    p += np.asarray(shift)
    ref = np.tile(shift,(61,1)).astype(float)
    return t,p,ref


class MotionTests(TestCase):
    def test_constant_motion_and_shift_invariance(self):
        paths = []
        for shift in ((0.,0.),(-3000.,413.)):
            t,p,ref = departure(shift)
            features,choices,cruise = ambiguity.proposals(t,p,ref,ref,"return_to_dwell",50.)
            self.assertIsNotNone(cruise)
            self.assertTrue(np.isfinite(features).all())
            self.assertEqual(choices.shape,(6,61,2))
            actual,name = ambiguity.choose((features,choices,cruise),{})
            self.assertEqual(name,"identity_cruise")
            np.testing.assert_allclose(actual[0],np.asarray(shift)+[1120.,0.],atol=1.e-6)
            np.testing.assert_allclose(actual[-1],np.asarray(shift)+[3520.,0.],atol=1.e-6)
            self.assertLessEqual(np.linalg.norm(np.diff(choices,axis=1),axis=2).max(),250.00001)
            paths.append(choices-shift)
        np.testing.assert_allclose(*paths,atol=1.e-6)

    def test_missing_or_unambiguous_history_is_unchanged(self):
        t,p,ref = departure()
        for method in ambiguity.PROTECTED:
            self.assertIsNone(ambiguity.proposals(t,p,ref,ref,method,50.))
        for tt,xy in ((t+0.,np.zeros_like(p)),(t-30.,p),(t[-45:],p[-45:])):
            self.assertIsNone(ambiguity.proposals(tt,xy,ref,ref,"jump_filter",50.))

    def test_foreign_burst_preserves_supported_last_fix(self):
        t,p,ref = departure()
        p[-5:] = [0.,1250.]
        _,paths,_ = ambiguity.proposals(t,p,ref,ref,"jump_filter",50.)
        self.assertLessEqual(np.linalg.norm(paths[:,0]-p[-6],axis=1).max(),300.00001)
        self.assertGreater(np.linalg.norm(paths[0,0]-p[-1]),500.)

    def test_gap_uses_elapsed_time_without_changing_destination(self):
        t = np.arange(-600.,-120.)
        p = np.zeros((len(t),2))
        p[-1] = [900.,0.]
        path = np.zeros((61,2))
        path[:4,0] = [900.,650.,400.,150.]
        q,name = ambiguity.recover_origin(t,p,path,"residence_filter",50.)
        self.assertEqual(name,"identity_gap")
        np.testing.assert_array_equal(q,np.zeros_like(path))
        self.assertIsNone(ambiguity.recover_origin(t+120,p,path,"residence_filter",50.))
        self.assertIsNone(ambiguity.recover_origin(t,p,path,"confirmed_stop",50.))
        self.assertIsNone(ambiguity.recover_origin(t,p+1000,path,"residence_filter",50.))
        path[30,0] = 5.
        self.assertIsNone(ambiguity.recover_origin(t,p,path,"residence_filter",50.))

    def test_repeated_sparse_stop_requires_impossible_jumps(self):
        t = np.arange(-600.,0.,10.)
        p = np.zeros((len(t),2))
        p[::4,0] = 900.
        base = np.tile([900.,0.],(61,1))
        q,method = ambiguity.recurring_stop(t,p,base,"paused_return",50.)
        self.assertEqual(method,"identity_residence")
        np.testing.assert_array_equal(q,np.zeros_like(q))
        self.assertIsNone(ambiguity.recurring_stop(t,p,base,"confirmed_stop",50.))
        self.assertIsNone(ambiguity.recurring_stop(t,p*.4,base,"paused_return",50.))
        p[-10:,0] = 900.
        self.assertIsNone(ambiguity.recurring_stop(t,p,base,"paused_return",50.))

    def test_brief_coast_needs_evidence_to_displace_a_stable_reference(self):
        paths = np.zeros((6,61,2))
        paths[1,2:6,0] = 100.
        m = dict(center=[.5],scale=[1.],margin=.02,trees=[[[-1,0.,.1,0.,0.,0.,0.]]])
        self.assertEqual(ambiguity.choose((np.array([.8]),paths,None),m)[1],"identity_v1")
        self.assertEqual(ambiguity.choose((np.array([.5]),paths,None),m)[1],"identity_brief")
        paths[-1,:,0] = 250.
        self.assertEqual(ambiguity.choose((np.array([.9]),paths,None),m)[1],"identity_brief")

    def test_out_of_domain_and_corrupt_scores(self):
        model = dict(center=[0.],scale=[1.],margin=0.,trees=[[[-1,float("nan")]]])
        paths = np.zeros((6,61,2))
        self.assertIsNone(ambiguity.choose((np.array([6.]),paths,None),model))
        with self.assertRaises(ValueError):
            ambiguity.choose((np.array([0.]),paths,None),model)

    def test_reject_bad_child_and_nonfinite_leaf(self):
        meta = dict(center=[0.]*24,scale=[1.]*24,margin=.0,actions=list(ambiguity.ACTIONS))
        for nodes in ([[0,1.,0]], [[-1]+[float("inf")]*6], [[-1,0.]]):
            with self.assertRaises(ValueError):
                ambiguity.validate(dict(trees=[nodes],**meta))


class ResolutionTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(PROFILE)
        cls.times = np.arange(-9,1)

    def test_default_and_profile_chain(self):
        self.assertEqual(COMPETITION_PROFILES["default"],"official_pipeline.json")
        self.assertTrue(self.cfg.get("resolution.loaded"))
        self.assertTrue(self.cfg.get("transfer.loaded"))
        self.assertEqual(self.cfg.get("engine_version"),"ctp3-1.1.0-rc3.3")
        self.assertEqual(len(self.cfg.get("occupancy.resolution_model")),4)
        self.assertIsNone(load_config(PREVIOUS).get("track.ambiguity_model"))

    def test_field_offset_and_protection(self):
        y = np.array([1.,2.,1.5,1.2,1.4,2.1,2.2,1.7,1.5,2.4])
        model = self.cfg.get("field.resolution_model")
        def run(x):
            raw = field_forecast(x)
            return resolution.guarded(x,self.times,raw,raw,model,True,"site",[],[])
        self.assertTrue(run(y)[2].startswith("resolution_"))
        np.testing.assert_allclose(run(y-140.)[0]+140.,run(y)[0])
        self.assertFalse(run(y*10)[2].startswith("resolution_"))
        raw = (np.full(5,1.),.5,"robust_drift")
        self.assertIs(resolution.guarded(y,self.times,raw,raw,model,True,"a",[],[]),raw)

    def test_frozen_duty_cycle_snapshot_and_missing_minutes(self):
        y = np.arange(10.)+40.
        old = duty_forecast(y)
        for h,t in ((y,self.times-1),(y[:-1],self.times[:-1]),(y[-1:],self.times[-1:])):
            self.assertIs(resolution.guarded(h,t,old,old,[],False,"a",[],[]),old)
        cycle = (np.full(5,1.),.5,"duration_cycle")
        self.assertIs(resolution.guarded(y,self.times,cycle,old,[],False,"a",[],[]),old)

    def test_masked_slots_keep_time_and_field_offset(self):
        times = self.times[[0,1,2,4,5,6,8,9]]
        y = np.array([5.,6.,4.,5.5,6.2,5.4,5.7,5.8])
        model = self.cfg.get("field.masked_model")
        def run(h,t,end):
            raw = field_forecast(h)
            return resolution.guarded(h,t,raw,raw,None,True,"test",[],[],masked=model,end=end)
        primary = run(y,times,0)
        self.assertTrue(primary[2].startswith("masked_"))
        np.testing.assert_allclose(run(y-120,times-1,-1)[0]+120.,primary[0],atol=1.e-7)
        self.assertFalse(run(y,times+1,0)[2].startswith("masked_"))
        self.assertFalse(run(y[:-2],times[:-2],0)[2].startswith("masked_"))
        self.assertFalse(run(y,times-2,0)[2].startswith("masked_"))

    def test_partial_predictions_ignore_later_records(self):
        origin = datetime(2026,1,1,tzinfo=timezone.utc)
        ds = CanonicalDataset(origin_utc=origin)
        ds.target_cells = [TargetCell("site",0.,0.)]
        def add(t,v):
            stamp = origin+timedelta(minutes=t)
            ds.field.append(FieldRecord(stamp,"site",0.,0.,v,"dBμV",v,"dBμV"))
            ds.occupancy.append(OccupancyRecord(stamp,"a","a",90e6,2e5,v))
        for t,v in zip((-9,-7,-6,-5,-4,-3,-1,0),(32.,31.,25.,26.,33.,24.,28.,29.)):
            add(t,v)
        def predict():
            return [engine(ds,self.cfg).predict(origin)["blocks"]
                    for engine in (FieldEngine,OccupancyEngine)]
        original = predict()
        self.assertTrue(original[0][0]["cells"][0]["basis"].startswith("masked_"))
        add(1,100.)
        add(2,0.)
        self.assertEqual(predict(),original)

    def test_missing_duty_respects_protection_and_contradictions(self):
        h = np.array([32.,31.,25.,26.,33.,24.,28.,29.])
        t = np.arange(-8,0.)
        raw = (np.full(5,24.),1.,"robust_duty")
        masked = self.cfg.get("occupancy.masked_model")
        self.assertEqual(len(masked),8)
        def run(x,previous):
            with patch.object(resolution,"estimate",return_value=np.array([[x]])):
                return resolution.guarded(h,t,previous,previous,None,False,"a",[],[],masked=masked)
        self.assertIs(run(10.,raw),raw)
        np.testing.assert_allclose(run(57.,raw)[0],32.)
        cycle = (raw[0],1.,"duration_cycle")
        self.assertIs(run(57.,cycle),cycle)

    def test_occupancy_requires_evidence_and_respects_limits(self):
        y = np.array([[50.]*9+[60.],[50.]*9+[47.],[50.]*9+[100.],[50.]*9+[46.]])
        raw = np.full((4,5),45.)
        with patch.object(resolution,"estimate",return_value=np.full((4,1),49.)):
            paths,mask = resolution.resolve(y,raw,raw,np.zeros(4,bool),[],False)
        np.testing.assert_array_equal(mask,[True,False,False,False])
        np.testing.assert_allclose(paths[:,0],[47.,45.,45.,45.])
        series = np.random.default_rng(543).uniform(0,100,(500,10))
        base = np.tile(series.mean(1,keepdims=True),(1,5))
        model = self.cfg.get("occupancy.resolution_model")
        out,_ = resolution.resolve(series,base,base,np.zeros(500,bool),model,False)
        self.assertTrue(np.isfinite(out).all() and np.all((0<=out)&(out<=100)))
        self.assertLessEqual(abs(out-base).max(),4.00001)

    def test_broken_runtime_model_restores_previous(self):
        y = np.arange(10.)+40.
        raw = duty_forecast(y)
        warnings,failures = [],[]
        result = resolution.guarded(y,self.times,raw,raw,[()],False,"source",warnings,failures)
        self.assertIs(result,raw)
        self.assertTrue(warnings)
        self.assertEqual(failures,["source"])

    def test_corruption_disables_entire_new_stage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = json.loads(PROFILE.read_bytes())
            for stage in ("selectors","refinement","near_term","recovery","correction","transfer"):
                name = cfg[stage]["file"]
                (root/name).write_bytes((CONFIGS/name).read_bytes())
            prof = root/PROFILE.name
            prof.write_bytes(PROFILE.read_bytes())
            path = root/cfg["resolution"]["file"]
            path.write_bytes(b"{}")
            h = ROOT/"data/demo_input"
            result = run_predict(h,root/"run",config_path=prof)
            self.assertEqual(result["manifest"]["disabled_models"],["resolution"])
            prev = run_predict(h,root/"old",config_path=PREVIOUS)
            for task in ("track","field","occupancy"):
                self.assertEqual(result["predictions"][task],prev["predictions"][task])
            malformed = json.loads((CONFIGS/path.name).read_bytes())
            malformed["occupancy"]["networks"][0][1][0] = 0.
            path.write_text(json.dumps(malformed),encoding="utf-8")
            cfg["resolution"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            prof.write_text(json.dumps(cfg),encoding="utf-8")
            disabled = load_config(prof)
            self.assertFalse(disabled.get("resolution.loaded"))
            self.assertIsNone(disabled.get("track.ambiguity_model"))
            self.assertIsNone(disabled.get("field.resolution_model"))
