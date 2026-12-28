"""Release invariants and failure handling for RC3.4."""
from datetime import datetime,timedelta,timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from ctp3.config import COMPETITION_PROFILES,load_config
from ctp3.engines import periodic_drift, utility
from ctp3.engines.occupancy import OccupancyEngine
from ctp3.engines.short_window import duty_forecast,field_forecast
from ctp3.schema import CanonicalDataset, OccupancyRecord
from ctp3.service import run_predict

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT/"configs"
PROFILE = CONFIGS/"challenger_rc34.json"
PREVIOUS = CONFIGS/"challenger_rc33.json"


class Candidates(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(PROFILE)
        cls.occ = cls.cfg.get("occupancy.utility_model")
        cls.field = cls.cfg.get("field.utility_model")

    def test_version_and_defaults(self):
        self.assertEqual(COMPETITION_PROFILES["default"],"official_pipeline.json")
        self.assertEqual(COMPETITION_PROFILES["rc34"],PROFILE.name)
        self.assertTrue(self.cfg.get("utility.loaded"))
        self.assertTrue(self.cfg.get("resolution.loaded"))
        self.assertEqual(len(self.occ["trees"]),48)
        self.assertEqual(len(self.cfg.get("track.drift_model")["trees"]),40)

    def test_corrupt_bundle_and_bad_reference(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = json.loads(PROFILE.read_bytes())
            for value in cfg.values():
                if isinstance(value,dict) and "file" in value:
                    name = value["file"]
                    (root/name).write_bytes((CONFIGS/name).read_bytes())
            profile = root/PROFILE.name
            profile.write_bytes(PROFILE.read_bytes())
            model_path = root/cfg["utility"]["file"]
            data = json.loads(model_path.read_bytes())
            model_path.write_bytes(b"{}")
            demo = ROOT/"data/demo_input"
            old = run_predict(demo,root/"old",config_path=PREVIOUS)
            new = run_predict(demo,root/"broken",config_path=profile)
            self.assertEqual(new["manifest"]["disabled_models"],["utility"])
            for task in ("track","field","occupancy"):
                self.assertEqual(old["predictions"][task],new["predictions"][task])
            data["occupancy"]["trees"][0][0][2] = 0
            model_path.write_text(json.dumps(data),encoding="utf-8")
            cfg["utility"]["sha256"] = sha256(model_path.read_bytes()).hexdigest()
            profile.write_text(json.dumps(cfg),encoding="utf-8")
            broken = load_config(profile)
            self.assertFalse(broken.get("utility.loaded"))
            self.assertIn("split",broken.get("utility.warning"))
            for key in ("track.drift_model","field.utility_model","occupancy.utility_model"):
                self.assertIsNone(broken.get(key))
            (root/cfg["resolution"]["file"]).write_bytes(b"{}")
            self.assertIn("RC3.3",load_config(profile).get("utility.warning"))

    def test_complete_tree_validation(self):
        utility.validate_trees([[[0,1.,2],[-1,1.],[-1,.2]]],1,1)
        for tree in ([],[[0,1.,1],[-1,1.]], [[-1,.2],[-1,1.]],
                     [[-1,1.,2.]],[[1,1.,2],[-1,1.],[-1,1.]], [[-1,np.nan]]):
            with self.assertRaises(ValueError):
                utility.validate_trees([tree],1,1)

    def test_observation_slots_and_field_offsets(self):
        h = np.full((2,10),np.nan)
        h[0,[0,1,4,8]] = h[1,[4,5,6,9]] = [20.,25.,23.,24.]
        x,loc,scale,centers = utility.describe(h,True)
        self.assertFalse(np.array_equal(x[0],x[1]))
        shifted,level,spread,choices = utility.describe(h-115.,True)
        np.testing.assert_allclose(x,shifted)
        np.testing.assert_allclose(loc,level+115.)
        np.testing.assert_allclose(scale,spread)
        np.testing.assert_allclose(centers,choices)
        y = h[0,np.isfinite(h[0])]
        r = field_forecast(y)
        def vote(t,end):
            return utility.guarded(y,np.array(t),r,r,self.field,True,"test",[],[],end=end)
        p = vote([-9,-8,-5,-1],0)
        self.assertTrue(p[2].startswith("utility_"))
        np.testing.assert_array_equal(p[0],vote([-10,-9,-6,-2],-1)[0])
        self.assertIs(vote([-9,-9,-5,0],0),r)
        self.assertIs(vote([-9,-8,-5,1],0),r)

    def test_short_series_and_protected_paths(self):
        t = np.arange(-9,1)
        y = np.linspace(20,26,10)
        r = duty_forecast(y)
        def apply(obs,time,base):
            return utility.guarded(obs,time,base,base,self.occ,False,"a",[],[])
        for name in utility.PROTECTED:
            base = r[0],1.,name
            self.assertIs(apply(y,t,base),base)
        self.assertIs(apply(y[:1],t[:1],r),r)
        self.assertIs(apply(np.ones(10),t,r),r)
        self.assertIs(apply(y+74.,t,r),r)
        self.assertIs(apply(np.r_[y[:-1],80.],t,r),r)
        with patch.object(utility,"estimate",return_value=np.array([85.])):
            self.assertIs(apply(y,t,r),r)

    def test_broken_forecast_keeps_previous(self):
        h = np.array([55.,56.,59.,52.,51.])
        raw = duty_forecast(h)
        old = np.full(5,54.),1.,"previous"
        failures,warnings = [],[]
        with patch.object(utility,"predict_gains",return_value=np.full(16,np.nan)):
            actual = utility.guarded(h,np.arange(-4,1),raw,old,self.occ,False,"a",warnings,failures)
        self.assertIs(actual,old)
        self.assertTrue(warnings)
        self.assertEqual(failures,["a"])

    def test_engine_partial_history_ignores_future(self):
        origin = datetime(2026,1,1,tzinfo=timezone.utc)
        ds = CanonicalDataset(origin_utc=origin)
        for i,v in zip([-9,-6,-4,-1,0],[46.,51.,48.,52.,53.]):
            ds.occupancy.append(OccupancyRecord(origin+timedelta(minutes=i),"a","a",1.e8,2.e5,v))
        def predict():
            out = OccupancyEngine(ds,self.cfg).predict(origin)
            self.assertFalse(out["diagnostics"].get("runtime_fallbacks"))
            return [b["sources"][0] for b in out["blocks"]]
        paths = predict()
        self.assertTrue(paths[0]["basis"].startswith("utility_"))
        ds.occupancy.append(OccupancyRecord(origin+timedelta(minutes=1),"a","a",1.e8,2.e5,100.))
        self.assertEqual(paths,predict())

    def test_drift_speed_and_translation(self):
        rng = np.random.default_rng(2)
        t = np.arange(-600.,-1.)[rng.random(599)>.42]
        grid = periodic_drift.GRID
        def path(u):
            return np.column_stack([u*8.,140*np.sin(2*np.pi*u/220.)])
        xy = path(t)+rng.normal(0,4,(len(t),2))
        base = np.column_stack([grid*8.,grid*2.])
        model = self.cfg.get("track.drift_model")
        preds = []
        for shift in (np.array([0.,0.]),np.array([1400.,-568.])):
            args = periodic_drift.proposal(t,xy+shift,base+shift,"example",50.)
            pred = periodic_drift.choose(args,model)
            self.assertIsNotNone(pred)
            self.assertLess(np.max(np.linalg.norm(np.diff(pred,axis=0),axis=1)),250.00001)
            np.testing.assert_allclose(pred,path(grid)+shift,atol=6.)
            preds.append(pred-shift)
        np.testing.assert_allclose(*preds,atol=1.e-6)
        for name in (*periodic_drift.PROTECTED,"identity_cruise"):
            self.assertIsNone(periodic_drift.proposal(t,xy,base,name,50.))
        self.assertIsNone(periodic_drift.proposal(t[-30:],xy[-30:],base,"example",50.))
        self.assertIsNone(periodic_drift.proposal(t-250.,xy,base,"example",50.))
