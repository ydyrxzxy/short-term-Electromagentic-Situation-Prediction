"""Generalization, measurement semantics and failure handling for RC3.2."""
from datetime import datetime,timezone,timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from ctp3.adapters.legacy_csv import _canonical_field
from ctp3.calibration import FieldCalibrator
from ctp3.config import load_config
from ctp3.engines import departure,receiver
from ctp3.engines.field import FieldEngine
from ctp3.engines.short_window import field_forecast,duty_forecast
from ctp3.schema import CanonicalDataset,FieldRecord,TargetCell
from ctp3.service import run_predict

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT/"configs"
RC32 = CONFIGS/"challenger_rc32.json"
RC31 = CONFIGS/"challenger_rc31.json"


class ReceiverTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(RC32)
        cls.y = np.array([23.,25.,23.5,22.,21.,24.,25.,23.,24.,24.5])
        cls.times = np.arange(-9,1)

    def test_real_units_and_independence_of_absolute_level(self):
        # Synthetic paired calibration checks the interface, not a physical offset.
        cal = FieldCalibrator.fit_linear([10,20,30],[-70,-60,-50],input_unit="dBμV",receiver_id="B")
        origin = datetime(2026,1,1,tzinfo=timezone.utc)
        def predict(table,device,future):
            ds = CanonicalDataset(origin_utc=origin)
            ds.target_cells = [TargetCell("grid",0.,0.)]
            for minute,v in zip(np.arange(-9,2),np.r_[self.y,future]):
                value,unit = _canonical_field(v,"dBμV",device,90000000,table)
                ds.field.append(FieldRecord(origin+timedelta(minutes=int(minute)),"grid",0.,0.,
                                value,unit,v,"dBμV",receiver_id=device))
            ds.field_unit = unit
            ds.field_unit_status = "calibrated" if table else "uncalibrated"
            result = FieldEngine(ds,self.cfg).predict(origin)
            self.assertEqual(result["field_unit"],"dBV/m" if table else "dBμV")
            self.assertEqual(result["unit_status"],ds.field_unit_status)
            cells = [b["cells"][0] for b in result["blocks"]]
            self.assertTrue(all(c["basis"]=="receiver_robust_level" for c in cells))
            return np.array([c["p50"] for c in cells])
        baseline = predict(None,"A",0.)
        np.testing.assert_allclose(predict(None,"other",500.),baseline,atol=1.e-6)
        np.testing.assert_allclose(predict(cal,"B",-100.),baseline-80.,atol=1.e-5)

    def test_model_requires_complete_recent_data(self):
        old = (np.ones(5),1.,"previous")
        raw = field_forecast(self.y)
        for times in (np.arange(-11,-1),np.r_[-10,-8:1]):
            self.assertIs(receiver.forecast(self.y,times,raw,old,{},True),old)
        self.assertIs(receiver.forecast(self.y[:-2],self.times[:-2],raw,old,{},False),old)
        self.assertIs(receiver.forecast([41.],[0],raw,old,{},False),old)
        protected = (np.ones(5),1.,"duration_cycle")
        self.assertIs(receiver.forecast(self.y,self.times,protected,old,{},False),protected)

    def test_occupancy_and_gain_floor(self):
        model = self.cfg.get("occupancy.receiver_model")
        for y in (self.y,100-self.y,np.zeros(10),np.full(10,100.),np.linspace(0,100,10)):
            old = duty_forecast(y)
            out = receiver.forecast(y,self.times,old,old,model,False)
            self.assertTrue(np.all((out[0]>=0)&(out[0]<=100)))
            self.assertLessEqual(np.max(abs(out[0]-old[0])),15.000001)
        raw = duty_forecast(self.y)
        with patch.object(receiver,"predict_gains",return_value=np.zeros(15)):
            self.assertIs(receiver.forecast(self.y,self.times,raw,None,model,False),raw)

    def test_invalid_weights_restore_previous_result(self):
        raw = field_forecast(self.y)
        old = (np.full(5,21.),.5,"rc31")
        warnings,failures = [],[]
        with patch.object(receiver,"predict_gains",return_value=np.full(15,np.nan)):
            result = receiver.guarded_receiver(self.y,self.times,raw,old,{"trees":[]},True,
                                               "grid",warnings,failures)
        self.assertIs(result,old)
        self.assertTrue(warnings)
        self.assertEqual(failures,["grid"])


class MotionTests(TestCase):
    def test_limited_rejoin_and_true_stop(self):
        t = np.arange(-600.,0.)
        xy = np.column_stack([np.maximum(0,t+75.)*8.,np.zeros(len(t))])
        base = np.zeros((60,2))
        base[:3,0] = [400.,200.,0.]
        self.assertIsNone(departure.proposals(t,xy,xy[-1],base,"residence_filter",50.))
        xy[::5] = [900.,-700.]
        self.assertIsNone(departure.proposals(t,xy,xy[-1],base,"confirmed_stop",50.))
        features,paths = departure.proposals(t,xy,xy[-1],base,"residence_filter",50.)
        self.assertTrue(np.isfinite(features).all())
        for path in paths:
            self.assertLessEqual(np.max(np.linalg.norm(np.diff(path,axis=0),axis=1)),250.00001)
            self.assertLessEqual(np.linalg.norm(path[0]-xy[-1]),50.00001)
            np.testing.assert_array_equal(path[12:],base[11:])

    def test_malformed_gains_rejected(self):
        model = dict(center=[0.],scale=[1.],margin=.02,trees=[[[-1,np.nan,0.,0.]]])
        with self.assertRaises(ValueError):
            departure.choose((np.zeros(1),np.zeros((3,61,2))),model)

    def test_uncertain_identity_preserves_near_term(self):
        times = np.arange(-600.,0.)
        p = np.zeros((len(times),2))
        p[-90:,0] = np.arange(90)*8.
        p[::5] = [1100.,900.]
        origin = p[-1]
        path = origin+np.column_stack([np.arange(1,61)*40.,np.zeros(60)])
        ref = np.zeros_like(path)
        revised = departure.uncertain_tail(times,p,origin,path,ref,50.)
        np.testing.assert_allclose(revised[1:18],path[:17])
        np.testing.assert_allclose(revised[-1],ref[-1])
        self.assertLessEqual(np.linalg.norm(np.diff(revised,axis=0),axis=1).max(),250.00001)
        p[-60:] = origin
        self.assertIsNone(departure.uncertain_tail(times,p,origin,path,ref,50.))


class ProfileTests(TestCase):
    def test_bad_transfer_hash_keeps_rc31(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in (RC32.name,"v1_selectors.json","v11_motion.json","rc2_near.json",
                         "rc3_recovery.json","rc31_models.json"):
                (root/name).write_bytes((CONFIGS/name).read_bytes())
            (root/"rc32_models.json").write_bytes(b"{}")
            h = ROOT/"data/demo_input"
            r = run_predict(h,root/"out",config_path=root/RC32.name)
            self.assertEqual(r["manifest"]["disabled_models"],["transfer"])
            old = run_predict(h,root/"previous",config_path=RC31)
            for task in ("track","field","occupancy"):
                self.assertEqual(r["predictions"][task],old["predictions"][task])
            (root/"rc32_models.json").write_bytes((CONFIGS/"rc32_models.json").read_bytes())
            (root/"rc31_models.json").write_bytes(b"{}")
            self.assertFalse(load_config(root/RC32.name).get("transfer.loaded"))
