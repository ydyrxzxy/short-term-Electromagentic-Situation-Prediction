"""Regression checks for the optional RC3.1 profile."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from ctp3.config import load_config
from ctp3.engines import calibration, correction
from ctp3.io import write_json
from ctp3.service import run_predict

CONFIGS = Path(__file__).resolve().parents[1]/"configs"
RC3 = CONFIGS/"challenger_rc3.json"
RC31 = CONFIGS/"challenger_rc31.json"


class RadioTests(TestCase):
    def test_complete_minutes_only(self):
        values = np.arange(10.)
        old = (np.ones(5),2.,"robust_level")
        for times in (np.arange(-10,0),np.arange(-9,1)):
            result = calibration.calibrate("field",values,times,old,
                        {"levels":{"active":np.ones((14,5))},"limit":.75})
            np.testing.assert_allclose(result[0],1.75)
        for times in (np.r_[-10,-8:1],np.arange(-11,-1)):
            self.assertIs(calibration.calibrate("field",values,times,old,{}),old)
        for method in ("robust_drift","repeated_cycle","damped_cycle"):
            original = (*old[:2],method)
            self.assertIs(calibration.calibrate("field",values,np.arange(-9,1),original,{}),original)

    def test_agreement_and_clipping(self):
        old = (np.full(5,99.5),1.,"robust_duty")
        def predict(first,second):
            with patch.object(calibration,"_adjust",side_effect=(first,second)):
                return calibration.calibrate("occupancy",np.arange(10.),np.arange(-9,1),old,
                                             {"peer":{},"limit":1.})
        self.assertIs(predict(np.ones(5),-np.ones(5)),old)
        self.assertIs(predict(np.ones(5),None),old)
        np.testing.assert_allclose(predict(np.ones(5),np.ones(5))[0],100.)
        np.testing.assert_allclose(predict(-np.full(5,8.),-np.full(5,3.))[0],98.5)

    def test_invalid_calibration_keeps_rc3(self):
        old = (np.ones(5),1.,"robust_level")
        warnings,failures = [],[]
        out = calibration.guarded("field",np.arange(10.),np.arange(-9,1),old,
                                  {"levels":{"active":[1.]}},"grid",warnings,failures)
        self.assertIs(out,old)
        self.assertTrue(warnings)
        self.assertEqual(failures,["grid"])


class MotionTests(TestCase):
    def test_turn_equivariance_and_speed_limits(self):
        t = np.arange(-590.,-29.,3.)
        a = .031*t+.12*np.sin(t/37.)
        p = 280*np.column_stack([np.cos(a),np.sin(a)])
        base = np.tile(p[-1],(61,1))
        def propose(p,b):
            return correction.turn(t,p,b,"return_to_dwell",50.)
        _,x,paths,enabled = propose(p,base)
        rot = np.array([[0.,-1.],[1.,0.]])
        _,x2,paths2,enabled2 = propose(p@rot+500.,base@rot+500.)
        np.testing.assert_array_equal(enabled,enabled2)
        np.testing.assert_allclose(x,x2,atol=1.e-8)
        np.testing.assert_allclose(paths@rot+500.,paths2,atol=1.e-7)
        self.assertLessEqual(np.linalg.norm(paths[:,0]-p[-1],axis=1).max(),-50*t[-1]+1.e-7)
        self.assertLessEqual(np.linalg.norm(np.diff(paths,axis=1),axis=2).max(),250.00001)

    def test_single_departure_and_protected_routes(self):
        t = np.arange(-600.,0.)
        p = np.zeros((len(t),2))
        p[-4:,0] = 800.
        base = np.zeros((60,2))
        self.assertIsNone(correction.proposals(t,p,p[-1],base,"residence_filter",50.))
        p[1::5,0] = 800.
        for basis in correction.PROTECTED:
            self.assertIsNone(correction.proposals(t,p,p[-1],base,basis,50.))

    def test_alternating_sites_do_not_prove_a_pause(self):
        t = np.arange(-600.,0.,5.)
        p = np.zeros((len(t),2))
        p[::3,0] = 820.
        p[-2:,0] = 820.
        base = np.zeros((61,2))
        opt = correction.site(t,p,base,"near_pause",50.)
        self.assertTrue(correction.ambiguous_pause(opt))
        base[-1] = 500.
        self.assertIsNone(correction.site(t,p,base,"near_pause",50.))


class ProfileTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.h = self.root/"input"
        write_json(self.h/"field.json",{"grids":[{"grid_id":str(i),"values":[-85]*6+[-85.5]*4}
                                                 for i in range(5)]})
        write_json(self.h/"occupancy.json",{"channel":[{"source_id":str(i),"occupancy":8}
                                                       for i in range(5)]})
        t = np.arange(0,560,3)
        theta = .018*t+.4*np.sin(t/65)
        xy = np.cumsum(24*np.column_stack([np.cos(theta),np.sin(theta)]),axis=0)
        turn = [{"t":int(i),"x":float(u),"y":float(v)} for i,(u,v) in zip(t,xy)]
        site = [{"t":i,"x":800 if i%5==1 or i>=597 else 0,"y":0} for i in range(600)]
        write_json(self.h/"track.json",{"tracks":[{"source_id":"site","points":site},
                                                  {"source_id":"turn","points":turn}]})

    def test_trained_weights_and_observation_preservation(self):
        r = run_predict(self.h,self.root/"out",config_path=RC31)
        self.assertEqual(set(r["manifest"]["corrected_tracks"]),{"site","turn"})
        self.assertFalse(r["manifest"]["runtime_fallbacks"])
        site,turn = r["predictions"]["track"]
        self.assertEqual(site["basis"],"corrected_site0")
        self.assertEqual(site["last_observed"]["east_m"],800.)
        self.assertEqual(site["origin_estimate"]["east_m"],0.)
        self.assertTrue(turn["basis"].startswith("corrected_turn"))
        self.assertEqual(r["predictions"]["field"][0]["cells"][0]["basis"],"calibrated_robust_level")

    def test_fault_preserves_rc3(self):
        old = run_predict(self.h,self.root/"old",config_path=RC3)
        with patch.object(correction,"proposals",side_effect=ValueError("invalid model")):
            r = run_predict(self.h,self.root/"out",config_path=RC31)
        self.assertEqual(set(r["manifest"]["runtime_fallbacks"]["track"]),{"site","turn"})
        self.assertEqual(r["predictions"]["track"],old["predictions"]["track"])

    def test_unverified_weights_disable_all_new_models(self):
        for name in (RC31.name,"v1_selectors.json","v11_motion.json","rc2_near.json","rc3_recovery.json"):
            (self.root/name).write_bytes((CONFIGS/name).read_bytes())
        old = run_predict(self.h,self.root/"old",config_path=RC3)
        r = run_predict(self.h,self.root/"out",config_path=self.root/RC31.name)
        self.assertEqual(r["manifest"]["disabled_models"],["correction"])
        for task in ("track","field","occupancy"):
            self.assertEqual(r["predictions"][task],old["predictions"][task])
        (self.root/"rc31_models.json").write_bytes(b"{}")
        cfg = load_config(self.root/RC31.name)
        self.assertTrue(cfg.get("recovery.loaded"))
        self.assertFalse(cfg.get("correction.loaded"))
        (self.root/"rc31_models.json").write_bytes((CONFIGS/"rc31_models.json").read_bytes())
        (self.root/"rc3_recovery.json").write_bytes(b"{}")
        cfg = load_config(self.root/RC31.name)
        self.assertFalse(cfg.get("recovery.loaded"))
        self.assertFalse(cfg.get("correction.loaded"))
