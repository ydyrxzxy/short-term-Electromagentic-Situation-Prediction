"""Regression and deployment checks for the RC2 short-horizon model."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from ctp3.config import load_config
from ctp3.engines.near_term import ACTIONS, END, H, choose, proposals, reconnect
from ctp3.io import write_json
from ctp3.service import run_predict

CONFIGS = Path(__file__).resolve().parents[1]/"configs"
RC1 = CONFIGS/"challenger_v11.json"
RC2 = CONFIGS/"challenger_rc2.json"


class NearTermTests(TestCase):
    def setUp(self):
        self.t = np.arange(-90.,1.,2.)
        self.xy = np.column_stack([6*self.t,0*self.t])
        self.base = np.column_stack([-5*H,0*H])

    def test_join_is_reachable_and_tail_is_identical(self):
        rng = np.random.default_rng(500)
        for _ in range(100):
            anchor = rng.normal(0,500,2)
            angle = rng.uniform(-np.pi,np.pi,len(H))
            steps = np.column_stack([np.cos(angle),np.sin(angle)])*rng.uniform(0,250,(len(H),1))
            base = anchor + np.cumsum(steps,axis=0)
            prefix = rng.normal(0,3000,(END,2))
            path = reconnect(base,anchor,prefix,50.)
            self.assertTrue(np.isfinite(path).all())
            self.assertLessEqual(np.max(np.linalg.norm(
                np.diff(np.vstack([anchor,path]),axis=0),axis=1)),250.000001)
            np.testing.assert_array_equal(path[END-1:],base[END-1:])

    def test_rotation_and_translation(self):
        omega = .017
        points = 6/omega*np.column_stack([np.sin(omega*self.t),1-np.cos(omega*self.t)])
        x,paths,valid,reliable = proposals(self.t,points,points[-1],self.base,"return_to_dwell",50.)
        self.assertTrue(valid[ACTIONS.index("curve")])
        rotate = np.array([[0.,-1.],[1.,0.]])
        offset = np.array([800.,2300.])
        z,other,mask,allowed = proposals(self.t,points@rotate+offset,offset,
                                 self.base@rotate+offset,"return_to_dwell",50.)
        self.assertEqual(reliable,allowed)
        np.testing.assert_allclose(z,x,atol=1.e-8)
        np.testing.assert_allclose(other,paths@rotate+offset,atol=1.e-8)
        np.testing.assert_array_equal(valid,mask)

    def test_no_weak_or_stale_evidence(self):
        for basis in ("confirmed_site_change","confirmed_stop","refined_cruise","harmonic_holdout"):
            self.assertIsNone(proposals(self.t,self.xy,self.xy[-1],self.base,basis,50.))
        for t in (self.t-21,self.t[-8:]):
            p = self.xy[-len(t):]
            self.assertIsNone(proposals(t,p,p[-1],self.base,"return_to_dwell",50.))

    def test_two_interleaved_routes_veto_even_a_consistent_fit(self):
        xy = self.xy.copy()
        xy[-2::-2,1] += 500
        opts = proposals(self.t,xy,xy[-1],self.base,"return_to_dwell",50.)
        self.assertTrue(opts[2][ACTIONS.index("continue")])
        self.assertFalse(opts[3])
        self.assertIsNone(choose(opts,load_config(RC2).get("track.near_model")))

    def test_invalid_action_and_margin(self):
        opts = proposals(self.t,self.xy,self.xy[-1],self.base,"return_to_dwell",50.)
        model = load_config(RC2).get("track.near_model")
        self.assertIsNone(choose((*opts[:3],False),model))
        path, action = choose(opts,model)
        self.assertEqual(action,"near_continue")
        np.testing.assert_array_equal(path[END-1:], self.base[END-1:])
        self.assertIsNone(choose(opts,dict(model,margin=1.e6)))
        self.assertIsNone(choose((opts[0]+100,*opts[1:]),model))
        with self.assertRaisesRegex(ValueError,"invalid near-term scores"):
            choose(opts,dict(model,trees=[[[-1,1,2]]]))


class DeploymentTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.h = self.root/"history"
        write_json(self.h/"field.json",{"grids":[{"grid_id":str(i),"values":[i]*10} for i in range(5)]})
        write_json(self.h/"occupancy.json",{"channel":[{"source_id":"s","occupancy":37}]})
        write_json(self.h/"track.json",{"tracks":[{"source_id":"s","points":[
            {"t":i,"x":max(0,i-560)*8,"y":0} for i in range(0,601,2)]}]})

    def test_release_profile_switches_only_the_near_segment(self):
        write_json(self.h/"track.json",{"tracks":[{"source_id":"s","points":[
            {"t":i,"x":max(0,i-570)*10,"y":0} for i in range(0,601,2)]}]})
        old = run_predict(self.h,self.root/"old",config_path=RC1)
        new = run_predict(self.h,self.root/"new",config_path=RC2)
        self.assertEqual(new["manifest"]["near_term_tracks"],["s"])
        self.assertFalse(new["manifest"]["runtime_fallbacks"])
        a, b = [r["predictions"]["track"][0] for r in (old,new)]
        self.assertEqual(b["rc1_basis"],a["basis"])
        self.assertEqual(b["basis"],"near_continue")
        self.assertNotEqual(a["points"][:END-1],b["points"][:END-1])
        self.assertEqual(a["points"][END-1:],b["points"][END-1:])

    def test_missing_near_term_model_reverts_to_rc1(self):
        for f in [RC2,CONFIGS/"v11_motion.json",CONFIGS/"v1_selectors.json"]:
            (self.root/f.name).write_bytes(f.read_bytes())
        result = run_predict(self.h,self.root/"bad",config_path=self.root/RC2.name)
        old = run_predict(self.h,self.root/"old",config_path=RC1)
        self.assertEqual(result["manifest"]["disabled_models"],["near_term"])
        self.assertEqual(result["predictions"]["track"],old["predictions"]["track"])
        (self.root/"rc2_near.json").write_bytes((CONFIGS/"rc2_near.json").read_bytes())
        (self.root/"v11_motion.json").write_bytes(b"{}")
        disabled = load_config(self.root/RC2.name)
        self.assertFalse(disabled.get("near_term.loaded"))

    def test_runtime_fault_is_visible(self):
        with patch("ctp3.engines.near_term.proposals",side_effect=ValueError("bad motion")):
            failed = run_predict(self.h,self.root/"failed",config_path=RC2)
        old = run_predict(self.h,self.root/"old",config_path=RC1)
        self.assertEqual(failed["manifest"]["runtime_fallbacks"],{"track":["s"]})
        self.assertEqual(failed["predictions"]["track"],old["predictions"]["track"])
