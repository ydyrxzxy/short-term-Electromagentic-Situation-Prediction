import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from ctp3.config import load_config
from ctp3.competition import pack
from ctp3.engines.adaptive import (H, align_start, bounded, imm_velocity, recover_course,
                                   repeat_path, supported, vertical)
from ctp3.engines.radio import duration_duty, predict_radio
from ctp3.service import run_predict
from ctp3.io import read_json, write_json

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT/"configs/official_pipeline.json"


class AdaptiveTests(TestCase):
    def test_recent_course_needs_a_matching_holdout(self):
        t = np.arange(-105., 1., 3.)
        xy = np.column_stack([7*t, -2*t])
        xy[4] += 900
        backwards = np.column_stack([-5*H, H])
        result = recover_course(t, xy, backwards, 50)
        np.testing.assert_allclose(result[:6], np.column_stack([7*H, -2*H])[:6])
        np.testing.assert_allclose(result[14:], backwards[14:])
        self.assertIsNone(recover_course(t-30, xy, backwards, 50))
        xy[-6:] = xy[-7]
        self.assertIsNone(recover_course(t, xy, backwards, 50))

    def test_unconfirmed_return_cannot_teleport_after_outage(self):
        t = np.arange(-100., 1., 1.)
        xy = np.column_stack([4*t, 0*t])
        path = np.full((60,2), -1000.)
        for age in [0, 1, 60]:
            result, boundary = align_start(t-age, xy, path, "residence_filter", 50, 3)
            self.assertIsNone(boundary)
            steps = np.linalg.norm(np.diff(np.vstack([xy[-1],result]),axis=0),axis=1)
            self.assertLessEqual(steps.max(), 250.00001)
            if age <= 1:
                self.assertLessEqual(np.linalg.norm(result[0]-[20,0]), 15*(age+2.5)+1.e-6)

    def test_conflicts_do_not_disable_unrelated_motion_holdouts(self):
        # One conflicting time early in the history, one repeated matching fix.
        t = np.sort(np.r_[np.arange(-600., 1., 5.), -550, -500])
        xy = np.zeros((len(t),2))
        xy[np.searchsorted(t,-550)] = 2000
        def candidates(a, b, base, speed):
            self.assertTrue((np.diff(a)>0).all())
            self.assertEqual(np.max(abs(b)),0)
            return base, "baseline", (None, [np.full_like(base,500),np.zeros_like(base)])
        with patch("ctp3.engines.adaptive.candidates",side_effect=candidates):
            choice = supported(t,xy,np.ones(60,int),50.)
        self.assertTrue(choice[:18].all())

    def test_filter_irregular_velocity_and_stop(self):
        t=np.arange(-100,1,4,dtype=float)
        t[1::2]+=.6
        xy=np.column_stack([3*t,-2*t])
        v,prob,noise=imm_velocity(t,xy)
        np.testing.assert_allclose(v,[3,-2],atol=.1)
        self.assertAlmostEqual(prob.sum(),1.)
        self.assertGreater(noise,0.)
        stopped=xy.copy()
        stopped[-10:]=xy[-10]
        end,_,_=imm_velocity(t,stopped)
        self.assertLess(np.linalg.norm(end),.1)

    def test_repeat_uses_only_complete_laps(self):
        t=np.arange(-600.,1,5)
        def points(x):
            return np.column_stack([120*np.cos(x*np.pi/60),80*np.sin(x*np.pi/60)])
        np.testing.assert_allclose(repeat_path(t,points(t),H),points(H),atol=1.e-6)
        self.assertIsNone(repeat_path(t[-22:],points(t[-22:]),H))
        self.assertIsNone(repeat_path(t,np.column_stack([t,t]),H))

    def test_no_extrapolation_across_gaps_and_speed_limit(self):
        t=np.arange(-60.,1.,5.)
        p=np.column_stack([t,3*t])
        mask=supported(t,p,np.full(60,3),50.)
        self.assertFalse(mask.any())
        path=bounded(np.column_stack([100*H,H]),np.zeros(2),10.)
        steps=np.linalg.norm(np.diff(np.vstack([np.zeros(2),path]),axis=0),axis=1)
        self.assertLessEqual(steps.max(),50.000001)

    def test_height_requires_recent_trend_and_credible_range(self):
        t=np.arange(-90.,1,5)
        y=30+(t+90)*.5
        path=vertical(t,y,H,75)
        self.assertGreater(path[-1],75)
        self.assertLessEqual(path[-1],100)
        self.assertEqual(vertical(t-60,y,H,75),[75]*len(H))
        self.assertEqual(vertical(t,y-1200,H,-1125),[-1125]*len(H))
        self.assertEqual(vertical(t,[None]*len(t),H,None),[None]*len(H))

    def test_sparse_minutes_and_snapshot_preserved(self):
        model=load_config(DEFAULT).get("occupancy.radio_model")
        original=(np.full(5,50.),3.,"test")
        self.assertIs(predict_radio("occupancy",[50],[0],original,model),original)
        self.assertIs(predict_radio("occupancy",np.arange(10),np.arange(-10,0),original,model),original)
        self.assertIsNone(duration_duty(np.full(10,50)))
        duty=duration_duty(np.array([10,10,90,90,10,10,90,90,10,10]))
        self.assertEqual(len(duty),5)
        self.assertTrue(np.all((10<=duty)&(duty<=90)))

    def test_verified_weights_and_fallback(self):
        cfg=load_config(DEFAULT)
        self.assertTrue(cfg.get("selectors.loaded"))
        self.assertIsNone(cfg.get("field.radio_model"))
        self.assertTrue(cfg.get("track.gain_model.trees"))
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            cfgpath=root/"local.json"
            cfgpath.write_bytes(DEFAULT.read_bytes())
            self.assertFalse(load_config(cfgpath).get("selectors.loaded"))
            (root/"v1_selectors.json").write_text("{}",encoding="utf-8")
            self.assertIn("mismatch",load_config(cfgpath).get("selectors.warning"))
            h=root/"history"
            write_json(h/"field.json",{"grids":[{"grid_id":str(i),"values":[i]*10} for i in range(5)]})
            write_json(h/"occupancy.json",{"channel":[{"source_id":"s","occupancy":25}]})
            write_json(h/"track.json",{"tracks":[{"source_id":"s","points":[
                {"t":t,"x":t,"y":0,"z":20} for t in range(0,601,5)]}]})
            result=run_predict(h,root/"out",config_path=cfgpath)
            self.assertIn("selectors",result["manifest"]["disabled_models"])
            self.assertTrue(result["manifest"]["fallback_used"])
            run_predict(h, root/"robust", config_path=ROOT/"configs/robust_v1.json")
            with ZipFile(root/"out/task3.zip") as actual, ZipFile(root/"robust/task3.zip") as backup:
                for name in actual.namelist():
                    self.assertEqual(actual.read(name), backup.read(name))
            with ZipFile(root/"out/task3.zip") as z:
                track=json.loads(z.read("pred_track.json"))["tracks"][0]
                self.assertEqual([p["t"] for p in track["points"]],list(range(600,901,5)))
            file=root/"out/official/pred_track.json"
            raw=read_json(file)
            raw["tracks"][0]["points"].pop(4)
            write_json(file,raw)
            with self.assertRaisesRegex(ValueError,"incomplete"):
                pack(file.parent,h,1)
