"""Evidence, outage, package, and fallback checks for V1.1 RC3."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from ctp3.config import load_config
from ctp3.engines.recovery import (_cycle, _limit, ACTIONS, GRID, choose, previous_site,
                                   proposals)
from ctp3.engines.turning import forecast as turn_forecast
from ctp3.io import write_json
from ctp3.service import run_predict

CONFIGS = Path(__file__).resolve().parents[1]/"configs"
RC2 = CONFIGS/"challenger_rc2.json"
RC3 = CONFIGS/"challenger_rc3.json"


class OutageTests(TestCase):
    def test_turn_forecast_and_held_out_motion(self):
        t = np.arange(901.)
        for sign in (-1,1):
            theta = sign*(.032*t - .0000125*t*t)
            route = np.cumsum(8*np.column_stack([np.cos(theta),np.sin(theta)]),axis=0)
            past = route[:541:3].copy()
            times = t[:541:3]-600
            result,method = turn_forecast(times,past,"return_to_dwell",50.)
            self.assertEqual(method,"recovery_turn")
            np.testing.assert_allclose(result,route[600::5],atol=.01)
            # A contradictory recent segment vetoes the earlier turn.
            past[-15:] += 140.
            self.assertIsNone(turn_forecast(times,past,"return_to_dwell",50.))

    def test_turn_requires_continuity(self):
        t = np.arange(-600.,1.,3.)
        xy = np.column_stack([300*np.cos(t/35),300*np.sin(t/35)])
        valid = (t<-150) | (t>-80)
        self.assertIsNone(turn_forecast(t[valid],xy[valid],"return_to_dwell",50.))
        self.assertIsNone(turn_forecast(t,xy,"confirmed_stop",50.))
        self.assertIsNone(turn_forecast(t-110,xy,"return_to_dwell",50.))

    def test_reachability(self):
        rng = np.random.default_rng(23)
        for age in (0.,.1,20.,60.,180.,240.):
            last = rng.normal(0,3000,2)
            path = _limit(rng.normal(0,4000,(61,2)), last, age, 50.)
            self.assertLessEqual(np.linalg.norm(path[0]-last),age*50+1.e-7)
            self.assertLessEqual(np.max(np.linalg.norm(np.diff(path,axis=0),axis=1)),250.000001)

    def test_cycle_matches_outage_phase(self):
        t = np.arange(-540.,1.,3.)
        def route(q):
            return np.column_stack([np.abs(q%180-90)*7,np.zeros(len(q))])
        pred,lag,err,_ = _cycle(t,route(t),GRID+107)
        self.assertAlmostEqual(lag,180.)
        self.assertLess(err,1.e-6)
        np.testing.assert_allclose(pred,route(GRID+107),atol=1.e-6)
        self.assertIsNone(_cycle(t,np.zeros((len(t),2)),GRID))

    def test_switching_requires_repeated_jumps(self):
        t = np.arange(-480.,-59.)
        xy = np.zeros((len(t),2))
        xy[-31:,0] = 700.
        base = np.tile(xy[-1],(60,1))
        self.assertIsNone(previous_site(t,xy,base,"dwell_cluster",50))
        xy[-30:-1:2,0] = 0
        revised,method = previous_site(t,xy,base,"dwell_cluster",50)
        self.assertEqual(method,"recovery_site")
        np.testing.assert_allclose(revised,0.)
        self.assertIsNone(previous_site(t+60,xy,base,"dwell_cluster",50))
        self.assertIsNone(previous_site(t,xy,base,"confirmed_stop",50))

    def test_no_extrapolation_without_evidence(self):
        t = np.arange(-600.,-299.,3.)
        p = np.column_stack([6*t,np.zeros(len(t))])
        base = np.tile(p[-1],(60,1))
        self.assertIsNone(proposals(t,p,p[-1],base,"return_to_dwell",50))
        self.assertIsNone(proposals(t+300,p,p[-1],base,"confirmed_stop",50))
        self.assertIsNone(proposals(t[-12:]+300,p[-12:],p[-1],base,"return_to_dwell",50))

    def test_veto_does_not_promote_runner_up(self):
        x = np.zeros(46)
        x[1] = np.log1p(500.)
        x[10] = np.log1p(60.)
        paths = np.zeros((len(ACTIONS),61,2))
        model = dict(center=x,scale=np.ones(len(x)),margin=.075,
                     trees=[[[-1,.4,.3,0.,0.,0.,0.]]])
        opts = (x,paths,np.ones(len(ACTIONS),dtype=bool))
        self.assertIsNone(choose(opts,model))
        with self.assertRaises(ValueError):
            choose(opts,dict(model,trees=[[[-1,np.nan]]]))


class IntegrationTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.h = self.root/"input"
        write_json(self.h/"field.json",{"grids":[{"grid_id":str(i),"values":[i]*10} for i in range(5)]})
        self.values = [10,20,30,60,90]
        write_json(self.h/"occupancy.json",{"channel":[{"source_id":str(i),"occupancy":a}
                                                  for i,a in enumerate(self.values)]})
        points = [{"t":i,"x":float(8*i+50*np.sin(i/15)),"y":0} for i in range(0,481,3)]
        write_json(self.h/"track.json",{"tracks":[{"source_id":"s","points":points}]})

    def test_delayed_origin_and_aggregate_export(self):
        r = run_predict(self.h,self.root/"out",config_path=RC3)
        self.assertEqual(r["manifest"]["recovery_tracks"],["s"])
        self.assertFalse(r["manifest"]["runtime_fallbacks"])
        track = r["predictions"]["track"][0]
        self.assertEqual(track["rc2_basis"],"return_to_dwell")
        self.assertNotEqual(track["last_observed"]["t_utc"],track["origin_estimate"]["t_utc"])
        with ZipFile(self.root/"out/task3.zip") as z:
            out = json.loads(z.read("pred_track.json"))["tracks"][0]["points"]
            self.assertEqual([p["t"] for p in out],list(range(600,901,5)))
            self.assertAlmostEqual(out[0]["x"],track["origin_estimate"]["east_m"],places=3)
            channels = json.loads(z.read("pred_occupancy.json"))["channel"]
            self.assertEqual([c["occupancy"] for c in channels],self.values)
        old = run_predict(self.h,self.root/"old",config_path=RC2)
        self.assertNotEqual(r["predictions"]["occupancy"],old["predictions"]["occupancy"])

    def test_fault_keeps_rc2_trajectory(self):
        with patch("ctp3.engines.recovery.proposals",side_effect=ValueError("bad model")):
            r = run_predict(self.h,self.root/"out",config_path=RC3)
        old = run_predict(self.h,self.root/"old",config_path=RC2)
        self.assertEqual(r["manifest"]["runtime_fallbacks"],{"track":["s"]})
        self.assertEqual(r["predictions"]["track"],old["predictions"]["track"])

    def test_missing_and_damaged_dependencies(self):
        for p in (RC3,CONFIGS/"v1_selectors.json",CONFIGS/"v11_motion.json",CONFIGS/"rc2_near.json"):
            (self.root/p.name).write_bytes(p.read_bytes())
        cfg = load_config(self.root/RC3.name)
        self.assertFalse(cfg.get("recovery.loaded"))
        self.assertTrue(cfg.get("near_term.loaded"))
        (self.root/"rc3_recovery.json").write_bytes((CONFIGS/"rc3_recovery.json").read_bytes())
        (self.root/"rc2_near.json").write_bytes(b"{}")
        cfg = load_config(self.root/RC3.name)
        self.assertFalse(cfg.get("near_term.loaded"))
        self.assertFalse(cfg.get("recovery.loaded"))
