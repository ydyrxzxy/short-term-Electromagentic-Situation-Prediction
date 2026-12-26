"""Release tests for the optional post-V1.0 motion model."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from ctp3.config import COMPETITION_PROFILES, load_config, prediction_config
from ctp3.engines.adaptive import H
from ctp3.engines.refinement import ACTIONS, choose, predict_gains, proposals
from ctp3.io import read_json, write_json
from ctp3.service import run_predict

CONFIGS = Path(__file__).resolve().parents[1]/"configs"
CANDIDATE = CONFIGS/"challenger_v11.json"


def straight(seconds=600):
    t = np.arange(-seconds,1.,2.)
    xy = np.column_stack([6*t, 0*t])
    base = np.column_stack([-4*H, 0*H])
    return t, xy, base


class RefinementTests(TestCase):
    def test_export_float64_thresholds(self):
        # Float32 comparisons can round the threshold up to exactly 1.
        trees = [[[0, 1.-1.e-9, 2],[-1, 0.],[-1, 1.]]]
        np.testing.assert_equal(predict_gains(np.array([1.]), trees), [1.])

    def test_artifact_and_constraints(self):
        t,xy,base = straight()
        cfg = load_config(CANDIDATE)
        self.assertTrue(cfg.get("refinement.loaded"))
        options = proposals(t,xy,xy[-1],base,"return_to_dwell",50.)
        path,action = choose(options,cfg.get("track.refinement_model"))
        self.assertEqual(action, "refined_cruise")
        np.testing.assert_allclose(path[:,0],6*H)
        for trial in options[1]:
            steps = np.diff(np.vstack([xy[-1],trial]),axis=0)
            self.assertLessEqual(np.linalg.norm(steps,axis=1).max(),250.000001)

    def test_rotation_and_translation_invariance(self):
        t,xy,base = straight()
        xy[50:54] += [800,300]
        x,paths,eligible,evidence = proposals(t,xy,xy[-1],base,"return_to_dwell",50.)
        rot = np.array([[0.,-1.],[1.,0.]])
        shift = np.array([-2000.,456.])
        z,others,allowed,stable = proposals(t,xy@rot+shift,shift,base@rot+shift,"return_to_dwell",50.)
        np.testing.assert_allclose(x,z,atol=1.e-8)
        np.testing.assert_allclose(paths@rot+shift,others,atol=1.e-8)
        np.testing.assert_array_equal(eligible,allowed)
        np.testing.assert_array_equal(evidence,stable)

    def test_no_long_projection_from_short_or_reversing_history(self):
        t,xy,base = straight(100)
        opts = proposals(t,xy,xy[-1],base,"return_to_dwell",50.)
        self.assertEqual([a for a,ok in zip(ACTIONS,opts[3]) if ok],["short_course"])
        t,xy,base = straight()
        xy[:,0] = 6*(150-abs((t+150)%300-150))
        # Current leg has a consistent velocity, earlier legs go both ways.
        opts = proposals(t,xy,xy[-1],base,"return_to_dwell",50.)
        self.assertFalse(opts[3].any())

    def test_protected_paths_and_stale_observations(self):
        t,xy,base = straight()
        for basis in ("confirmed_site_change","revisited_site","harmonic_holdout","fallback_hold"):
            self.assertIsNone(proposals(t,xy,xy[-1],base,basis,50.))
        self.assertIsNone(proposals(t-100,xy,xy[-1],base,"return_to_dwell",50.))

    def test_vetoes_and_invalid_model_scores(self):
        t,xy,base = straight()
        opts = proposals(t,xy,xy[-1],base,"return_to_dwell",50.)
        model = load_config(CANDIDATE).get("track.refinement_model")
        self.assertIsNone(choose(opts,dict(model,margin=2.)))
        self.assertIsNone(choose((opts[0]+100,*opts[1:]),model))
        with self.assertRaisesRegex(ValueError,"invalid refinement scores"):
            choose(opts,dict(model,trees=[[[-1,1.,2.]]]))


class ChallengerTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.h = self.root/"history"
        write_json(self.h/"field.json",{"grids":[{"grid_id":str(i),"values":[i]*10} for i in range(5)]})
        write_json(self.h/"occupancy.json",{"channel":[{"source_id":"a","occupancy":34}]})
        # Interrupted stationary period followed by sustained travel.
        self.points = [{"t":t,"x":max(0,t-280)*6,"y":0} for t in range(0,601,2)]
        write_json(self.h/"track.json",{"tracks":[{"source_id":"a","points":self.points}]})

    def test_rollback_preserves_v1_model_and_public_bytes(self):
        self.assertEqual(COMPETITION_PROFILES["v11"],CANDIDATE.name)
        self.assertFalse(prediction_config(self.h).get("refinement.loaded"))
        cfg = self.root/CANDIDATE.name
        cfg.write_bytes(CANDIDATE.read_bytes())
        name = "v1_selectors.json"
        (self.root/name).write_bytes((CONFIGS/name).read_bytes())
        (self.root/"v11_motion.json").write_text("{}",encoding="utf8")
        result = run_predict(self.h,self.root/"broken",config_path=cfg)
        self.assertEqual(result["manifest"]["disabled_models"],["refinement"])
        self.assertEqual(result["manifest"]["selector_tasks"],["occupancy","track"])
        run_predict(self.h,self.root/"v1")
        with ZipFile(self.root/"broken/task3.zip") as a, ZipFile(self.root/"v1/task3.zip") as b:
            for item in a.namelist():
                self.assertEqual(a.read(item),b.read(item))
        (self.root/name).write_text("{}",encoding="utf8")
        self.assertFalse(load_config(cfg).get("refinement.loaded"))

    def test_runtime_failure_keeps_original_track(self):
        with patch("ctp3.engines.refinement.proposals",side_effect=FloatingPointError("invalid fit")):
            failed = run_predict(self.h,self.root/"failed",config_path=CANDIDATE)
        original = run_predict(self.h,self.root/"old")
        self.assertEqual(failed["manifest"]["runtime_fallbacks"],{"track":["a"]})
        self.assertEqual(failed["predictions"]["track"],original["predictions"]["track"])

    def test_official_export_and_real_model_activation(self):
        result = run_predict(self.h,self.root/"run",config_path=CANDIDATE)
        self.assertIn("refinement",result["manifest"]["model_hashes"])
        self.assertFalse(result["manifest"]["fallback_used"])
        self.assertEqual(result["manifest"]["refined_tracks"],["a"])
        payload = read_json(self.root/"run/official/pred_track.json")
        self.assertEqual([p["t"] for p in payload["tracks"][0]["points"]], list(range(600,901,5)))
        self.assertEqual(payload["tracks"][0]["points"][-1]["x"],3720)
