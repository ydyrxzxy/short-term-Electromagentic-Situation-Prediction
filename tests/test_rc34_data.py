"""Data split invariants for offline training. No measured inputs are required."""
from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]/"scripts"


class InputTests(TestCase):
    def test_check_recording_date(self):
        with patch.object(sys,"path",[str(SCRIPTS),*sys.path]):
            from iq_fluctuations import dates
        np.testing.assert_array_equal(dates(["a/08-27-26-a","a/20260828_b"]),[27,28])
        for name in ("08-29-26-c","20260827_08-28-26-","undated"):
            with self.assertRaises(ValueError):
                dates([name])

    def test_windows_allow_history_gaps_but_require_complete_targets(self):
        with patch.object(sys,"path",[str(SCRIPTS),*sys.path]):
            import receiver_windows
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root/"data_20260827.zip"
            archive.touch()
            def build(drop):
                frames = [dict(file="20260827000000.dp",device=1,
                               signals=[(100,20,3000,0,t*60000,0,50)])
                          for t in range(15) if t!=drop]
                with patch.object(receiver_windows,"frames",return_value=frames):
                    return receiver_windows.extract((archive,root,3,True))
            f,_ = build(5)
            with np.load(root/f,allow_pickle=False) as z:
                self.assertTrue(np.isnan(z["rows"][:,12]).all())
                self.assertTrue(np.isfinite(z["rows"][:,17:]).all())
            with self.assertRaises(ValueError):
                build(12)

    @skipUnless(find_spec("sklearn") and find_spec("scipy"),"optional training dependencies")
    def test_noise_respects_split_and_never_fills_a_gap(self):
        with patch.object(sys,"path",[str(SCRIPTS),*sys.path]):
            from train_utility import augment,load_noise,fit
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            x = np.array([[1,0,.2,0],[3,0,.3,0]]*4)
            x[4:] = np.nan
            np.savez(root/"iq.npz",owner=np.repeat(np.arange(4),2),train=[True,True,False,True],
                     is_wav=[True,False,True,True],values=x)
            np.savez(root/"shr.npz",total=2,used=2,rows=[[27,0,1.,.1],[28,1,2.,.3]])
            noise,report = load_noise(root,27,np.array([27,27,27,28]))
            self.assertEqual(report["iq_train"],4)
            self.assertEqual((len(noise[0]),len(noise[1]),len(noise[2])),(2,2,1))
            values = np.tile([12.,np.nan,54.,np.nan,6.,18.,np.nan,95.,88.,100.],(20,1))
            for field in (True,False):
                a = augment(values,field,noise,np.random.default_rng(1))
                np.testing.assert_array_equal(np.isnan(values),np.isnan(a))
                self.assertLessEqual(np.nanmax(abs(values-a)),6. if field else 15.)
                self.assertTrue(np.all(np.sum(abs(a-values)>0,1)<=2))
            with self.assertRaisesRegex(ValueError,"training dates"):
                fit(np.full((10,22),29.),False,1)
