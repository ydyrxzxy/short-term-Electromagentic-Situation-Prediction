"""Regression tests for train/validation separation and optional model inference."""
import sys
from pathlib import Path
from unittest import TestCase

import numpy as np

from ctp3.engines.selection import adjust_series, guarded_motion, motion_choices, select
from ctp3.engines.track import TrackEngine

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_selectors import CONFIG, fit, history, load_config, partition, track_distance


class SelectorTests(TestCase):
    def test_same_series_cuts_share_one_vote(self):
        def row(label, reward):
            return (label, np.array([0.]), ["baseline", "hold"], [0., reward])
        model = fit([row("one", 1.)]*10 + [row("two", 0.)])
        self.assertAlmostEqual(model["weights"][0][0], .5)

    def test_partitions_and_cutoff(self):
        self.assertEqual(partition("29_0830", False), "date")
        self.assertEqual(partition("28_0855", True), "device")
        self.assertEqual(partition("29_0830", True), "device_date")
        t = np.arange(0,900,5)
        data = np.column_stack([t, 2*t, t])
        def predict():
            ds = history("29_0830", {"example":data}, 600)
            log = {}
            result = TrackEngine(ds, load_config(CONFIG)).predict(ds.origin_utc, candidate_log=log)
            return result, log["example"][0]
        first, features = predict()
        data[t >= 600,1:] = 100000
        second, after = predict()
        self.assertEqual(first, second)
        np.testing.assert_array_equal(features, after)

    def test_geometry_and_stale_fix(self):
        t = np.arange(-300,0,5)
        xy = np.column_stack([2*t,3*t])
        h = np.arange(5,301,5)
        base = np.zeros((len(h),2))
        x, options = motion_choices(t,xy,h,base,50,extended=True,recovery=True)
        y, other = motion_choices(t,xy[:,::-1]+42,h,base+42,50,extended=True,recovery=True)
        np.testing.assert_allclose(x,y)
        for name in options:
            np.testing.assert_allclose(options[name][:,::-1]+42,other[name])
        _, stale = motion_choices(t-80,xy,h,base,50,extended=True)
        np.testing.assert_allclose(stale["linear"], stale["hold"])

    def test_serialized_boundary_required(self):
        points = np.array([[0.,0.,0.],[300.,300.,600.]])
        truth = np.array([[0.,0.,0.],[150.,150.,300.]])
        np.testing.assert_allclose(track_distance(points, truth), 0.)
        points[0,0] = -30.
        with self.assertRaises(ValueError):
            track_distance(points, truth)

    def test_residence_requires_time_coverage_and_return(self):
        t = np.arange(-600, 0)
        xy = np.zeros((600, 2))
        xy[:,0] = np.interp(t, [-600,-400,-200,-20], [0.,0.,500.,0.])
        baseline = np.column_stack([np.arange(1,61)*5, np.zeros(60)])
        options = (None, {"baseline":baseline, "hold":np.zeros_like(baseline)})
        model = {"rule_only":True}
        self.assertEqual(guarded_motion(t,xy,options,model)[1], "revisited_site")
        sparse = (t>=-400) | (t < -585)
        self.assertEqual(guarded_motion(t[sparse],xy[sparse],options,model)[1], "baseline")
        xy[-20:,0] = 150
        self.assertEqual(guarded_motion(t,xy,options,model)[1], "baseline")

    def test_tree_and_distribution_guard(self):
        model = dict(names=["hold"], trees=[[[0,0.,2],[-1,-.1],[-1,.25]]],
                     center=[0.], scale=[1.], margin=.06)
        paths = {"baseline":0, "hold":1}
        for x, expected in [(-1.,0),(1.,1),(9.,0)]:
            self.assertEqual(select((np.array([x]),paths),model)[0], expected)
        model["trees"][0][0][2] = 0
        with self.assertRaises(ValueError):
            select((np.array([1.]),paths),model)

    def test_aggregate_occupancy_does_not_use_minute_model(self):
        forecast = (np.full(5, 40.), .5, "snapshot")
        self.assertEqual(adjust_series("occupancy", [40], forecast, {"unused":True}), forecast)
