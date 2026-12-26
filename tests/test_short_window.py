import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from ctp3.adapters.legacy_csv import _canonical_field
from ctp3.calibration import FieldCalibrator
from ctp3.competition import pack
from ctp3.config import load_config
from ctp3.engines.motion_selection import choose_course
from ctp3.engines.short_window import duty_forecast, field_forecast, motion_forecast
from ctp3.io import read_json, write_json
from ctp3.official_scoring import score_official_track, score_official_occupancy
from ctp3.service import run_predict, EngineError
from ctp3.timeutil import parse_time

ROOT = Path(__file__).resolve().parents[1]


class ForecastTests(TestCase):
    def test_new_site_requires_continuous_confirmation(self):
        t = np.arange(-600, 1, 5)
        xy = np.zeros((len(t), 2))
        xy[-5:,0] = 400
        path, method = motion_forecast(t, xy, [5, 300])
        self.assertEqual(method, "confirmed_stop")
        np.testing.assert_allclose(path[:,0], 400.)
        xy[-3,0] = 0
        self.assertNotEqual(motion_forecast(t, xy, [5, 300])[1], "confirmed_stop")

    def test_duration_cycle_respects_gaps_and_phase(self):
        y = [10, 10, 90, 90, 10, 10, 90, 90, 10]
        path, _, method = duty_forecast(y)
        self.assertEqual(method, "duration_cycle")
        np.testing.assert_allclose(path, [10, 90, 90, 10, 10])
        self.assertNotEqual(duty_forecast(y, times=[-9,-8,-7,-6,-4,-3,-2,-1,0])[2], method)

    def test_validated_turn_and_stale_fallback(self):
        t = np.arange(-600, 1, 5)
        h = np.array([5, 35, 140, 300])
        def orbit(times):
            return 200 * np.column_stack([np.cos(.05*times), np.sin(.05*times)])
        fallback = np.zeros((len(h), 2))
        path, method = choose_course(t, orbit(t), h, fallback)
        self.assertEqual(method, "turn")
        np.testing.assert_allclose(path, orbit(h), atol=2)
        self.assertIsNone(choose_course(t-120, orbit(t), h, fallback)[1])

    def test_sparse_horizon_keeps_validated_straight_course(self):
        t = np.arange(-600, 1, 5)
        h = np.array([200, 290])
        xy = np.column_stack([10*t, 0*t])
        path, name = choose_course(t, xy, h, np.zeros((2, 2)))
        self.assertEqual(name, "linear")
        np.testing.assert_allclose(path[:, 0], 10*h)

    def test_trend_cycle_and_impulse(self):
        np.testing.assert_allclose(field_forecast(np.arange(10))[0], np.arange(10,15))
        np.testing.assert_allclose(field_forecast([4,12]*5)[0], [4,12,4,12,4])
        np.testing.assert_allclose(field_forecast([50]*9+[90])[0], 50)

    def test_chain_and_gap(self):
        y = [0,100]*5
        path, _, method = duty_forecast(y)
        self.assertEqual(method, "markov_duty")
        self.assertLess(path[0], path[1])
        self.assertTrue(np.all((path>=0)&(path<=100)))
        self.assertNotEqual(duty_forecast(y, times=np.arange(-10,0))[2], method)
        for v in (0,100):
            np.testing.assert_allclose(duty_forecast([v], prior=50)[0], v)

    def test_periodic_holdout(self):
        t = np.arange(-600, 1, 5)
        future = np.arange(5, 301, 5)
        def curve(x):
            return np.column_stack([160*np.sin(x/180*2*np.pi), 190*np.cos(x/230*2*np.pi)])
        pred, method = motion_forecast(t, curve(t), future)
        self.assertEqual(method, "harmonic_holdout")
        self.assertLess(np.max(np.linalg.norm(pred-curve(future),axis=1)), 30)

    def test_straight_and_speed_limit(self):
        t = np.arange(-300, 1, 5)
        path, _ = motion_forecast(t, np.column_stack([t*10,t*0]), [5,10,15], max_speed=5)
        np.testing.assert_allclose(path[:,0], [25,50,75])
        with self.assertRaises(ValueError):
            motion_forecast([1], [[0,0]], [5])

    def test_inbound_leg(self):
        t = np.arange(-180,1,5)
        xy = np.column_stack([-abs(t+35)*5,t*0])
        path, mode = motion_forecast(t,xy,[5,60,120])
        self.assertEqual(mode,"corridor_reversal")
        np.testing.assert_allclose(path[:,0],[-200,-475,-725])

    def test_local_orbit_after_transition(self):
        t = np.arange(-600,1,5)
        xy = np.column_stack([170*np.cos(t*2*np.pi/150),120*np.sin(t*2*np.pi/150)])
        xy[t < -350] += 800
        path, mode = motion_forecast(t, xy, [5,150,300])
        self.assertEqual(mode,"recent_harmonic")
        self.assertLess(np.linalg.norm(path[-1]-xy[-1]), 30)

    def test_short_loop_after_transition(self):
        t = np.arange(-600, 1, 5)
        h = np.arange(5, 301, 5)
        def orbit(s):
            return 120*np.column_stack([np.cos(s*np.pi/50), np.sin(s*np.pi/50)])
        xy = orbit(t)
        xy[t < -170] += 900
        path, mode = motion_forecast(t, xy, h)
        self.assertEqual(mode, "phase_replay")
        self.assertLess(np.max(np.linalg.norm(path-orbit(h), axis=1)), 10)

    def test_pause_before_return_requires_continuous_fixes(self):
        t = np.arange(-200, 1, 5)
        xy = np.column_stack([np.minimum(t+200, 180)*8, t*0])
        h = [5, 30, 180, 300]
        path, mode = motion_forecast(t, xy, h, hub=np.zeros(2))
        self.assertEqual(mode, "paused_return")
        np.testing.assert_allclose(path[:2, 0], 1440)
        self.assertLess(np.linalg.norm(path[-1]), 1)
        keep = (t <= -20) | (t == 0)
        self.assertNotEqual(motion_forecast(t[keep], xy[keep], h, hub=np.zeros(2))[1],
                            "paused_return")

    def test_repeated_spikes_before_downsampling(self):
        t = np.arange(-600,1)
        xy = np.zeros((len(t),2))
        xy[::5] = 500
        path, mode = motion_forecast(t,xy,[5,10,60])
        self.assertEqual(mode,"residence_filter")
        np.testing.assert_allclose(path[-1],0.)
        self.assertLessEqual(np.linalg.norm(path[0]-xy[-1]),250.01)

    def test_three_dimensions_and_id_authority(self):
        def track(sid, z):
            return {"tracks":[{"source_id":sid, "points":[{"t":30,"x":0,"y":0,"z":z}]}]}
        self.assertEqual(score_official_track(track("a",0),track("b",0))["normalized_5"], 0)
        self.assertEqual(score_official_track(track("a",0),track("a",200))["normalized_5"], 2.5)

    def test_strict_boundaries(self):
        def channels(offsets):
            return {"channel":[{"source_id":str(i),"occupancy":10.1+v} for i,v in enumerate(offsets)]}
        self.assertAlmostEqual(score_official_occupancy(channels([3,5,10]),channels([0]*3))["total_points"],0.4)

    def test_calibration_requires_unit_match(self):
        for unit in ("dBm", "dBμV"):
            cal = FieldCalibrator.fit_linear([10,20,30], [-70,-60,-50], input_unit=unit)
            value, out = _canonical_field(20, "dBμV", "rx", 100e6, cal)
            self.assertEqual(out, "dBV/m" if unit=="dBμV" else "dBμV")
            self.assertAlmostEqual(value, -60 if unit=="dBμV" else 20)


class DeliveryTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.h = self.root/"history"
        self.config = load_config(ROOT/"configs/official_pipeline.json")
        write_json(self.h/"field.json", {"grids":[{"grid_id":str(i), "values":list(range(10))}
                                                for i in range(5)]})
        write_json(self.h/"occupancy.json", {"channel":[{"source_id":"a","occupancy":50}]})
        write_json(self.h/"track.json", {"tracks":[{"points":[{"t":t,"x":t,"y":0,"z":15}
                                                             for t in range(0,600,5)]}]})
        write_json(self.h/"signals.json", {"signals":[]})

    def predict(self, dest="run", **kw):
        return run_predict(self.h, self.root/dest, config=self.config, **kw)

    def test_implicit_v1_and_explicit_backups(self):
        for name, version in [(None, "ctp3-1.0.0"), ("robust_v1.json", "ctp3-1.0.0-robust"),
                              ("baseline_081.json", "ctp3-0.8.1")]:
            out = self.root/(name or "default")
            result = run_predict(self.h, out, config_path=ROOT/"configs"/name if name else None)
            self.assertEqual(result["manifest"]["engine_version"], version)
            self.assertEqual(result["manifest"]["config_file"], name or "official_pipeline.json")
            self.assertEqual(result["manifest"]["selector_tasks"], [] if name else ["occupancy", "track"])
            self.assertEqual(result["official_submission"]["counts"]["track_points"], 61)
            self.assertTrue((out/"task3.zip").is_file())
        (self.h/"track.json").unlink()
        with self.assertRaises(EngineError):
            run_predict(self.h, self.root/"partial")

    def test_parallel_launcher_profiles_have_distinct_run_directories(self):
        def launch(profile):
            command = [sys.executable, "-X", "utf8", "-B", str(ROOT/"engine/launch.py"),
                       "--history", str(self.h), "--runs-dir", str(self.root/"runs")]
            if profile:
                command += ["--profile", profile]
            result = subprocess.run(command, capture_output=True, encoding="utf-8", timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads(result.stdout.splitlines()[0])
            self.assertFalse(summary["demo_input"])
            self.assertTrue((Path(summary["output_dir"])/"task3.zip").is_file())
            return summary
        with ThreadPoolExecutor(max_workers=3) as pool:
            runs = list(pool.map(launch, [None, "robust", "baseline"]))
        self.assertEqual(len({r["output_dir"] for r in runs}), 3)
        self.assertEqual([r["config_file"] for r in runs],
                         ["official_pipeline.json", "robust_v1.json", "baseline_081.json"])

    def test_id_aliases_survive_export_and_pack_checks(self):
        points = [{"t":t, "x":t, "y":0} for t in range(0, 601, 5)]
        write_json(self.h/"track.json", {"tracks":[{"id":0,"points":points},
                   {"trajectory_id":"b","points":points},{"points":points}]})
        self.predict()
        path = self.root/"run/official/pred_track.json"
        data = read_json(path)
        self.assertEqual({x.get("source_id") for x in data["tracks"]}, {"0","b",None})
        data["tracks"][0]["source_id"] = "unknown"
        write_json(path, data)
        with self.assertRaisesRegex(ValueError, "identifiers"):
            pack(path.parent, self.h, 3)

    def test_terminal_spike_only_on_coherent_single_jump(self):
        def track(name, jump):
            return {"source_id":name, "points":[{"t":t,"x":0 if t < jump else 3000,"y":0}
                                                for t in range(0, 601, 5)]}
        write_json(self.h/"track.json", {"tracks":[track("single",600),track("new_site",580)]})
        result = self.predict()
        self.assertEqual(result["diagnostics"]["track"]["rejected_terminal_ids"], ["single"])
        rows = {r["source_id"]: r["points"] for r in read_json(
            self.root/"run/official/pred_track.json")["tracks"]}
        self.assertEqual({p["x"] for p in rows["single"]}, {0})
        self.assertEqual(rows["new_site"][0]["x"], 3000)
        old = run_predict(self.h,self.root/"old",config_path=ROOT/"configs/baseline_081.json")
        self.assertEqual(old["predictions"]["track"][1]["last_observed"]["east_m"], 3000)

    def test_gap_speed_bound_from_submitted_origin(self):
        write_json(self.h/"track.json", {"tracks":[{"source_id":"a","points":[
            {"t":t,"x":12*t,"y":0} for t in range(0,541,5)]}]})
        result = self.predict()
        row = result["predictions"]["track"][0]
        self.assertEqual(row["last_observed"]["east_m"], 6480)
        self.assertEqual(row["origin_estimate"]["east_m"], 7200)
        self.assertEqual(result["diagnostics"]["track"]["delayed_observations_s"], {"a":60})
        path = read_json(self.root/"run/official/pred_track.json")["tracks"][0]["points"]
        self.assertEqual([p["x"] for p in path], list(range(7200,10801,60)))

    def test_motion_failure_is_isolated_to_one_track(self):
        def forecast(t, xy, *args):
            if xy[0][1] == 0:
                raise np.linalg.LinAlgError("singular")
            return motion_forecast(t, xy, *args)
        write_json(self.h/"track.json", {"tracks":[{"source_id":name,"points":[
            {"t":t,"x":t,"y":y} for t in range(0,601,5)]} for name,y in [("a",0),("b",25)]]})
        with patch("ctp3.engines.short_window.motion_forecast", side_effect=forecast):
            result = self.predict()
        self.assertTrue(result["manifest"]["fallback_used"])
        self.assertEqual(result["manifest"]["runtime_fallbacks"], {"track":["a"]})
        self.assertEqual([tr["points"][-1]["east_m"] for tr in result["predictions"]["track"]], [600,900])

    def test_invalid_selector_output_is_reported_and_finite(self):
        write_json(self.h/"occupancy_minutes.json", {"sources":{"a":[50]*10}})
        self.config.set("occupancy.radio_model", {"center":[0]*14, "scale":[1e6]*14,
                        "trees":[[[-1]+[float("nan")]*6]], "margin":0})
        with patch("ctp3.engines.adaptive.forecast",return_value=(np.zeros((59,2)), "bad")):
            result = self.predict()
        self.assertTrue(result["manifest"]["fallback_used"])
        self.assertEqual(result["manifest"]["runtime_fallbacks"], {"track":["T1"],"occupancy":["a"]})
        self.assertEqual(result["predictions"]["occupancy"][0]["sources"][0]["pct"], 50)
        self.assertEqual(len(result["predictions"]["track"][0]["points"]),60)

    def test_vertical_fault_preserves_horizontal_motion(self):
        with patch("ctp3.engines.adaptive.vertical", return_value=[float("nan")]*60):
            result = self.predict()
        self.assertEqual(result["manifest"]["runtime_fallbacks"], {"track":["T1"]})
        points = result["predictions"]["track"][0]["points"]
        self.assertEqual({p["up_m"] for p in points}, {15})
        self.assertEqual(points[-1]["east_m"], 900)

    def test_duplicate_fixes_do_not_depend_on_input_order(self):
        points = [{"t":t, "x":t, "y":0} for t in range(0, 601, 5)]
        spikes = [{"t":t, "x":2500, "y":2000} for t in [590, 595, 600]]
        for name, rows, extra in [("before", points[:-3]+spikes, points[-3:]),
                                  ("after", points, spikes)]:
            write_json(self.h/"track.json", {"tracks":[{"source_id":"a","points":rows}]})
            write_json(self.h/"track_candidates.json", {"tracks":[{"source_id":"a","points":extra}]})
            self.predict(name)
            pred = read_json(self.root/name/"official"/"pred_track.json")["tracks"][0]
            self.assertAlmostEqual(pred["points"][-1]["x"], 900)
            with ZipFile(self.root/name/"combined.zip") as z:
                self.assertNotIn("track_candidates.json", z.namelist())
                self.assertEqual(json.loads(z.read("track.json"))["tracks"][0]["points"], rows)

    def test_reject_unknown_and_future_candidates(self):
        write_json(self.h/"track.json", {"tracks":[{"source_id":"a","points":[{"t":595,"x":0,"y":0}]}]})
        for source, stamp in [("b", 595), ("a", 601), ("a", -1)]:
            write_json(self.h/"track_candidates.json", {"tracks":[
                {"source_id":source,"points":[{"t":stamp,"x":0,"y":0}]}]})
            with self.assertRaises(EngineError):
                self.predict()

    def test_isolated_auxiliary_spike_does_not_break_straight_path(self):
        write_json(self.h/"track_candidates.json", {"tracks":[
            {"source_id":"a","points":[{"t":592,"x":3000,"y":1500}]}]})
        write_json(self.h/"track.json", {"tracks":[{"source_id":"a","points":[
            {"t":t,"x":t,"y":0} for t in range(0,601,5)]}]})
        result = self.predict()
        self.assertEqual(result["predictions"]["track"][0]["basis"], "confirmed_velocity")

    def test_simultaneous_site_change_needs_two_sided_support(self):
        def track(source, start, end):
            return {"source_id":source, "points":[
                {"t":t, "x":start if t < 599 else end, "y":0} for t in range(500,601)]}
        a = track("a", 0, 500)
        b = track("b", 500, 1000)
        c = track("c", 1000, 0)
        write_json(self.h/"track.json", {"tracks":[a,b]})
        partial = self.predict("partial")["predictions"]["track"]
        self.assertNotIn("confirmed_site_change", [tr["basis"] for tr in partial])
        write_json(self.h/"track.json", {"tracks":[a,b,c]})
        complete = self.predict("complete")["predictions"]["track"]
        self.assertEqual({tr["basis"] for tr in complete}, {"confirmed_site_change"})
        self.assertEqual({tr["source_id"]:tr["points"][-1]["east_m"] for tr in complete},
                         {"a":500, "b":1000, "c":0})

    def test_joint_grid_correction_on_shared_cycle(self):
        grids = [{"grid_id":str(i), "values":[0,6]*5} for i in range(5)]
        grids[0]["values"][5:7] = [16, 10]
        write_json(self.h/"field.json", {"grids":grids})
        result = self.predict()
        self.assertEqual(result["predictions"]["method"]["field"], "shared_grid_change")
        values = read_json(self.root/"run"/"official"/"pred_field.json")["grids"][0]["values"]
        self.assertEqual(values, [0,6,0,6,0])

    def test_strict_package_and_no_reference_dependency(self):
        self.predict()
        for name in ("field","occupancy","track"):
            (self.h/f"pred_{name}.json").write_text("invalid future label")
        self.predict("again")
        with ZipFile(self.root/"run"/"task3.zip") as a, ZipFile(self.root/"again"/"task3.zip") as b:
            self.assertEqual(len(a.namelist()),3)
            for name in a.namelist():
                self.assertEqual(a.read(name), b.read(name))
            t = json.loads(a.read("pred_track.json"))["tracks"][0]
            self.assertNotIn("source_id", t)
            self.assertEqual([t["points"][i]["t"] for i in (0,-1)], [600,900])
            self.assertEqual(json.loads(a.read("pred_field.json"))["grids"][0]["values"],list(range(10,15)))
        with ZipFile(self.root/"run"/"combined.zip") as z:
            self.assertEqual(len(z.namelist()),7)
        self.assertFalse((self.root/"run"/"field_map.html").exists())

    def test_strict_bad_package(self):
        with self.assertRaises(EngineError):
            self.predict(minutes=4)
        with self.assertRaises(EngineError):
            self.predict(require_calibrated=True)
        raw = read_json(self.h/"field.json")
        raw["grids"][1]["grid_id"]="0"
        write_json(self.h/"field.json", raw)
        with self.assertRaises(EngineError):
            self.predict()

    def test_source_series_and_map(self):
        self.config.set("service.target_cells", [{"cell_id":str(i),"east_m":i*100+5,"north_m":125}
                                                for i in range(5)])
        write_json(self.h/"occupancy_minutes.json", {"sources":{"a":[0,100]*5}})
        result = self.predict()
        self.assertEqual(result["predictions"]["method"]["occupancy"],"markov_duty")
        self.assertTrue((self.root/"run"/"field_map.html").exists())

    def test_channel_threshold_and_missing_coverage(self):
        from ctp3.channel import minute_duty
        path = self.h/"channel_samples.csv"
        header = "source_id,start_s,end_s,freq_hz,channel_hz,signal_db,noise_db\n"
        path.write_text(header + "a,0,30,100000000,25000,-67,-70\n"
                        "a,30,125,100000000,25000,-66,-70\n")
        self.assertEqual(minute_duty(path, {"a"})["a"][:3],[50,100,None])
        result = self.predict()
        self.assertEqual(result["predictions"]["sufficiency"]["occupancy_rows"],1)
        self.assertEqual(result["manifest"]["runtime_fallbacks"], {"occupancy_minutes":["a"]})
        self.assertEqual(result["predictions"]["occupancy"][0]["sources"][0]["pct"], 50)
        path.write_text(header + "a,599,601,100000000,25000,-66,-70\n")
        with self.assertRaises(ValueError):
            minute_duty(path, {"a"})

    def test_stale_detail_never_overrides_summary_or_other_sources(self):
        write_json(self.h/"occupancy.json", {"channel":[{"source_id":"a","occupancy":10},
                                                       {"source_id":"b","occupancy":40}]})
        write_json(self.h/"occupancy_minutes.json", {"sources":{"a":[90,95]+[None]*8,"b":[60]*10}})
        result = self.predict()
        rows = result["predictions"]["occupancy"][0]["sources"]
        self.assertEqual({r["source"]:r["pct"] for r in rows},{"a":10,"b":60})
        self.assertEqual(result["manifest"]["runtime_fallbacks"], {"occupancy_minutes":["a"]})
        write_json(self.h/"occupancy_minutes.json", {"sources":{"a":[-1,95]+[None]*8}})
        with self.assertRaises(EngineError):
            self.predict("bad")

    def test_iso_explicit_cutoff(self):
        write_json(self.h/"track.json", {"tracks":[{"source_id":"a","points":[
            {"t":"2026-08-29T10:04:55+08:00","lon":113.5,"lat":31.8,"alt":60}]}]})
        self.predict(origin=parse_time("2026-08-29T02:05:00Z"))
        track = read_json(self.root/"run"/"official"/"pred_track.json")["tracks"][0]
        self.assertEqual(track["points"][0]["t"],"2026-08-29T10:05:00+08:00")
        self.assertEqual(track["points"][-1]["t"],"2026-08-29T10:10:00+08:00")
        with self.assertRaises(EngineError):
            self.predict("past",origin=parse_time("2026-08-29T02:00:00Z"))
