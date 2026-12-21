import json
import tempfile
import unittest
from pathlib import Path

from ctp3.official_scoring import (
    OfficialScoreError,
    score_official_directory,
    score_official_field,
    score_official_occupancy,
    score_official_track,
)


class OfficialFieldScoreTests(unittest.TestCase):
    def test_field_thresholds(self):
        pred = {"grids": [{"grid_id": "G1", "values": [81.0, 84.9, 87.0, 95.0, 80.0]}]}
        truth = {"grids": [{"grid_id": "G1", "values": [80.0, 80.0, 80.0, 80.0, 80.0]}]}
        result = score_official_field(pred, truth)
        self.assertEqual(result["n_points"], 5)
        self.assertAlmostEqual(result["native_point_score"], 0.5, places=9)
        self.assertAlmostEqual(result["normalized_10"], 5.0, places=9)
        self.assertEqual(result["missing_predictions"], 0)

    def test_field_last_alignment_is_opt_in(self):
        truth = {"grids": [{"grid_id": "G1", "values": [100, 100, 100, 100, 100,
                                                       80, 80, 80, 80, 80]}]}
        pred = {"grids": [{"grid_id": "G1", "values": [80, 80, 80, 80, 80]}]}
        with self.assertRaises(OfficialScoreError):
            score_official_field(pred, truth)
        result = score_official_field(pred, truth, allow_last=True)
        self.assertAlmostEqual(result["normalized_10"], 10.0, places=9)


class OfficialOccupancyScoreTests(unittest.TestCase):
    def test_occupancy_thresholds_are_strict(self):
        pred = {"channel": [
            {"source_id": "U1", "occupancy": 48.0},
            {"source_id": "U2", "occupancy": 56.0},
            {"source_id": "U3", "occupancy": 80.0},
        ]}
        truth = {"channel": [
            {"source_id": "U1", "occupancy": 50.0},
            {"source_id": "U2", "occupancy": 60.0},
            {"source_id": "U3", "occupancy": 70.0},
        ]}
        result = score_official_occupancy(pred, truth)
        # errors are 2, 4 and 10 percentage points: 0.5 + 0.3 + 0.0
        self.assertAlmostEqual(result["total_points"], 0.8, places=9)
        self.assertAlmostEqual(result["normalized_5"], 0.8 / 1.5 * 5.0, places=9)


class OfficialTrackScoreTests(unittest.TestCase):
    def test_track_thresholds_and_interpolation(self):
        pred = {"tracks": [{
            "source_id": "U1",
            "points": [
                {"t": 0, "x": 50.0, "y": 0.0},
                {"t": 30, "x": 100.0, "y": 0.0},
                {"t": 60, "x": 150.0, "y": 0.0},
                {"t": 120, "x": 400.0, "y": 0.0},
            ],
        }]}
        truth = {"tracks": [{
            "source_id": "U1",
            "points": [
                {"t": 0, "x": 0.0, "y": 0.0},
                {"t": 60, "x": 0.0, "y": 0.0},
                {"t": 120, "x": 0.0, "y": 0.0},
            ],
        }]}
        result = score_official_track(pred, truth)
        # distances 50, 150, 400 -> 1.0, 0.75, 0.0; average 0.58333
        self.assertAlmostEqual(result["per_track"]["U1"]["normalized"], 0.5833333333, places=6)
        self.assertAlmostEqual(result["total_points"], 0.2916666667, places=6)
        self.assertAlmostEqual(result["normalized_5"], 2.9166666667, places=6)

    def test_track_window_and_optimal_assignment_without_source_id(self):
        truth = {"tracks": [
            {"points": [
                {"t": 0, "lon": 113.5, "lat": 31.85},
                {"t": 60, "lon": 113.501, "lat": 31.851},
                {"t": 120, "lon": 113.502, "lat": 31.852},
            ]},
            {"points": [
                {"t": 0, "lon": 113.6, "lat": 31.9},
                {"t": 60, "lon": 113.601, "lat": 31.901},
                {"t": 120, "lon": 113.602, "lat": 31.902},
            ]},
        ]}
        # Reversed track order and no source_id: assignment must match by cost.
        pred = {"tracks": [
            {"points": list(reversed(truth["tracks"][1]["points"]))},
            {"points": list(reversed(truth["tracks"][0]["points"]))},
        ]}
        result = score_official_track(pred, truth)
        self.assertEqual(result["n_tracks"], 2)
        self.assertAlmostEqual(result["normalized_5"], 5.0, places=9)
        self.assertEqual(result["unmatched_truth_tracks"], [])

        windowed = score_official_track(pred, truth, start=60, end=120)
        self.assertEqual(windowed["n_tracks"], 2)
        self.assertEqual(sum(item["n_points"] for item in windowed["per_track"].values()), 4)


class OfficialDirectoryTests(unittest.TestCase):
    def test_directory_scores_all_three_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pred = root / "pred"
            truth = root / "truth"
            pred.mkdir()
            truth.mkdir()
            field = {"grids": [{"grid_id": "G1", "values": [80.0]}]}
            occ = {"channel": [{"source_id": "U1", "occupancy": 20.0}]}
            track = {"tracks": [{"source_id": "U1", "points": [
                {"t": "2026-12-20T09:00:00", "lon": 113.5, "lat": 31.85},
                {"t": "2026-12-20T09:05:00", "lon": 113.501, "lat": 31.851},
            ]}]}
            for name, value in (("pred_field.json", field), ("pred_occupancy.json", occ),
                                ("pred_track.json", track)):
                (pred / name).write_text(json.dumps(value), encoding="utf-8")
            for name, value in (("pred_field.json", field), ("pred_occupancy.json", occ),
                                ("pred_track.json", track)):
                (truth / name).write_text(json.dumps(value), encoding="utf-8")
            report = score_official_directory(pred, truth)
            self.assertTrue(report["local_only"])
            self.assertEqual(set(report["sections"]), {"field", "occupancy", "track"})
            self.assertAlmostEqual(report["normalized_by_task"]["field"], 10.0, places=9)
            self.assertAlmostEqual(report["normalized_by_task"]["occupancy"], 5.0, places=9)
            self.assertAlmostEqual(report["normalized_by_task"]["track"], 5.0, places=9)
            self.assertAlmostEqual(report["normalized_total"], 20.0, places=9)


if __name__ == "__main__":
    unittest.main()
