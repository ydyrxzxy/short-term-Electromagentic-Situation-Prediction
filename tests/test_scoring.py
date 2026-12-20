from __future__ import annotations

import math
import unittest

from ctp3.scoring import score_field, score_occupancy, score_track


def field_case(errors):
    predictions = {"field": []}
    truth = {"field": []}
    for minute, error in enumerate(errors, start=1):
        stamp = f"2026-08-28T10:{10 + minute:02d}:00+00:00"
        predictions["field"].append({
            "snapshot_utc": stamp,
            "cells": [{"cell_id": "T1", "p50": 10.0 + error}],
        })
        truth["field"].append({
            "snapshot_utc": stamp,
            "cells": [{"cell_id": "T1", "truth": 10.0}],
        })
    return predictions, truth


class FieldScoreTests(unittest.TestCase):
    def test_thresholds_are_literal(self):
        errors = [0.0, 3.0, 3.000001, 6.0, 6.000001, None]
        predictions, truth = field_case([e if e is not None else 0.0 for e in errors])
        # Remove the last prediction to exercise the missing-prediction branch.
        predictions["field"][-1]["cells"] = []
        result = score_field(predictions, truth)
        expected_points = [0.2, 0.2, 0.1, 0.1, 0.0, 0.0]
        self.assertAlmostEqual(result["native_point_score"], sum(expected_points))
        self.assertEqual(result["missing_predictions"], 1)
        self.assertEqual(result["n_points"], 6)
        self.assertAlmostEqual(result["normalized_10"], sum(expected_points) / (0.2 * 6) * 10.0)

    def test_unit_rate_is_not_hard_coded(self):
        predictions, truth = field_case([0.0])
        result = score_field(predictions, truth)
        self.assertAlmostEqual(result["native_point_score"], 0.2)
        self.assertAlmostEqual(result["normalized_10"], 10.0)

    def test_truth_empty_is_error(self):
        with self.assertRaises(ValueError):
            score_field({"field": []}, {"field": []})


class OccupancyScoreTests(unittest.TestCase):
    def _build(self, error):
        stamp = "2026-08-28T10:12:00+00:00"
        predictions = {
            "occupancy": [
                {"t_utc": stamp, "sources": [{"source": "S1", "pct": 25.0 + error}]}
            ]
        }
        truth = {
            "occupancy": [
                {"t_utc": stamp, "sources": [{"source": "S1", "truth": 25.0}]}
            ]
        }
        return predictions, truth

    def test_strict_thresholds(self):
        # Strictly below 3 gets 0.5; exactly 3 is only below 5 (0.3); exactly
        # 10 is outside all strict bounds (0).
        cases = [(2.999, 0.5), (3.0, 0.3), (4.999, 0.3), (5.0, 0.1), (9.999, 0.1), (10.0, 0.0)]
        for error, expected in cases:
            with self.subTest(error=error):
                result = score_occupancy(*self._build(error))
                self.assertAlmostEqual(result["total_points"], expected)

    def test_no_truth_source_is_error(self):
        with self.assertRaises(ValueError):
            score_occupancy({"occupancy": []}, {"occupancy": []})


class TrackScoreTests(unittest.TestCase):
    def _build(self, distance):
        predictions = {
            "track": [
                {
                    "trajectory_id": "T1",
                    "points": [
                        {"t_utc": "2026-08-28T10:11:00+00:00", "east_m": 0.0, "north_m": 0.0},
                        {"t_utc": "2026-08-28T10:13:00+00:00", "east_m": 120.0, "north_m": 0.0},
                    ],
                }
            ]
        }
        truth = {
            "track": [
                {
                    "trajectory_id": "T1",
                    "points": [
                        {"t_utc": "2026-08-28T10:11:00+00:00", "east_m": 0.0, "north_m": 0.0},
                        {"t_utc": "2026-08-28T10:12:00+00:00", "east_m": 60.0, "north_m": 0.0},
                        {"t_utc": "2026-08-28T10:13:00+00:00", "east_m": 120.0 + distance, "north_m": 0.0},
                    ],
                }
            ]
        }
        return predictions, truth

    def test_interpolation_and_linear_falloff(self):
        result = score_track(*self._build(200.0))
        track = result["per_track"]["T1"]
        # truth points: exact, interpolated exact, and 200 m => 0.5 point score.
        self.assertEqual(track["n_points"], 3)
        self.assertAlmostEqual(track["normalized"], (1.0 + 1.0 + 0.5) / 3.0)
        self.assertAlmostEqual(track["points"], 0.5 * (1.0 + 1.0 + 0.5) / 3.0)

    def test_missing_track_gets_zero(self):
        predictions = {"track": []}
        truth = {
            "track": [{
                "trajectory_id": "T1",
                "points": [{"t_utc": "2026-08-28T10:11:00+00:00", "east_m": 0.0, "north_m": 0.0}],
            }]
        }
        result = score_track(predictions, truth)
        self.assertEqual(result["total_points"], 0.0)
        self.assertFalse(result["per_track"]["T1"]["matched"])


if __name__ == "__main__":
    unittest.main()
