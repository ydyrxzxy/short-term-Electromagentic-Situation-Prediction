import csv
import json
import tempfile
import unittest
from pathlib import Path

from ctp3.config import Config
from ctp3.submission import export_submission


def _tiny_predictions() -> dict:
    return {
        "schema_version": 1,
        "engine_version": "test",
        "origin_utc": "2026-08-28T10:11:00+00:00",
        "horizon_minutes": 5,
        "step_minutes": 1,
        "step_s": 60,
        "field_unit": "dBV/m",
        "unit_status": "calibrated",
        "warnings": ["unit warning"],
        "field": [
            {
                "t_minutes": 1,
                "snapshot_utc": "2026-08-28T10:12:00+00:00",
                "unit": "dBV/m",
                "cells": [
                    {"cell_id": "T1", "east_m": 10.0, "north_m": 20.0,
                     "p10": -47.0, "p50": -46.0, "p90": -45.0,
                     "basis": "fallback_anchor_trend", "quality": "ok"},
                    {"cell_id": "T2", "east_m": 30.0, "north_m": 40.0,
                     "p10": -48.0, "p50": -47.0, "p90": -46.0,
                     "basis": "fallback_anchor_trend", "quality": "ok"},
                ],
            }
        ],
        "occupancy": [
            {
                "t_minutes": 1,
                "t_utc": "2026-08-28T10:12:00+00:00",
                "sources": [
                    {"source": "S1", "pct": 12.5, "p10": 11.0, "p90": 14.0,
                     "basis": "fallback_ewma_trend", "quality": "ok"}
                ],
            }
        ],
        "track": [
            {
                "trajectory_id": "TR1",
                "source_id": "SRC1",
                "basis": "fallback_imm_five_primitives",
                "confidence": "A",
                "points": [
                    {"t_utc": "2026-08-28T10:11:05+00:00",
                     "east_m": 100.0, "north_m": 200.0, "conf": "A"}
                ],
            }
        ],
    }


class SubmissionTests(unittest.TestCase):
    def test_export_creates_all_files_and_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = export_submission(
                _tiny_predictions(),
                tmp,
                config=Config(),
                evaluation_id="eval-1",
            )
            root = Path(tmp)
            self.assertEqual(manifest["evaluation_id"], "eval-1")
            self.assertEqual(manifest["counts"]["field_rows"], 2)
            self.assertEqual(manifest["counts"]["occupancy_rows"], 1)
            self.assertEqual(manifest["counts"]["trajectory_rows"], 1)
            self.assertEqual(manifest["cell_ids"], ["T1", "T2"])
            # Two cells are fewer than the white-paper five-grid requirement.
            self.assertTrue(any("contains 2 cells" in w for w in manifest["warnings"]))
            self.assertTrue(any("unit warning" in w for w in manifest["warnings"]))
            self.assertEqual(set(manifest["files"]), {
                "field_strength.csv", "occupancy.csv", "trajectory.csv"
            })
            for name in manifest["files"]:
                self.assertTrue((root / name).exists())
                self.assertEqual(len(manifest["sha256"][name]), 64)

            with (root / "field_strength.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertAlmostEqual(float(rows[0]["field_strength_dBv_m"]), -46.0)
            self.assertAlmostEqual(
                float(rows[0]["field_strength_V_m"]), 10 ** (-46.0 / 20.0), places=12
            )
            self.assertIn("T1", rows[0]["cell_id"])

            with (root / "submission_manifest.json").open(encoding="utf-8") as f:
                saved = json.load(f)
            self.assertEqual(saved["profile"], "generic")
            self.assertEqual(saved["engine_version"], "test")

    def test_export_converts_timezone(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Config({"submission": {"timezone": "Asia/Shanghai"}})
            manifest = export_submission(_tiny_predictions(), tmp, config=config)
            self.assertEqual(manifest["origin_local"], "2026-08-28T18:11:00+08:00")
            with (Path(tmp) / "field_strength.csv").open(
                encoding="utf-8", newline=""
            ) as f:
                row = next(csv.DictReader(f))
            self.assertEqual(row["time"], "2026-08-28T18:12:00+08:00")
            self.assertEqual(row["time_utc"], "2026-08-28T10:12:00+00:00")

    def test_export_accepts_full_predict_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = {
                "predictions": _tiny_predictions(),
                "manifest": {"engine_version": "test", "model_hashes": {}},
                "diagnostics": {"warnings": []},
            }
            manifest = export_submission(result, tmp)
            self.assertEqual(manifest["source_manifest"]["engine_version"], "test")
            self.assertEqual(manifest["source_diagnostics"], {"warnings": []})

    def test_export_rejects_non_dbv_per_meter(self):
        predictions = _tiny_predictions()
        predictions["field_unit"] = "dBm"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "dBV/m"):
                export_submission(predictions, tmp)

    def test_export_rejects_uncalibrated_field(self):
        predictions = _tiny_predictions()
        predictions["unit_status"] = "uncalibrated"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "calibrated"):
                export_submission(predictions, tmp)

    def test_export_official_writes_three_pred_files(self):
        predictions = _tiny_predictions()
        predictions["input_style"] = {
            "time_mode": "iso",
            "coord_mode": "lonlat",
            "geo_origin": {"lon": 113.5, "lat": 31.8},
        }
        with tempfile.TemporaryDirectory() as tmp:
            manifest = export_submission(
                predictions, tmp, config=Config(), profile="official"
            )
            root = Path(tmp)
            self.assertEqual(manifest["profile"], "official")
            self.assertEqual(manifest["counts"]["grids"], 2)
            self.assertEqual(manifest["counts"]["occupancy_sources"], 1)
            self.assertEqual(manifest["counts"]["tracks"], 1)
            self.assertEqual(set(manifest["files"]), {
                "pred_field.json", "pred_occupancy.json", "pred_track.json"
            })
            field = json.loads((root / "pred_field.json").read_text(encoding="utf-8"))
            self.assertEqual(len(field["grids"]), 2)
            self.assertEqual(field["grids"][0]["grid_id"], "T1")
            self.assertEqual(len(field["grids"][0]["values"]), 1)
            occ = json.loads((root / "pred_occupancy.json").read_text(encoding="utf-8"))
            self.assertEqual(occ["channel"][0]["source_id"], "S1")
            track = json.loads((root / "pred_track.json").read_text(encoding="utf-8"))
            self.assertEqual(track["tracks"][0]["source_id"], "SRC1")
            self.assertEqual(len(track["tracks"][0]["points"]), 1)
            self.assertIn("lat", track["tracks"][0]["points"][0])

    def test_export_official_preserves_numeric_time_style(self):
        predictions = _tiny_predictions()
        predictions["input_style"] = {
            "time_mode": "numeric",
            "numeric_base_utc": "2026-08-28T10:11:00+00:00",
        }
        with tempfile.TemporaryDirectory() as tmp:
            export_submission(
                predictions, tmp, config=Config(), profile="official",
                timezone_name="Asia/Shanghai",
            )
            track = json.loads(
                (Path(tmp) / "pred_track.json").read_text(encoding="utf-8")
            )
            self.assertAlmostEqual(track["tracks"][0]["points"][0]["t"], 5.0)


if __name__ == "__main__":
    unittest.main()
