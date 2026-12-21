from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_synthetic import make  # noqa: E402

from ctp3.config import Config  # noqa: E402
from ctp3.service import EngineError, run_predict  # noqa: E402


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.history = self.root / "history"
        make(self.history)
        self.out = self.root / "output"

    def tearDown(self):
        self.tmp.cleanup()

    def test_contract_files_and_manifest(self):
        result = run_predict(self.history, self.out)
        for name in ("predictions.json", "manifest.json", "diagnostics.json",
                     "场强预测.csv", "占用度预测.csv", "轨迹预测.csv"):
            self.assertTrue((self.out / name).is_file(), name)
        manifest = result["manifest"]
        self.assertEqual(len(manifest["target_cells"]), 5)
        self.assertEqual(manifest["source_ids"], ["S1", "S2"])
        self.assertEqual(manifest["track_ids"], ["TR1", "TR2"])
        self.assertEqual(manifest["input_hash"], result["manifest"]["input_hash"])
        predictions = result["predictions"]
        self.assertEqual(predictions["horizon_minutes"], 5)
        self.assertEqual(len(predictions["field"]), 5)
        self.assertEqual(len(predictions["occupancy"]), 5)
        self.assertEqual(len(predictions["track"]), 2)
        self.assertEqual(len(predictions["track"][0]["points"]), 60)
        self.assertEqual(predictions["method"]["field"], "fallback_anchor_trend")

    def test_field_targets_are_explicit_in_manifest(self):
        result = run_predict(self.history, self.out)
        self.assertTrue(all("cell_id" in t for t in result["manifest"]["target_cells"]))

    def test_stale_tracks_are_not_forecast(self):
        make(self.history)
        origin = datetime(2026, 8, 28, 10, 11, tzinfo=timezone.utc)
        with (self.history / "track_history.csv").open(
            "a", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "TR3", "SRC3", (origin - timedelta(minutes=10)).isoformat(),
                50.0, 50.0, 0.0, 10.0, 1,
            ])
        result = run_predict(self.history, self.out)
        self.assertEqual(result["manifest"]["track_ids"], ["TR1", "TR2"])
        self.assertEqual(
            [t["trajectory_id"] for t in result["predictions"]["track"]],
            ["TR1", "TR2"],
        )

    def test_adaptive_ar_is_used_for_predictable_tracks(self):
        make(self.history, track_points=70)
        result = run_predict(self.history, self.out)
        bases = [t["basis"] for t in result["predictions"]["track"]]
        self.assertEqual(bases, ["adaptive_ar_10", "adaptive_ar_10"])
        self.assertEqual(
            [len(t["points"]) for t in result["predictions"]["track"]],
            [60, 60],
        )
        self.assertGreater(result["diagnostics"]["track"]["ar_tracks"], 0)

    def test_ar_order_ensemble_is_validation_gated(self):
        make(self.history, track_points=70)
        result = run_predict(
            self.history,
            self.out,
            config=Config({
                "track": {
                    "ar_orders": [8, 10, 12],
                    "ar_ensemble_top_k": 3,
                },
            }),
        )
        tracks = result["predictions"]["track"]
        self.assertEqual(len(tracks), 2)
        self.assertTrue(
            all(t["basis"].startswith("adaptive_ar_ensemble_") for t in tracks),
            [t["basis"] for t in tracks],
        )
        self.assertEqual([len(t["points"]) for t in tracks], [60, 60])
        self.assertEqual(result["diagnostics"]["track"]["ar_tracks"], 2)
        for track in tracks:
            self.assertGreaterEqual(len(track["ar_validation"]["orders"]), 2)

    def test_existing_output_is_not_overwritten(self):
        self.out.mkdir()
        with self.assertRaises(EngineError) as ctx:
            run_predict(self.history, self.out)
        self.assertEqual(ctx.exception.exit_code, 2)

    def test_empty_history_fails_cleanly(self):
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaises(EngineError) as ctx:
            run_predict(empty, self.root / "empty_out")
        self.assertEqual(ctx.exception.exit_code, 3)

    def test_uncalibrated_field_is_refused_when_requested(self):
        history = self.root / "uncalibrated"
        history.mkdir()
        (history / "field_history.csv").write_text(
            "snapshot_utc,cell_id,east_m,north_m,value,unit\n"
            "2026-08-28T10:10:00+00:00,T1,100,100,-40,dBm\n"
            "2026-08-28T10:11:00+00:00,T1,100,100,-39,dBm\n",
            encoding="utf-8",
        )
        with self.assertRaises(EngineError) as ctx:
            run_predict(history, self.root / "uncal_out", require_calibrated=True)
        self.assertEqual(ctx.exception.exit_code, 4)

    def test_output_schema_is_json_serialisable(self):
        run_predict(self.history, self.out, minutes=5)
        text = (self.out / "predictions.json").read_text(encoding="utf-8")
        parsed = json.loads(text)
        self.assertFalse(any(token in text for token in ("NaN", "Infinity")))
        self.assertEqual(parsed["field"][0]["cells"][0]["cell_id"], "T1")


if __name__ == "__main__":
    unittest.main()
