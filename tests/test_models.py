from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from ctp3.models import (
    TemporalResidualNet,
    TrackSequenceNet,
    load_checkpoint,
    load_model,
    save_checkpoint,
)


class ModelTests(unittest.TestCase):
    def test_temporal_model_shapes_and_scale_is_bounded(self):
        model = TemporalResidualNet(history_steps=10, horizon_steps=5, hidden=8, layers=2)
        mean, log_scale = model(torch.zeros(4, 2, 10))
        self.assertEqual(tuple(mean.shape), (4, 5))
        self.assertEqual(tuple(log_scale.shape), (4, 5))
        self.assertGreaterEqual(float(log_scale.detach().min()), -3.0)
        self.assertLessEqual(float(log_scale.detach().max()), 3.0)

    def test_track_model_shapes(self):
        model = TrackSequenceNet(lookback=12, horizon_steps=60, hidden=8)
        out = model(torch.zeros(2, 12, 3))
        self.assertEqual(tuple(out.shape), (2, 60, 2))

    def test_checkpoint_roundtrip_keeps_metadata_and_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "field.pt"
            model = TemporalResidualNet(history_steps=10, horizon_steps=5, hidden=8, layers=1)
            cfg = {
                "history_steps": 10,
                "horizon_steps": 5,
                "hidden": 8,
                "layers": 1,
                "in_channels": 2,
            }
            metadata = {
                "training": {
                    "n_windows": 12,
                    "model_gate": {"enabled": True, "reason": "unit-test"},
                }
            }
            save_checkpoint(path, model, kind="field", model_config=cfg, metadata=metadata)
            saved = load_checkpoint(path)
            self.assertEqual(saved["kind"], "field")
            self.assertIn("state_dict", saved)
            loaded, loaded_saved = load_model(path)
            self.assertEqual(loaded_saved["metadata"], metadata)
            x = torch.randn(2, 2, 10)
            with torch.inference_mode():
                expected = model(x)
                actual = loaded(x)
            self.assertTrue(torch.allclose(expected[0], actual[0]))
            self.assertTrue(torch.allclose(expected[1], actual[1]))

    def test_unknown_checkpoint_kind_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.pt"
            torch.save(
                {
                    "kind": "unknown",
                    "model_config": {},
                    "metadata": {},
                    "state_dict": {},
                },
                path,
            )
            with self.assertRaises(ValueError):
                load_model(path)


if __name__ == "__main__":
    unittest.main()
