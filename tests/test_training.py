from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_synthetic import make  # noqa: E402

from ctp3.models import TemporalResidualNet, load_model, save_checkpoint  # noqa: E402
from ctp3.service import run_predict  # noqa: E402
from ctp3.training import _seed_torch, train_task  # noqa: E402


class TrainingAndGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.history = cls.root / "history"
        make(cls.history, seed=7, history_minutes=25, track_points=90)
        cls.config_path = cls.root / "config.json"
        cls.config_path.write_text(
            json.dumps(
                {
                    "training": {
                        "epochs": 1,
                        "batch_size": 32,
                        "learning_rate": 0.002,
                        "seed": 7,
                    },
                    "field": {"tcn_hidden": 8, "tcn_layers": 1},
                    "occupancy": {"tcn_hidden": 8, "tcn_layers": 1},
                    "track": {"model_hidden": 8},
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        cls.models = {}
        for task in ("field", "occupancy", "track"):
            path = cls.root / f"{task}.pt"
            cls.models[task] = path
            train_task(task, cls.history, path, cls.config_path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_all_three_checkpoints_are_trained_and_gated(self):
        for task, path in self.models.items():
            _, saved = load_model(path)
            self.assertEqual(saved["kind"], task)
            self.assertEqual(saved["format"], "ctp3-model-v1")
            gate = saved["metadata"]["training"]["model_gate"]
            self.assertIn("enabled", gate)
            self.assertIn("model_loss", gate)
            self.assertIn("anchor_loss", gate)
            self.assertGreaterEqual(saved["metadata"]["training"]["n_windows"], 1)

    def test_model_gate_is_true_or_false_not_missing(self):
        for task in ("field", "occupancy", "track"):
            _, saved = load_model(self.models[task])
            self.assertIsInstance(saved["metadata"]["training"]["model_gate"]["enabled"], bool)

    def test_service_uses_a_gate_enabled_field_model(self):
        model, saved = load_model(self.models["field"])
        metadata = copy.deepcopy(saved["metadata"])
        metadata["training"]["model_gate"]["enabled"] = True
        metadata["training"]["model_gate"]["reason"] = "unit-test enabled"
        enabled = self.root / "field_enabled.pt"
        save_checkpoint(
            enabled, model, kind="field",
            model_config=saved["model_config"], metadata=metadata,
        )
        config = {
            "field": {"model_path": str(enabled)},
            "service": {"target_cells": [
                {"cell_id": "T1", "east_m": 100, "north_m": 100},
                {"cell_id": "T2", "east_m": 400, "north_m": 250},
                {"cell_id": "T3", "east_m": 700, "north_m": 500},
                {"cell_id": "T4", "east_m": 250, "north_m": 800},
                {"cell_id": "T5", "east_m": 900, "north_m": 100},
            ]},
        }
        config_path = self.root / "enabled_config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        output = self.root / "enabled_out"
        result = run_predict(self.history, output, config_path=config_path)
        self.assertEqual(result["predictions"]["method"]["field"], "model_residual")
        self.assertEqual(result["diagnostics"]["field"]["neural_targets"], ["T1", "T2", "T3", "T4", "T5"])
        self.assertNotIn("field model checkpoint was disabled by its validation gate",
                         result["predictions"]["warnings"])

    def test_service_disables_a_gate_rejected_model(self):
        model, saved = load_model(self.models["field"])
        metadata = copy.deepcopy(saved["metadata"])
        metadata["training"]["model_gate"]["enabled"] = False
        metadata["training"]["model_gate"]["reason"] = "unit-test disabled"
        disabled = self.root / "field_disabled.pt"
        save_checkpoint(
            disabled, model, kind="field",
            model_config=saved["model_config"], metadata=metadata,
        )
        config = {
            "field": {"model_path": str(disabled)},
            "service": {"target_cells": [
                {"cell_id": "T1", "east_m": 100, "north_m": 100},
                {"cell_id": "T2", "east_m": 400, "north_m": 250},
                {"cell_id": "T3", "east_m": 700, "north_m": 500},
                {"cell_id": "T4", "east_m": 250, "north_m": 800},
                {"cell_id": "T5", "east_m": 900, "north_m": 100},
            ]},
        }
        config_path = self.root / "disabled_config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        output = self.root / "disabled_out"
        result = run_predict(self.history, output, config_path=config_path)
        self.assertEqual(result["predictions"]["method"]["field"], "fallback_anchor_trend")
        self.assertIn("field model checkpoint was disabled by its validation gate",
                      result["predictions"]["warnings"])

    def test_seeded_model_initialisation_is_reproducible(self):
        config = {
            "history_steps": 10,
            "horizon_steps": 5,
            "hidden": 8,
            "layers": 1,
            "in_channels": 2,
        }
        _seed_torch(7)
        first = TemporalResidualNet(**config)
        _seed_torch(7)
        second = TemporalResidualNet(**config)
        for left, right in zip(first.state_dict().values(), second.state_dict().values()):
            self.assertTrue(torch.equal(left, right))


if __name__ == "__main__":
    unittest.main()
