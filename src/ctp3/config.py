"""Configuration loading (JSON; no YAML dependency)."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
COMPETITION_PROFILES = {
    "default": "official_pipeline.json",
    "match": "competition_v101.json",
    "robust": "robust_v1.json",
    "baseline": "baseline_081.json",
    "v11": "challenger_v11.json",
    "rc2": "challenger_rc2.json",
    "rc3": "challenger_rc3.json",
    "rc31": "challenger_rc31.json",
    "rc32": "challenger_rc32.json",
    "rc33": "challenger_rc33.json",
    "rc34": "challenger_rc34.json",
}


def prediction_config(history: str | Path, explicit: str | Path | None = None,
                      *, legacy: str | Path | None = None) -> "Config":
    """Select strict V1.0 even for a partial official input. Preserve CSV defaults."""
    root = Path(history)
    if explicit is None:
        official = not (root / "manifest.json").exists() and any(
            (root / name).is_file() for name in ("field.json", "occupancy.json", "track.json"))
        explicit = CONFIG_DIR / COMPETITION_PROFILES["default"] if official else legacy
    return load_config(explicit)


DEFAULT_CONFIG: dict[str, Any] = {
    "engine_version": "ctp3-0.3.0",
    "field": {
        "step_s": 60,
        "history_steps": 10,
        "horizon_steps": 5,
        "max_change_db": 6.0,
        "max_slope_db_per_min": 2.0,
        "min_sigma_db": 0.5,
        "spatial_k": 64,
        "spatial_mode": "gp",
        "gp_length_m": 120.0,
        "gp_noise": 0.25,
        "model_path": "",
        "calibration_path": "",
        "bounds": [-200.0, 300.0],
        "tcn_hidden": 64,
        "tcn_layers": 3,
    },
    "occupancy": {
        "step_s": 60,
        "history_steps": 15,
        "horizon_steps": 5,
        "ewma_alpha": 0.3,
        "active_threshold": 5.0,
        "shrinkage": 2.0,
        "aggregation": "max",           # max | mean | bandwidth_weighted
        "model_path": "",
        "tcn_hidden": 64,
        "tcn_layers": 3,
    },
    "track": {
        "step_s": 5,
        "horizon_s": 300,
        "lookback_s": 120,
        "max_age_s": 300.0,
        "max_history_points": 60,
        "max_speed_mps": 50.0,
        "max_turn_rate_radps": 0.08,
        "max_accel_mps2": 3.0,
        "turn_rate_prior_radps": 0.05,
        "damping_tau_s": 600.0,
        "model_path": "",
        # Adaptive AR position model.  It is only used when a held-out tail
        # inside the track's own history validates better than persistence.
        "ar_enabled": True,
        "ar_order": 10,
        # Optional multi-order ensemble.  Empty keeps the single-order
        # behaviour; configured lists are validation-gated per order.
        "ar_orders": [],
        "ar_ensemble_top_k": 3,
        "ar_max_history_points": 120,
        "ar_min_history": 36,
        "ar_validation_steps": 24,
        "ar_max_root": 1.02,
        "ar_ridge": 0.0001,
        "ar_min_coverage": 0.8,
    },
    "service": {
        "grid_step_m": 10,
        "target_cells": [],
        "output_timezone": "UTC",
        "default_target_count": 5,
        "official_field_unit": "dBV/m",
    },
    "submission": {
        "profile": "generic",
        "timezone": "UTC",
        "expected_field_cells": 5,
        "expected_horizon_minutes": 5,
        "official_dir_name": "official",
        "reconstruction_dir": "",
    },
    "grid": {
        "origin_east_m": 0.0,
        "origin_north_m": 0.0,
        "step_m": 10.0,
        "width_m": 1000.0,
        "height_m": 1000.0,
        "altitude_m": 0.0,
    },
    "training": {
        "epochs": 8,
        "batch_size": 128,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "val_fraction": 0.2,
        "seed": 42,
    },
    "assume_timezone": "UTC",
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any], *, owned=False) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value, owned=owned)
        else:
            out[key] = value if owned else copy.deepcopy(value)
    return out


class Config:
    """Thin wrapper with dotted-path lookup and deterministic defaults."""

    def __init__(self, data: dict[str, Any] | None = None, source: str | None = None):
        self.data = _deep_merge(DEFAULT_CONFIG, data or {})
        self.source = source

    def get(self, path: str, default: Any = None) -> Any:
        cur: Any = self.data
        for key in path.split("."):
            if not isinstance(cur, dict) or key not in cur:
                return default
            cur = cur[key]
        return cur

    def section(self, name: str) -> dict[str, Any]:
        value = self.get(name, {})
        if not isinstance(value, dict):
            raise ValueError(f"config section must be an object: {name}")
        return value

    def set(self, path: str, value: Any) -> None:
        parts = path.split(".")
        cur = self.data
        for key in parts[:-1]:
            nxt = cur.get(key)
            if not isinstance(nxt, dict):
                nxt = {}
                cur[key] = nxt
            cur = nxt
        cur[parts[-1]] = value

    def validate(self) -> "Config":
        f = self.section("field")
        if f["history_steps"] < 2:
            raise ValueError("field.history_steps must be >= 2")
        if f["horizon_steps"] != 5:
            # The current user-facing contract is five one-minute horizons.
            raise ValueError("third-task horizon_steps must be 5")
        if f["step_s"] <= 0:
            raise ValueError("field.step_s must be positive")
        if not (0 < f["gp_noise"] < 1e6):
            raise ValueError("field.gp_noise must be positive")
        o = self.section("occupancy")
        if "max_minute_age" in o and (type(o["max_minute_age"]) is not int
                                      or not 0 <= o["max_minute_age"] <= 9):
            raise ValueError("occupancy.max_minute_age must be an integer in [0,9]")
        if not (0 < o["ewma_alpha"] <= 1):
            raise ValueError("occupancy.ewma_alpha must be in (0,1]")
        if o["aggregation"] not in ("max", "mean", "bandwidth_weighted"):
            raise ValueError("occupancy.aggregation is invalid")
        t = self.section("track")
        if t["max_speed_mps"] <= 0 or t["max_turn_rate_radps"] <= 0:
            raise ValueError("track limits must be positive")
        if t["step_s"] <= 0 or t["horizon_s"] <= 0:
            raise ValueError("track step/horizon must be positive")
        if t.get("max_age_s", 0.0) <= 0:
            raise ValueError("track.max_age_s must be positive")
        if int(t.get("ar_order", 10)) < 2:
            raise ValueError("track.ar_order must be at least 2")
        orders = t.get("ar_orders", [])
        if not isinstance(orders, (list, tuple)):
            raise ValueError("track.ar_orders must be a list of integer orders")
        if any(int(order) < 2 for order in orders):
            raise ValueError("track.ar_orders entries must be at least 2")
        max_order = max([int(order) for order in orders] or [int(t.get("ar_order", 10))])
        if int(t.get("ar_ensemble_top_k", 3)) < 1:
            raise ValueError("track.ar_ensemble_top_k must be positive")
        if int(t.get("ar_max_history_points", 120)) < int(t.get("ar_min_history", 36)):
            raise ValueError("track.ar_max_history_points must cover track.ar_min_history")
        if int(t.get("ar_min_history", 36)) <= max_order + 2:
            raise ValueError("track.ar_min_history must exceed the largest AR order + 2")
        if int(t.get("ar_validation_steps", 24)) < 1:
            raise ValueError("track.ar_validation_steps must be positive")
        if not (1.0 <= float(t.get("ar_max_root", 1.02)) <= 1.2):
            raise ValueError("track.ar_max_root must be in [1.0, 1.2]")
        if float(t.get("ar_ridge", 0.0001)) < 0:
            raise ValueError("track.ar_ridge must be non-negative")
        if not (0.5 <= float(t.get("ar_min_coverage", 0.8)) <= 1.0):
            raise ValueError("track.ar_min_coverage must be in [0.5, 1.0]")
        sub = self.section("submission")
        if sub["profile"] not in ("generic", "official"):
            raise ValueError("submission.profile must be 'generic' or 'official'")
        try:
            from zoneinfo import ZoneInfo
            ZoneInfo(str(sub["timezone"]))
        except Exception as exc:
            raise ValueError(f"invalid submission.timezone: {sub['timezone']}") from exc
        if int(sub["expected_field_cells"]) < 1:
            raise ValueError("submission.expected_field_cells must be positive")
        if int(sub["expected_horizon_minutes"]) < 1:
            raise ValueError("submission.expected_horizon_minutes must be positive")
        return self


def load_config(path: str | Path | None = None) -> Config:
    data: dict[str, Any] = {}
    source = None
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(p)
        with p.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("config root must be a JSON object")
        source = str(p)
        if "selectors" in data:
            spec = data["selectors"]
            try:
                raw = (p.parent / spec["file"]).read_bytes()
                if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
                    raise ValueError("weight hash mismatch")
                weights = json.loads(raw)
                tasks = spec["tasks"]
                if not tasks or not set(tasks) <= {"field", "occupancy", "track"}:
                    raise ValueError("invalid selector tasks")
                if not all(weights[task]["trees"] for task in tasks):
                    raise ValueError("empty selector")
                for task in tasks:
                    key = "gain_model" if task == "track" else "radio_model"
                    data.setdefault(task, {})[key] = weights[task]
                spec["loaded"] = True
            except (OSError, TypeError, KeyError, ValueError) as exc:
                data["selectors"] = {"loaded": False, "warning": f"selectors unavailable: {exc}"}
        for stage, param in (("refinement","refinement_model"), ("near_term","near_model"),
                             ("recovery","recovery_model")):
            if stage not in data:
                continue
            if stage == "refinement":
                from .engines.refinement import ACTIONS
            elif stage == "near_term":
                from .engines.near_term import ACTIONS
            else:
                from .engines.recovery import ACTIONS
            spec = data[stage]
            try:
                if not data.get("selectors", {}).get("loaded") or "track" not in data["selectors"]["tasks"]:
                    raise ValueError("refinement requires the V1.0 trajectory selector")
                if stage == "near_term" and not data.get("refinement",{}).get("loaded"):
                    raise ValueError("near-term correction requires RC1")
                if stage == "recovery" and not data.get("near_term",{}).get("loaded"):
                    raise ValueError("recovery requires RC2")
                raw = (p.parent / spec["file"]).read_bytes()
                if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
                    raise ValueError(f"{stage} weight hash mismatch")
                model = json.loads(raw)
                if model["actions"] != list(ACTIONS) or not model["trees"]:
                    raise ValueError("incompatible correction actions or empty forest")
                data["track"][param] = model
                spec["loaded"] = True
            except (OSError, TypeError, ValueError, KeyError) as exc:
                data[stage] = {"loaded": False, "warning": f"{stage} unavailable: {exc}"}
        if "correction" in data:
            spec = data["correction"]
            try:
                if not data.get("recovery",{}).get("loaded"):
                    raise ValueError("RC3.1 requires the full RC3 profile")
                raw = (p.parent / spec["file"]).read_bytes()
                if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
                    raise ValueError("correction weight hash mismatch")
                models = json.loads(raw)
                radio = models["radio"]
                if not all(m["trees"] for m in (models["turn"],models["site"],radio["occupancy"],
                                                 radio["occupancy"]["peer"])):
                    raise ValueError("empty correction forest")
                if set(radio["field"]["levels"])!={"quiet","active"}:
                    raise ValueError("incomplete level calibration")
                data["track"]["correction_model"] = models
                for task in ("field","occupancy"):
                    data[task]["minute_model"] = radio[task]
                spec["loaded"] = True
            except (OSError, TypeError, ValueError, KeyError) as exc:
                data["correction"] = {"loaded": False, "warning": f"correction unavailable: {exc}"}
        if "transfer" in data:
            spec = data["transfer"]
            try:
                if not data.get("correction",{}).get("loaded"):
                    raise ValueError("RC3.2 requires the full RC3.1 profile")
                raw = (p.parent / spec["file"]).read_bytes()
                if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
                    raise ValueError("transfer weight hash mismatch")
                models = json.loads(raw)
                for task in ("field","occupancy"):
                    model = models[task]
                    if (not model["trees"] or model["choice"] not in range(8)
                            or not 0<model["weight"]<=1 or not 0<model["limit"]<=(4 if task=="field" else 15)):
                        raise ValueError("invalid receiver model")
                if not models["departure"]["trees"]:
                    raise ValueError("empty departure model")
                data["track"]["departure_model"] = models["departure"]
                for task in ("field","occupancy"):
                    data[task]["receiver_model"] = models[task]
                spec["loaded"] = True
            except (OSError, TypeError, ValueError, KeyError) as exc:
                data["transfer"] = {"loaded": False, "warning": f"transfer unavailable: {exc}"}
        if "resolution" in data:
            spec = data["resolution"]
            try:
                if not data.get("transfer",{}).get("loaded"):
                    raise ValueError("RC3.3 requires the full RC3.2 profile")
                raw = (p.parent / spec["file"]).read_bytes()
                if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
                    raise ValueError("resolution weight hash mismatch")
                models = json.loads(raw)
                from .engines.ambiguity import validate as validate_identity
                from .engines.resolution import weights
                motion = models["ambiguity"]
                validate_identity(motion)
                level = models["field"]
                if not (0<=level["weight"]<=.5 and 0<=level["latest"]<=1):
                    raise ValueError("invalid field shrinkage")
                networks = weights(models["occupancy"])
                masked_field = weights(models["masked_field"],42)
                masked_duty = weights(models["masked_occupancy"],count=8)
                data["field"]["resolution_model"] = level
                data["occupancy"]["resolution_model"] = networks
                data["field"]["masked_model"] = masked_field
                data["occupancy"]["masked_model"] = masked_duty
                data["track"]["ambiguity_model"] = motion
                spec["loaded"] = True
            except (OSError, TypeError, ValueError, KeyError) as exc:
                data["resolution"] = {"loaded": False, "warning": f"resolution unavailable: {exc}"}
        if "utility" in data:
            spec = data["utility"]
            try:
                if not data.get("resolution",{}).get("loaded"):
                    raise ValueError("RC3.4 requires the full RC3.3 profile")
                raw = (p.parent / spec["file"]).read_bytes()
                if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
                    raise ValueError("utility weight hash mismatch")
                models = json.loads(raw)
                import numpy as np
                from .engines import periodic_drift, utility
                from .engines.selection import selector_in_domain
                motion = models["drift"]
                selector_in_domain(np.zeros(periodic_drift.DIM), motion)
                utility.validate_trees(motion["trees"],periodic_drift.DIM,2)
                if not (0<=motion["margin"]<=1 and 0<=motion["quality"]<=1):
                    raise ValueError("invalid drift thresholds")
                for task in ("field","occupancy"):
                    utility.validate(models[task],task=="field")
                for task in ("field","occupancy"):
                    data[task]["utility_model"] = models[task]
                data["track"]["drift_model"] = motion
                spec["loaded"] = True
            except (OSError, TypeError, ValueError, KeyError, IndexError, OverflowError) as exc:
                data["utility"] = {"loaded": False, "warning": f"utility unavailable: {exc}"}
    # The parsed files belong to this call only. Avoid copying every tree twice
    # at startup. Public Config(dict) still isolates caller-owned dictionaries.
    config = Config(source=source)
    config.data = _deep_merge(DEFAULT_CONFIG,data,owned=True)
    return config.validate()
