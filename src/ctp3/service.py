"""End-to-end prediction service and output contract writer."""
from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .adapters import load_dataset, target_cells_from_config
from .config import Config, prediction_config
from .engines import FieldEngine, OccupancyEngine, TrackEngine
from .io import input_fingerprint, sha256_file, write_csv, write_json
from .schema import CanonicalDataset, TargetCell
from .submission import export_submission
from .timeutil import parse_time, to_iso


class EngineError(Exception):
    def __init__(self, message: str, exit_code: int = 1):
        super().__init__(message)
        self.exit_code = int(exit_code)


def resolve_origin(ds: CanonicalDataset, explicit: datetime | None = None) -> datetime:
    if explicit is not None:
        if explicit.tzinfo is None:
            raise EngineError("explicit origin must be timezone-aware", 2)
        ds.origin_utc = explicit
        return explicit
    if ds.origin_utc is not None:
        return ds.origin_utc
    for rows in (ds.field, ds.occupancy, ds.tracks):
        if rows:
            latest = max(r.t_utc for r in rows)
            ds.origin_utc = latest
            return latest
    raise EngineError("history contains no usable rows", 3)


def _actual_fallback_used(
    field_result: dict[str, Any],
    occ_result: dict[str, Any],
    track_result: dict[str, Any],
) -> bool:
    """Report whether any output point came from a deterministic fallback path."""
    for block in field_result.get("blocks", []) or []:
        for cell in block.get("cells", []) or []:
            basis = str(cell.get("basis", ""))
            if basis.startswith("fallback") or basis.startswith("no_field"):
                return True
    for block in occ_result.get("blocks", []) or []:
        for source in block.get("sources", []) or []:
            if str(source.get("basis", "")).startswith("fallback"):
                return True
    for track in track_result.get("tracks", []) or []:
        if str(track.get("basis", "")).startswith("fallback"):
            return True
    return False


def run_predict(
    history_dir: str | Path,
    output_dir: str | Path,
    *,
    minutes: int = 5,
    grid_step: int = 10,
    origin: datetime | None = None,
    config_path: str | Path | None = None,
    config: Config | None = None,
    require_calibrated: bool = False,
) -> dict[str, Any]:
    if int(minutes) < 1 or int(minutes) > 60:
        raise EngineError("minutes must be in [1, 60]", 2)
    history_dir = Path(history_dir)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise EngineError(f"output directory already exists: {output_dir}", 2)
    if not history_dir.exists() or not history_dir.is_dir():
        raise EngineError(f"history directory not found: {history_dir}", 2)
    if not (history_dir / "manifest.json").exists():
        # Legacy history needs at least one recognised table.
        candidates = [p for p in history_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".csv", ".json", ".jsonl")]
        if not candidates:
            raise EngineError("history directory has no supported rows", 3)

    try:
        cfg = config or prediction_config(history_dir, config_path)
        if origin is not None and cfg.get("submission.strict"):
            # Only the service section is changed. Keep the caller's settings
            # immutable without duplicating the read-only prediction forests.
            instance = Config(source=cfg.source)
            instance.data = {**cfg.data, "service": {**cfg.section("service"),
                                                   "official_origin": to_iso(origin)}}
            cfg = instance
        ds = load_dataset(history_dir, cfg)
        ds.validate()
    except FileNotFoundError as exc:
        raise EngineError(str(exc), 3) from exc
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        raise EngineError(str(exc), 3) from exc

    if not (ds.field or ds.occupancy or ds.tracks):
        raise EngineError("history directory has no usable rows", 3)
    if require_calibrated and ds.field and (
        ds.field_unit != "dBV/m" or ds.field_unit_status != "calibrated"
    ):
        raise EngineError(
            f"field unit is {ds.field_unit} ({ds.field_unit_status}); "
            "official submission requires calibrated dBV/m",
            4,
        )

    if cfg.get("submission.strict"):
        if not ds.metadata.get("official_json") or minutes != 5 or grid_step != 10:
            raise EngineError("official mode requires JSON history, 5 minutes, 10 m grid", 2)
        if ds.diagnostics["parse"]["dropped_rows"]:
            raise EngineError("invalid official package rows", 3)
    origin_dt = resolve_origin(ds, origin)
    if not ds.target_cells:
        ds.target_cells = target_cells_from_config(cfg)
    if not ds.grid_spec.target_cells and ds.target_cells:
        ds.grid_spec.target_cells = list(ds.target_cells)

    models: dict[str, Any] = {}
    model_metadata: dict[str, Any] = {}
    disabled_models: list[str] = []
    model_notes: list[str] = []
    for name in ("selectors", "refinement", "near_term", "recovery", "correction", "transfer", "resolution", "utility"):
        if cfg.get(f"{name}.warning"):
            disabled_models.append(name)
            model_notes.append(cfg.get(f"{name}.warning"))
    for task in ("field", "occupancy", "track"):
        model_path = cfg.get(f"{task}.model_path") or ""
        if model_path:
            path = Path(model_path)
            if not path.is_file():
                raise EngineError(f"{task} model checkpoint not found: {path}", 4)
            try:
                from .models import load_model
                model, saved = load_model(path)
            except (ValueError, RuntimeError) as exc:
                raise EngineError(f"failed to load {task} model checkpoint {path}: {exc}", 4) from exc
            models[task] = model
            model_metadata[task] = saved
            gate = saved.get("metadata", {}).get("training", {}).get("model_gate")
            if isinstance(gate, dict) and gate.get("enabled") is False:
                disabled_models.append(task)
                model_notes.append(f"{task} model checkpoint was disabled by its validation gate")
                models.pop(task, None)
                continue
            if task == "track":
                track_step_s = float(cfg.get("track.step_s", 5))
                model_horizon_s = float(getattr(model, "horizon_steps", 0)) * track_step_s
                requested_s = float(minutes) * 60.0
                if model_horizon_s <= 0 or requested_s > model_horizon_s:
                    disabled_models.append(task)
                    model_notes.append(
                        f"{task} model checkpoint covers {model_horizon_s:.0f}s but "
                        f"{requested_s:.0f}s were requested; using deterministic fallback"
                    )
                    models.pop(task, None)
            else:
                model_horizon = int(getattr(model, "horizon_steps", 0))
                if model_horizon and int(minutes) > model_horizon:
                    disabled_models.append(task)
                    model_notes.append(
                        f"{task} model checkpoint covers {model_horizon} steps but "
                        f"{int(minutes)} were requested; using deterministic fallback"
                    )
                    models.pop(task, None)
    track_scale = float(
        model_metadata.get("track", {}).get("metadata", {}).get("scale_m", cfg.get("track.scale_m", 100.0))
    )
    field_result = FieldEngine(ds, cfg, models.get("field")).predict(origin_dt, horizon_steps=int(minutes))
    occ_result = OccupancyEngine(ds, cfg, models.get("occupancy")).predict(origin_dt, horizon_steps=int(minutes))
    track_result = TrackEngine(ds, cfg, models.get("track"), scale_m=track_scale).predict(
        origin_dt, horizon_steps=int(minutes)
    )
    if cfg.get("submission.strict"):
        if (len(track_result["tracks"]) != len({r.trajectory_id for r in ds.tracks})
                or not occ_result["blocks"] or not field_result["blocks"]):
            raise EngineError("incomplete predictions, check timestamps and history", 3)
    if not ds.target_cells:
        inferred = field_result.get("diagnostics", {}).get("targets", [])
        ds.target_cells = [
            TargetCell(
                cell_id=str(t["cell_id"]),
                east_m=float(t["east_m"]),
                north_m=float(t["north_m"]),
            )
            for t in inferred
            if isinstance(t, dict) and "cell_id" in t
        ]
        if ds.target_cells:
            ds.grid_spec.target_cells = list(ds.target_cells)

    parse_stats = ds.diagnostics.get("parse", {})
    warnings: list[str] = []
    warnings.extend(model_notes)
    for w in parse_stats.get("warnings", []) if isinstance(parse_stats, dict) else []:
        warnings.append(str(w))
    for result in (field_result, occ_result, track_result):
        warnings.extend(str(w) for w in result.get("warnings", []))
    track_diagnostics = track_result["diagnostics"]
    for tid in track_diagnostics.get("rejected_terminal_ids", []):
        warnings.append(f"{tid}: ignored isolated terminal jump")
    for tid, age in track_diagnostics.get("delayed_observations_s", {}).items():
        warnings.append(f"{tid}: last valid position is {age:g}s before origin")
    runtime_fallbacks = {}
    for task, result in (("field", field_result), ("occupancy", occ_result), ("track", track_result)):
        affected = result["diagnostics"].get("runtime_fallbacks")
        if affected:
            runtime_fallbacks[task] = sorted(set(affected))
    if ds.metadata.get("minute_fallbacks"):
        runtime_fallbacks["occupancy_minutes"] = sorted(ds.metadata["minute_fallbacks"])
    if ds.field and ds.field_unit != "dBV/m":
        warnings.append(f"field unit is {ds.field_unit}; output is not an official dBV/m submission")
    if ds.metadata.get("official_json"):
        configured = {c.cell_id for c in target_cells_from_config(cfg)}
        if not {c.cell_id for c in ds.target_cells}.issubset(configured):
            warnings.append("no grid locations supplied; placeholder CSV coordinates are not physical map locations")
        span = (origin_dt - min((r.t_utc for r in ds.tracks), default=origin_dt)).total_seconds()
        if span < 590:
            warnings.append(f"track history spans {span:g}s; check prediction origin before submission")
        if ds.occupancy and all(r.state == "official_snapshot" for r in ds.occupancy):
            warnings.append("only one historical aggregate per source; transitions unavailable")
    if ds.metadata.get("manifest", {}).get("name") == "suizhou_real_history":
        warnings.append("legacy receiver-channel averages are not emitter-specific occupancy")

    method = {
        "field": field_result.get("method", "fallback"),
        "occupancy": occ_result.get("method", "fallback"),
        "track": track_result.get("method", "fallback"),
        "baseline": "short-window" if cfg.get("track.short_window") else "legacy",
    }
    field_blocks = field_result.get("blocks", [])
    occ_blocks = occ_result.get("blocks", [])
    tracks = track_result.get("tracks", [])
    snapshots = len({r.t_utc for r in ds.field}) if ds.field else 0
    source_ids = sorted({r.source_id for r in ds.occupancy})
    track_ids = sorted({str(t.get("trajectory_id")) for t in tracks if t.get("trajectory_id")})
    if not track_ids:
        track_ids = sorted({r.trajectory_id for r in ds.tracks if r.is_target})
    predictions: dict[str, Any] = {
        "schema_version": 1,
        "engine_version": cfg.get("engine_version", "ctp3"),
        "origin_utc": to_iso(origin_dt),
        "horizon_minutes": int(minutes),
        "step_minutes": 1,
        "step_s": int(cfg.get("field.step_s", 60)),
        "grid_step_m": int(grid_step),
        "field_unit": field_result.get("field_unit", "unknown"),
        "unit_status": field_result.get("unit_status", "unknown"),
        "method": method,
        "sufficiency": {
            "snapshots": snapshots,
            "field_cells": len({r.cell_id for r in ds.field}),
            "field_state": "ok" if field_blocks else "missing",
            "occupancy_sources": len(source_ids),
            "track_count": len(tracks),
            "field_rows": len(ds.field),
            "occupancy_rows": len(ds.occupancy),
            "track_rows": len(ds.tracks),
        },
        "field": field_blocks,
        "occupancy": occ_blocks,
        "track": tracks,
        "input_style": ds.metadata.get("input_style", {}),
        "warnings": sorted(set(warnings)),
    }

    input_files = [Path(p) for p in ds.metadata.get("input_files", []) if p]
    input_hash = input_fingerprint(input_files) if input_files else {"files": [], "hash": ""}
    model_versions: dict[str, str] = {}
    model_hashes: dict[str, str] = {}
    for name in ("selectors", "refinement", "near_term", "recovery", "correction", "transfer", "resolution", "utility"):
        if cfg.get(f"{name}.loaded"):
            model_versions[name] = cfg.get(f"{name}.file")
            model_hashes[name] = cfg.get(f"{name}.sha256")
    for task in ("field", "occupancy", "track"):
        model_path = cfg.get(f"{task}.model_path") or ""
        model_versions[task] = str(model_path)
        if model_path and Path(model_path).exists():
            model_hashes[task] = sha256_file(model_path)

    def tracks_using(prefix):
        # Later stages keep the previous basis when they replace a path.
        keys = ("basis","rc1_basis","rc2_basis","rc3_basis","rc31_basis","rc32_basis","rc33_basis")
        return [t["trajectory_id"] for t in tracks if any(t.get(k,"").startswith(prefix) for k in keys)]

    manifest = {
        "schema_version": 1,
        "config_file": Path(cfg.source).name if cfg.source else None,
        "engine_version": cfg.get("engine_version", "ctp3"),
        "model_versions": model_versions,
        "selector_tasks": cfg.get("selectors.tasks", []) if cfg.get("selectors.loaded") else [],
        "refined_tracks": tracks_using("refined_"),
        "near_term_tracks": tracks_using("near_"),
        "recovery_tracks": tracks_using("recovery_"),
        "corrected_tracks": tracks_using("corrected_"),
        "departure_tracks": tracks_using("departure_"),
        "identity_tracks": tracks_using("identity_"),
        "drift_tracks": tracks_using("periodic_"),
        "model_hashes": model_hashes,
        "calibration_id": str(cfg.get("field.calibration_path") or "none"),
        "field_unit_status": predictions["unit_status"],
        "origin_utc": predictions["origin_utc"],
        "target_cells": [
            {"cell_id": t.cell_id, "east_m": t.east_m, "north_m": t.north_m}
            for t in ds.grid_spec.target_cells
        ],
        "source_ids": source_ids,
        "track_ids": track_ids,
        "input_files": [str(p) for p in input_files],
        "input_hash": input_hash.get("hash", ""),
        "model_hashes_unavailable": not bool(model_hashes),
        "warnings": predictions["warnings"],
        "runtime_fallbacks": runtime_fallbacks,
        "fallback_used": bool(disabled_models or runtime_fallbacks) or _actual_fallback_used(
            field_result, occ_result, track_result),
        "disabled_models": sorted(disabled_models),
        "model_notes": model_notes,
        "created_at": to_iso(datetime.now(timezone.utc)),
    }
    diagnostics = {
        "parse": parse_stats,
        "counts": {
            "field": len(ds.field), "occupancy": len(ds.occupancy), "tracks": len(ds.tracks),
        },
        "field": field_result.get("diagnostics", {}),
        "occupancy": occ_result.get("diagnostics", {}),
        "track": track_result.get("diagnostics", {}),
        "field_unit": predictions["field_unit"],
        "unit_status": predictions["unit_status"],
        "warnings": predictions["warnings"],
    }

    _write_outputs(output_dir, predictions, manifest, diagnostics)
    official_manifest = None
    if ds.metadata.get("official_json") or cfg.get("submission.profile") == "official":
        official_dir = output_dir / str(cfg.get("submission.official_dir_name", "official"))
        official_manifest = export_submission(
            predictions,
            official_dir,
            config=cfg,
            profile="official",
            timezone_name=str(cfg.get("submission.timezone", "UTC")),
            source_manifest=manifest,
            source_diagnostics=diagnostics,
        )
    if cfg.get("submission.strict"):
        from .competition import pack, field_map
        field_map(output_dir / "field_map.html", field_blocks, target_cells_from_config(cfg))
        pack(official_dir, history_dir, len({r.trajectory_id for r in ds.tracks}))
    return {
        "predictions": predictions,
        "manifest": manifest,
        "diagnostics": diagnostics,
        "official_submission": official_manifest,
    }


def _write_outputs(output_dir: Path, predictions: dict[str, Any], manifest: dict[str, Any],
                   diagnostics: dict[str, Any]) -> None:
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        output_dir.mkdir(parents=False, exist_ok=False)
        created = True
        write_json(output_dir / "predictions.json", predictions)
        write_json(output_dir / "manifest.json", manifest)
        write_json(output_dir / "diagnostics.json", diagnostics)
        field_rows = []
        for block in predictions["field"]:
            for cell in block["cells"]:
                field_rows.append([
                    block["snapshot_utc"], cell["east_m"], cell["north_m"],
                    cell["p10"], cell["p50"], cell["p90"], cell["basis"],
                ])
        write_csv(
            output_dir / "场强预测.csv",
            ["snapshot_utc", "east_m", "north_m", "p10", "p50", "p90", "basis"],
            field_rows,
        )
        occ_rows = []
        for block in predictions["occupancy"]:
            for src in block["sources"]:
                occ_rows.append([
                    block["t_utc"], src["source"], src["pct"], src["p10"], src["p90"], src["basis"],
                ])
        write_csv(
            output_dir / "占用度预测.csv",
            ["t_utc", "source", "pct", "p10", "p90", "basis"],
            occ_rows,
        )
        track_rows = []
        for track in predictions["track"]:
            for point in track["points"]:
                track_rows.append([
                    track["trajectory_id"], point["t_utc"], point["east_m"],
                    point["north_m"], point["conf"], track["basis"],
                ])
        write_csv(
            output_dir / "轨迹预测.csv",
            ["trajectory_id", "t_utc", "east_m", "north_m", "conf", "basis"],
            track_rows,
        )
    except Exception:
        if created and output_dir.exists():
            shutil.rmtree(output_dir, ignore_errors=True)
        raise EngineError(f"failed to write outputs to {output_dir}", 5)
