"""Submission adapter for the three competition tasks.

The competition white paper fixes the scientific quantities and the scoring
rules but leaves the concrete file template to the organiser.  This module
therefore writes one self-describing, versioned package with explicit units,
timestamps, cell identifiers and checksums.  The ``profile`` field and the
column names are deliberately simple so that a thin organiser-specific
adapter can be added without touching the prediction engines.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .config import Config
from .io import sha256_file, write_csv, write_json


SUPPORTED_PROFILES = ("generic",)


def _timezone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except Exception as exc:
        raise ValueError(f"invalid submission timezone: {name}") from exc


def _localize(value: str, tz: ZoneInfo) -> tuple[str, str]:
    dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError(f"submission timestamp is naive: {value!r}")
    return dt.astimezone(tz).isoformat(timespec="seconds"), dt.astimezone(timezone.utc).isoformat(
        timespec="seconds"
    )


def _field_rows(
    predictions: dict[str, Any], tz: ZoneInfo
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for block in predictions.get("field", []) or []:
        stamp_utc = block.get("snapshot_utc")
        if not stamp_utc:
            raise ValueError("field block is missing snapshot_utc")
        stamp, stamp_utc_iso = _localize(stamp_utc, tz)
        for cell in block.get("cells", []) or []:
            p50 = float(cell["p50"])
            rows.append(
                {
                    "cell_id": cell.get("cell_id", ""),
                    "east_m": cell.get("east_m"),
                    "north_m": cell.get("north_m"),
                    "time": stamp,
                    "time_utc": stamp_utc_iso,
                    "field_strength_dBv_m": p50,
                    "field_strength_V_m": 10.0 ** (p50 / 20.0),
                    "p10_dBv_m": float(cell["p10"]),
                    "p90_dBv_m": float(cell["p90"]),
                    "basis": cell.get("basis", ""),
                    "quality": cell.get("quality", ""),
                }
            )
    return rows


def _occupancy_rows(
    predictions: dict[str, Any], tz: ZoneInfo
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for block in predictions.get("occupancy", []) or []:
        stamp_utc = block.get("t_utc")
        if not stamp_utc:
            raise ValueError("occupancy block is missing t_utc")
        stamp, stamp_utc_iso = _localize(stamp_utc, tz)
        for source in block.get("sources", []) or []:
            rows.append(
                {
                    "source_id": source.get("source", ""),
                    "time": stamp,
                    "time_utc": stamp_utc_iso,
                    "occupancy_pct": float(source["pct"]),
                    "p10_pct": float(source["p10"]),
                    "p90_pct": float(source["p90"]),
                    "basis": source.get("basis", ""),
                    "quality": source.get("quality", ""),
                }
            )
    return rows


def _track_rows(
    predictions: dict[str, Any], tz: ZoneInfo
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for track in predictions.get("track", []) or []:
        track_id = track.get("trajectory_id", "")
        source_id = track.get("source_id", "")
        for point in track.get("points", []) or []:
            stamp_utc = point.get("t_utc")
            if not stamp_utc:
                raise ValueError("trajectory point is missing t_utc")
            stamp, stamp_utc_iso = _localize(stamp_utc, tz)
            rows.append(
                {
                    "trajectory_id": track_id,
                    "source_id": source_id,
                    "time": stamp,
                    "time_utc": stamp_utc_iso,
                    "east_m": float(point["east_m"]),
                    "north_m": float(point["north_m"]),
                    "confidence": point.get("conf", track.get("confidence", "")),
                    "basis": track.get("basis", ""),
                }
            )
    return rows


def export_submission(
    result_or_predictions: dict[str, Any],
    output_dir: str | Path,
    *,
    config: Config | None = None,
    profile: str = "generic",
    evaluation_id: str | None = None,
    timezone_name: str | None = None,
    source_manifest: dict[str, Any] | None = None,
    source_diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a submission package and return its manifest.

    ``result_or_predictions`` may be either the full ``run_predict`` result or
    just its ``predictions`` dictionary.  The export is intentionally
    additive: it never drops the canonical predictions, warnings or model
    provenance.
    """
    if profile not in SUPPORTED_PROFILES:
        raise ValueError(f"unsupported submission profile: {profile}")
    if "predictions" in result_or_predictions and isinstance(
        result_or_predictions["predictions"], dict
    ):
        result = result_or_predictions
        predictions = result["predictions"]
        source_manifest = source_manifest or result.get("manifest")
        source_diagnostics = source_diagnostics or result.get("diagnostics")
    else:
        predictions = result_or_predictions
    if not isinstance(predictions, dict):
        raise ValueError("predictions must be a JSON object")
    if not predictions.get("field") or not predictions.get("occupancy") or not predictions.get("track"):
        raise ValueError("submission requires non-empty field, occupancy and track sections")
    if predictions.get("field_unit") != "dBV/m":
        raise ValueError(
            "submission field predictions must be in dBV/m; "
            f"got {predictions.get('field_unit')!r}; calibrate or convert the field first"
        )
    if predictions.get("unit_status") not in (None, "calibrated"):
        raise ValueError(
            "submission field unit status must be calibrated; "
            f"got {predictions.get('unit_status')!r}"
        )

    cfg = config
    tz_name = (
        timezone_name
        or (cfg.get("submission.timezone") if cfg is not None else None)
        or (cfg.get("service.output_timezone") if cfg is not None else None)
        or "UTC"
    )
    tz = _timezone(str(tz_name))
    profile = str(profile)

    field_rows = _field_rows(predictions, tz)
    occupancy_rows = _occupancy_rows(predictions, tz)
    track_rows = _track_rows(predictions, tz)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    write_csv(
        output / "field_strength.csv",
        [
            "cell_id",
            "east_m",
            "north_m",
            "time",
            "time_utc",
            "field_strength_dBv_m",
            "field_strength_V_m",
            "p10_dBv_m",
            "p90_dBv_m",
            "basis",
            "quality",
        ],
        [
            [
                row["cell_id"],
                row["east_m"],
                row["north_m"],
                row["time"],
                row["time_utc"],
                row["field_strength_dBv_m"],
                row["field_strength_V_m"],
                row["p10_dBv_m"],
                row["p90_dBv_m"],
                row["basis"],
                row["quality"],
            ]
            for row in field_rows
        ],
    )
    write_csv(
        output / "occupancy.csv",
        [
            "source_id",
            "time",
            "time_utc",
            "occupancy_pct",
            "p10_pct",
            "p90_pct",
            "basis",
            "quality",
        ],
        [
            [
                row["source_id"],
                row["time"],
                row["time_utc"],
                row["occupancy_pct"],
                row["p10_pct"],
                row["p90_pct"],
                row["basis"],
                row["quality"],
            ]
            for row in occupancy_rows
        ],
    )
    write_csv(
        output / "trajectory.csv",
        [
            "trajectory_id",
            "source_id",
            "time",
            "time_utc",
            "east_m",
            "north_m",
            "confidence",
            "basis",
        ],
        [
            [
                row["trajectory_id"],
                row["source_id"],
                row["time"],
                row["time_utc"],
                row["east_m"],
                row["north_m"],
                row["confidence"],
                row["basis"],
            ]
            for row in track_rows
        ],
    )

    cell_ids = sorted({row["cell_id"] for row in field_rows})
    horizon_minutes = predictions.get("horizon_minutes")
    warnings = list(predictions.get("warnings", []) or [])
    expected_cells = cfg.get("submission.expected_field_cells", 5) if cfg is not None else 5
    if expected_cells and len(cell_ids) != int(expected_cells):
        warnings.append(
            f"submission field export contains {len(cell_ids)} cells, expected {expected_cells}"
        )
    expected_minutes = cfg.get("submission.expected_horizon_minutes", 5) if cfg is not None else 5
    if expected_minutes and horizon_minutes != expected_minutes:
        warnings.append(
            f"submission horizon is {horizon_minutes} minutes, expected {expected_minutes}"
        )

    files = [
        "field_strength.csv",
        "occupancy.csv",
        "trajectory.csv",
    ]
    checksums = {name: sha256_file(output / name) for name in files}
    manifest = {
        "schema_version": 1,
        "profile": profile,
        "evaluation_id": evaluation_id,
        "engine_version": predictions.get("engine_version"),
        "origin_utc": predictions.get("origin_utc"),
        "origin_local": (
            _localize(predictions["origin_utc"], tz)[0]
            if predictions.get("origin_utc")
            else None
        ),
        "timezone": str(tz_name),
        "horizon_minutes": horizon_minutes,
        "step_minutes": predictions.get("step_minutes"),
        "step_s": predictions.get("step_s"),
        "field_unit": predictions.get("field_unit", "dBV/m"),
        "cell_ids": cell_ids,
        "counts": {
            "field_rows": len(field_rows),
            "occupancy_rows": len(occupancy_rows),
            "trajectory_rows": len(track_rows),
            "field_cells": len(cell_ids),
            "field_horizons": len(predictions.get("field", []) or []),
            "occupancy_sources": len(
                {row["source_id"] for row in occupancy_rows}
            ),
            "trajectories": len(predictions.get("track", []) or []),
        },
        "files": files,
        "sha256": checksums,
        "warnings": warnings,
        "field_note": (
            "field_strength_dBv_m is a calibrated field-strength prediction; "
            "field_strength_V_m is 10**(dBV/m/20)."
        ),
        "occupancy_note": (
            "occupancy_pct is a source-level percentage over the requested horizon; "
            "it is not a channel-level or band-level occupancy estimate."
        ),
        "trajectory_note": (
            "east_m/north_m are local Cartesian coordinates; the export does not "
            "invent altitude or a global coordinate frame."
        ),
    }
    if source_manifest is not None:
        manifest["source_manifest"] = source_manifest
    if source_diagnostics is not None:
        manifest["source_diagnostics"] = source_diagnostics
    write_json(output / "submission_manifest.json", manifest)
    write_json(
        output / "submission.json",
        {
            "schema_version": 1,
            "profile": profile,
            "evaluation_id": evaluation_id,
            "timezone": str(tz_name),
            "predictions": predictions,
        },
    )
    return manifest
