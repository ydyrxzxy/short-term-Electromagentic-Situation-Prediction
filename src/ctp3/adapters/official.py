"""Adapter for an official/handover package with a manifest."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..calibration import CalibrationError, FieldCalibrator, load_calibrator
from ..config import Config
from ..io import read_json, read_table
from ..schema import (
    CanonicalDataset, FieldRecord, GridSpec, OccupancyRecord, TargetCell, TrackRecord,
)
from ..timeutil import parse_time
from ._parse import (
    FIELD_CELL, FIELD_EAST, FIELD_FREQ, FIELD_NORTH, FIELD_RECEIVER, FIELD_ROUND,
    FIELD_TIME, FIELD_UNIT, FIELD_VALUE, OCC_BANDWIDTH, OCC_CENTER, OCC_CHANNEL,
    OCC_CLASS, OCC_ROUND, OCC_SOURCE, OCC_STATE, OCC_TIME, OCC_VALUE, OCC_WINDOW,
    TRACK_DOA, TRACK_EAST, TRACK_ELEV, TRACK_ID, TRACK_NORTH, TRACK_ROUND,
    TRACK_SIGMA, TRACK_SOURCE, TRACK_TARGET, TRACK_TIME, TRACK_TYPE, TRACK_UP,
    ParseStats, parse_bool, parse_float, parse_optional_float, parse_percent,
    parse_row_time, pick,
)
from .legacy_csv import _canonical_field, files_by_task


class OfficialAdapter:
    def __init__(self, root: str | Path, config: Config):
        self.root = Path(root)
        self.config = config
        self.stats = ParseStats()
        self.calibrator: FieldCalibrator | None = None
        cal_path = config.get("field.calibration_path") or ""
        if cal_path:
            self.calibrator = load_calibrator(cal_path)

    def load(self) -> CanonicalDataset:
        if not self.root.exists():
            raise FileNotFoundError(self.root)
        manifest = read_json(self.root / "manifest.json")
        if not isinstance(manifest, dict):
            raise ValueError("manifest.json root must be an object")
        paths = files_by_task(self.root, manifest.get("files"))
        ds = CanonicalDataset()
        ds.metadata["adapter"] = "official"
        ds.metadata["manifest"] = manifest
        ds.metadata["input_files"] = [str(p) for task in paths.values() for p in task]
        ds.field_unit = _manifest_unit(manifest, self.config)
        if manifest.get("prediction_origin_utc"):
            ds.origin_utc = parse_time(manifest["prediction_origin_utc"], default_tz=self.config.get("assume_timezone", "UTC"))
        ds.target_cells = _manifest_target_cells(manifest)
        ds.grid_spec = _manifest_grid(manifest, self.config)

        for p in paths["field"]:
            rows = self._records(p, "field")
            for row in rows:
                self.stats.input["field"] += 1
                rec = self._parse_field(row)
                if rec is not None:
                    ds.field.append(rec)
        for p in paths["occupancy"]:
            rows = self._records(p, "occupancy")
            for row in rows:
                self.stats.input["occupancy"] += 1
                rec = self._parse_occupancy(row)
                if rec is not None:
                    ds.occupancy.append(rec)
        for p in paths["track"]:
            rows = self._records(p, "track")
            for row in rows:
                self.stats.input["track"] += 1
                rec = self._parse_track(row)
                if rec is not None:
                    ds.tracks.append(rec)

        ds.field.sort(key=lambda r: (r.t_utc, r.cell_id))
        ds.occupancy.sort(key=lambda r: (r.t_utc, r.source_id, r.channel_id))
        ds.tracks.sort(key=lambda r: (r.trajectory_id, r.t_utc))
        _set_units(ds, self.stats)
        ds.diagnostics["parse"] = self.stats.as_dict()
        return ds

    def _records(self, path: Path, task: str) -> list[dict[str, Any]]:
        if not path.exists():
            self.stats.warnings.append(f"missing {task} file: {path}")
            return []
        try:
            return read_table(path)
        except Exception as exc:
            self.stats.fail(task, f"read error: {exc}")
            return []

    def _parse_field(self, row: dict[str, Any]) -> FieldRecord | None:
        try:
            t = parse_row_time(pick(row, FIELD_TIME), self.config)
            x = parse_float(pick(row, FIELD_EAST), name="east_m")
            y = parse_float(pick(row, FIELD_NORTH), name="north_m")
            raw = parse_float(pick(row, FIELD_VALUE), name="field value")
            raw_unit = _row_field_unit(row, self.config, self.root)
            receiver = pick(row, FIELD_RECEIVER)
            freq = parse_optional_float(pick(row, FIELD_FREQ))
            value, unit = _canonical_field(raw, raw_unit, receiver, freq, self.calibrator)
            cid = pick(row, FIELD_CELL)
            if cid in (None, ""):
                g = self.config.get("grid")
                ix = round((x - float(g["origin_east_m"])) / float(g["step_m"]))
                iy = round((y - float(g["origin_north_m"])) / float(g["step_m"]))
                cid = f"G{ix}_{iy}"
            round_id = pick(row, FIELD_ROUND)
            up = parse_optional_float(pick(row, ("up_m", "up", "z_m", "altitude_m")))
            return FieldRecord(
                t_utc=t, cell_id=str(cid), east_m=x, north_m=y, up_m=up,
                value=value, unit=unit, value_original=raw, unit_original=raw_unit,
                receiver_id=str(receiver) if receiver not in (None, "") else None,
                round_id=str(round_id) if round_id not in (None, "") else None,
            )
        except (ValueError, TypeError, CalibrationError) as exc:
            self.stats.fail("field", str(exc))
            return None

    def _parse_occupancy(self, row: dict[str, Any]) -> OccupancyRecord | None:
        try:
            t = parse_row_time(pick(row, OCC_TIME), self.config)
            source = pick(row, OCC_SOURCE)
            if source in (None, ""):
                raise ValueError("missing source")
            pct = parse_percent(pick(row, OCC_VALUE))
            if not (0.0 <= pct <= 100.0):
                raise ValueError("occupancy_pct outside [0,100]")
            window = pick(row, OCC_WINDOW)
            window_s = int(parse_float(window)) if window not in (None, "") else int(self.config.get("occupancy.step_s", 60))
            source_class = pick(row, OCC_CLASS)
            round_id = pick(row, OCC_ROUND)
            return OccupancyRecord(
                t_utc=t, source_id=str(source),
                channel_id=str(pick(row, OCC_CHANNEL) or "default"),
                center_hz=float(parse_optional_float(pick(row, OCC_CENTER)) or 0.0),
                bandwidth_hz=float(parse_optional_float(pick(row, OCC_BANDWIDTH)) or 0.0),
                occupancy_pct=pct, window_s=window_s,
                state=str(pick(row, OCC_STATE) or "unknown"),
                source_class=str(source_class) if source_class not in (None, "") else None,
                round_id=str(round_id) if round_id not in (None, "") else None,
            )
        except (ValueError, TypeError) as exc:
            self.stats.fail("occupancy", str(exc))
            return None

    def _parse_track(self, row: dict[str, Any]) -> TrackRecord | None:
        try:
            tid = pick(row, TRACK_ID)
            if tid in (None, ""):
                raise ValueError("missing trajectory_id")
            t = parse_row_time(pick(row, TRACK_TIME), self.config)
            x = parse_float(pick(row, TRACK_EAST), name="east_m")
            y = parse_float(pick(row, TRACK_NORTH), name="north_m")
            up = parse_optional_float(pick(row, TRACK_UP))
            source = pick(row, TRACK_SOURCE)
            sigma = parse_optional_float(pick(row, TRACK_SIGMA))
            doa = parse_optional_float(pick(row, TRACK_DOA))
            elev = parse_optional_float(pick(row, TRACK_ELEV))
            stype = pick(row, TRACK_TYPE)
            is_target = parse_bool(pick(row, TRACK_TARGET), True)
            round_id = pick(row, TRACK_ROUND)
            return TrackRecord(
                trajectory_id=str(tid), t_utc=t, east_m=x, north_m=y, up_m=up,
                source_id=str(source) if source not in (None, "") else None,
                sigma_xy_m=sigma, doa_deg=doa, elev_deg=elev,
                source_type=str(stype) if stype not in (None, "") else None,
                is_target=is_target,
                round_id=str(round_id) if round_id not in (None, "") else None,
            )
        except (ValueError, TypeError) as exc:
            self.stats.fail("track", str(exc))
            return None


def _manifest_unit(manifest: dict, config: Config) -> str:
    unit = manifest.get("field_unit")
    if unit is None:
        unit = manifest.get("field_unit_original")
    if unit is None:
        unit = config.get("field.default_unit", "unknown")
    from ..schema import normalise_field_unit
    return normalise_field_unit(unit)


def _row_field_unit(row: dict[str, Any], config: Config, root: Path) -> str:
    from ..schema import normalise_field_unit
    unit = pick(row, FIELD_UNIT)
    if unit is None:
        # Prefer explicit value column semantics, then manifest-level unit.
        value = pick(row, FIELD_VALUE)
        if "power_dbm" in row or "p_dbm" in row or "power" in row:
            unit = "dBm"
        elif unit is None:
            manifest = _manifest_cache(root)
            unit = manifest.get("field_unit", config.get("field.default_unit", "unknown"))
    unit = normalise_field_unit(unit)
    if unit == "unknown":
        raise ValueError("field unit is missing or unknown")
    return unit


_MANIFEST_CACHE: dict[str, dict] = {}


def _manifest_cache(root: Path) -> dict:
    key = str(root.resolve())
    if key not in _MANIFEST_CACHE:
        try:
            _MANIFEST_CACHE[key] = read_json(root / "manifest.json")
        except Exception:
            _MANIFEST_CACHE[key] = {}
    return _MANIFEST_CACHE[key]


def _manifest_target_cells(manifest: dict) -> list[TargetCell]:
    raw = manifest.get("target_cells") or manifest.get("grid_cells") or []
    out = []
    if not isinstance(raw, list):
        return out
    for i, item in enumerate(raw):
        if isinstance(item, dict):
            cid = str(item.get("cell_id") or item.get("id") or f"T{i + 1}")
            if "east_m" in item and "north_m" in item:
                out.append(TargetCell(cid, float(item["east_m"]), float(item["north_m"]),
                                      float(item["up_m"]) if item.get("up_m") is not None else None))
        elif isinstance(item, (list, tuple)) and len(item) >= 3:
            out.append(TargetCell(str(item[0]), float(item[1]), float(item[2])))
    return out


def _manifest_grid(manifest: dict, config: Config) -> GridSpec:
    g = config.section("grid")
    raw = manifest.get("grid_spec") or {}
    return GridSpec(
        origin_east_m=float(raw.get("origin_east_m", g["origin_east_m"])),
        origin_north_m=float(raw.get("origin_north_m", g["origin_north_m"])),
        step_m=float(raw.get("step_m", g["step_m"])),
        width_m=float(raw.get("width_m", g["width_m"])),
        height_m=float(raw.get("height_m", g["height_m"])),
        altitude_m=float(raw.get("altitude_m", g["altitude_m"])),
    )


def _set_units(ds: CanonicalDataset, stats: ParseStats) -> None:
    units = {r.unit for r in ds.field}
    if not units:
        ds.field_unit, ds.field_unit_status = "unknown", "unknown"
    elif len(units) > 1:
        raise ValueError(f"mixed field units after calibration: {sorted(units)}")
    else:
        ds.field_unit = units.pop()
        ds.field_unit_status = "calibrated" if ds.field_unit == "dBV/m" else (
            "legacy" if ds.field_unit == "dBm" and ds.metadata.get("adapter") == "legacy_csv" else "uncalibrated")
    if ds.field_unit != "dBV/m" and ds.field:
        stats.warnings.append(
            f"field unit is {ds.field_unit}; official dBV/m submission is not allowed without calibration")

