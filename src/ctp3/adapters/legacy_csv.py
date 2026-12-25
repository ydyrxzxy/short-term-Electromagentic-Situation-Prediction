"""Adapter for the legacy ``engine3`` history directory."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

from ..calibration import CalibrationError, FieldCalibrator, load_calibrator
from ..config import Config
from ..io import read_table
from ..schema import (
    CanonicalDataset, FieldRecord, GridSpec, OccupancyRecord, TargetCell, TrackRecord,
    field_to_dbv_m, normalise_field_unit,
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


def files_by_task(root: Path, manifest_files: dict[str, Any] | None = None) -> dict[str, list[Path]]:
    """Map legacy/official table paths to field/occupancy/track."""
    out: dict[str, list[Path]] = {"field": [], "occupancy": [], "track": []}
    if manifest_files:
        if isinstance(manifest_files, dict):
            for task, value in manifest_files.items():
                key = str(task).lower()
                if key not in out:
                    continue
                values = value if isinstance(value, list) else [value]
                out[key] = [root / str(v) for v in values]
        elif isinstance(manifest_files, list):
            for value in manifest_files:
                path = root / str(value)
                stem = path.name.lower()
                for task in out:
                    if task in stem:
                        out[task].append(path)
        return out
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in (".csv", ".json", ".jsonl"):
            continue
        if path.name.lower() == "manifest.json":
            continue
        stem = path.name.lower()
        for task in out:
            if stem.startswith(task) or task in stem:
                out[task].append(path)
                break
    return out


class LegacyCsvAdapter:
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
        paths = files_by_task(self.root)
        ds = CanonicalDataset()
        ds.metadata["adapter"] = "legacy_csv"
        ds.metadata["input_files"] = [str(p) for task in paths.values() for p in task]

        for p in paths["field"]:
            for row in read_table(p):
                self.stats.input["field"] += 1
                rec = self._parse_field(row)
                if rec is not None:
                    ds.field.append(rec)
        for p in paths["occupancy"]:
            for row in read_table(p):
                self.stats.input["occupancy"] += 1
                rec = self._parse_occupancy(row)
                if rec is not None:
                    ds.occupancy.append(rec)
        for p in paths["track"]:
            for row in read_table(p):
                self.stats.input["track"] += 1
                rec = self._parse_track(row)
                if rec is not None:
                    ds.tracks.append(rec)

        ds.field = _dedup(ds.field, lambda r: (r.t_utc, r.cell_id, r.receiver_id))
        ds.occupancy = _dedup(ds.occupancy, lambda r: (r.t_utc, r.source_id, r.channel_id))
        ds.tracks = _dedup(ds.tracks, lambda r: (r.trajectory_id, r.t_utc))
        ds.field.sort(key=lambda r: (r.t_utc, r.cell_id))
        ds.occupancy.sort(key=lambda r: (r.t_utc, r.source_id, r.channel_id))
        ds.tracks.sort(key=lambda r: (r.trajectory_id, r.t_utc))

        _set_field_unit(ds, legacy=True)
        self._set_grid(ds)
        ds.diagnostics["parse"] = self.stats.as_dict()
        self.stats.kept["field"] = len(ds.field)
        self.stats.kept["occupancy"] = len(ds.occupancy)
        self.stats.kept["track"] = len(ds.tracks)
        ds.diagnostics["parse"] = self.stats.as_dict()
        return ds

    def _set_grid(self, ds: CanonicalDataset) -> None:
        g = self.config.section("grid")
        ds.grid_spec = GridSpec(
            origin_east_m=float(g["origin_east_m"]),
            origin_north_m=float(g["origin_north_m"]),
            step_m=float(g["step_m"]),
            width_m=float(g["width_m"]),
            height_m=float(g["height_m"]),
            altitude_m=float(g["altitude_m"]),
        )
        ds.target_cells = [
            TargetCell(str(x["cell_id"]), float(x["east_m"]), float(x["north_m"]))
            for x in (self.config.get("service.target_cells", []) or [])
            if isinstance(x, dict)
        ]

    def _cell_id(self, row: dict[str, Any], x: float, y: float) -> str:
        explicit = pick(row, FIELD_CELL)
        if explicit not in (None, ""):
            return str(explicit)
        g = self.config.get("grid")
        ix = round((x - float(g["origin_east_m"])) / float(g["step_m"]))
        iy = round((y - float(g["origin_north_m"])) / float(g["step_m"]))
        return f"G{ix}_{iy}"

    def _parse_field(self, row: dict[str, Any]) -> FieldRecord | None:
        try:
            t = parse_row_time(pick(row, FIELD_TIME), self.config)
            x = parse_float(pick(row, FIELD_EAST), name="east_m")
            y = parse_float(pick(row, FIELD_NORTH), name="north_m")
            raw = parse_float(pick(row, FIELD_VALUE), name="field value")
            raw_unit = normalise_field_unit(pick(row, FIELD_UNIT) or self.config.get("legacy_field_unit", "dBm"))
            receiver = pick(row, FIELD_RECEIVER)
            freq = parse_optional_float(pick(row, FIELD_FREQ))
            if raw_unit == "unknown":
                raise ValueError(f"unknown field unit: {pick(row, FIELD_UNIT)}")
            value, unit = _canonical_field(raw, raw_unit, receiver, freq, self.calibrator)
            return FieldRecord(
                t_utc=t, cell_id=self._cell_id(row, x, y), east_m=x, north_m=y,
                value=value, unit=unit, value_original=raw, unit_original=raw_unit,
                receiver_id=str(receiver) if receiver not in (None, "") else None,
                round_id=(str(pick(row, FIELD_ROUND)) if pick(row, FIELD_ROUND) not in (None, "") else None),
                quality="ok",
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
                channel_id=str(pick(row, OCC_CHANNEL) or "legacy"),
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


def _canonical_field(raw: float, raw_unit: str, receiver, freq,
                     calibrator: FieldCalibrator | None) -> tuple[float, str]:
    if raw_unit == "dBm":
        if calibrator is not None:
            return calibrator.apply(raw, None if receiver in (None, "") else str(receiver), freq), "dBV/m"
        return raw, "dBm"
    if raw_unit == "dBμV":
        if calibrator is not None and any(e.input_unit == raw_unit for e in calibrator.entries):
            entry = calibrator.select(str(receiver) if receiver else None, freq, raw_unit)
            return entry.apply(raw), "dBV/m"
        # Receiver input level is not an electric field strength. Keep it as an
        # explicitly uncalibrated legacy unit; never fabricate a dBV/m value.
        return raw, "dBμV"
    converted = field_to_dbv_m(raw, raw_unit)
    if converted is None:
        raise ValueError(f"unsupported field unit: {raw_unit}")
    return converted, "dBV/m"


def _set_field_unit(ds: CanonicalDataset, *, legacy: bool) -> None:
    units = {r.unit for r in ds.field}
    if not units:
        ds.field_unit, ds.field_unit_status = "unknown", "unknown"
        return
    if len(units) > 1:
        raise ValueError(f"mixed field units after conversion: {sorted(units)}")
    ds.field_unit = units.pop()
    if ds.field_unit == "dBV/m":
        ds.field_unit_status = "calibrated"
    elif ds.field_unit == "dBm":
        ds.field_unit_status = "legacy" if legacy else "uncalibrated"
    else:
        ds.field_unit_status = "uncalibrated"


def _dedup(rows: list[Any], key):
    seen = OrderedDict()
    duplicates = 0
    for row in rows:
        k = key(row)
        if k in seen:
            duplicates += 1
        seen[k] = row
    if duplicates:
        # Store the count on the row's dataset later; adapters include it in
        # ParseStats via their own stats object.
        pass
    return list(seen.values())

