"""Adapter for the organiser's standalone JSON task package.

The package has no manifest.  Inputs are the reconstruction files
``field.json``, ``occupancy.json`` and ``track.json`` (``signals.json`` is
ignored by the third-task predictor).  The JSON shapes follow the organiser's
result-submission specification rather than the canonical CSV contract.

Important design choices:

* Field values are used in the numerical scale of the input.  The specification
  labels field strength as dBV/m; we do not apply a hidden +120/-120 offset.
* Track points may use ``lon``/``lat``/``alt`` or local ``x``/``y``/``z`` and
  either ISO timestamps or numeric seconds.  Both styles are preserved through
  ``dataset.metadata["input_style"]`` so the official exporter can write the
  prediction back in the same convention.
* A field/occupancy file has no timestamp of its own.  It is aligned to the
  latest track timestamp (the prediction origin); if there is no track file the
  configurable default origin is used.
"""
from __future__ import annotations

import math
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..config import Config
from ..io import read_json
from ..official_scoring import track_source_id
from ..schema import (
    CanonicalDataset, FieldRecord, GridSpec, OccupancyRecord, TargetCell, TrackRecord,
    normalise_field_unit,
)
from ..timeutil import parse_time, to_iso
from ._parse import ParseStats


_NUMERIC_TZ_BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _load_json(path: Path) -> Any:
    if not path.exists():
        return None
    return read_json(path)


def looks_like_official_json(root: str | Path) -> bool:
    """Return True when *root* is an organiser JSON package (no manifest)."""
    root = Path(root)
    if not root.is_dir():
        return False
    if (root / "manifest.json").exists():
        return False
    field = _load_json(root / "field.json")
    occupancy = _load_json(root / "occupancy.json")
    track = _load_json(root / "track.json")
    field_ok = isinstance(field, dict) and isinstance(field.get("grids"), list)
    occ_ok = isinstance(occupancy, dict) and (
        isinstance(occupancy.get("channel"), list) or isinstance(occupancy.get("band"), list)
    )
    track_ok = isinstance(track, dict) and isinstance(track.get("tracks"), list)
    # At least one predictor input must be present.
    return bool(field_ok or occ_ok or track_ok)


class OfficialJsonAdapter:
    def __init__(self, root: str | Path, config: Config):
        self.root = Path(root)
        self.config = config
        self.stats = ParseStats()

    def load(self) -> CanonicalDataset:
        if not self.root.exists():
            raise FileNotFoundError(self.root)
        raw_field = _load_json(self.root / "field.json")
        raw_occ = _load_json(self.root / "occupancy.json")
        raw_track = _load_json(self.root / "track.json")
        raw_signals = _load_json(self.root / "signals.json")

        if self.config.get("submission.strict"):
            self._check_package(raw_field, raw_occ, raw_track)
        time_info = self._track_time_info(raw_track)
        origin = time_info["origin_utc"]
        # An explicit cutoff describes the time of the untimestamped field
        # and duty summaries. Reject a history that extends past it.
        cutoff = self.config.get("service.official_origin")
        if cutoff is not None:
            supplied = _point_time(cutoff, time_mode=time_info["style"]["time_mode"]
                                   if _looks_like_number(cutoff) else "iso",
                                   base=_NUMERIC_TZ_BASE, default_tz=time_info["style"]["timezone"])
            if raw_track and supplied < origin:
                raise ValueError("history contains samples after the requested cutoff")
            origin = supplied
        elif self.config.get("submission.strict") and raw_track:
            raw_times = [p["t"] for r in raw_track["tracks"] for p in r["points"]]
            start = min(_point_time(t, time_mode=time_info["style"]["time_mode"],
                                    base=_NUMERIC_TZ_BASE, default_tz=time_info["style"]["timezone"])
                        for t in raw_times)
            if time_info["style"]["time_mode"] == "numeric" and all(0 <= float(v) <= 600 for v in raw_times):
                origin = _NUMERIC_TZ_BASE + timedelta(seconds=600)
            elif 590 <= (origin - start).total_seconds() < 600 and start.second == 0:
                origin = start + timedelta(seconds=600)
        time_info["origin_utc"] = origin
        time_info["style"]["anonymous"] = []
        if isinstance(raw_track, dict) and isinstance(raw_track.get("tracks"), list):
            time_info["style"]["anonymous"] = [
                f"T{i+1}" for i, track in enumerate(raw_track["tracks"])
                if track_source_id(track) is None
            ]
        ds = CanonicalDataset()
        ds.metadata["adapter"] = "official_json"
        ds.metadata["official_json"] = True
        ds.origin_utc = origin
        ds.metadata["input_files"] = [
            str(self.root / name)
            for name in ("field.json", "occupancy.json", "track.json", "signals.json")
            if (self.root / name).exists()
        ]
        ds.metadata["input_style"] = time_info["style"]
        if raw_signals is not None:
            ds.metadata["signals_present"] = True

        field_records, targets = self._field(raw_field, origin, ds)
        occ_records = self._occupancy(raw_occ, origin, ds)
        auxiliary = self.root / "track_candidates.json"
        if auxiliary.is_file() and self.config.get("track.short_window"):
            raw_track = self._merge_candidates(raw_track, read_json(auxiliary), time_info)
            ds.metadata["input_files"].append(str(auxiliary))
        track_records = self._tracks(raw_track, time_info, ds)
        style = ds.metadata.get("input_style")
        if isinstance(style, dict):
            style["coord_mode"] = ds.metadata.get("coord_mode")
            style["geo_origin"] = ds.metadata.get("geo_origin")
        ds.field.extend(field_records)
        ds.occupancy.extend(occ_records)
        # Optional internal handoff, separate from the seven public files.
        detail = self.root / "occupancy_minutes.json"
        intervals = self.root / "channel_samples.csv"
        if (detail.is_file() or intervals.is_file()) and self.config.get("occupancy.short_window"):
            if intervals.is_file() and detail.is_file():
                raise ValueError("supply either channel_samples.csv or occupancy_minutes.json")
            if intervals.is_file():
                from ..channel import minute_duty
                ds.metadata["input_files"].append(str(intervals))
                series = minute_duty(intervals, {row.source_id for row in occ_records})
            else:
                ds.metadata["input_files"].append(str(detail))
                series = read_json(detail)["sources"]
            if not isinstance(series, dict):
                raise ValueError("minute sources must be an object keyed by source ID")
            max_age = self.config.get("occupancy.max_minute_age")
            for row in occ_records:
                if row.source_id not in series:
                    continue
                values = series[row.source_id]
                if not isinstance(values, list) or not 1 <= len(values) <= 10:
                    raise ValueError("expected one to ten historical minutes per source")
                observed = [i for i, v in enumerate(values) if v is not None]
                if any(isinstance(values[i], bool) or not 0 <= float(values[i]) <= 100 for i in observed):
                    raise ValueError("minute occupancy outside [0,100]")
                if len(observed) < 2 or (max_age is not None and len(values)-1-observed[-1] > max_age):
                    self.stats.warnings.append(f"{row.source_id}: using aggregate, insufficient or stale minute data")
                    ds.metadata.setdefault("minute_fallbacks", []).append(row.source_id)
                    continue
                ds.occupancy.remove(row)
                for i, value in enumerate(values):
                    if value is not None:
                        ds.occupancy.append(replace(
                            row, t_utc=origin - timedelta(minutes=len(values)-1-i),
                            occupancy_pct=float(value), window_s=60, state="observed"))
        ds.tracks.extend(track_records)
        ds.target_cells = targets
        ds.grid_spec = self._grid_spec(targets)
        ds.field.sort(key=lambda r: (r.t_utc, r.cell_id))
        ds.occupancy.sort(key=lambda r: (r.t_utc, r.source_id, r.channel_id))
        ds.tracks.sort(key=lambda r: (r.trajectory_id, r.t_utc))
        self._set_units(ds)
        self.stats.kept["field"] = len(ds.field)
        self.stats.kept["occupancy"] = len(ds.occupancy)
        self.stats.kept["track"] = len(ds.tracks)
        ds.diagnostics["parse"] = self.stats.as_dict()
        return ds

    @staticmethod
    def _merge_candidates(primary, extra, time_info):
        """Accept additional fixes only for explicit, known source IDs."""
        from ..official_scoring import _parse_track_file
        if (not isinstance(primary, dict) or not isinstance(extra, dict)
                or "tracks" not in primary or "tracks" not in extra):
            raise ValueError("track_candidates.json requires a track package")
        original = _parse_track_file(primary, "history")
        candidates = _parse_track_file(extra, "track candidates")
        if any(original[k] != candidates[k] for k in ("time_mode", "coord_mode")):
            raise ValueError("track candidate coordinate or time format mismatch")
        style = time_info["style"]
        origin = time_info["origin_utc"]
        known = {track_source_id(row) for row in primary["tracks"]}
        for row in extra["tracks"]:
            source = track_source_id(row)
            if source is None or source not in known:
                raise ValueError("track candidate needs a known source_id")
            for point in row["points"]:
                stamp = _point_time(point["t"], time_mode=style["time_mode"],
                                    base=_NUMERIC_TZ_BASE, default_tz=style["timezone"])
                if not 0 <= (origin - stamp).total_seconds() <= 600:
                    raise ValueError("track candidate outside observation window")
        # Keep the primary points first to retain the same geographic origin.
        return {"tracks": primary["tracks"] + extra["tracks"]}

    @staticmethod
    def _check_package(field, occ, tracks):
        from ..official_scoring import _grid_map, _channel_map, _parse_track_file
        if not all(isinstance(x, dict) for x in (field, occ, tracks)):
            raise ValueError("field.json, occupancy.json and track.json are required")
        grids = _grid_map(field, "history")
        if len(grids) != 5 or any(len(v) != 10 for v in grids.values()):
            raise ValueError("expected 5 distinct grids with 10 historical values each")
        _channel_map(occ, "history")
        _parse_track_file(tracks, "history")
        ids = [track_source_id(r) or f"T{i+1}"
               for i, r in enumerate(tracks["tracks"])]
        if len(set(ids)) != len(ids) or any(not r["points"] for r in tracks["tracks"]):
            raise ValueError("empty or duplicate track")

    # ------------------------------------------------------------------ time
    def _track_time_info(self, raw_track: Any) -> dict[str, Any]:
        """Determine prediction origin and the public time convention."""
        points: list[dict[str, Any]] = []
        if isinstance(raw_track, dict):
            tracks = raw_track.get("tracks")
            if isinstance(tracks, list):
                for track in tracks:
                    if isinstance(track, dict) and isinstance(track.get("points"), list):
                        points.extend(p for p in track["points"] if isinstance(p, dict))
        values = [p.get("t") for p in points if p.get("t") is not None]
        default_tz = str(self.config.get("assume_timezone", "UTC"))
        if not values:
            explicit = self.config.get("service.official_origin")
            origin = parse_time(explicit, default_tz=default_tz) if explicit else _NUMERIC_TZ_BASE
            return {
                "origin_utc": origin,
                "style": {
                    "time_mode": "numeric",
                    "numeric_base_utc": to_iso(_NUMERIC_TZ_BASE),
                    "iso_naive": False,
                    "timezone": default_tz,
                },
            }
        numeric = all(_looks_like_number(v) for v in values)
        if numeric:
            nums = [float(v) for v in values]
            times = [_NUMERIC_TZ_BASE + timedelta(seconds=n) for n in nums]
            origin = max(times)
            return {
                "origin_utc": origin,
                "numeric_base_utc": _NUMERIC_TZ_BASE,
                "style": {
                    "time_mode": "numeric",
                    "numeric_base_utc": to_iso(_NUMERIC_TZ_BASE),
                    "timezone": default_tz,
                    "iso_naive": False,
                },
            }
        naive = any(isinstance(v, str) and "T" in v and not _has_tz(v) for v in values)
        times = [parse_time(v, default_tz=default_tz) for v in values]
        origin = max(times)
        return {
            "origin_utc": origin,
            "style": {
                "time_mode": "iso",
                "iso_naive": bool(naive),
                "timezone": default_tz,
                "iso_example": str(values[0]),
                "numeric_base_utc": to_iso(_NUMERIC_TZ_BASE),
            },
        }

    # ---------------------------------------------------------------- field
    def _field(
        self, raw: Any, origin: datetime, ds: CanonicalDataset
    ) -> tuple[list[FieldRecord], list[TargetCell]]:
        unit = normalise_field_unit(
            self.config.get("service.official_field_unit", "dBV/m")
        )
        if unit == "unknown":
            unit = "dBV/m"
        sources = self._field_grids(raw)
        step_s = int(self.config.get("field.step_s", 60))
        config_cells = _config_target_cells(self.config)
        records: list[FieldRecord] = []
        targets: list[TargetCell] = []
        for index, (grid_id, values) in enumerate(sources):
            cell = config_cells.get(grid_id)
            if cell is None:
                # Synthetic but deterministic coordinates: the sample format
                # does not carry spatial coordinates.  The field engine uses
                # the cell_id and its own time series; these coordinates only
                # matter if a spatial fallback is requested.
                step = float(self.config.get("grid.step_m", 10.0))
                cell = TargetCell(grid_id, index * step, 0.0)
            targets.append(cell)
            n = len(values)
            for i, value in enumerate(values):
                offset = n - i if self.config.get("field.short_window") else n - 1 - i
                t = origin - timedelta(seconds=offset * step_s)
                records.append(
                    FieldRecord(
                        t_utc=t,
                        cell_id=grid_id,
                        east_m=float(cell.east_m),
                        north_m=float(cell.north_m),
                        up_m=cell.up_m,
                        value=float(value),
                        unit=unit,
                        value_original=float(value),
                        unit_original=unit,
                        quality="ok",
                    )
                )
        if not sources:
            self.stats.warnings.append("official field.json has no grids")
        return records, targets

    def _field_grids(self, raw: Any) -> list[tuple[str, list[float]]]:
        if not isinstance(raw, dict):
            return []
        grids = raw.get("grids")
        if not isinstance(grids, list):
            return []
        out: list[tuple[str, list[float]]] = []
        for index, item in enumerate(grids):
            if not isinstance(item, dict):
                self.stats.fail("field", f"invalid grid entry: {item!r}")
                continue
            grid_id = item.get("grid_id", item.get("cell_id", item.get("id")))
            if grid_id in (None, ""):
                grid_id = f"G{index + 1}"
            values_raw = item.get("values")
            if values_raw is None and "value" in item:
                values_raw = [item.get("value")]
            if not isinstance(values_raw, list):
                self.stats.fail("field", f"grid {grid_id} has no value list")
                continue
            values: list[float] = []
            for v in values_raw:
                try:
                    values.append(float(v))
                except (TypeError, ValueError):
                    self.stats.fail("field", f"grid {grid_id} has a non-numeric value: {v!r}")
            if values:
                out.append((str(grid_id), values))
        return out

    # ------------------------------------------------------------ occupancy
    def _occupancy(
        self, raw: Any, origin: datetime, ds: CanonicalDataset
    ) -> list[OccupancyRecord]:
        if not isinstance(raw, dict):
            return []
        channel = raw.get("channel")
        records: list[OccupancyRecord] = []
        if isinstance(channel, list):
            for item in channel:
                if not isinstance(item, dict):
                    continue
                source = item.get("source_id", item.get("source", item.get("id")))
                if source in (None, ""):
                    self.stats.fail("occupancy", f"missing source_id: {item!r}")
                    continue
                try:
                    pct = float(item.get("occupancy", item.get("pct", item.get("value"))))
                except (TypeError, ValueError):
                    self.stats.fail("occupancy", f"non-numeric occupancy for {source}")
                    continue
                if not (0.0 <= pct <= 100.0):
                    self.stats.fail("occupancy", f"occupancy outside [0,100] for {source}")
                    continue
                records.append(
                    OccupancyRecord(
                        t_utc=origin,
                        source_id=str(source),
                        channel_id=str(item.get("channel_id") or "default"),
                        center_hz=float(item.get("center_hz") or 0.0),
                        bandwidth_hz=float(item.get("bandwidth_hz") or 0.0),
                        occupancy_pct=pct,
                        window_s=int(item.get("window_s") or 600),
                        state="official_snapshot",
                        source_class=item.get("signal_type") or item.get("source_class"),
                    )
                )
        band = raw.get("band")
        if isinstance(band, list):
            ds.metadata["official_band_points"] = len(band)
        if not records:
            self.stats.warnings.append("official occupancy.json has no channel entries")
        return records

    # ---------------------------------------------------------------- track
    def _tracks(
        self, raw: Any, time_info: dict[str, Any], ds: CanonicalDataset
    ) -> list[TrackRecord]:
        if not isinstance(raw, dict):
            return []
        tracks = raw.get("tracks")
        if not isinstance(tracks, list):
            return []
        raw_points = [
            p
            for track in tracks
            if isinstance(track, dict) and isinstance(track.get("points"), list)
            for p in track["points"]
            if isinstance(p, dict)
        ]
        coord_mode = "lonlat" if any(
            p.get("lon") is not None and p.get("lat") is not None for p in raw_points
        ) else "xyz"
        lonlat_points = [
            (float(p["lon"]), float(p["lat"]))
            for p in raw_points
            if p.get("lon") is not None and p.get("lat") is not None
        ]
        if coord_mode == "lonlat" and lonlat_points:
            lon0 = float(self.config.get("service.official_geo_origin", {}).get("lon", lonlat_points[0][0]))
            lat0 = float(self.config.get("service.official_geo_origin", {}).get("lat", lonlat_points[0][1]))
            ds.metadata["geo_origin"] = {"lon": lon0, "lat": lat0}
            ds.metadata["coord_mode"] = "lonlat"
        else:
            lon0 = lat0 = 0.0
            ds.metadata["geo_origin"] = None
            ds.metadata["coord_mode"] = "xyz"
        default_tz = str(self.config.get("assume_timezone", "UTC"))
        base = time_info.get("numeric_base_utc") or _NUMERIC_TZ_BASE
        records: list[TrackRecord] = []
        for t_index, track in enumerate(tracks):
            if not isinstance(track, dict):
                continue
            points = track.get("points")
            if not isinstance(points, list):
                continue
            source = track_source_id(track) or f"T{t_index + 1}"
            for p in points:
                if not isinstance(p, dict):
                    continue
                try:
                    t = _point_time(
                        p.get("t"),
                        time_mode=time_info["style"]["time_mode"],
                        base=base,
                        default_tz=default_tz,
                    )
                    if coord_mode == "lonlat" and p.get("lon") is not None and p.get("lat") is not None:
                        east, north = _lonlat_to_local(float(p["lon"]), float(p["lat"]), lon0, lat0)
                        up = _optional_float(p.get("alt", p.get("z")))
                    else:
                        east = float(p.get("x", p.get("east_m")))
                        north = float(p.get("y", p.get("north_m")))
                        up = _optional_float(p.get("z", p.get("alt", p.get("up_m"))))
                except (TypeError, ValueError) as exc:
                    self.stats.fail("track", str(exc))
                    continue
                records.append(
                    TrackRecord(
                        trajectory_id=str(source),
                        t_utc=t,
                        east_m=east,
                        north_m=north,
                        up_m=up,
                        source_id=str(source),
                        is_target=True,
                    )
                )
        if not records:
            self.stats.warnings.append("official track.json has no track points")
        return records

    def _grid_spec(self, targets: list[TargetCell]) -> GridSpec:
        g = self.config.section("grid")
        spec = GridSpec(
            origin_east_m=float(g["origin_east_m"]),
            origin_north_m=float(g["origin_north_m"]),
            step_m=float(g["step_m"]),
            width_m=float(g["width_m"]),
            height_m=float(g["height_m"]),
            altitude_m=float(g["altitude_m"]),
        )
        spec.target_cells = list(targets)
        return spec

    def _set_units(self, ds: CanonicalDataset) -> None:
        units = {r.unit for r in ds.field}
        if not units:
            ds.field_unit, ds.field_unit_status = "unknown", "unknown"
        elif len(units) > 1:
            raise ValueError(f"mixed field units in official JSON: {sorted(units)}")
        else:
            ds.field_unit = next(iter(units))
            ds.field_unit_status = (
                "unknown" if ds.field_unit == "dBV/m" else "uncalibrated"
            )
        if ds.field_unit == "dBV/m":
            ds.metadata["field_unit_assumed"] = True
        if ds.field:
            self.stats.warnings.append(
                "official field.json carries no unit; values used as-is in the configured "
                f"unit ({ds.field_unit})"
            )


def _config_target_cells(config: Config) -> dict[str, TargetCell]:
    out: dict[str, TargetCell] = {}
    for i, item in enumerate(config.get("service.target_cells", []) or []):
        if not isinstance(item, dict):
            continue
        cid = str(item.get("cell_id") or item.get("id") or f"T{i + 1}")
        if "east_m" in item and "north_m" in item:
            out[cid] = TargetCell(cid, float(item["east_m"]), float(item["north_m"]),
                                  float(item["up_m"]) if item.get("up_m") is not None else None)
    return out


def _looks_like_number(value: Any) -> bool:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return True
    if isinstance(value, str):
        try:
            float(value.strip())
            return True
        except ValueError:
            return False
    return False


def _has_tz(value: str) -> bool:
    text = value.strip()
    if text.endswith(("Z", "z")):
        return True
    return len(text) >= 6 and text[-6] in "+-" and text[-5:].replace(":", "").isdigit()


def _optional_float(value: Any) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return float(value)


def _point_time(
    value: Any, *, time_mode: str, base: datetime, default_tz: str
) -> datetime:
    if time_mode == "numeric":
        return base + timedelta(seconds=float(value))
    return parse_time(value, default_tz=default_tz)


def _lonlat_to_local(lon: float, lat: float, lon0: float, lat0: float) -> tuple[float, float]:
    """Equirectangular local projection, adequate for the 1 km competition box."""
    east = (lon - lon0) * 111320.0 * math.cos(math.radians(lat0))
    north = (lat - lat0) * 111320.0
    return east, north
