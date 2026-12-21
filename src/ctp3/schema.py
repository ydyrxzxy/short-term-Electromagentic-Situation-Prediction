"""Canonical data model for the third task.

The model layer never reads raw official files.  Adapters turn raw files
into these records; a dataset is validated once before it reaches an engine.
"""
from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from datetime import datetime
from math import isfinite
from typing import Any


@dataclass
class FieldRecord:
    t_utc: datetime
    cell_id: str
    east_m: float
    north_m: float
    value: float                 # in dataset field unit; see unit below
    unit: str                    # dBV/m | dBm | dBμV | unknown
    value_original: float
    unit_original: str
    receiver_id: str | None = None
    round_id: str | None = None
    up_m: float | None = None
    quality: str = "ok"


@dataclass
class OccupancyRecord:
    t_utc: datetime
    source_id: str
    channel_id: str
    center_hz: float
    bandwidth_hz: float
    occupancy_pct: float          # 0..100
    window_s: int = 60
    state: str = "unknown"
    source_class: str | None = None
    round_id: str | None = None
    quality: str = "ok"


@dataclass
class TrackRecord:
    trajectory_id: str
    t_utc: datetime
    east_m: float
    north_m: float
    up_m: float | None = None
    source_id: str | None = None
    sigma_xy_m: float | None = None
    doa_deg: float | None = None
    elev_deg: float | None = None
    source_type: str | None = None
    is_target: bool = True
    round_id: str | None = None
    quality: str = "ok"


@dataclass
class TargetCell:
    cell_id: str
    east_m: float
    north_m: float
    up_m: float | None = None


@dataclass
class GridSpec:
    origin_east_m: float = 0.0
    origin_north_m: float = 0.0
    step_m: float = 10.0
    width_m: float = 1000.0
    height_m: float = 1000.0
    altitude_m: float = 0.0
    target_cells: list[TargetCell] = dc_field(default_factory=list)


@dataclass
class CanonicalDataset:
    field: list[FieldRecord] = dc_field(default_factory=list)
    occupancy: list[OccupancyRecord] = dc_field(default_factory=list)
    tracks: list[TrackRecord] = dc_field(default_factory=list)
    field_unit: str = "unknown"
    field_unit_status: str = "unknown"   # calibrated | legacy | uncalibrated | unknown
    origin_utc: datetime | None = None
    target_cells: list[TargetCell] = dc_field(default_factory=list)
    grid_spec: GridSpec = dc_field(default_factory=GridSpec)
    metadata: dict[str, Any] = dc_field(default_factory=dict)
    diagnostics: dict[str, Any] = dc_field(default_factory=dict)

    def validate(self) -> "CanonicalDataset":
        """Validate canonical invariants, raising on semantic corruption.

        Row-level parse failures are handled by adapters and recorded in
        ``diagnostics``.  This method checks the canonical contract itself.
        """
        for r in self.field:
            if r.t_utc.tzinfo is None:
                raise ValueError("field timestamp is naive")
            if not all(isfinite(v) for v in (r.east_m, r.north_m, r.value)):
                raise ValueError("field record has non-finite value")
            if r.unit not in ("dBV/m", "dBm", "dBμV", "unknown"):
                raise ValueError(f"field unit not canonical: {r.unit}")
        for r in self.occupancy:
            if r.t_utc.tzinfo is None:
                raise ValueError("occupancy timestamp is naive")
            if not (isfinite(r.occupancy_pct) and 0.0 <= r.occupancy_pct <= 100.0):
                raise ValueError("occupancy_pct outside [0,100]")
            if r.window_s <= 0:
                raise ValueError("occupancy window_s must be positive")
            if not isfinite(r.center_hz) or not isfinite(r.bandwidth_hz):
                raise ValueError("occupancy frequency fields must be finite")
        for r in self.tracks:
            if r.t_utc.tzinfo is None:
                raise ValueError("track timestamp is naive")
            if not (isfinite(r.east_m) and isfinite(r.north_m)):
                raise ValueError("track position is non-finite")
            if r.up_m is not None and not isfinite(r.up_m):
                raise ValueError("track altitude is non-finite")
        if self.field_unit not in ("dBV/m", "dBm", "dBμV", "unknown"):
            raise ValueError(f"dataset field_unit not canonical: {self.field_unit}")
        return self

    @property
    def latest_utc(self):
        candidates = []
        if self.field:
            candidates.append(max(r.t_utc for r in self.field))
        if self.occupancy:
            candidates.append(max(r.t_utc for r in self.occupancy))
        if self.tracks:
            candidates.append(max(r.t_utc for r in self.tracks))
        return max(candidates) if candidates else None

    def resolve_origin(self, explicit: datetime | None = None) -> datetime:
        if explicit is not None:
            if explicit.tzinfo is None:
                raise ValueError("origin must be timezone-aware")
            self.origin_utc = explicit
            return explicit
        if self.origin_utc is not None:
            return self.origin_utc
        latest = self.latest_utc
        if latest is None:
            raise ValueError("history contains no usable rows")
        self.origin_utc = latest
        return latest


def normalise_field_unit(unit: str | None) -> str:
    if unit is None:
        return "unknown"
    raw = str(unit).strip().lower().replace(" ", "")
    if raw in ("dbv/m", "dbv/m", "dbvpm", "field_dbv_m"):
        return "dBV/m"
    if raw in ("dbm", "power_dbm"):
        return "dBm"
    if raw in ("dbuv", "dbμv", "dbµv", "receiver_level_dbuv"):
        return "dBμV"
    if raw in ("dbuv/m", "dbμv/m", "dbµv/m"):
        return "dBμV/m"
    if raw in ("v/m", "vpm"):
        return "V/m"
    if raw in ("mv/m", "mvpm"):
        return "mV/m"
    return "unknown"


def field_to_dbv_m(value: float, unit: str) -> float | None:
    """Convert a field value to dBV/m, or return None if it is uncalibrated."""
    unit = normalise_field_unit(unit)
    if unit == "dBV/m":
        return float(value)
    if unit == "dBμV/m":
        return float(value) - 120.0
    if unit == "V/m":
        if value <= 0:
            raise ValueError("V/m field must be positive")
        import math
        return 20.0 * math.log10(float(value))
    if unit == "mV/m":
        if value <= 0:
            raise ValueError("mV/m field must be positive")
        import math
        return 20.0 * math.log10(float(value) / 1e-3)
    return None
