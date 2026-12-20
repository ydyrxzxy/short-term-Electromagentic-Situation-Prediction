"""Shared row parsing helpers for adapters."""
from __future__ import annotations

from collections import defaultdict
from numbers import Number
from typing import Any

from ..timeutil import parse_time


class ParseStats:
    def __init__(self):
        self.input = defaultdict(int)
        self.kept = defaultdict(int)
        self.dropped = defaultdict(int)
        self.reasons = defaultdict(lambda: defaultdict(int))
        self.warnings: list[str] = []

    def fail(self, kind: str, reason: str, count: int = 1) -> None:
        self.dropped[kind] += count
        self.reasons[kind][reason] += count

    def as_dict(self) -> dict[str, Any]:
        return {
            "input_rows": dict(self.input),
            "kept_rows": dict(self.kept),
            "dropped_rows": dict(self.dropped),
            "drop_reasons": {k: dict(v) for k, v in self.reasons.items()},
            "warnings": list(self.warnings),
        }


def pick(row: dict[str, Any], aliases: tuple[str, ...]) -> Any:
    for key in aliases:
        if key in row and row[key] not in (None, ""):
            return row[key]
    # Some consumers export headers with surrounding whitespace or BOM.
    cleaned = {str(k).strip().lstrip("\ufeff").lower(): v for k, v in row.items()}
    for key in aliases:
        value = cleaned.get(key.lower())
        if value not in (None, ""):
            return value
    return None


def parse_float(value: Any, *, name: str = "value") -> float:
    if isinstance(value, Number) and not isinstance(value, bool):
        return float(value)
    if value is None:
        raise ValueError(f"missing {name}")
    text = str(value).strip().replace(",", "")
    if not text:
        raise ValueError(f"missing {name}")
    return float(text)


def parse_percent(value: Any) -> float:
    if value is None:
        raise ValueError("missing occupancy value")
    text = str(value).strip().replace("%", "")
    return float(text)


def parse_bool(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "y", "是"):
        return True
    if text in ("0", "false", "no", "n", "否"):
        return False
    return default


def parse_optional_float(value: Any) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    return parse_float(value)


def parse_row_time(value: Any, config) -> Any:
    if value is None or str(value).strip() == "":
        raise ValueError("missing timestamp")
    return parse_time(value, default_tz=config.get("assume_timezone", "UTC"))


FIELD_TIME = ("snapshot_utc", "t_utc", "timestamp", "time", "datetime")
FIELD_EAST = ("east_m", "east", "x_m", "x")
FIELD_NORTH = ("north_m", "north", "y_m", "y")
FIELD_VALUE = ("value_dbv_m", "electric_field_dbv_m", "field_dbv_m", "power_dbm",
               "power_dbm_raw", "power", "p_dbm", "value")
FIELD_CELL = ("cell_id", "grid_id", "cell", "grid")
FIELD_UNIT = ("unit", "unit_original", "field_unit")
FIELD_RECEIVER = ("receiver_id", "receiver", "device", "node_id", "station_id")
FIELD_FREQ = ("frequency_hz", "freq_hz", "frequency", "freq")
FIELD_ROUND = ("round_id", "round", "session", "session_id", "batch_id")

OCC_TIME = ("t_utc", "timestamp", "window_utc", "time", "snapshot_utc")
OCC_SOURCE = ("source", "source_id", "signal", "case", "emitter_id")
OCC_VALUE = ("pct", "filtered_pct", "occupancy_pct", "value", "occupancy")
OCC_CHANNEL = ("channel_id", "channel", "channel_no", "chan")
OCC_CENTER = ("center_hz", "freq_hz", "frequency_hz", "center_frequency_hz")
OCC_BANDWIDTH = ("bandwidth_hz", "bw_hz", "bandwidth")
OCC_WINDOW = ("window_s", "window_seconds", "duration_s")
OCC_STATE = ("state", "status")
OCC_CLASS = ("source_class", "class", "source_type", "type")
OCC_ROUND = FIELD_ROUND

TRACK_ID = ("trajectory_id", "track_id", "id", "target_id")
TRACK_TIME = ("t_utc", "timestamp", "time", "datetime")
TRACK_EAST = ("east_m", "east", "x_m", "x")
TRACK_NORTH = ("north_m", "north", "y_m", "y")
TRACK_UP = ("up_m", "up", "z_m", "altitude_m")
TRACK_SOURCE = ("source_id", "source", "emitter_id")
TRACK_SIGMA = ("sigma_xy_m", "sigma_m", "position_sigma_m")
TRACK_DOA = ("doa_deg", "doa", "bearing_deg", "azimuth_deg")
TRACK_ELEV = ("elev_deg", "elev", "elevation_deg")
TRACK_TYPE = ("source_type", "target_type", "type")
TRACK_TARGET = ("is_target", "target")
TRACK_ROUND = FIELD_ROUND

