"""Field-unit calibration.

dBm is received power and dBV/m is electric field strength.  There is no
universal constant that converts between them.  This module only accepts an
explicit, versioned calibration table fitted from paired measurements.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path
from typing import Any, Iterable
import numpy as np


class CalibrationError(ValueError):
    pass


@dataclass
class CalibrationEntry:
    slope: float
    offset: float
    receiver_id: str | None = None
    freq_min_hz: float | None = None
    freq_max_hz: float | None = None
    residual_std_db: float | None = None
    n: int | None = None
    input_unit: str = "dBm"

    def matches(self, receiver_id: str | None, freq_hz: float | None) -> bool:
        if self.receiver_id not in (None, "", "*") and str(self.receiver_id) != str(receiver_id):
            return False
        if self.freq_min_hz is not None and (freq_hz is None or freq_hz < self.freq_min_hz):
            return False
        if self.freq_max_hz is not None and (freq_hz is None or freq_hz > self.freq_max_hz):
            return False
        return True

    def apply(self, value_dbm: float) -> float:
        if self.slope <= 0:
            raise CalibrationError("calibration slope must be positive")
        return float(self.slope) * float(value_dbm) + float(self.offset)


class FieldCalibrator:
    def __init__(self, entries: list[CalibrationEntry], version: str = "unknown"):
        if not entries:
            raise CalibrationError("calibration has no entries")
        self.entries = entries
        self.version = version

    @classmethod
    def from_file(cls, path: str | Path) -> "FieldCalibrator":
        with Path(path).open("r", encoding="utf-8-sig") as f:
            obj = json.load(f)
        return cls.from_dict(obj)

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "FieldCalibrator":
        raw_entries = obj.get("entries", [])
        if not raw_entries:
            raise CalibrationError("calibration JSON needs a non-empty 'entries' list")
        entries = []
        for item in raw_entries:
            if not isinstance(item, dict):
                raise CalibrationError("calibration entry must be an object")
            entries.append(CalibrationEntry(
                input_unit=str(item.get("input_unit", "dBm")),
                slope=float(item["slope"]),
                offset=float(item["offset"]),
                receiver_id=item.get("receiver_id"),
                freq_min_hz=(float(item["freq_min_hz"]) if item.get("freq_min_hz") is not None else None),
                freq_max_hz=(float(item["freq_max_hz"]) if item.get("freq_max_hz") is not None else None),
                residual_std_db=(float(item["residual_std_db"]) if item.get("residual_std_db") is not None else None),
                n=(int(item["n"]) if item.get("n") is not None else None),
            ))
        return cls(entries, version=str(obj.get("version", "unknown")))

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version, "entries": [asdict(e) for e in self.entries]}

    def select(self, receiver_id: str | None, freq_hz: float | None,
               input_unit: str = "dBm") -> CalibrationEntry:
        candidates = [e for e in self.entries if e.input_unit == input_unit and e.matches(receiver_id, freq_hz)]
        if not candidates:
            raise CalibrationError(f"no calibration for receiver={receiver_id!r}, freq_hz={freq_hz!r}")
        # Prefer the most specific entry: receiver/band over global.
        candidates.sort(key=lambda e: (
            e.receiver_id in (None, "", "*"),
            e.freq_min_hz is None and e.freq_max_hz is None,
            e.freq_min_hz if e.freq_min_hz is not None else float("-inf"),
        ))
        return candidates[0]

    def apply(self, value_dbm: float, receiver_id: str | None = None,
              freq_hz: float | None = None) -> float:
        return self.select(receiver_id, freq_hz).apply(value_dbm)

    @classmethod
    def fit_linear(cls, values_dbm: Iterable[float], truth_dbv_m: Iterable[float],
                   *, version: str = "manual",
                   receiver_id: str | None = None,
                   freq_min_hz: float | None = None,
                   freq_max_hz: float | None = None,
                   input_unit: str = "dBm") -> "FieldCalibrator":
        x = np.asarray(list(values_dbm), dtype=np.float64)
        y = np.asarray(list(truth_dbv_m), dtype=np.float64)
        if x.ndim != 1 or x.shape != y.shape or x.size < 2:
            raise CalibrationError("need at least two paired measurements")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise CalibrationError("paired measurements contain non-finite values")
        slope, offset = np.polyfit(x, y, 1)
        if slope <= 0:
            raise CalibrationError("fitted calibration is not monotone increasing")
        pred = slope * x + offset
        residual = float(np.std(y - pred, ddof=0))
        entry = CalibrationEntry(
            slope=float(slope), offset=float(offset), receiver_id=receiver_id,
            freq_min_hz=freq_min_hz, freq_max_hz=freq_max_hz,
            residual_std_db=residual, n=int(x.size), input_unit=input_unit,
        )
        return cls([entry], version=version)


def load_calibrator(path: str | Path | None) -> FieldCalibrator | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"calibration file not found: {p}")
    return FieldCalibrator.from_file(p)

