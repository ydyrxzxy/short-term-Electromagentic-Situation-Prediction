"""Time parsing and formatting helpers.

Internally every timestamp is timezone-aware UTC.  Output is ISO-8601 with
an explicit offset so that the legacy consumer and the official adapter can
both parse it without guessing.
"""
from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import math


UTC = timezone.utc


def parse_time(value, default_tz: str = "UTC") -> datetime:
    """Parse an ISO timestamp (or numeric epoch) into aware UTC.

    Naive strings are interpreted in ``default_tz``.  Callers that want strict
    rejection of naive input can validate the original value before calling.
    """
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(float(value)):
            raise ValueError("non-finite timestamp")
        dt = datetime.fromtimestamp(float(value), tz=UTC)
    else:
        text = str(value).strip()
        if not text:
            raise ValueError("empty timestamp")
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        # Accept +0800 as well as +08:00.
        if len(text) >= 5 and text[-5] in "+-" and text[-4:].isdigit():
            text = text[:-2] + ":" + text[-2:]
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            dt = None
            for fmt in ("%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M:%S",
                        "%Y/%m/%d %H:%M", "%Y%m%d%H%M%S"):
                try:
                    dt = datetime.strptime(text, fmt)
                    break
                except ValueError:
                    continue
            if dt is None:
                raise ValueError(f"unrecognized timestamp: {value!r}") from None
    if dt.tzinfo is None:
        try:
            dt = dt.replace(tzinfo=ZoneInfo(default_tz))
        except Exception as exc:  # pragma: no cover - bad user config
            raise ValueError(f"invalid default timezone: {default_tz}") from exc
    return dt.astimezone(UTC)


def to_iso(dt: datetime) -> str:
    """Format an aware datetime as stable UTC ISO-8601."""
    if dt.tzinfo is None:
        raise ValueError("cannot format a naive datetime")
    return dt.astimezone(UTC).isoformat(timespec="seconds")


def epoch_s(value) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return parse_time(value).timestamp()


def floor_bin(ts: float, step_s: int) -> float:
    return math.floor(ts / step_s) * step_s


def ceil_bin(ts: float, step_s: int) -> float:
    return math.ceil(ts / step_s) * step_s

