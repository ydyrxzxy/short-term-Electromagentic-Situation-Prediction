"""Local scorer for the organiser's seven-JSON schema.

This module is deliberately separate from :mod:`ctp3.scoring`.  The latter
scores the engine's canonical, timestamped predictions; this module reads the
``pred_field.json`` / ``pred_occupancy.json`` / ``pred_track.json`` files and
applies the literal white-paper thresholds.  It is an engineering helper for
hypothesis testing and back-testing, not the organiser's scoring program.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .timeutil import parse_time


TASKS = ("field", "occupancy", "track")
PRED_FILES = {
    "field": ("pred_field.json",),
    "occupancy": ("pred_occupancy.json",),
    "track": ("pred_track.json",),
}
TRUTH_FILES = {
    "field": ("pred_field.json", "field.json"),
    "occupancy": ("pred_occupancy.json", "occupancy.json"),
    "track": ("pred_track.json", "track.json"),
}


class OfficialScoreError(ValueError):
    """Malformed official-schema input or an unsupported comparison."""


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        value = json.load(f)
    if not isinstance(value, dict):
        raise OfficialScoreError(f"expected a JSON object: {path}")
    return value


def _num(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise OfficialScoreError(f"boolean instead of a number: {name}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise OfficialScoreError(f"not a number: {name}") from exc
    if not math.isfinite(out):
        raise OfficialScoreError(f"non-finite number: {name}")
    return out


def _resolve(directory: Path, names: tuple[str, ...]) -> Path:
    for name in names:
        path = directory / name
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"none of {', '.join(names)} found in {directory}"
    )


# ---------------------------------------------------------------------------
# field
# ---------------------------------------------------------------------------
def _grid_map(obj: dict[str, Any], label: str) -> dict[str, list[float]]:
    grids = obj.get("grids")
    if not isinstance(grids, list):
        raise OfficialScoreError(f"{label}: field JSON must contain a grids list")
    out: dict[str, list[float]] = {}
    for grid in grids:
        if not isinstance(grid, dict):
            raise OfficialScoreError(f"{label}: each grid must be an object")
        grid_id = grid.get("grid_id", grid.get("id"))
        if grid_id is None or str(grid_id) == "":
            raise OfficialScoreError(f"{label}: grid is missing grid_id")
        values = grid.get("values")
        if not isinstance(values, list):
            raise OfficialScoreError(f"{label}: grid {grid_id} is missing values")
        if str(grid_id) in out or not values:
            raise OfficialScoreError(f"{label}: duplicate or empty grid {grid_id}")
        out[str(grid_id)] = [_num(v, f"{label} grid {grid_id}") for v in values]
    if not out:
        raise OfficialScoreError(f"{label}: no field grids")
    return out


def score_official_field(
    predictions: dict[str, Any],
    truth: dict[str, Any],
    *,
    allow_last: bool = False,
) -> dict[str, Any]:
    """Score field values with the literal 3 dB / 6 dB thresholds.

    When ``allow_last`` is true, a truth vector longer than the predicted
    vector is aligned to its last ``len(prediction)`` entries.  This is useful
    for a reconstruction file that contains the ten historical minutes while
    only five future minutes are predicted; it is opt-in so a wrong alignment
    cannot happen silently.
    """
    pred = _grid_map(predictions, "prediction")
    actual = _grid_map(truth, "truth")
    details: list[dict[str, Any]] = []
    per_grid: dict[str, dict[str, Any]] = {}
    native = 0.0
    total = 0
    missing = 0
    for grid_id, truth_values in actual.items():
        pred_values = pred.get(grid_id)
        if pred_values is None:
            missing += len(truth_values)
            total += len(truth_values)
            details.append({"grid_id": grid_id, "truth": truth_values, "prediction": None,
                            "errors_db": None, "points": None})
            per_grid[grid_id] = {"n": len(truth_values), "points": 0.0, "mae_db": None,
                                 "missing": len(truth_values)}
            continue
        if len(pred_values) != len(truth_values):
            if allow_last and len(truth_values) > len(pred_values):
                truth_values = truth_values[-len(pred_values):]
            else:
                raise OfficialScoreError(
                    f"grid {grid_id}: truth has {len(truth_values)} values but "
                    f"prediction has {len(pred_values)}"
                )
        errors: list[float] = []
        points: list[float] = []
        for index, (value, actual_value) in enumerate(zip(pred_values, truth_values)):
            error = abs(value - actual_value)
            point = 0.2 if error <= 3.0 + 1e-9 else (0.1 if error <= 6.0 + 1e-9 else 0.0)
            errors.append(error)
            points.append(point)
            native += point
            total += 1
        details.append({
            "grid_id": grid_id,
            "truth": truth_values,
            "prediction": pred_values,
            "errors_db": errors,
            "points": points,
        })
        per_grid[grid_id] = {
            "n": len(truth_values),
            "points": sum(points),
            "mae_db": sum(errors) / len(errors) if errors else None,
            "missing": 0,
        }
    max_native = 0.2 * total
    return {
        "task": "field",
        "n_points": total,
        "missing_predictions": missing,
        "native_point_score": native,
        "max_native_point_score": max_native,
        "normalized_10": (native / max_native * 10.0) if max_native else 0.0,
        "thresholds_db": {"full": 3.0, "half": 6.0},
        "per_grid": per_grid,
        "details": details,
        "extra_prediction_grids": sorted(set(pred) - set(actual)),
    }


# ---------------------------------------------------------------------------
# occupancy
# ---------------------------------------------------------------------------
def _channel_map(obj: dict[str, Any], label: str) -> dict[str, float]:
    channels = obj.get("channel", obj.get("channels"))
    if not isinstance(channels, list):
        raise OfficialScoreError(f"{label}: occupancy JSON must contain a channel list")
    out: dict[str, float] = {}
    for item in channels:
        if not isinstance(item, dict):
            raise OfficialScoreError(f"{label}: each channel must be an object")
        source_id = item.get("source_id", item.get("source"))
        if source_id is None or str(source_id) == "":
            raise OfficialScoreError(f"{label}: channel is missing source_id")
        if "occupancy" not in item:
            raise OfficialScoreError(f"{label}: channel {source_id} is missing occupancy")
        value = _num(item["occupancy"], f"{label} channel {source_id}")
        if str(source_id) in out or not 0 <= value <= 100:
            raise OfficialScoreError(f"{label}: duplicate source or invalid percentage {source_id}")
        out[str(source_id)] = value
    if not out:
        raise OfficialScoreError(f"{label}: no occupancy channels")
    return out


def score_official_occupancy(
    predictions: dict[str, Any], truth: dict[str, Any]
) -> dict[str, Any]:
    """Score one five-minute occupancy value per source.

    The comparison is strict below 3/5/10 percentage points, matching the
    wording in the white paper.  A missing source earns zero.
    """
    pred = _channel_map(predictions, "prediction")
    actual = _channel_map(truth, "truth")
    per_source: dict[str, dict[str, Any]] = {}
    native = 0.0
    for source_id, truth_value in actual.items():
        pred_value = pred.get(source_id)
        if pred_value is None:
            points = 0.0
            error = None
        else:
            error = abs(pred_value - truth_value)
            points = 0.5 if error < 3.0 - 1e-9 else (
                0.3 if error < 5.0 - 1e-9 else (
                    0.1 if error < 10.0 - 1e-9 else 0.0
                )
            )
        native += points
        per_source[source_id] = {
            "truth": truth_value,
            "prediction": pred_value,
            "abs_error_pp": error,
            "points": points,
        }
    n = len(actual)
    max_native = 0.5 * n
    return {
        "task": "occupancy",
        "n_sources": n,
        "total_points": native,
        "max_literal_points": max_native,
        "normalized_5": (native / max_native * 5.0) if max_native else 0.0,
        "thresholds_pp": [3.0, 5.0, 10.0],
        "per_source": per_source,
        "extra_prediction_sources": sorted(set(pred) - set(actual)),
    }


# ---------------------------------------------------------------------------
# track
# ---------------------------------------------------------------------------
def _is_numeric_time(value: Any) -> bool:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return True
    if isinstance(value, str):
        try:
            float(value)
            return True
        except ValueError:
            return False
    return False


def _raw_track_points(track: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(track, dict):
        raise OfficialScoreError("each track must be an object")
    points = track.get("points")
    if not isinstance(points, list):
        raise OfficialScoreError("track is missing points")
    return points


def track_source_id(track: dict[str, Any]) -> str | None:
    """Preserve numeric zero and use the same ID for import, export and scoring."""
    for key in ("source_id", "trajectory_id", "id"):
        if track.get(key) not in (None, ""):
            return str(track[key])
    return None


def _parse_track_file(obj: dict[str, Any], label: str) -> dict[str, Any]:
    tracks = obj.get("tracks", obj.get("track"))
    if not isinstance(tracks, list):
        raise OfficialScoreError(f"{label}: track JSON must contain a tracks list")
    if not tracks:
        raise OfficialScoreError(f"{label}: no tracks")
    all_points = [
        point for track in tracks for point in _raw_track_points(track)
        if isinstance(point, dict)
    ]
    if not all_points:
        raise OfficialScoreError(f"{label}: tracks contain no points")
    time_values = [point.get("t") for point in all_points]
    numeric_flags = {_is_numeric_time(value) for value in time_values}
    if len(numeric_flags) != 1:
        raise OfficialScoreError(f"{label}: mixed numeric and ISO timestamps")
    time_mode = "numeric" if next(iter(numeric_flags)) else "iso"
    geo_values = [("lon" in point and "lat" in point) for point in all_points]
    if len(set(geo_values)) != 1:
        raise OfficialScoreError(f"{label}: mixed lon/lat and x/y coordinates")
    coord_mode = "lonlat" if geo_values[0] else "xy"
    if any("t" not in point for point in all_points):
        raise OfficialScoreError(f"{label}: track point is missing t")
    out: list[dict[str, Any]] = []
    for track in tracks:
        source_id = track_source_id(track)
        points = []
        for point in _raw_track_points(track):
            if not isinstance(point, dict):
                raise OfficialScoreError(f"{label}: track point must be an object")
            if time_mode == "numeric":
                stamp = _num(point["t"], f"{label} t")
            else:
                stamp = parse_time(point["t"]).timestamp()
            if coord_mode == "lonlat":
                if "lon" not in point or "lat" not in point:
                    raise OfficialScoreError(f"{label}: point is missing lon/lat")
                x = _num(point["lon"], f"{label} lon")
                y = _num(point["lat"], f"{label} lat")
            else:
                if "x" not in point or "y" not in point:
                    raise OfficialScoreError(f"{label}: point is missing x/y")
                x = _num(point["x"], f"{label} x")
                y = _num(point["y"], f"{label} y")
            z = point.get("alt" if coord_mode == "lonlat" else "z")
            points.append((stamp, x, y, _num(z, "altitude") if z is not None else None))
        points.sort(key=lambda item: item[0])
        if not points or any(a[0] == b[0] for a,b in zip(points,points[1:])):
            raise OfficialScoreError(f"{label}: empty track or duplicate timestamp")
        if source_id is not None and any(r["source_id"] == source_id for r in out):
            raise OfficialScoreError(f"{label}: duplicate source_id {source_id}")
        out.append({
            "source_id": source_id,
            "points": points,
        })
    return {"time_mode": time_mode, "coord_mode": coord_mode, "tracks": out}


def _project_lonlat(points, lon0: float, lat0: float):
    scale_x = 111320.0 * math.cos(math.radians(lat0))
    return [(t, (x - lon0) * scale_x, (y - lat0) * 111320.0, z) for t, x, y, z in points]


def _interp(points, t: float):
    if not points:
        return None
    for i, (pt, x, y, z) in enumerate(points):
        if abs(pt - t) <= 1e-6:
            return x, y, z
        if pt > t:
            if i == 0:
                return None
            pt0, x0, y0, z0 = points[i - 1]
            span = pt - pt0
            if span <= 0:
                return None
            f = (t - pt0) / span
            height = None if z0 is None or z is None else z0 + f * (z - z0)
            return x0 + f * (x - x0), y0 + f * (y - y0), height
    return None


def _distance(pos, x, y, z):
    dz = 0. if z is None or pos[2] is None else pos[2] - z
    return math.hypot(pos[0] - x, pos[1] - y, dz)


def _odd_point_score(distance: float) -> float:
    if distance <= 100.0 + 1e-9:
        return 1.0
    if distance < 300.0:
        return max(0.0, (300.0 - distance) / 200.0)
    return 0.0


def _assign(
    truth: list[dict[str, Any]], pred: list[dict[str, Any]]
) -> dict[int, int]:
    matched: dict[int, int] = {}
    used_pred: set[int] = set()
    # Source IDs, when present, are authoritative and avoid assignment
    # ambiguity.  Missing IDs use a one-to-one optimal assignment below.
    for ti, track in enumerate(truth):
        sid = track.get("source_id")
        if not sid:
            continue
        for pj, candidate in enumerate(pred):
            if pj not in used_pred and candidate.get("source_id") == sid:
                matched[ti] = pj
                used_pred.add(pj)
                break
    remaining_truth = [i for i in range(len(truth)) if i not in matched]
    remaining_pred = [j for j in range(len(pred)) if j not in used_pred]
    if not remaining_truth or not remaining_pred:
        return matched
    cost: list[list[float]] = []
    for ti in remaining_truth:
        row = []
        for pj in remaining_pred:
            if truth[ti]["source_id"] and pred[pj]["source_id"]:
                row.append(1e15)
                continue
            ds = []
            for stamp, x, y, z in truth[ti]["points"]:
                pos = _interp(pred[pj]["points"], stamp)
                ds.append(1e12 if pos is None else _distance(pos, x, y, z))
            row.append(sum(ds) / len(ds) if ds else 1e12)
        cost.append(row)
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError as exc:
        raise OfficialScoreError("install SciPy for optimal anonymous trajectory matching") from exc
    rows, cols = linear_sum_assignment(cost)
    pairs = list(zip(rows.tolist(), cols.tolist()))
    for i, j in pairs:
        if cost[i][j] < 1e15:
            matched[remaining_truth[i]] = remaining_pred[j]
    return matched


def score_official_track(
    predictions: dict[str, Any],
    truth: dict[str, Any],
    *,
    start: str | float | None = None,
    end: str | float | None = None,
) -> dict[str, Any]:
    """Score trajectories with 100 m full credit and 300 m zero credit.

    A truth time window can be supplied with ``start``/``end``.  This matters
    when the truth file contains the historical track as well as the future
    segment; otherwise the predictor would be penalised for points outside
    its forecast horizon.
    """
    pred_file = _parse_track_file(predictions, "prediction")
    truth_file = _parse_track_file(truth, "truth")
    if pred_file["time_mode"] != truth_file["time_mode"]:
        raise OfficialScoreError("prediction and truth use different time modes")
    if pred_file["coord_mode"] != truth_file["coord_mode"]:
        raise OfficialScoreError("prediction and truth use different coordinate modes")

    truth_tracks = truth_file["tracks"]
    pred_tracks = pred_file["tracks"]
    if truth_file["coord_mode"] == "lonlat":
        first_point = truth_tracks[0]["points"][0]
        lon0, lat0 = first_point[1], first_point[2]
        truth_tracks = [
            {**track, "points": _project_lonlat(track["points"], lon0, lat0)}
            for track in truth_tracks
        ]
        pred_tracks = [
            {**track, "points": _project_lonlat(track["points"], lon0, lat0)}
            for track in pred_tracks
        ]

    def _window(value: str | float | None) -> float | None:
        if value is None:
            return None
        if truth_file["time_mode"] == "numeric":
            return _num(value, "window")
        return parse_time(value).timestamp()

    start_s = _window(start)
    end_s = _window(end)
    if start_s is not None and end_s is not None and start_s > end_s:
        raise OfficialScoreError("start must not be after end")
    filtered_truth: list[dict[str, Any]] = []
    for track in truth_tracks:
        points = [
            point for point in track["points"]
            if (start_s is None or point[0] >= start_s - 1e-9)
            and (end_s is None or point[0] <= end_s + 1e-9)
        ]
        if points:
            filtered_truth.append({**track, "points": points})
    if not filtered_truth:
        raise OfficialScoreError("truth has no track points in the requested window")
    assignment = _assign(filtered_truth, pred_tracks)
    per_track: dict[str, dict[str, Any]] = {}
    total = 0.0
    for ti, track in enumerate(filtered_truth):
        pred_index = assignment.get(ti)
        pred_track = pred_tracks[pred_index] if pred_index is not None else None
        points = pred_track["points"] if pred_track else []
        details: list[dict[str, Any]] = []
        normalized_values: list[float] = []
        missing = 0
        for stamp, x, y, z in track["points"]:
            pos = _interp(points, stamp)
            if pos is None:
                distance = None
                point_score = 0.0
                missing += 1
            else:
                distance = _distance(pos, x, y, z)
                point_score = _odd_point_score(distance)
            normalized_values.append(point_score)
            details.append({
                "t": stamp, "truth_east_m": x, "truth_north_m": y, "truth_up_m": z,
                "prediction": list(pos) if pos is not None else None,
                "distance_m": distance, "point_score": point_score,
            })
        normalized = sum(normalized_values) / len(normalized_values)
        points_score = 0.5 * normalized
        total += points_score
        key = track.get("source_id") or f"track-{ti}"
        per_track[key] = {
            "matched": pred_track is not None,
            "n_points": len(track["points"]),
            "missing_points": missing,
            "normalized": normalized,
            "rounded_normalized": round(normalized, 2),
            "points": points_score,
            "details": details,
        }
    n = len(filtered_truth)
    max_native = 0.5 * n
    return {
        "task": "track",
        "n_tracks": n,
        "rounded_literal_points": min(5., sum(0.5 * r["rounded_normalized"] for r in per_track.values())),
        "total_points": total,
        "max_literal_points": max_native,
        "normalized_5": (total / max_native * 5.0) if max_native else 0.0,
        "thresholds_m": {"full": 100.0, "zero": 300.0},
        "per_track": per_track,
        "unmatched_truth_tracks": [k for k, v in per_track.items() if not v["matched"]],
        "extra_prediction_tracks": len(pred_tracks) - sum(
            1 for v in per_track.values() if v["matched"]
        ),
    }


# ---------------------------------------------------------------------------
# combined directory API
# ---------------------------------------------------------------------------
def score_official_directory(
    predictions_dir: str | Path,
    truth_dir: str | Path,
    *,
    tasks: tuple[str, ...] = TASKS,
    start: str | float | None = None,
    end: str | float | None = None,
    allow_last: bool = False,
) -> dict[str, Any]:
    """Score the three ``pred_*.json`` files against truth JSON files.

    Truth lookup prefers ``pred_<task>.json`` and falls back to the
    reconstruction file (``field.json``, ``occupancy.json``, ``track.json``).
    """
    predictions_root = Path(predictions_dir)
    truth_root = Path(truth_dir)
    report: dict[str, Any] = {
        "schema_version": 1,
        "local_only": True,
        "note": (
            "Local engineering scorer using the literal white-paper thresholds; "
            "it is not the organiser's official grading program."
        ),
        "predictions_dir": str(predictions_root.resolve()),
        "truth_dir": str(truth_root.resolve()),
        "sections": {},
    }
    for task in tasks:
        if task not in PRED_FILES:
            raise OfficialScoreError(f"unknown task: {task}")
        pred_path = _resolve(predictions_root, PRED_FILES[task])
        truth_path = _resolve(truth_root, TRUTH_FILES[task])
        pred = _load_json(pred_path)
        truth = _load_json(truth_path)
        if task == "field":
            section = score_official_field(pred, truth, allow_last=allow_last)
        elif task == "occupancy":
            section = score_official_occupancy(pred, truth)
        else:
            section = score_official_track(pred, truth, start=start, end=end)
        section["prediction_file"] = str(pred_path.resolve())
        section["truth_file"] = str(truth_path.resolve())
        report["sections"][task] = section
    normalized_key = {"field": "normalized_10", "occupancy": "normalized_5", "track": "normalized_5"}
    normalized = {
        task: report["sections"][task][normalized_key[task]]
        for task in report["sections"]
    }
    report["normalized_by_task"] = normalized
    if "track" in report["sections"]:
        section = report["sections"]["track"]
        spans = []
        for tr in section["per_track"].values():
            times = [pt["t"] for pt in tr["details"]]
            spans.append(max(times) - min(times))
        section["truth_span_seconds"] = spans
        if min(spans) < 295:
            report.setdefault("warnings", []).append(
                "reference tracks span less than five minutes; score covers supplied timestamps only")
    report["normalized_total"] = sum(normalized.values())
    report["normalized_max"] = sum(10. if task == "field" else 5. for task in normalized)
    report["literal_by_task"] = {
        k: round(v["native_point_score"] if k == "field" else
                 v["rounded_literal_points"] if k == "track" else min(v["total_points"], 5.), 6)
        for k, v in report["sections"].items()
    }
    return report


__all__ = [
    "OfficialScoreError",
    "score_official_directory",
    "score_official_field",
    "score_official_occupancy",
    "score_official_track",
]
