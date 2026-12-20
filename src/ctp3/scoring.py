"""Local score checks using the thresholds stated in the competition brief.

The competition rules are ambiguous in two places (the number of field
submission minutes and the source identity for occupancy).  This module
therefore reports the literal point score and a normalised score instead of
hiding those assumptions.  It is a local evaluation helper, not an official
leaderboard replacement.
"""
from __future__ import annotations

import math
from typing import Any, Iterable

from .timeutil import parse_time, to_iso


def _num(value: Any, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"not a number: {name}") from exc
    if not math.isfinite(out):
        raise ValueError(f"non-finite number: {name}")
    return out


def _time_key(value: Any) -> str:
    return to_iso(parse_time(value))


def _field_points_from_prediction(predictions: dict[str, Any]) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for block in predictions.get("field", []) or []:
        stamp = _time_key(block.get("snapshot_utc"))
        for cell in block.get("cells", []) or []:
            cell_id = str(cell.get("cell_id", ""))
            if not cell_id:
                continue
            value = cell.get("p50", cell.get("prediction"))
            if value is None:
                continue
            out[(stamp, cell_id)] = _num(value, f"field {stamp} {cell_id}")
    return out


def _field_points_from_truth(truth: dict[str, Any]) -> list[tuple[str, str, float]]:
    rows: list[tuple[str, str, float]] = []
    for block in truth.get("field", []) or []:
        stamp = _time_key(block.get("snapshot_utc", block.get("t_utc")))
        for cell in block.get("cells", []) or []:
            cell_id = str(cell.get("cell_id", ""))
            if not cell_id:
                continue
            value = cell.get("truth", cell.get("value", cell.get("value_dbv_m")))
            if value is None:
                continue
            rows.append((stamp, cell_id, _num(value, f"truth {stamp} {cell_id}")))
    if not rows:
        # Also accept a flat list of point records for local experiments.
        for point in truth.get("points", []) or []:
            stamp = _time_key(point.get("snapshot_utc", point.get("t_utc")))
            cell_id = str(point.get("cell_id", ""))
            value = point.get("truth", point.get("value", point.get("value_dbv_m")))
            if cell_id and value is not None:
                rows.append((stamp, cell_id, _num(value, f"truth {stamp} {cell_id}")))
    return rows


def score_field(predictions: dict[str, Any], truth: dict[str, Any]) -> dict[str, Any]:
    """Score field predictions.

    A point earns 0.2 for absolute error <= 3 dB and 0.1 for <= 6 dB.  The
    literal sum is reported, together with a 10-point-normalised value under
    the assumption of five grids x five minutes.
    """
    pred = _field_points_from_prediction(predictions)
    truth_rows = _field_points_from_truth(truth)
    if not truth_rows:
        raise ValueError("truth has no field points")
    per_cell: dict[str, dict[str, float]] = {}
    details = []
    missing = 0
    native = 0.0
    for stamp, cell_id, actual in truth_rows:
        value = pred.get((stamp, cell_id))
        if value is None:
            missing += 1
            err = None
            point = 0.0
        else:
            err = abs(value - actual)
            point = 0.2 if err <= 3.0 + 1e-9 else (0.1 if err <= 6.0 + 1e-9 else 0.0)
        native += point
        cell = per_cell.setdefault(cell_id, {"n": 0, "native_score": 0.0, "mae_db": 0.0, "missing": 0})
        cell["n"] += 1
        cell["native_score"] += point
        if err is not None:
            cell["mae_db"] += err
        else:
            cell["missing"] += 1
        details.append({
            "snapshot_utc": stamp, "cell_id": cell_id, "truth": actual,
            "prediction": value, "abs_error_db": err, "point_score": point,
        })
    for cell in per_cell.values():
        scored = max(1, cell["n"] - cell["missing"])
        cell["mae_db"] = cell["mae_db"] / scored
    n = len(truth_rows)
    max_native = 0.2 * n
    return {
        "task": "field",
        "n_points": n,
        "missing_predictions": missing,
        "native_point_score": native,
        "max_native_point_score": max_native,
        "normalized_10": (native / max_native * 10.0) if max_native else 0.0,
        "thresholds_db": {"full": 3.0, "half": 6.0},
        "per_cell": per_cell,
        "details": details,
        "note": "normative 0.2/0.1 per literal 5x5 field point; normalized_10 scales the literal point score",
    }


def _occ_points(predictions: dict[str, Any]) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for block in predictions.get("occupancy", []) or []:
        stamp = _time_key(block.get("t_utc", block.get("snapshot_utc")))
        for source in block.get("sources", []) or []:
            sid = str(source.get("source", source.get("source_id", "")))
            if not sid:
                continue
            value = source.get("pct", source.get("prediction"))
            if value is not None:
                out[(stamp, sid)] = _num(value, f"occupancy {stamp} {sid}")
    return out


def _occ_truth(truth: dict[str, Any]) -> dict[str, list[tuple[str | None, float]]]:
    out: dict[str, list[tuple[str | None, float]]] = {}
    for block in truth.get("occupancy", []) or []:
        stamp = _time_key(block["t_utc"]) if block.get("t_utc") else None
        for source in block.get("sources", []) or []:
            sid = str(source.get("source", source.get("source_id", "")))
            value = source.get("truth", source.get("pct"))
            if sid and value is not None:
                out.setdefault(sid, []).append((stamp, _num(value, f"truth occupancy {sid}")))
    for source in truth.get("sources", []) or []:
        sid = str(source.get("source", source.get("source_id", "")))
        value = source.get("truth", source.get("pct"))
        if sid and value is not None:
            out.setdefault(sid, []).append((None, _num(value, f"truth occupancy {sid}")))
    return out


def score_occupancy(predictions: dict[str, Any], truth: dict[str, Any]) -> dict[str, Any]:
    """Score source occupancy in percentage points.

    The rules use the strict thresholds <3, <5 and <10 percent and award
    0.5/0.3/0.1 points per source.  When the truth provides no timestamp the
    mean of the predicted horizon for that source is compared with the
    single truth value; this is the only safe interpretation without an
    explicit reference definition.
    """
    pred = _occ_points(predictions)
    truth_by_source = _occ_truth(truth)
    if not truth_by_source:
        raise ValueError("truth has no occupancy points")
    per_source: dict[str, dict[str, Any]] = {}
    total = 0.0
    for sid, rows in sorted(truth_by_source.items()):
        errors: list[float] = []
        details = []
        for stamp, actual in rows:
            if stamp is None:
                vals = [v for (t, s), v in pred.items() if s == sid]
                if not vals:
                    errors.append(float("inf"))
                    details.append({"snapshot_utc": None, "truth": actual, "prediction": None, "abs_error_pp": None})
                    continue
                value = sum(vals) / len(vals)
            else:
                value = pred.get((stamp, sid))
            if value is None:
                errors.append(float("inf"))
                details.append({"snapshot_utc": stamp, "truth": actual, "prediction": None, "abs_error_pp": None})
                continue
            err = abs(value - actual)
            errors.append(err)
            details.append({"snapshot_utc": stamp, "truth": actual, "prediction": value, "abs_error_pp": err})
        finite = [e for e in errors if math.isfinite(e)]
        mean_err = sum(finite) / len(finite) if finite else float("inf")
        if mean_err < 3.0 - 1e-9:
            points = 0.5
        elif mean_err < 5.0 - 1e-9:
            points = 0.3
        elif mean_err < 10.0 - 1e-9:
            points = 0.1
        else:
            points = 0.0
        total += points
        per_source[sid] = {
            "mean_abs_error_pp": mean_err if math.isfinite(mean_err) else None,
            "points": points,
            "n": len(rows),
            "details": details,
        }
    n = len(truth_by_source)
    max_literal = 0.5 * n
    return {
        "task": "occupancy",
        "n_sources": n,
        "total_points": total,
        "max_literal_points": max_literal,
        "normalized_5": (total / max_literal * 5.0) if max_literal else 0.0,
        "thresholds_pp": [3.0, 5.0, 10.0],
        "per_source": per_source,
        "note": "strict < thresholds; points 0.5/0.3/0.1 per source; normalized_5 assumes the official 10-source total",
    }


def _track_points(track: dict[str, Any]) -> list[tuple[float, float, float]]:
    pts = []
    for point in track.get("points", []) or []:
        stamp = parse_time(point.get("t_utc", point.get("time"))).timestamp()
        x = _num(point.get("east_m", point.get("x")), "track x")
        y = _num(point.get("north_m", point.get("y")), "track y")
        pts.append((stamp, x, y))
    pts.sort(key=lambda p: p[0])
    return pts


def _interp_at(points: list[tuple[float, float, float]], t: float) -> tuple[float, float] | None:
    if not points:
        return None
    for i, (pt, x, y) in enumerate(points):
        if abs(pt - t) <= 1e-6:
            return x, y
        if pt > t:
            if i == 0:
                return None
            pt0, x0, y0 = points[i - 1]
            if pt - pt0 <= 0:
                return None
            f = (t - pt0) / (pt - pt0)
            return x0 + f * (x - x0), y0 + f * (y - y0)
    return None


def _track_truth(truth: dict[str, Any]) -> dict[str, list[tuple[float, float, float]]]:
    out: dict[str, list[tuple[float, float, float]]] = {}
    for track in truth.get("track", []) or []:
        tid = str(track.get("trajectory_id", track.get("id", "")))
        if not tid:
            continue
        out[tid] = _track_points(track)
    return out


def _assign_tracks(
    predictions: list[dict[str, Any]], truth: dict[str, list[tuple[float, float, float]]]
) -> dict[str, dict[str, Any]]:
    pred_by_id = {str(t.get("trajectory_id", t.get("id", ""))): t for t in predictions}
    assigned: dict[str, dict[str, Any]] = {}
    for tid in truth:
        if tid in pred_by_id:
            assigned[tid] = pred_by_id[tid]
    remaining_truth = [tid for tid in truth if tid not in assigned]
    remaining_pred = [(pid, t) for pid, t in pred_by_id.items() if pid not in set(truth)]
    if remaining_truth and remaining_pred:
        # Prefer scipy's optimal assignment; fall back to a deterministic greedy
        # assignment so that scoring works in a minimal runtime.
        cost = []
        for tid in remaining_truth:
            tpts = truth[tid]
            row = []
            for _, pred in remaining_pred:
                ppts = _track_points(pred)
                ds = []
                for ts, x, y in tpts:
                    pos = _interp_at(ppts, ts)
                    ds.append(float("inf") if pos is None else math.hypot(pos[0] - x, pos[1] - y))
                row.append(sum(ds) / len(ds) if ds else float("inf"))
            cost.append(row)
        pairs: list[tuple[int, int]] = []
        try:
            from scipy.optimize import linear_sum_assignment  # type: ignore
            ridx, cidx = linear_sum_assignment(cost)
            pairs = list(zip(ridx.tolist(), cidx.tolist()))
        except Exception:
            used: set[int] = set()
            for i, row in enumerate(cost):
                best = min((j for j in range(len(row)) if j not in used), key=lambda j: row[j], default=None)
                if best is not None:
                    used.add(best)
                    pairs.append((i, best))
        for i, j in pairs:
            assigned[remaining_truth[i]] = remaining_pred[j][1]
    return assigned


def score_track(predictions: dict[str, Any], truth: dict[str, Any]) -> dict[str, Any]:
    """Score trajectories with 100 m / 300 m thresholds and linear falloff."""
    truth_by_id = _track_truth(truth)
    if not truth_by_id:
        raise ValueError("truth has no track points")
    assigned = _assign_tracks(predictions.get("track", []) or [], truth_by_id)
    per_track: dict[str, dict[str, Any]] = {}
    total = 0.0
    for tid, tpts in truth_by_id.items():
        pred = assigned.get(tid)
        ppts = _track_points(pred) if pred else []
        details = []
        norms = []
        for ts, x, y in tpts:
            pos = _interp_at(ppts, ts)
            if pos is None:
                d = None
                point = 0.0
            else:
                d = math.hypot(pos[0] - x, pos[1] - y)
                point = 1.0 if d <= 100.0 + 1e-9 else (max(0.0, (300.0 - d) / 200.0) if d < 300.0 else 0.0)
            norms.append(point)
            details.append({
                "t_utc": to_iso(parse_time(ts)), "truth_east_m": x, "truth_north_m": y,
                "prediction": list(pos) if pos is not None else None,
                "distance_m": d, "point_score": point,
            })
        normalized = sum(norms) / len(norms) if norms else 0.0
        track_score = 0.5 * normalized
        total += track_score
        per_track[tid] = {
            "matched": pred is not None,
            "n_points": len(tpts),
            "normalized": normalized,
            "points": track_score,
            "details": details,
        }
    n = len(truth_by_id)
    max_literal = 0.5 * n
    return {
        "task": "track",
        "n_tracks": n,
        "total_points": total,
        "max_literal_points": max_literal,
        "normalized_5": (total / max_literal * 5.0) if max_literal else 0.0,
        "thresholds_m": {"full": 100.0, "zero": 300.0},
        "per_track": per_track,
        "note": "matches by trajectory_id when present; otherwise by mean-distance assignment; interpolates at truth timestamps",
    }


def score(task: str, predictions: dict[str, Any], truth: dict[str, Any]) -> dict[str, Any]:
    if task == "field":
        return score_field(predictions, truth)
    if task == "occupancy":
        return score_occupancy(predictions, truth)
    if task == "track":
        return score_track(predictions, truth)
    raise ValueError(f"unknown task: {task}")
