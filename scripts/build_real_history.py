"""Build a ctp3 canonical history directory from the real Suizhou data.

The existing baseline caches are used for the receiver-level field proxy and
RTK trajectories.  Occupancy is rebuilt from the source-4 receiver records:
it is the receiver valid-row occupancy mean, not a physical emitter occupancy.
No absolute field calibration is available, so field rows stay in ``dBμV``
and remain explicitly uncalibrated.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baseline"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

DEFAULT_DATA = Path(r"F:\随州电磁态势实验数据")


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _grid_xy(cell_id: str) -> tuple[float, float]:
    x, y = cell_id[1:].split("_")
    return (float(x) + 0.5) * 10.0, (float(y) + 0.5) * 10.0


def _load_meta(z) -> list[dict]:
    raw = z["metadata"]
    value = raw.item() if getattr(raw, "shape", None) == () else raw
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode("utf-8")
    if isinstance(value, str):
        value = json.loads(value)
    return list(value)


def write_field(out: Path, cache: Path) -> list[dict]:
    z = np.load(cache, allow_pickle=True)
    meta = _load_meta(z)
    path = out / "field.csv"
    rows = 0
    target_votes: Counter = Counter()
    latest = -1.0
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "snapshot_utc", "cell_id", "east_m", "north_m", "value", "unit",
            "receiver_id", "frequency_hz", "round_id",
        ])
        for i, m in enumerate(meta):
            t = np.asarray(z[f"{i}_times"], dtype=np.float64)
            v = np.asarray(z[f"{i}_values"], dtype=np.float64).reshape(len(t), -1)[:, 0]
            mask = np.asarray(z[f"{i}_mask"], dtype=bool).reshape(len(t), -1)[:, 0]
            if not mask.any():
                continue
            cell = str(m.get("grid_id") or m.get("cell_id"))
            east, north = _grid_xy(cell)
            for ts, val in zip(t[mask], v[mask]):
                w.writerow([
                    _iso(ts), cell, east, north, float(val), "dBμV",
                    m.get("entity", ""), m.get("frequency_hz", ""), m.get("session", ""),
                ])
                rows += 1
                if ts > latest:
                    latest = float(ts)
                if ts >= latest - 600:
                    target_votes[cell] += 1
    # Prefer cells observed in the final ten minutes; fill with any observed cell.
    top = [cell for cell, _ in target_votes.most_common(5)]
    if len(top) < 5:
        seen = {m.get("grid_id") for m in meta if m.get("grid_id")}
        for cell in sorted(seen):
            if cell not in top:
                top.append(cell)
            if len(top) == 5:
                break
    targets = []
    for cell in top:
        east, north = _grid_xy(cell)
        targets.append({"cell_id": cell, "east_m": east, "north_m": north})
    return [{"rows": rows, "targets": targets}]


def write_track(out: Path, cache: Path) -> dict:
    z = np.load(cache, allow_pickle=True)
    meta = _load_meta(z)
    rows = 0
    with (out / "track.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "trajectory_id", "t_utc", "east_m", "north_m", "source_id",
            "round_id", "is_target",
        ])
        for i, m in enumerate(meta):
            t = np.asarray(z[f"{i}_times"], dtype=np.float64)
            v = np.asarray(z[f"{i}_values"], dtype=np.float64).reshape(len(t), 2)
            mask = np.asarray(z[f"{i}_mask"], dtype=bool).reshape(len(t), 2)
            valid = mask[:, 0] & mask[:, 1]
            tid = f"{m.get('session', 'session')}:{m.get('entity', i)}"
            for ts, (east, north) in zip(t[valid], v[valid]):
                w.writerow([
                    tid, _iso(ts), float(east), float(north),
                    m.get("entity", ""), m.get("session", ""), 1,
                ])
                rows += 1
    return {"rows": rows, "trajectories": len(meta)}


def _read_source4_series(data_root: Path):
    # The source-4 daily ZIPs are inside the extracted directories.  Pass that
    # directory as daily_copy_dir so baseline's audit-verified reader is used.
    import audit_occupancy as ao
    import receiver_occupancy as ro

    starts = [r[1] for r in ro.ROUNDS]
    series = defaultdict(dict)
    devices = set()

    def record(frame):
        device = frame["device"]
        devices.add(device)
        t = int(datetime.strptime(Path(frame["file"]).stem, "%Y%m%d%H%M%S")
                .replace(tzinfo=ro.TZ).timestamp())
        for hz, bw, _, _, offset_ms, _, occupy, *_ in frame["signals"]:
            if occupy > 100:
                continue
            second = t + offset_ms // 1000
            i = int(np.searchsorted(starts, second, side="right") - 1)
            if i < 0 or second >= ro.ROUNDS[i][2]:
                continue
            offset = second - starts[i]
            keys = [(i, device, 0, 0, 0)]
            if ro.BAND[0] <= hz <= ro.BAND[1]:
                keys.append((i, device, 1, hz, bw))
            for key in keys:
                bucket = series[key].setdefault(offset, [0, 0])
                bucket[0] += occupy
                bucket[1] += 1

    source4_dir = data_root / "数据源4"
    sizes, tables, inserts, refs, found = ao.source4(
        data_root, on_frame=record, daily_copy_dir=source4_dir,
    )
    return series, devices, ro, sizes


def write_occupancy(out: Path, data_root: Path) -> dict:
    # Python 3.12's tempfile creates 0o700 directories; on this Windows sandbox
    # that can leave unreadable directories on cleanup.  Ignore the mode so the
    # existing baseline source4 reader can use TemporaryDirectory safely.
    original_mkdir = os.mkdir

    def mkdir(path, mode=0o777, *args, **kwargs):
        return original_mkdir(path, 0o777, *args, **kwargs)

    os.mkdir = mkdir
    try:
        series, devices, ro, sizes = _read_source4_series(data_root)
    finally:
        os.mkdir = original_mkdir

    rows = 0
    source_points = 0
    channels: Counter = Counter()
    source_accum = defaultdict(dict)  # (round, device, scope) -> ts -> [sum, count]
    for (i, device, scope, hz, bw), timeline in sorted(series.items()):
        if scope not in (0, 1):
            continue
        name, start, end, split = ro.ROUNDS[i]
        raw = np.zeros((end - start, 2), dtype=np.int64)
        for offset, values in timeline.items():
            raw[offset] = values
        count = np.cumsum(raw, axis=0)
        key = (i, device, scope)
        channels[key] += 1
        for window_end in range(60, len(raw) + 1, 60):
            window_start = window_end - 60
            signal_count = int(
                count[window_end - 1, 1]
                - (count[window_start - 1, 1] if window_start > 0 else 0)
            )
            if signal_count <= 0:
                continue
            occupancy = float(
                (count[window_end - 1, 0]
                 - (count[window_start - 1, 0] if window_start > 0 else 0))
                / signal_count
            )
            if not 0.0 <= occupancy <= 100.0:
                continue
            ts = start + window_end
            bucket = source_accum[key].setdefault(ts, [0.0, 0])
            bucket[0] += occupancy
            bucket[1] += 1

    with (out / "occupancy.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "t_utc", "source_id", "channel_id", "center_hz", "bandwidth_hz",
            "occupancy_pct", "window_s", "state", "round_id",
        ])
        for (i, device, scope), values in sorted(source_accum.items()):
            name, start, end, split = ro.ROUNDS[i]
            source_id = f"D{device}_S{scope}"
            channel_id = f"scope{scope}:channel_mean"
            hz = 0.0 if scope == 0 else (ro.BAND[0] + ro.BAND[1]) / 2.0
            bw = 0.0 if scope == 0 else float(ro.BAND[1] - ro.BAND[0])
            for ts in sorted(values):
                total, n_channels = values[ts]
                w.writerow([
                    _iso(ts), source_id, channel_id, hz, bw,
                    total / n_channels, 60, "observed", name,
                ])
                rows += 1
            source_points += len(values)
    return {
        "rows": rows, "samples": source_points, "devices": sorted(devices),
        "frames": int(sizes.get("frames", 0)), "source4_signals": int(sizes.get("signals", 0)),
        "scopes": [0, 1], "channels": {f"R{k[0]}:D{k[1]}:S{k[2]}": v for k, v in sorted(channels.items())},
        "window_s": 60, "aggregation": "mean across receiver channels",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "history_real")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    field_info = write_field(out, ROOT / "baseline" / "data_field_delta.npz")[0]
    track_info = write_track(out, ROOT / "baseline" / "data_trajectory.npz")
    occ_info = write_occupancy(out, args.data_root)
    manifest = {
        "name": "suizhou_real_history",
        "description": (
            "Real Suizhou data history. Field rows are receiver input levels in dBuV "
            "(uncalibrated, not dBV/m). Occupancy rows are source-level means of "
            "60-second receiver channel occupancy percentages. Trajectories are RTK positions."
        ),
        "field_unit": "dBμV",
        "field_unit_status": "uncalibrated",
        "files": {
            "field": ["field.csv"],
            "occupancy": ["occupancy.csv"],
            "track": ["track.csv"],
        },
        "target_cells": field_info["targets"],
        "grid_spec": {
            "origin_east_m": 0.0, "origin_north_m": 0.0, "step_m": 10.0,
            "width_m": 1000.0, "height_m": 1000.0, "altitude_m": 0.0,
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    info = {
        "field": field_info, "track": track_info, "occupancy": occ_info,
        "manifest": str((out / "manifest.json").resolve()),
    }
    (out / "build_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
