"""Create a small, self-contained synthetic dataset for interface tests.

The official 202 GB raw dataset is not distributed.  This script produces a
short history and a matching truth file so the whole pipeline (adapters,
prediction service, output contract and local scoring) can be exercised
without network access or private data.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path


UTC = timezone.utc


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def make(root: Path, seed: int = 42, history_minutes: int = 15, track_points: int = 30) -> None:
    rng = random.Random(seed)
    root.mkdir(parents=True, exist_ok=True)
    origin = datetime(2026, 8, 28, 10, 11, 0, tzinfo=UTC)
    targets = [("T1", 100.0, 100.0), ("T2", 400.0, 250.0),
               ("T3", 700.0, 500.0), ("T4", 250.0, 800.0), ("T5", 900.0, 100.0)]

    def field_value(cell_index: int, minute: float) -> float:
        return (-48.0 + 0.04 * cell_index + 0.09 * minute
                + 0.8 * math.sin(minute / 2.0 + cell_index * 0.4))

    field_rows: list[list[object]] = []
    for j in range(history_minutes):
        stamp = origin - timedelta(minutes=history_minutes - 1 - j)
        for i, (cell_id, x, y) in enumerate(targets):
            value = field_value(i, j) + rng.gauss(0.0, 0.15)
            field_rows.append([stamp.isoformat(), cell_id, x, y, round(value, 4), "dBV/m"])
    write_csv(
        root / "field_history.csv",
        ["snapshot_utc", "cell_id", "east_m", "north_m", "value_dbv_m", "unit"],
        field_rows,
    )

    occ_rows: list[list[object]] = []
    for j in range(history_minutes):
        stamp = origin - timedelta(minutes=history_minutes - 1 - j)
        for source, base in (("S1", 35.0), ("S2", 70.0)):
            for channel, offset in (("C1", 0.0), ("C2", 4.0), ("C3", -3.0)):
                value = max(0.0, min(100.0, base + offset + 0.6 * j + 1.5 * math.sin(j / 2.0)))
                occ_rows.append([
                    stamp.isoformat(), source, channel, 100_000_000.0 + offset * 1_000_000.0,
                    1_000_000.0, round(value, 3), 60, "on" if value > 5.0 else "off",
                ])
    write_csv(
        root / "occupancy_history.csv",
        ["t_utc", "source_id", "channel_id", "center_hz", "bandwidth_hz",
         "occupancy_pct", "window_s", "state"],
        occ_rows,
    )

    track_rows: list[list[object]] = []
    track_defs = [("TR1", "SRC1", 12.0, 4.0, 100.0, 200.0), ("TR2", "SRC2", -6.0, 9.0, 800.0, 700.0)]
    for tid, sid, vx, vy, x0, y0 in track_defs:
        for j in range(track_points):
            seconds = (j - (track_points - 1)) * 5.0
            x = x0 + vx * seconds + 0.004 * seconds * seconds
            y = y0 + vy * seconds + 0.002 * seconds * seconds
            track_rows.append([
                tid, sid, (origin + timedelta(seconds=seconds)).isoformat(),
                round(x, 3), round(y, 3), 10.0, 25.0, 1,
            ])
    write_csv(
        root / "track_history.csv",
        ["trajectory_id", "source_id", "t_utc", "east_m", "north_m",
         "up_m", "sigma_xy_m", "is_target"],
        track_rows,
    )

    truth: dict[str, object] = {"field": [], "occupancy": [], "track": []}
    for minute in range(1, 6):
        stamp = origin + timedelta(minutes=minute)
        truth["field"].append({
            "snapshot_utc": stamp.isoformat(),
            "cells": [
                {"cell_id": cell_id, "truth": round(field_value(i, history_minutes - 1 + minute), 4)}
                for i, (cell_id, _, _) in enumerate(targets)
            ],
        })
        truth["occupancy"].append({
            "t_utc": stamp.isoformat(),
            "sources": [
                {"source": source, "truth": round(min(100.0, max(0.0, 35.0 if source == "S1" else 70.0)) + 0.6 * (history_minutes - 1 + minute), 3)}
                for source in ("S1", "S2")
            ],
        })
        truth["track"].append({
            "trajectory_id": "TR1",
            "points": [
                {
                    "t_utc": (origin + timedelta(seconds=minute * 60)).isoformat(),
                    "east_m": 100.0 + 12.0 * (minute * 60) + 0.004 * (minute * 60) ** 2,
                    "north_m": 200.0 + 4.0 * (minute * 60) + 0.002 * (minute * 60) ** 2,
                }
            ],
        })
    # Track truth needs the full 5-minute sampling grid for meaningful scoring.
    track_truth = []
    for tid, _, vx, vy, x0, y0 in track_defs:
        points = []
        for k in range(1, 61):
            seconds = 5.0 * k
            points.append({
                "t_utc": (origin + timedelta(seconds=seconds)).isoformat(),
                "east_m": x0 + vx * seconds + 0.004 * seconds * seconds,
                "north_m": y0 + vy * seconds + 0.002 * seconds * seconds,
            })
        track_truth.append({"trajectory_id": tid, "points": points})
    truth["track"] = track_truth
    (root / "truth.json").write_text(
        json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/synthetic_legacy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--history-minutes", type=int, default=15)
    parser.add_argument("--track-points", type=int, default=30)
    args = parser.parse_args()
    make(Path(args.root), args.seed, args.history_minutes, args.track_points)


if __name__ == "__main__":
    main()
