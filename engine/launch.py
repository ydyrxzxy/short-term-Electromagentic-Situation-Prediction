#!/usr/bin/env python3
"""Third-track launcher used by the competition console.

The console runs this file with the package's Python interpreter and a fresh
output directory.  The launcher keeps the command-line surface deliberately
small, adds the local package directories to sys.path, and delegates the
algorithm to ``ctp3.service.run_predict``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _prepare_imports() -> None:
    """Make the package self-contained when launched from another cwd."""
    for candidate in (ROOT / ".deps", ROOT / "src"):
        if candidate.is_dir():
            text = str(candidate)
            if text not in sys.path:
                sys.path.insert(0, text)
    os.chdir(ROOT)


def _parse_origin(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise SystemExit(f"invalid --origin (expected ISO-8601 with timezone): {value}") from exc
    if parsed.tzinfo is None:
        raise SystemExit("invalid --origin: timezone is required")
    return parsed.astimezone(timezone.utc)


def _summary(result: dict, output_dir: Path) -> dict:
    predictions = result.get("predictions", {})
    manifest = result.get("manifest", {})
    field_blocks = predictions.get("field", []) or []
    occ_blocks = predictions.get("occupancy", []) or []
    track_rows = predictions.get("track", []) or []
    field_cells = {
        str(cell.get("cell_id"))
        for block in field_blocks
        for cell in (block.get("cells") or [])
        if cell.get("cell_id") is not None
    }
    occ_sources = {
        str(src.get("source"))
        for block in occ_blocks
        for src in (block.get("sources") or [])
        if src.get("source") is not None
    }
    artifacts = [
        "predictions.json", "manifest.json", "diagnostics.json",
        "场强预测.csv", "占用度预测.csv", "轨迹预测.csv", "运行摘要.json",
    ]
    artifacts.extend(name for name in ("task3.zip", "combined.zip", "field_map.html")
                     if (output_dir / name).is_file())
    official_dir = output_dir / "official"
    if official_dir.is_dir():
        for name in (
            "pred_field.json", "pred_occupancy.json", "pred_track.json",
            "submission_manifest.json",
        ):
            if (official_dir / name).is_file():
                artifacts.append(f"official/{name}")
    return {
        "ok": True,
        "task": "t3",
        "engine_version": predictions.get("engine_version"),
        "origin_utc": predictions.get("origin_utc"),
        "horizon_minutes": predictions.get("horizon_minutes"),
        "field_unit": predictions.get("field_unit"),
        "unit_status": predictions.get("unit_status"),
        "method": predictions.get("method"),
        "counts": {
            "field_cells": len(field_cells),
            "field_rows": sum(len(block.get("cells") or []) for block in field_blocks),
            "occupancy_sources": len(occ_sources),
            "occupancy_rows": sum(len(block.get("sources") or []) for block in occ_blocks),
            "tracks": len(track_rows),
            "track_points": sum(len(track.get("points") or []) for track in track_rows),
        },
        "official_submission": bool(result.get("official_submission")),
        "fallback_used": bool(manifest.get("fallback_used")),
        "disabled_models": manifest.get("disabled_models", []),
        "warnings": predictions.get("warnings", []),
        "output_dir": str(output_dir),
        "artifacts": artifacts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="第三题短时电磁态势预测")
    parser.add_argument("--history", default="data/history_real",
                        help="规范历史数据目录（默认 data/history_real）")
    parser.add_argument("--config", default="configs/real_pipeline.json",
                        help="预测配置（默认 configs/real_pipeline.json）")
    parser.add_argument("--output", required=True, help="新的输出目录")
    parser.add_argument("--origin", default="", help="预测起点 ISO-8601（默认取历史最新时刻）")
    parser.add_argument("--minutes", type=int, default=5, help="预测视野（默认 5 分钟）")
    parser.add_argument("--grid-step", type=int, default=10, help="网格步长（默认 10 m）")
    args = parser.parse_args(argv)

    _prepare_imports()
    from ctp3.service import EngineError, run_predict

    history = (ROOT / args.history).resolve() if not os.path.isabs(args.history) else Path(args.history)
    config = (ROOT / args.config).resolve() if not os.path.isabs(args.config) else Path(args.config)
    output = Path(args.output).resolve()
    origin = _parse_origin(args.origin or None)

    try:
        result = run_predict(
            history,
            output,
            minutes=args.minutes,
            grid_step=args.grid_step,
            origin=origin,
            config_path=config,
        )
        summary = _summary(result, output)
        (output / "运行摘要.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, ensure_ascii=False))
        return 0
    except EngineError as exc:
        print(f"第三题预测失败：{exc}", file=sys.stderr)
        return int(exc.exit_code or 1)
    except Exception as exc:
        print(f"第三题预测失败：{exc!r}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
