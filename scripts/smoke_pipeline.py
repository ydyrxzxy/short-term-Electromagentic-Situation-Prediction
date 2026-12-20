"""Run the full synthetic pipeline: data -> train -> predict -> score.

This is the reproducible smoke test for the third-task implementation.  It does
not replace official data or official scoring; it proves that the adapters,
training gate, model-backed service, output contract and local scoring agree on
the same time base.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from make_synthetic import make  # noqa: E402

from ctp3.scoring import score  # noqa: E402
from ctp3.service import run_predict  # noqa: E402
from ctp3.submission import export_submission  # noqa: E402
from ctp3.training import train_task  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/smoke_pipeline")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--history-minutes", type=int, default=25)
    parser.add_argument("--track-points", type=int, default=90)
    parser.add_argument("--fresh", action="store_true", help="remove previous smoke outputs under --root")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if args.fresh:
        for name in ("history", "models", "predictions", "submission"):
            path = root / name
            if path.exists():
                shutil.rmtree(path)
    if (root / "predictions").exists():
        raise SystemExit(f"output already exists; rerun with --fresh: {root / 'predictions'}")

    history = root / "history"
    models_dir = root / "models"
    output = root / "predictions"
    models_dir.mkdir(parents=True, exist_ok=True)
    make(history, seed=42, history_minutes=args.history_minutes, track_points=args.track_points)

    config = {
        "engine_version": "ctp3-0.3.0",
        "training": {
            "epochs": args.epochs,
            "batch_size": 32,
            "learning_rate": 0.002,
            "seed": 42,
        },
        "field": {"tcn_hidden": 16, "tcn_layers": 2},
        "occupancy": {"tcn_hidden": 16, "tcn_layers": 2},
        "track": {"model_hidden": 16},
        "service": {
            "target_cells": [
                {"cell_id": "T1", "east_m": 100, "north_m": 100},
                {"cell_id": "T2", "east_m": 400, "north_m": 250},
                {"cell_id": "T3", "east_m": 700, "north_m": 500},
                {"cell_id": "T4", "east_m": 250, "north_m": 800},
                {"cell_id": "T5", "east_m": 900, "north_m": 100},
            ],
        },
    }
    config_path = root / "config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    trained: dict[str, object] = {}
    for task in ("field", "occupancy", "track"):
        path = models_dir / f"{task}.pt"
        trained[task] = train_task(task, history, path, config_path)
        config[f"{task}"]["model_path"] = str(path)
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    result = run_predict(history, output, config_path=config_path)
    submission_dir = root / "submission"
    export_submission(
        result,
        submission_dir,
        evaluation_id="synthetic-smoke",
    )
    truth = json.loads((history / "truth.json").read_text(encoding="utf-8"))
    scores = {
        task: score(task, result["predictions"], truth)
        for task in ("field", "occupancy", "track")
    }
    summary = {
        "root": str(root),
        "history": str(history),
        "config": str(config_path),
        "predictions": str(output),
        "submission": str(submission_dir),
        "method": result["predictions"]["method"],
        "warnings": result["predictions"]["warnings"],
        "model_gates": {
            task: trained[task]["metadata"]["training"]["model_gate"]  # type: ignore[index]
            for task in ("field", "occupancy", "track")
        },
        "scores": {
            "field_normalized_10": scores["field"]["normalized_10"],
            "occupancy_normalized_5": scores["occupancy"]["normalized_5"],
            "track_normalized_5": scores["track"]["normalized_5"],
        },
    }
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
