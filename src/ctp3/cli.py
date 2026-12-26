"""Command line entry point for the competition-compatible prediction engine."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config, prediction_config
from .official_scoring import TASKS, score_official_directory
from .scoring import score
from .service import EngineError, run_predict
from .submission import SUPPORTED_PROFILES, export_submission
from .timeutil import parse_time


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ctp3")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predict", help="predict the next five minutes")
    p.add_argument("--history", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--minutes", type=int, default=5)
    p.add_argument("--grid-step", type=int, default=10)
    p.add_argument("--origin", default=None)
    p.add_argument("--config", default=None)
    p.add_argument("--require-calibrated", action="store_true")
    p.add_argument("--submission", default=None, help="also write a competition submission package")
    p.add_argument("--profile", choices=SUPPORTED_PROFILES, default="generic")
    p.add_argument("--evaluation-id", default=None)
    p.add_argument("--submission-timezone", default=None)
    e = sub.add_parser("export", help="write a submission package from canonical predictions")
    e.add_argument("--predictions", required=True)
    e.add_argument("--output", required=True)
    e.add_argument("--manifest", default=None)
    e.add_argument("--diagnostics", default=None)
    e.add_argument("--config", default=None)
    e.add_argument("--profile", choices=SUPPORTED_PROFILES, default="generic")
    e.add_argument("--evaluation-id", default=None)
    e.add_argument("--timezone", default=None)
    s = sub.add_parser("score", help="score predictions against a local truth JSON")
    s.add_argument("--task", required=True, choices=("field", "occupancy", "track"))
    s.add_argument("--predictions", required=True)
    s.add_argument("--truth", required=True)
    s.add_argument("--output", default=None)
    o = sub.add_parser(
        "score-official",
        help="score organiser-schema pred_*.json files against truth JSON files",
    )
    o.add_argument("--task", choices=("all",) + TASKS, default="all")
    o.add_argument("--predictions", required=True, help="directory containing pred_*.json")
    o.add_argument("--truth", required=True, help="directory containing truth JSON files")
    o.add_argument("--start", default=None, help="optional truth track window start")
    o.add_argument("--end", default=None, help="optional truth track window end")
    o.add_argument("--allow-last", action="store_true",
                   help="align a longer truth vector to the prediction's last values")
    o.add_argument("--output", default=None)
    t = sub.add_parser("train", help="train an optional compact residual checkpoint")
    t.add_argument("--task", required=True, choices=("field", "occupancy", "track"))
    t.add_argument("--history", required=True)
    t.add_argument("--output", required=True)
    t.add_argument("--config", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "predict":
        try:
            config = prediction_config(args.history, args.config)
            origin = parse_time(args.origin) if args.origin else None
            result = run_predict(
                args.history, args.output, minutes=args.minutes,
                grid_step=args.grid_step, origin=origin, config=config,
                require_calibrated=args.require_calibrated,
            )
            if args.submission:
                export_submission(
                    result,
                    args.submission,
                    config=config,
                    profile=args.profile,
                    evaluation_id=args.evaluation_id,
                    timezone_name=args.submission_timezone,
                )
        except EngineError as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return exc.exit_code
        except (ValueError, KeyError, FileNotFoundError) as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 2
        return 0
    if args.command == "export":
        try:
            with open(args.predictions, "r", encoding="utf-8-sig") as f:
                predictions = json.load(f)
            manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8-sig")) if args.manifest else None
            diagnostics = json.loads(Path(args.diagnostics).read_text(encoding="utf-8-sig")) if args.diagnostics else None
            config = load_config(args.config)
            export_submission(
                predictions,
                args.output,
                config=config,
                profile=args.profile,
                evaluation_id=args.evaluation_id,
                timezone_name=args.timezone,
                source_manifest=manifest,
                source_diagnostics=diagnostics,
            )
        except (ValueError, KeyError, FileNotFoundError, json.JSONDecodeError) as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 2
        return 0
    if args.command == "train":
        try:
            from .training import train_task
            summary = train_task(args.task, args.history, args.output, args.config)
            print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
        except (ValueError, FileNotFoundError) as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 2
        return 0
    if args.command == "score":
        try:
            with open(args.predictions, "r", encoding="utf-8-sig") as f:
                predictions = json.load(f)
            with open(args.truth, "r", encoding="utf-8-sig") as f:
                truth = json.load(f)
            result = score(args.task, predictions, truth)
            text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
            if args.output:
                Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                Path(args.output).write_text(text + "\n", encoding="utf-8")
            else:
                print(text)
        except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 2
        return 0
    if args.command == "score-official":
        try:
            tasks = TASKS if args.task == "all" else (args.task,)
            result = score_official_directory(
                args.predictions,
                args.truth,
                tasks=tasks,
                start=args.start,
                end=args.end,
                allow_last=args.allow_last,
            )
            text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
            if args.output:
                Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                Path(args.output).write_text(text + "\n", encoding="utf-8")
            else:
                print(text)
        except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 2
        return 0
    parser.error("unsupported command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
