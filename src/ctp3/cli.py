"""Command line entry point for the competition-compatible prediction engine."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .scoring import score
from .service import EngineError, run_predict
from .timeutil import parse_time
from .training import train_task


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
    s = sub.add_parser("score", help="score predictions against a local truth JSON")
    s.add_argument("--task", required=True, choices=("field", "occupancy", "track"))
    s.add_argument("--predictions", required=True)
    s.add_argument("--truth", required=True)
    s.add_argument("--output", default=None)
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
            config = load_config(args.config)
            origin = parse_time(args.origin) if args.origin else None
            run_predict(
                args.history, args.output, minutes=args.minutes,
                grid_step=args.grid_step, origin=origin, config=config,
                require_calibrated=args.require_calibrated,
            )
        except EngineError as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return exc.exit_code
        except (ValueError, FileNotFoundError) as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 2
        return 0
    if args.command == "train":
        try:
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
    parser.error("unsupported command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
