"""Freeze, run and score the stage 4 baseline using one cloud-ready entry point."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.stage4_protocol import prepare_protocol, run_protocol
from evaluation.stage4_report import write_report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Freeze all five test splits and inference settings before training")
    prepare.add_argument("--dataset", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--revision", required=True, help="Full 40-character model commit; main is rejected")
    prepare.add_argument("--config", type=Path)
    prepare.add_argument("--model", help="Independent baseline model override, e.g. Qwen3-VL-2B-Instruct")
    run = commands.add_parser("run", help="Run real model predictions or CPU-only dry-run")
    run.add_argument("--protocol", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--condition", choices=("all", "image", "text_only", "random_image"), default="all")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--adapter", type=Path, help="Evaluate a stage 5 adapter on the same frozen B0 protocol")
    score = commands.add_parser("score", help="Calculate all metrics and create manual review materials, without loading weights")
    score.add_argument("--protocol", type=Path, required=True)
    score.add_argument("--predictions-dir", type=Path, required=True)
    score.add_argument("--output-dir", type=Path, required=True)
    score.add_argument("--reviews", type=Path, help="Completed b1_review_filled.csv from an earlier report")
    score.add_argument("--allow-incomplete", action="store_true", help="Allow entire control runs to be absent; label them pending")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            protocol = prepare_protocol(args.dataset, args.output_dir, revision=args.revision, config_path=args.config, model=args.model)
            print(json.dumps({key: protocol[key] for key in ("schema", "sample_count", "group_count")}, ensure_ascii=False))
            return 0
        if args.command == "run":
            return run_protocol(args.protocol, args.output_dir, condition=args.condition, resume=args.resume, dry_run=args.dry_run, adapter_path=args.adapter)
        report = write_report(args.protocol, args.predictions_dir, args.output_dir, reviews_path=args.reviews, allow_incomplete=args.allow_incomplete)
        print(json.dumps(report["acceptance"], ensure_ascii=False))
        # A report with missing/error predictions is useful but cannot silently pass cloud jobs.
        return 0 if report["acceptance"]["inference_complete"] else 1
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
