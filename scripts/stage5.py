"""Stage 5: verified SFT data, cloud training and paired B0/B1 acceptance."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.stage5_compare import compare_sft
from training.sft_data import prepare_sft
from training.train_sft import main as train_main


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "train":
        return train_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train", help="Use train --help for training arguments")
    prepare = commands.add_parser("prepare", help="Validate stage 3 release and prepare train/validation targets")
    prepare.add_argument("--dataset", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--max-accuracy-drop", type=float, default=0.01)
    prepare.add_argument("--min-format-rate", type=float, default=0.95)
    prepare.add_argument("--min-evidence-f1", type=float, default=0.9)
    prepare.add_argument("--min-image-drop", type=float, default=0.05)
    prepare.add_argument("--max-truncation-rate", type=float, default=0.01)
    compare = commands.add_parser("compare", help="Compare scored B0/B1 reports against pre-training thresholds")
    for name in ("protocol", "b0-report", "b1-report", "training-dir", "data", "output-dir"):
        compare.add_argument("--" + name, type=Path, required=True)
    compare.add_argument("--smoke-dir", type=Path, help="Completed short training run after resuming an earlier checkpoint")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            thresholds = {key: getattr(args, key) for key in ("max_accuracy_drop", "min_format_rate", "min_evidence_f1", "min_image_drop", "max_truncation_rate")}
            if any(not 0 <= value <= 1 for value in thresholds.values()):
                raise ValueError("Acceptance thresholds must be between 0 and 1")
            result = prepare_sft(args.dataset, args.output_dir, acceptance=thresholds)
        else:
            result = compare_sft(args.protocol, args.b0_report, args.b1_report, args.training_dir, args.data, args.output_dir, smoke_dir=args.smoke_dir)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0 if args.command == "prepare" or result["stage5_complete"] else 1
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
