"""Stage 3 generation entry point (CPU only)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_engine.stage3.config import load_config
from data_engine.stage3.dataset import generate_dataset, rebuild_dataset, validate_dataset


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate stage-3 data with group-safe held-out splits.")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/data/stage3.yaml")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-base-samples", type=int)
    parser.add_argument("--seed", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--rebuild-from", type=Path)
    args = parser.parse_args(argv)
    if (args.validate_only or args.rebuild_from) and (args.seed is not None or args.num_base_samples is not None):
        parser.error("Validation/rebuild cannot use generation overrides")
    progress = lambda message: print(message, file=sys.stderr, flush=True)
    try:
        if args.validate_only:
            report = validate_dataset(args.output_dir, progress)
        elif args.rebuild_from:
            report = rebuild_dataset(args.rebuild_from, args.output_dir, progress)
        else:
            config = load_config(args.config)
            overrides = {key: getattr(args, key) for key in ("seed", "num_base_samples") if getattr(args, key) is not None}
            report = generate_dataset(replace(config, **overrides), args.output_dir, progress)
        print(json.dumps({key: report[key] for key in ("status", "group_count", "sample_count", "family_counts_original", "difficulty_counts_original", "model_comparison_status")}, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
