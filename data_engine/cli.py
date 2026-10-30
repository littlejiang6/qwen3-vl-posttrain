"""数据生成和复核的 CLI，共用轻量 CPU 依赖。"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import yaml

from data_engine.config import load_config
from data_engine.dataset import generate_dataset, validate_dataset


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "data" / "stage2.yaml"


#它根据命令行参数，决定生成新数据集还是校验已有数据集。
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or validate stage-2 visual reasoning data (CPU only).")
    parser.add_argument("--output-dir", type=Path, required=True, help="New dataset directory, or existing directory with --validate-only.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--num-base-samples", type=int, help="Original count; total PNG/JSONL rows = 3 times this value.")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--validate-only", action="store_true", help="Recheck saved scenes, truth, groups and PNG pixels without writing.")
    args = parser.parse_args(argv)
    if args.validate_only and (args.num_base_samples is not None or args.seed is not None):
        parser.error("--validate-only cannot be combined with generation overrides")
    try:
        if args.validate_only:
            report = validate_dataset(args.output_dir)
        else:
            config = load_config(args.config)
            overrides = {name: getattr(args, name) for name in ("num_base_samples", "seed")
                         if getattr(args, name) is not None}
            report = generate_dataset(replace(config, **overrides), args.output_dir)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
