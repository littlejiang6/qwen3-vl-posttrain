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
    parser.add_argument("--extra-train-groups", type=int, help="Append training groups without changing the base splits")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--image-comparison", choices=("bytes", "pixels"), default="bytes",
                        help="With --validate-only: compare regenerated PNG bytes or decoded pixels; always verify saved SHA256")

    #用于选择“验证已有数据”或“重建数据”。
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--rebuild-from", type=Path)
    #这里的“重建”指的是：使用之前保存的配置和随机种子，重新运行数据生成程序，生成与原来一致的数据集
    #用来保证可复现

    args = parser.parse_args(argv)
    if args.image_comparison != "bytes" and not args.validate_only:
        parser.error("--image-comparison pixels requires --validate-only")

    #如果选择“验证”或“重建”，就不能同时指定新的随机种子或样本数量。 参数组合不符合要求时，就报错并退出。
    if (args.validate_only or args.rebuild_from) and any(
            getattr(args, key) is not None for key in ("seed", "num_base_samples", "extra_train_groups")):
        parser.error("Validation/rebuild cannot use generation overrides")
    progress = lambda message: print(message, file=sys.stderr, flush=True)  #通过标准错误流及时输出进度信息
    try:
        if args.validate_only:
            report = validate_dataset(args.output_dir, progress, image_comparison=args.image_comparison)
        elif args.rebuild_from:
            report = rebuild_dataset(args.rebuild_from, args.output_dir, progress)
        else:
            config = load_config(args.config)
            overrides = {key: getattr(args, key) for key in ("seed", "num_base_samples", "extra_train_groups") if getattr(args, key) is not None}
            report = generate_dataset(replace(config, **overrides), args.output_dir, progress)
        summary = {key: report[key] for key in ("status", "group_count", "sample_count", "family_counts_original", "difficulty_counts_original", "model_comparison_status")}
        summary["image_validation"] = report["image_validation"]
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
