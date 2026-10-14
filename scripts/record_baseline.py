"""Create a Stage 1.4 baseline record from a manifest and saved inference JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.record_baseline import write_report  # noqa: E402


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record baseline behavior without loading model weights.")
    parser.add_argument("--manifest", required=True, type=Path, help="JSONL with sample_id and answer.")
    parser.add_argument("--inference-jsonl", required=True, type=Path, help="Saved inference results.")
    parser.add_argument("--output-dir", required=True, type=Path, help="New report directory.")
    parser.add_argument("--annotations-jsonl", type=Path, help="Optional manual observations.")
    args = parser.parse_args(argv)
    try:
        summary = write_report(args.manifest, args.inference_jsonl, args.output_dir,
                               args.annotations_jsonl)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
