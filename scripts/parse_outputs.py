"""Parse saved inference JSONL without loading model weights."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]

#sys.path 是 Python 导入模块时查找目录的列表
#就是把项目根目录插入列表最前面
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.parse_output import parse_output  # noqa: E402


def parse_record(record: dict[str, Any]) -> dict[str, Any]:
    """Attach parsed output, retaining the original inference fields."""
    updated = dict(record)
    response = record.get("response")
    if isinstance(response, str):
        updated["parsed"] = parse_output(response)
    else:
        updated["parsed"] = {
            "evidence": [],
            "analysis": "",
            "answer": "",
            "answer_raw": "",
            "answer_unit": None,
            "parse_success": False,
            "errors": ["missing_response"],
        }
    return updated


def parse_jsonl(source: Path, target: Path, *, overwrite: bool = False) -> tuple[int, int]:
    """Read inference records and write one annotated record per input line."""
    source = source.expanduser().resolve()
    target = target.expanduser().resolve()
    if source == target:
        raise ValueError("Input and output paths must differ.")
    if not source.is_file():
        raise FileNotFoundError(f"Input JSONL does not exist: {source}")
    if target.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {target}; pass --overwrite to replace it.")

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    total = failed = 0
    try:
        with source.open("r", encoding="utf-8") as input_handle, temporary.open(
            "w", encoding="utf-8"
        ) as output_handle:
            for line_number, line in enumerate(input_handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_number}: {exc.msg}") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"Line {line_number} must contain a JSON object.")
                parsed_record = parse_record(record)
                output_handle.write(json.dumps(parsed_record, ensure_ascii=False) + "\n")
                total += 1
                failed += not parsed_record["parsed"]["parse_success"]
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return total, failed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parse EviGRPO-VL model responses.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Parse one response and print JSON.")
    source.add_argument("--input-jsonl", type=Path, help="Existing inference result JSONL.")
    parser.add_argument("--output-jsonl", type=Path, help="Annotated JSONL output.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output.")
    args = parser.parse_args(argv)
    if args.input_jsonl and not args.output_jsonl:
        parser.error("--output-jsonl is required with --input-jsonl.")
    if args.text is not None and args.output_jsonl:
        parser.error("--output-jsonl is only used with --input-jsonl.")

    try:
        if args.text is not None:
            print(json.dumps(parse_output(args.text), ensure_ascii=False, indent=2))
        else:
            total, failed = parse_jsonl(args.input_jsonl, args.output_jsonl, overwrite=args.overwrite)
            print(f"Parsed {total} records; {failed} have parse_success=false.")
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
