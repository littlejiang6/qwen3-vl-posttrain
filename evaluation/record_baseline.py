"""Stage 1.4: join ground truth and inference output into auditable records.

This module is intentionally CPU-only and also works for later evaluation runs.
It does not infer whether the model actually used an image from its text.
"""

from __future__ import annotations

import csv
import hashlib
import json
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from evaluation.parse_output import _normalize_answer, parse_output


VISUAL_OBSERVATIONS = {"apparent_reference", "no_visible_reference", "uncertain"}


def read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{label} line {line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{label} line {line_number}: expected JSON object")
            rows.append(value)
    if not rows:
        raise ValueError(f"{label} is empty: {path}")
    return rows


def sample_id(row: dict[str, Any], label: str, line_number: int) -> str:
    value = row.get("sample_id")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} line {line_number}: non-empty sample_id required")
    return value.strip()


def gold_answer(row: dict[str, Any], line_number: int) -> str:
    metadata = row.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError(f"manifest line {line_number}: metadata must be an object")
    top = row.get("answer")
    nested = metadata.get("answer")
    if top is not None and nested is not None and str(top).strip() != str(nested).strip():
        raise ValueError(f"manifest line {line_number}: answer conflicts with metadata.answer")
    value = top if top is not None else nested
    if isinstance(value, bool) or not isinstance(value, (str, int, float)) or not str(value).strip():
        raise ValueError(f"manifest line {line_number}: answer or metadata.answer required")
    return str(value).strip()


def answers_match(prediction: str, gold: str, prediction_unit: str | None = None) -> bool:
    """Compare answers; a unit specified by the gold answer must also match."""
    left = unicodedata.normalize("NFKC", prediction).strip().casefold()
    gold_value, gold_unit = _normalize_answer(gold)
    right = unicodedata.normalize("NFKC", gold_value).strip().casefold()
    if not left or not right:
        return False
    unit_aliases = {"°": "度", "厘米": "cm", "毫米": "mm", "千米": "km",
                    "米": "m", "千克": "kg", "克": "g"}
    if gold_unit is not None:
        if prediction_unit is None:
            return False
        expected_unit = unit_aliases.get(gold_unit.casefold(), gold_unit.casefold())
        actual_unit = unit_aliases.get(prediction_unit.casefold(), prediction_unit.casefold())
        if expected_unit != actual_unit:
            return False
    try:
        return Decimal(left.replace(",", "")) == Decimal(right.replace(",", ""))
    except InvalidOperation:
        return left == right


def _index_manifest(rows: list[dict[str, Any]]) -> tuple[list[str], dict[str, dict[str, Any]]]:
    order: list[str] = []
    indexed: dict[str, dict[str, Any]] = {}
    for line_number, row in enumerate(rows, 1):
        sid = sample_id(row, "manifest", line_number)
        if sid in indexed:
            raise ValueError(f"manifest: duplicate sample_id {sid!r}")
        gold_answer(row, line_number)
        order.append(sid)
        indexed[sid] = row
    return order, indexed


def _index_inference(rows: list[dict[str, Any]], expected: set[str]) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    successful: set[str] = set()
    for line_number, row in enumerate(rows, 1):
        sid = sample_id(row, "inference", line_number)
        if sid not in expected:
            raise ValueError(f"inference line {line_number}: unexpected sample_id {sid!r}")
        status = row.get("status")
        if status not in {"ok", "error"}:
            raise ValueError(f"inference line {line_number}: status must be ok or error")
        if sid in successful:
            raise ValueError(f"inference line {line_number}: record follows successful sample {sid!r}")
        if status == "ok":
            if not isinstance(row.get("response"), str):
                raise ValueError(f"inference line {line_number}: successful record needs response")
            successful.add(sid)
        indexed[sid] = row  # Error retries may be followed by a successful result.
    return indexed


def _index_annotations(rows: list[dict[str, Any]], expected: set[str]) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for line_number, row in enumerate(rows, 1):
        sid = sample_id(row, "annotations", line_number)
        if sid not in expected or sid in indexed:
            raise ValueError(f"annotations line {line_number}: unknown or duplicate sample_id {sid!r}")
        observation = row.get("visual_use_observation")
        if observation not in VISUAL_OBSERVATIONS:
            raise ValueError(
                f"annotations line {line_number}: visual_use_observation must be one of "
                f"{sorted(VISUAL_OBSERVATIONS)}"
            )
        notes = row.get("notes", "")
        if not isinstance(notes, str):
            raise ValueError(f"annotations line {line_number}: notes must be a string")
        indexed[sid] = {"visual_use_observation": observation, "notes": notes}
    return indexed


def build_records(
    manifest_rows: list[dict[str, Any]],
    inference_rows: list[dict[str, Any]],
    annotation_rows: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return one record per manifest sample and a denominator-explicit summary."""
    order, manifest = _index_manifest(manifest_rows)
    inference = _index_inference(inference_rows, set(order))
    annotations = _index_annotations(annotation_rows or [], set(order))
    records: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    parse_errors: Counter[str] = Counter()
    for line_number, sid in enumerate(order, 1):
        source = manifest[sid]
        result = inference.get(sid)
        gold = gold_answer(source, line_number)
        annotation = annotations.get(sid, {})
        parsed = None
        status = "missing" if result is None else result["status"]
        if status == "ok":
            # Re-parse the raw response, even when a saved parsed object exists.
            # This makes the report reproducible and detects stale parsed fields.
            parsed = parse_output(result["response"])
            if isinstance(result.get("parsed"), dict) and result["parsed"] != parsed:
                raise ValueError(f"inference sample {sid!r}: saved parsed output differs from response")
        format_valid = parsed["parse_success"] if parsed is not None else None
        model_answer = parsed["answer"] if parsed is not None else None
        correct = (
            answers_match(model_answer, gold, parsed["answer_unit"])
            if parsed is not None and format_valid else None
        )
        if status == "missing":
            outcome = "missing"
        elif status == "error":
            outcome = "inference_error"
        elif not format_valid:
            outcome = "format_error"
            parse_errors.update(parsed["errors"])
        elif correct:
            outcome = "correct"
        else:
            outcome = "wrong_answer"
        counts[outcome] += 1
        records.append({
            "sample_id": sid,
            "image_path": source.get("image_path", source.get("image")),
            "question": source.get("question"),
            "gold_answer": gold,
            "model_answer": model_answer,
            "answer_correct": correct,
            "format_valid": format_valid,
            "outcome": outcome,
            "visual_use_observation": annotation.get("visual_use_observation", "not_assessed"),
            "image_dependence_assessment": "not_determined",
            "review_notes": annotation.get("notes", ""),
            "parsed": parsed,
            "inference_record": result,
        })
    total = len(order)
    valid = counts["correct"] + counts["wrong_answer"]
    summary = {
        "sample_count": total,
        "outcomes": {name: counts[name] for name in
                     ("correct", "wrong_answer", "format_error", "inference_error", "missing")},
        "strict_accuracy": counts["correct"] / total,
        "valid_answer_accuracy": counts["correct"] / valid if valid else None,
        "valid_answer_count": valid,
        "format_valid_count": valid,
        "format_valid_rate": valid / total,
        "parse_error_counts": dict(sorted(parse_errors.items())),
        "visual_use_note": "Textual references and manual review do not prove image dependence; use controls later.",
    }
    return records, summary


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_report(
    manifest_path: Path,
    inference_path: Path,
    output_dir: Path,
    annotations_path: Path | None = None,
) -> dict[str, Any]:
    """Write JSONL, CSV and summary into a new directory; never overwrite."""
    manifest_path = manifest_path.expanduser().resolve()
    inference_path = inference_path.expanduser().resolve()
    annotations_path = annotations_path.expanduser().resolve() if annotations_path else None
    output_dir = output_dir.expanduser().resolve()
    records, summary = build_records(
        read_jsonl(manifest_path, "manifest"),
        read_jsonl(inference_path, "inference"),
        read_jsonl(annotations_path, "annotations") if annotations_path else None,
    )
    summary.update({
        "created_at": datetime.now(timezone.utc).isoformat(),
        "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
        "inference": {"path": str(inference_path), "sha256": sha256_file(inference_path)},
        "annotations": ({"path": str(annotations_path), "sha256": sha256_file(annotations_path)}
                        if annotations_path else None),
    })
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "records.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    fields = ("sample_id", "image_path", "question", "gold_answer", "model_answer",
              "answer_correct", "format_valid", "outcome", "visual_use_observation",
              "image_dependence_assessment", "review_notes")
    with (output_dir / "table.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({name: record[name] for name in fields})
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary
