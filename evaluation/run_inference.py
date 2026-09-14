"""Cloud-ready CLI for single-image and JSONL Qwen2.5-VL inference."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, TextIO

from evaluation.inference_engine import (
    PROJECT_ROOT,
    ConfigurationError,
    InferenceSample,
    QwenVLInferenceEngine,
    apply_overrides,
    build_messages,
    build_prompt,
    config_digest,
    environment_snapshot,
    generation_kwargs,
    load_config,
    section,
    validate_image,
)


DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "inference" / "base.yaml"
LOGGER = logging.getLogger("evigrpo.inference")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Qwen2.5-VL inference for one local image or a JSONL manifest."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Local image path for one sample.")
    source.add_argument(
        "--input-jsonl",
        type=Path,
        help="JSONL manifest with sample_id, image_path, and question fields.",
    )
    parser.add_argument(
        "--question",
        help="Question for --image mode; invalid with --input-jsonl.",
    )
    parser.add_argument(
        "--sample-id",
        help="Optional sample ID for --image mode; defaults to the image stem.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"YAML configuration (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        help="Structured JSONL output; required for batch mode.",
    )
    parser.add_argument(
        "--run-metadata",
        type=Path,
        help="Run metadata JSON; defaults next to --output-jsonl.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        help="Log file; defaults next to --output-jsonl.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to an existing output and skip successful sample IDs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output file.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop after the first sample failure instead of recording and continuing.",
    )
    parser.add_argument(
        "--save-traceback",
        action="store_true",
        help="Include Python tracebacks in failed JSONL records.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Process at most this many manifest samples.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and images without loading model weights.",
    )

    parser.add_argument("--model", help="Override model.name_or_path.")
    parser.add_argument("--revision", help="Override model.revision.")
    parser.add_argument(
        "--dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        help="Override model.dtype.",
    )
    parser.add_argument(
        "--device-map",
        help="Override model.device_map, for example auto or balanced_low_0.",
    )
    parser.add_argument(
        "--attn-implementation",
        choices=("eager", "sdpa", "flash_attention_2"),
        help="Override the attention backend.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        help="Override generation.max_new_tokens.",
    )

    args = parser.parse_args(argv)
    if args.image and not args.question:
        parser.error("--question is required with --image.")
    if args.input_jsonl and args.question:
        parser.error("--question can only be used with --image.")
    if args.input_jsonl and not args.output_jsonl and not args.dry_run:
        parser.error("--output-jsonl is required with --input-jsonl.")
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite are mutually exclusive.")
    if args.resume and not args.output_jsonl:
        parser.error("--resume requires --output-jsonl.")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive.")
    return args


def configure_logging(level: str, log_file: Path | None) -> None:
    """Configure repeatable console and optional UTF-8 file logging."""
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ConfigurationError(f"Invalid runtime.log_level: {level}")
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file is not None:
        resolved = log_file.expanduser().resolve()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(resolved, encoding="utf-8"))
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=handlers,
        force=True,
    )


def _resolve_image(raw: str, base_dir: Path) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def sample_from_mapping(
    payload: Mapping[str, Any],
    *,
    base_dir: Path,
    line_number: int,
) -> InferenceSample:
    """Validate one manifest object and resolve its image path."""
    sample_id = str(payload.get("sample_id", "")).strip()
    question = str(payload.get("question", "")).strip()
    image_value = payload.get("image_path", payload.get("image"))
    if not sample_id:
        raise ConfigurationError(f"Line {line_number}: sample_id is required.")
    if not question:
        raise ConfigurationError(f"Line {line_number}: question is required.")
    if not isinstance(image_value, str) or not image_value.strip():
        raise ConfigurationError(f"Line {line_number}: image_path is required.")
    metadata = payload.get("metadata", {})
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise ConfigurationError(f"Line {line_number}: metadata must be an object.")
    return InferenceSample(
        sample_id=sample_id,
        image_path=_resolve_image(image_value, base_dir),
        question=question,
        metadata=metadata,
    )


def load_manifest(path: Path, limit: int | None = None) -> list[InferenceSample]:
    """Load a JSONL manifest while rejecting malformed or duplicate samples."""
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Input manifest does not exist: {resolved}")
    samples: list[InferenceSample] = []
    seen: set[str] = set()
    with resolved.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                payload = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ConfigurationError(
                    f"Line {line_number}: invalid JSON: {exc.msg}."
                ) from exc
            if not isinstance(payload, dict):
                raise ConfigurationError(
                    f"Line {line_number}: each JSONL record must be an object."
                )
            sample = sample_from_mapping(
                payload,
                base_dir=resolved.parent,
                line_number=line_number,
            )
            if sample.sample_id in seen:
                raise ConfigurationError(
                    f"Line {line_number}: duplicate sample_id `{sample.sample_id}`."
                )
            seen.add(sample.sample_id)
            samples.append(sample)
            if limit is not None and len(samples) >= limit:
                break
    if not samples:
        raise ConfigurationError(f"No samples found in manifest: {resolved}")
    return samples


def load_samples(args: argparse.Namespace) -> list[InferenceSample]:
    if args.input_jsonl:
        return load_manifest(args.input_jsonl, args.limit)
    image_path = args.image.expanduser().resolve()
    return [
        InferenceSample(
            sample_id=(args.sample_id or image_path.stem).strip(),
            image_path=image_path,
            question=args.question.strip(),
        )
    ]


def load_successful_ids(path: Path) -> set[str]:
    """Read successful IDs from an existing JSONL output for resume mode."""
    completed: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ConfigurationError(
                    f"Existing output line {line_number} is invalid JSON."
                ) from exc
            if record.get("status") == "ok" and record.get("sample_id"):
                completed.add(str(record["sample_id"]))
    return completed


def prepare_output(
    path: Path | None,
    *,
    resume: bool,
    overwrite: bool,
) -> tuple[Path | None, set[str]]:
    """Validate output semantics and return successful IDs to skip."""
    if path is None:
        return None, set()
    resolved = path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    if resolved.exists():
        if resume:
            return resolved, load_successful_ids(resolved)
        if not overwrite:
            raise FileExistsError(
                f"Output already exists: {resolved}. Use --resume or --overwrite."
            )
    return resolved, set()


def append_record(handle: TextIO, record: Mapping[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    handle.flush()


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Write metadata through a sibling temporary file to avoid partial JSON."""
    resolved = path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    temporary = resolved.with_name(f".{resolved.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
            handle.write("\n")
        temporary.replace(resolved)
    finally:
        if temporary.exists():
            temporary.unlink()


def default_sidecar_path(output_path: Path, suffix: str) -> Path:
    return output_path.with_name(f"{output_path.stem}{suffix}")


def dry_run_summary(
    samples: Iterable[InferenceSample],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate all images and render prompts without loading model weights."""
    prompt_config = section(config, "prompt")
    system_prompt = prompt_config.get("system")
    preview: list[dict[str, Any]] = []
    count = 0
    for sample in samples:
        image_path = validate_image(sample.image_path)
        prompt = build_prompt(sample.question, str(prompt_config.get("template", "")))
        messages = build_messages(
            image_path,
            prompt,
            str(system_prompt) if system_prompt is not None else None,
        )
        count += 1
        if len(preview) < 3:
            preview.append({"sample_id": sample.sample_id, "messages": messages})
    return {
        "status": "dry-run-ok",
        "sample_count": count,
        "config_digest": config_digest(config),
        "model": section(config, "model"),
        "generation": generation_kwargs(config),
        "preview": preview,
    }


def error_record(
    sample: InferenceSample,
    exc: Exception,
    *,
    digest: str,
    save_traceback: bool,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "sample_id": sample.sample_id,
        "status": "error",
        "created_at": utc_now(),
        "image_path": str(sample.image_path),
        "question": sample.question,
        "metadata": dict(sample.metadata),
        "config_digest": digest,
        "error": {"type": type(exc).__name__, "message": str(exc)},
    }
    if save_traceback:
        record["error"]["traceback"] = traceback.format_exc()
    return record


def run(args: argparse.Namespace) -> int:
    config_path = args.config.expanduser().resolve()
    config = apply_overrides(
        load_config(config_path),
        model=args.model,
        revision=args.revision,
        dtype=args.dtype,
        device_map=args.device_map,
        attention=args.attn_implementation,
        max_new_tokens=args.max_new_tokens,
    )
    runtime = section(config, "runtime")
    output_path_hint = args.output_jsonl.expanduser().resolve() if args.output_jsonl else None
    log_file = args.log_file
    if log_file is None and output_path_hint is not None:
        log_file = default_sidecar_path(output_path_hint, ".log")
    configure_logging(str(runtime.get("log_level", "INFO")), log_file)

    samples = load_samples(args)
    if args.dry_run:
        print(json.dumps(dry_run_summary(samples, config), ensure_ascii=False, indent=2))
        return 0

    output_path, completed_ids = prepare_output(
        args.output_jsonl,
        resume=args.resume,
        overwrite=args.overwrite,
    )
    digest = config_digest(config)
    metadata_path = args.run_metadata
    if metadata_path is None and output_path is not None:
        metadata_path = default_sidecar_path(output_path, ".run.json")

    run_metadata: dict[str, Any] = {
        "run_id": uuid.uuid4().hex,
        "status": "running",
        "started_at": utc_now(),
        "finished_at": None,
        "config_path": str(config_path),
        "config_digest": digest,
        "effective_config": config,
        "environment": environment_snapshot(),
        "input": {
            "mode": "jsonl" if args.input_jsonl else "single",
            "path": str(args.input_jsonl.resolve()) if args.input_jsonl else None,
            "sample_count": len(samples),
        },
        "output_jsonl": str(output_path) if output_path else None,
        "counts": {"ok": 0, "error": 0, "skipped": 0},
        "model": None,
    }
    if metadata_path is not None:
        write_json_atomic(metadata_path, run_metadata)

    engine = QwenVLInferenceEngine(config)
    output_handle: TextIO | None = None
    try:
        LOGGER.info("Loading model %s", section(config, "model")["name_or_path"])
        engine.load()
        run_metadata["model"] = engine.model_snapshot()
        if metadata_path is not None:
            write_json_atomic(metadata_path, run_metadata)

        if output_path is not None:
            mode = "a" if args.resume else "w"
            output_handle = output_path.open(mode, encoding="utf-8")

        for index, sample in enumerate(samples, start=1):
            if sample.sample_id in completed_ids:
                run_metadata["counts"]["skipped"] += 1
                LOGGER.info("[%d/%d] skip %s", index, len(samples), sample.sample_id)
                continue
            LOGGER.info("[%d/%d] infer %s", index, len(samples), sample.sample_id)
            try:
                record = engine.infer(sample)
                record["created_at"] = utc_now()
                record["config_digest"] = digest
                record["model"] = engine.model_snapshot()
                run_metadata["counts"]["ok"] += 1
                if output_handle is not None:
                    append_record(output_handle, record)
                else:
                    print(record["response"])
            except Exception as exc:  # noqa: BLE001 - isolate malformed samples.
                run_metadata["counts"]["error"] += 1
                LOGGER.exception("Sample %s failed", sample.sample_id)
                record = error_record(
                    sample,
                    exc,
                    digest=digest,
                    save_traceback=args.save_traceback,
                )
                if output_handle is not None:
                    append_record(output_handle, record)
                if args.fail_fast:
                    break

        run_metadata["status"] = (
            "completed" if run_metadata["counts"]["error"] == 0 else "completed_with_errors"
        )
    except KeyboardInterrupt:
        run_metadata["status"] = "interrupted"
        LOGGER.warning("Inference interrupted by user")
        return_code = 130
    except Exception:
        run_metadata["status"] = "failed"
        LOGGER.exception("Inference run failed")
        return_code = 1
    else:
        return_code = 1 if run_metadata["counts"]["error"] else 0
    finally:
        if output_handle is not None:
            output_handle.close()
        run_metadata["finished_at"] = utc_now()
        if metadata_path is not None:
            write_json_atomic(metadata_path, run_metadata)
    return return_code


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except (ConfigurationError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
