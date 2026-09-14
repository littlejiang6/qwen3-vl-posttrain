"""Run deterministic single-image inference with Qwen2.5-VL."""

from __future__ import annotations

import argparse
import copy
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "inference" / "base.yaml"

LOGGER = logging.getLogger(__name__)


class ConfigurationError(ValueError):
    """Raised when an inference configuration is missing or invalid."""


def load_config(path: Path) -> dict[str, Any]:
    """Load a YAML inference configuration from disk."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required. Install dependencies with "
            "`pip install -r requirements.txt`."
        ) from exc

    if not path.is_file():
        raise ConfigurationError(f"Configuration file does not exist: {path}")

    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not isinstance(config, dict):
        raise ConfigurationError("The configuration root must be a mapping.")
    return config


def _section(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = config.get(name)
    if not isinstance(value, dict):
        raise ConfigurationError(f"Missing or invalid `{name}` configuration section.")
    return value


def build_prompt(question: str, template: str) -> str:
    """Insert a question into the configured user prompt template."""
    question = question.strip()
    if not question:
        raise ConfigurationError("Question must not be empty.")
    if "{question}" not in template:
        raise ConfigurationError("Prompt template must contain `{question}`.")
    return template.format(question=question)


def validate_image(path: Path) -> Path:
    """Resolve a local image path and verify that Pillow can decode it."""
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required. Install dependencies with "
            "`pip install -r requirements.txt`."
        ) from exc

    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Image file does not exist: {resolved}")

    try:
        with Image.open(resolved) as image:
            image.verify()
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Invalid or unsupported image: {resolved}") from exc
    return resolved


def build_messages(
    image_path: Path,
    prompt: str,
    system_prompt: str | None,
) -> list[dict[str, Any]]:
    """Build the multimodal chat consumed by ``apply_chat_template``."""
    messages: list[dict[str, Any]] = []
    if system_prompt and system_prompt.strip():
        messages.append(
            {
                "role": "system",
                "content": [{"type": "text", "text": system_prompt.strip()}],
            }
        )
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "image", "path": str(image_path)},
                {"type": "text", "text": prompt},
            ],
        }
    )
    return messages


def _torch_dtype(torch: Any, dtype_name: str) -> Any:
    if dtype_name == "auto":
        return "auto"
    supported = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    try:
        return supported[dtype_name]
    except KeyError as exc:
        choices = ", ".join(["auto", *supported])
        raise ConfigurationError(
            f"Unsupported model dtype `{dtype_name}`; choose one of: {choices}."
        ) from exc


def load_model_and_processor(config: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    """Load Qwen2.5-VL and its processor using native Transformers support."""
    try:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch and Transformers are required. Install dependencies with "
            "`pip install -r requirements.txt`."
        ) from exc

    model_config = _section(config, "model")
    model_name = str(model_config.get("name_or_path", "")).strip()
    if not model_name:
        raise ConfigurationError("`model.name_or_path` must not be empty.")

    load_kwargs: dict[str, Any] = {
        "device_map": model_config.get("device_map", "auto"),
        "torch_dtype": _torch_dtype(torch, str(model_config.get("dtype", "auto"))),
        "low_cpu_mem_usage": True,
    }
    attention = model_config.get("attn_implementation")
    if attention:
        load_kwargs["attn_implementation"] = str(attention)

    processor_kwargs: dict[str, Any] = {}
    for key in ("min_pixels", "max_pixels"):
        value = model_config.get(key)
        if value is not None:
            processor_kwargs[key] = int(value)

    LOGGER.info("Loading model %s", model_name)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        **load_kwargs,
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(model_name, **processor_kwargs)
    return torch, model, processor


def _generation_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    generation = _section(config, "generation")
    max_new_tokens = int(generation.get("max_new_tokens", 256))
    if max_new_tokens <= 0:
        raise ConfigurationError("`generation.max_new_tokens` must be positive.")

    do_sample = bool(generation.get("do_sample", False))
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
    }
    if do_sample:
        temperature = float(generation.get("temperature", 1.0))
        top_p = float(generation.get("top_p", 1.0))
        if temperature <= 0:
            raise ConfigurationError(
                "`generation.temperature` must be positive when sampling is enabled."
            )
        if not 0 < top_p <= 1:
            raise ConfigurationError(
                "`generation.top_p` must be in (0, 1] when sampling is enabled."
            )
        kwargs.update(temperature=temperature, top_p=top_p)
    return kwargs


def run_inference(
    config: Mapping[str, Any],
    messages: Sequence[Mapping[str, Any]],
) -> str:
    """Generate one response and decode only newly generated tokens."""
    torch, model, processor = load_model_and_processor(config)

    seed = int(config.get("seed", 42))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    inputs = processor.apply_chat_template(
        list(messages),
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **_generation_kwargs(config))

    generated_ids = [
        output[len(input_ids) :]
        for input_ids, output in zip(inputs["input_ids"], output_ids)
    ]
    decoded = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    if not decoded:
        raise RuntimeError("The model returned no decoded output.")
    return decoded[0].strip()


def save_result(
    output_path: Path,
    *,
    config: Mapping[str, Any],
    image_path: Path,
    question: str,
    prompt: str,
    response: str,
) -> None:
    """Save one inference result as UTF-8 JSON."""
    model_config = _section(config, "model")
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": model_config["name_or_path"],
        "image_path": str(image_path),
        "question": question,
        "prompt": prompt,
        "generation": _section(config, "generation"),
        "response": response,
    }
    resolved = output_path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    LOGGER.info("Saved result to %s", resolved)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run single-image inference with Qwen2.5-VL-3B-Instruct."
    )
    parser.add_argument("--image", type=Path, required=True, help="Local image path.")
    parser.add_argument("--question", required=True, help="Question about the image.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"YAML config path (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument("--model", help="Override model.name_or_path.")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        help="Override generation.max_new_tokens.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        help="Optional path for a structured JSON result.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print the request without loading the model.",
    )
    return parser.parse_args(argv)


def apply_overrides(config: Mapping[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Apply supported command-line overrides without mutating the loaded config."""
    updated = copy.deepcopy(dict(config))
    model_config = _section(updated, "model")
    generation_config = _section(updated, "generation")
    if args.model:
        model_config["name_or_path"] = args.model
    if args.max_new_tokens is not None:
        generation_config["max_new_tokens"] = args.max_new_tokens
    return updated


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    config = apply_overrides(load_config(args.config.resolve()), args)
    image_path = validate_image(args.image)
    prompt_config = _section(config, "prompt")
    template = str(prompt_config.get("template", ""))
    prompt = build_prompt(args.question, template)
    system_prompt = prompt_config.get("system")
    messages = build_messages(
        image_path,
        prompt,
        str(system_prompt) if system_prompt is not None else None,
    )

    if args.dry_run:
        request = {
            "model": _section(config, "model")["name_or_path"],
            "messages": messages,
            "generation": _generation_kwargs(config),
        }
        print(json.dumps(request, ensure_ascii=False, indent=2))
        return 0

    response = run_inference(config, messages)
    print(response)
    if args.output_json:
        save_result(
            args.output_json,
            config=config,
            image_path=image_path,
            question=args.question.strip(),
            prompt=prompt,
            response=response,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
