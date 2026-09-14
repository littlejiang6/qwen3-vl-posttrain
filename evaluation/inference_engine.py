"""Reusable Qwen2.5-VL inference engine for local or cloud GPU execution."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import random
import subprocess
import sys
import time
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ConfigurationError(ValueError):
    """Raised when inference configuration or input data is invalid."""


@dataclass(frozen=True)
class InferenceSample:
    """One image-question pair."""

    sample_id: str
    image_path: Path
    question: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


def load_config(path: Path) -> dict[str, Any]:
    """Load and validate the top-level YAML configuration."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to read the inference config.") from exc

    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ConfigurationError(f"Configuration file does not exist: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ConfigurationError("The configuration root must be a mapping.")

    for name in ("model", "processor", "generation", "prompt", "runtime"):
        section(config, name)
    return config


def section(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    """Return one required mapping section."""
    value = config.get(name)
    if not isinstance(value, dict):
        raise ConfigurationError(f"Missing or invalid `{name}` section.")
    return value


def apply_overrides(
    config: Mapping[str, Any],
    *,
    model: str | None = None,
    revision: str | None = None,
    dtype: str | None = None,
    device_map: str | None = None,
    attention: str | None = None,
    max_new_tokens: int | None = None,
) -> dict[str, Any]:
    """Create a deep-copied configuration with explicit CLI overrides."""
    updated = deepcopy(dict(config))
    model_config = section(updated, "model")
    generation_config = section(updated, "generation")
    replacements = {
        "name_or_path": model,
        "revision": revision,
        "dtype": dtype,
        "device_map": device_map,
        "attn_implementation": attention,
    }
    for key, value in replacements.items():
        if value is not None:
            model_config[key] = value
    if max_new_tokens is not None:
        generation_config["max_new_tokens"] = max_new_tokens
    return updated


def config_digest(config: Mapping[str, Any]) -> str:
    """Return a stable SHA-256 digest for the effective configuration."""
    serialized = json.dumps(config, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def build_prompt(question: str, template: str) -> str:
    """Insert a non-empty question into the configured template."""
    cleaned = question.strip()
    if not cleaned:
        raise ConfigurationError("Question must not be empty.")
    if "{question}" not in template:
        raise ConfigurationError("Prompt template must contain `{question}`.")
    try:
        return template.format(question=cleaned)
    except (KeyError, ValueError) as exc:
        raise ConfigurationError(f"Invalid prompt template: {exc}") from exc


def build_messages(
    image_path: Path,
    prompt: str,
    system_prompt: str | None,
) -> list[dict[str, Any]]:
    """Build a Transformers multimodal chat with a local image path."""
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


def validate_image(path: Path) -> Path:
    """Resolve and decode-check an image before expensive model inference."""
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError as exc:
        raise RuntimeError("Pillow is required to validate image inputs.") from exc

    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Image file does not exist: {resolved}")
    try:
        with Image.open(resolved) as image:
            image.verify()
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Invalid or unsupported image: {resolved}") from exc
    return resolved


def generation_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and build keyword arguments for ``model.generate``."""
    generation = section(config, "generation")
    max_new_tokens = int(generation.get("max_new_tokens", 256))
    if max_new_tokens <= 0:
        raise ConfigurationError("`generation.max_new_tokens` must be positive.")

    do_sample = bool(generation.get("do_sample", False))
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "num_beams": int(generation.get("num_beams", 1)),
        "repetition_penalty": float(generation.get("repetition_penalty", 1.0)),
        "use_cache": bool(generation.get("use_cache", True)),
    }
    if kwargs["num_beams"] <= 0:
        raise ConfigurationError("`generation.num_beams` must be positive.")
    if kwargs["repetition_penalty"] <= 0:
        raise ConfigurationError("`generation.repetition_penalty` must be positive.")

    if do_sample:
        temperature = float(generation.get("temperature", 1.0))
        top_p = float(generation.get("top_p", 1.0))
        top_k = int(generation.get("top_k", 50))
        if temperature <= 0:
            raise ConfigurationError(
                "`generation.temperature` must be positive when sampling is enabled."
            )
        if not 0 < top_p <= 1:
            raise ConfigurationError(
                "`generation.top_p` must be in (0, 1] when sampling is enabled."
            )
        if top_k < 0:
            raise ConfigurationError(
                "`generation.top_k` must be non-negative when sampling is enabled."
            )
        kwargs.update(temperature=temperature, top_p=top_p, top_k=top_k)
    return kwargs


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def git_commit(project_root: Path = PROJECT_ROOT) -> str | None:
    """Read the current Git commit without failing outside a Git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def environment_snapshot() -> dict[str, Any]:
    """Collect reproducibility metadata without requiring CUDA."""
    snapshot: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            name: _package_version(name)
            for name in (
                "torch",
                "torchvision",
                "transformers",
                "accelerate",
                "Pillow",
                "PyYAML",
            )
        },
        "git_commit": git_commit(),
    }
    try:
        import torch
    except ImportError:
        snapshot["cuda"] = {"available": False, "reason": "torch is not installed"}
        return snapshot

    cuda: dict[str, Any] = {
        "available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device_count": torch.cuda.device_count(),
        "devices": [],
    }
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            cuda["devices"].append(
                {
                    "index": index,
                    "name": properties.name,
                    "total_memory_mib": round(properties.total_memory / 2**20, 2),
                    "compute_capability": f"{properties.major}.{properties.minor}",
                }
            )
    snapshot["cuda"] = cuda
    return snapshot


def _normalize_max_memory(value: Any) -> dict[int | str, str | int] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ConfigurationError("`model.max_memory` must be null or a mapping.")
    normalized: dict[int | str, str | int] = {}
    for key, limit in value.items():
        normalized[int(key) if str(key).isdigit() else str(key)] = limit
    return normalized


class QwenVLInferenceEngine:
    """Load one model instance and run sequential image-question inference."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = deepcopy(dict(config))
        self.torch: Any = None
        self.model: Any = None
        self.processor: Any = None
        self.input_device: Any = None
        self.resolved_model_revision: str | None = None

    def load(self) -> None:
        """Load the model and processor exactly once."""
        if self.model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForMultimodalLM, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch, Transformers, and Accelerate are required for inference."
            ) from exc

        model_config = section(self.config, "model")
        processor_config = section(self.config, "processor")
        runtime_config = section(self.config, "runtime")
        model_name = str(model_config.get("name_or_path", "")).strip()
        if not model_name:
            raise ConfigurationError("`model.name_or_path` must not be empty.")

        dtype_name = str(model_config.get("dtype", "auto"))
        dtypes = {
            "auto": "auto",
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        if dtype_name not in dtypes:
            raise ConfigurationError(
                "`model.dtype` must be auto, float16, bfloat16, or float32."
            )

        seed = int(runtime_config.get("seed", 42))
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if bool(runtime_config.get("deterministic", False)):
            torch.use_deterministic_algorithms(True, warn_only=True)

        common_kwargs: dict[str, Any] = {
            "revision": model_config.get("revision", "main"),
            "cache_dir": model_config.get("cache_dir"),
            "local_files_only": bool(model_config.get("local_files_only", False)),
            "trust_remote_code": bool(model_config.get("trust_remote_code", False)),
        }
        model_kwargs = {
            **common_kwargs,
            "dtype": dtypes[dtype_name],
            "device_map": model_config.get("device_map", "auto"),
            "low_cpu_mem_usage": True,
        }
        attention = model_config.get("attn_implementation")
        if attention:
            model_kwargs["attn_implementation"] = str(attention)
        max_memory = _normalize_max_memory(model_config.get("max_memory"))
        if max_memory:
            model_kwargs["max_memory"] = max_memory
        offload_folder = model_config.get("offload_folder")
        if offload_folder:
            offload_path = Path(str(offload_folder)).expanduser().resolve()
            offload_path.mkdir(parents=True, exist_ok=True)
            model_kwargs["offload_folder"] = str(offload_path)

        processor_kwargs = {
            **common_kwargs,
            "min_pixels": int(processor_config.get("min_pixels", 200704)),
            "max_pixels": int(processor_config.get("max_pixels", 802816)),
        }
        if processor_kwargs["min_pixels"] <= 0:
            raise ConfigurationError("`processor.min_pixels` must be positive.")
        if processor_kwargs["max_pixels"] < processor_kwargs["min_pixels"]:
            raise ConfigurationError(
                "`processor.max_pixels` must be at least `processor.min_pixels`."
            )

        self.model = AutoModelForMultimodalLM.from_pretrained(
            model_name,
            **model_kwargs,
        )
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            **processor_kwargs,
        )
        self.torch = torch
        self.input_device = self._find_input_device()
        self.resolved_model_revision = getattr(self.model.config, "_commit_hash", None)

    def _find_input_device(self) -> Any:
        for parameter in self.model.parameters():
            if parameter.device.type != "meta":
                return parameter.device
        raise RuntimeError("Could not determine a non-meta model input device.")

    def model_snapshot(self) -> dict[str, Any]:
        """Return the requested and resolved model placement information."""
        model_config = section(self.config, "model")
        snapshot: dict[str, Any] = {
            "name_or_path": model_config.get("name_or_path"),
            "requested_revision": model_config.get("revision", "main"),
            "resolved_revision": self.resolved_model_revision,
            "dtype": model_config.get("dtype", "auto"),
            "input_device": str(self.input_device) if self.input_device else None,
        }
        if self.model is not None:
            snapshot["device_map"] = getattr(self.model, "hf_device_map", None)
        return snapshot

    def _reset_cuda_metrics(self) -> None:
        if not self.torch.cuda.is_available():
            return
        for index in range(self.torch.cuda.device_count()):
            self.torch.cuda.synchronize(index)
            self.torch.cuda.reset_peak_memory_stats(index)

    def _cuda_metrics(self) -> list[dict[str, Any]]:
        if not self.torch.cuda.is_available():
            return []
        metrics = []
        for index in range(self.torch.cuda.device_count()):
            self.torch.cuda.synchronize(index)
            metrics.append(
                {
                    "index": index,
                    "peak_allocated_mib": round(
                        self.torch.cuda.max_memory_allocated(index) / 2**20,
                        2,
                    ),
                    "peak_reserved_mib": round(
                        self.torch.cuda.max_memory_reserved(index) / 2**20,
                        2,
                    ),
                }
            )
        return metrics

    def infer(self, sample: InferenceSample) -> dict[str, Any]:
        """Run one sample and return a JSON-serializable success record."""
        self.load()
        image_path = validate_image(sample.image_path)
        prompt_config = section(self.config, "prompt")
        prompt = build_prompt(sample.question, str(prompt_config.get("template", "")))
        system_prompt = prompt_config.get("system")
        messages = build_messages(
            image_path,
            prompt,
            str(system_prompt) if system_prompt is not None else None,
        )

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        input_tokens = int(inputs["input_ids"].shape[-1])
        inputs = inputs.to(self.input_device)

        self._reset_cuda_metrics()
        started = time.perf_counter()
        with self.torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                **generation_kwargs(self.config),
            )
        elapsed = time.perf_counter() - started

        generated_ids = output_ids[:, input_tokens:]
        output_tokens = int(generated_ids.shape[-1])
        decoded = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        if not decoded:
            raise RuntimeError("The model returned no decoded output.")

        return {
            "sample_id": sample.sample_id,
            "status": "ok",
            "image_path": str(image_path),
            "question": sample.question.strip(),
            "prompt": prompt,
            "response": decoded[0].strip(),
            "metadata": dict(sample.metadata),
            "metrics": {
                "latency_seconds": round(elapsed, 6),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "output_tokens_per_second": (
                    round(output_tokens / elapsed, 4) if elapsed > 0 else None
                ),
                "cuda_memory": self._cuda_metrics(),
            },
        }
