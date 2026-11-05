"""Reusable Qwen3-VL inference engine for local or cloud GPU execution."""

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
DEFAULT_MIN_PIXELS = 256 * 32 * 32
DEFAULT_MAX_PIXELS = 1024 * 32 * 32


class ConfigurationError(ValueError):
    """Raised when inference configuration or input data is invalid."""


@dataclass(frozen=True)
class InferenceSample:
    """One image-question pair."""

    sample_id: str
    image_path: Path | None
    question: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


#读取并解析 YAML 配置文件，检查整体及各配置部分的格式是否正确，然后返回配置字典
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
        config = yaml.safe_load(handle)     #就是以安全的方式把yaml文件内容加载为python对象
    if not isinstance(config, dict):
        raise ConfigurationError("The configuration root must be a mapping.")

    for name in ("model", "processor", "generation", "prompt", "runtime"):
        section(config, name)
    processor_pixel_bounds(config)
    return config


#确保拿到的是字典
def section(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    """Return one required mapping section."""
    value = config.get(name)
    if not isinstance(value, dict):
        raise ConfigurationError(f"Missing or invalid `{name}` section.")
    return value


def processor_pixel_bounds(config: Mapping[str, Any]) -> dict[str, int]:
    """Validate pixel area limits before loading weights, including in dry runs."""
    processor = section(config, "processor")
    bounds = {
        "min_pixels": processor.get("min_pixels", DEFAULT_MIN_PIXELS),
        "max_pixels": processor.get("max_pixels", DEFAULT_MAX_PIXELS),
    }
    for key, value in bounds.items():
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ConfigurationError(f"`processor.{key}` must be a positive integer.")
    if bounds["max_pixels"] < bounds["min_pixels"]:
        raise ConfigurationError(
            "`processor.max_pixels` must be at least `processor.min_pixels`."
        )
    return bounds


def configure_image_processor(processor: Any, bounds: Mapping[str, int]) -> None:
    """Set the effective area limits on the image processor, not the tokenizer."""
    image_processor = processor.image_processor
    image_processor.size = {
        "shortest_edge": bounds["min_pixels"],
        "longest_edge": bounds["max_pixels"],
    }


def visual_input_metrics(
    inputs: Mapping[str, Any], processor: Any, *, expect_image: bool
) -> dict[str, Any]:
    """Verify single-image patch/token alignment and report actual resize results."""
    grid_tensor = inputs.get("image_grid_thw")
    pixels = inputs.get("pixel_values")
    token_ids = inputs["input_ids"].tolist()[0]
    image_token_id = processor.image_token_id   #读取 processor 中“图像特殊 token”的整数编号
    #这个input_ids里面包括图片占位token，这些图像占位 ID 的数值相同，作用是预留位置
    #比如图片经过空间合并后有 256 个视觉 token，输入序列中就会有对应数量的图像占位 token，项目会检查它们与图片网格计算出的数量是否一致

    token_count = token_ids.count(image_token_id)#有多少个视觉token
    if not expect_image:
        if grid_tensor is not None or pixels is not None or token_count:
            raise ConfigurationError("Text-only inputs unexpectedly contain image data.")
        return {"visual_tokens": 0, "image_grid_thw": [], "processed_image_sizes": []}
    if grid_tensor is None or pixels is None:
        raise ConfigurationError("Image inputs are missing pixel_values or image_grid_thw.")
    grid = grid_tensor.tolist()
    if len(grid) != 1 or len(grid[0]) != 3 or any(value <= 0 for value in grid[0]):
        raise ConfigurationError("Expected one valid image_grid_thw for a single image.")
    temporal, height, width = grid[0]
    image_processor = processor.image_processor
    patch_size = int(image_processor.patch_size)        #每个 patch 的边长
    merge_size = int(image_processor.merge_size)    #当前模型的 merge_size=2，会把每个 2×2 的 patch 特征合并为一个送入语言模型的视觉 token
    if patch_size <= 0 or merge_size <= 0 or height % merge_size or width % merge_size:
        raise ConfigurationError("Image grid is incompatible with the spatial merge size.")
    patches = temporal * height * width
    visual_tokens = patches // merge_size**2
    if int(pixels.shape[0]) != patches or token_count != visual_tokens:
        raise ConfigurationError("Image patches, grid and placeholder tokens do not match.")
    return {
        "visual_tokens": visual_tokens,     #真实生成的视觉token的个数
        "image_grid_thw": grid,

        #将 patch 数换算后得到的像素高度、宽度
        "processed_image_sizes": [{"height": height * patch_size, "width": width * patch_size}],
    }


#在不修改原始配置的前提下，用明确传入的命令行参数覆盖配置中的对应项，并返回更新后的新配置。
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
    updated = deepcopy(dict(config))    #深拷贝updated内层字典改变不影响config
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

        #上面修改的model_config和generation_config 都是同样在修改updated相应的部分
        #a字典包含b、c字典，直接把b、c赋值给其他变量，再从其他变量修改时还是会改变b、c

    return updated

#将配置序列化后计算 SHA-256 哈希，生成一个用于识别配置内容是否变化的唯一指纹
def config_digest(config: Mapping[str, Any]) -> str:
    """Return a stable SHA-256 digest for the effective configuration."""
    #把congig转成json字符串，sort_keys=True表示按键名排序，避免相同配置因字典顺序不同而得到不同结果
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
    image_path: Path | None,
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
            "content": ([{"type": "image", "path": str(image_path)}] if image_path is not None else [])
            + [{"type": "text", "text": prompt}],
        }
    )
    return messages


#在进行耗时的模型推理之前，检查图片路径是否有效、文件是否存在，以及文件是否能被 Pillow 识别为正常图片，最后返回规范的绝对路径
def validate_image(path: Path) -> Path:
    """Resolve and decode-check an image before expensive model inference."""
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError as exc:
        raise RuntimeError("Pillow is required to validate image inputs.") from exc

    resolved = path.expanduser().resolve()
    if not resolved.is_file():  #文件是否存在，目录也不行
        raise FileNotFoundError(f"Image file does not exist: {resolved}")
    try:
        with Image.open(resolved) as image:
            image.verify()      #做完整性检查，检查是不是图片，PIL是不是支持这个格式
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Invalid or unsupported image: {resolved}") from exc
    return resolved


def generation_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and build keyword arguments for ``model.generate``."""
    generation = section(config, "generation")
    #generation也是一个字典，保存控制模型如何生成回答的参数

    max_new_tokens = int(generation.get("max_new_tokens", 256))
    if max_new_tokens <= 0:
        raise ConfigurationError("`generation.max_new_tokens` must be positive.")

    do_sample = bool(generation.get("do_sample", False))        #是否采用随机采样
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "num_beams": int(generation.get("num_beams", 1)),   #束搜索宽度，1表示不采用束搜索
        "repetition_penalty": float(generation.get("repetition_penalty", 1.0)),
        #重复惩罚系数，1表示不惩罚，大于1会降低模型反复生成相同内容的概率

        "use_cache": bool(generation.get("use_cache", True)),
    }

    if kwargs["num_beams"] <= 0:
        raise ConfigurationError("`generation.num_beams` must be positive.")
    if kwargs["repetition_penalty"] <= 0:
        raise ConfigurationError("`generation.repetition_penalty` must be positive.")



    #温度用来调整概率分布的陡峭程度，adjusted_logits = logits / temperature
    # 大于1时低概率token更容易被选中，结果更随机
    #小于1时放大高概率token优势，结果更保守
    if do_sample:
        temperature = float(generation.get("temperature", 1.0))

        #选出概率和为top_p的几个最高概率的token为候选
        top_p = float(generation.get("top_p", 1.0))

        #top_k就是只让概率最高的k个token参与采样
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


def completion_stop_metrics(output_tokens: int, last_token: int | None, eos_ids: Any, max_new_tokens: int) -> dict[str, Any]:
    """Reaching the budget with a final EOS is a natural stop, not truncation."""
    eos_ids = eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids]
    eos = last_token is not None and last_token in eos_ids
    truncated = output_tokens >= max_new_tokens and not eos
    return {"truncated": truncated, "finish_reason": "length" if truncated else ("eos" if eos else "other")}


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

    #.isdigit()用来判断字符串中是否全是数字
    for key, limit in value.items():
        normalized[int(key) if str(key).isdigit() else str(key)] = limit
    return normalized


class QwenVLInferenceEngine:
    """Load one model instance and run sequential image-question inference."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = deepcopy(dict(config))        #这里不使用深拷贝的话，字典内层的字典仍然和传进来的那个共享
        self.torch: Any = None
        self.model: Any = None
        self.processor: Any = None
        self.input_device: Any = None
        self.resolved_model_revision: str | None = None

    def load(self) -> None:
        """Load the model and processor exactly once."""
        if self.model is not None and self.processor is not None and self.input_device is not None:
            return
        try:
            import torch
            from transformers import AutoModelForMultimodalLM, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch, Transformers, and Accelerate are required for inference."
            ) from exc

        model_config = section(self.config, "model")
        pixel_bounds = processor_pixel_bounds(self.config)
        from evaluation.adapters import verify_adapter
        adapter = verify_adapter(self.config)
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
            torch.cuda.manual_seed_all(seed)        #用于给所有 CUDA GPU 的随机数生成器设置相同的随机种子

        #这段代码用于开启 PyTorch 的“确定性计算模式”，尽量让相同输入和配置下的多次运行得到相同结果
        #warn_only代表如果某个操作没有确定性实现，只发出警告，不中断程序
        #torch.manual_seed(seed)控制的是随机数序列，但某些 GPU 算法由于并行计算方式，即使随机种子相同，结果仍可能有细微差异
        if bool(runtime_config.get("deterministic", False)):
            torch.use_deterministic_algorithms(True, warn_only=True)

        #保存模型和处理器加载时都会使用的公共参数
        common_kwargs: dict[str, Any] = {
            "revision": model_config.get("revision", "main"),   #指定从模型仓库加载哪个版本
            "cache_dir": model_config.get("cache_dir"),     #指定模型文件下载后的本地缓存目录
            "local_files_only": bool(model_config.get("local_files_only", False)),    #控制是否只允许使用本地已有文件
            "trust_remote_code": bool(model_config.get("trust_remote_code", False)),
            #控制是否允许执行模型仓库提供的自定义 Python 代码
        }

        model_kwargs = {
            **common_kwargs,
            "dtype": dtypes[dtype_name],
            "device_map": model_config.get("device_map", "auto"),
            "low_cpu_mem_usage": True,      #尽量降低加载模型过程中占用的 CPU 内存峰值
        }

        attention = model_config.get("attn_implementation")     #注意力机制的具体实现方式

        if attention:
            model_kwargs["attn_implementation"] = str(attention)
        #用来限制模型加载和自动分配时，每个设备最多可以使用多少内存
        max_memory = _normalize_max_memory(model_config.get("max_memory"))
        if max_memory:
            model_kwargs["max_memory"] = max_memory

        #用于读取“模型权重卸载目录”
        offload_folder = model_config.get("offload_folder")
        if offload_folder:
            offload_path = Path(str(offload_folder)).expanduser().resolve()
            offload_path.mkdir(parents=True, exist_ok=True)
            model_kwargs["offload_folder"] = str(offload_path)

        self.model = AutoModelForMultimodalLM.from_pretrained(
            model_name,
            **model_kwargs,
        )
        self.model.eval()
        self.resolved_model_revision = getattr(self.model.config, "_commit_hash", None)

        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter["path"], is_trainable=False)
            self.model.eval()

        #processor是模型的“输入预处理器和输出解码器”，负责把人类使用的图片、文本和对话消息，转换成模型能够处理的张量
        #自动加载与模型配套的处理器，通常整合了tokenizer，图片预处理器，chat-template
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            **{
                **common_kwargs,
                "revision": self.resolved_model_revision or common_kwargs["revision"],
            },
        )
        configure_image_processor(self.processor, pixel_bounds)
        if adapter:
            provenance = json.loads((Path(adapter["path"]) / "model_provenance.json").read_text(encoding="utf-8"))
            template = json.dumps(self.processor.chat_template, ensure_ascii=False, sort_keys=True)
            if hashlib.sha256(template.encode("utf-8")).hexdigest() != provenance["training_binding"]["chat_template_sha256"]:
                raise ConfigurationError("Inference chat template differs from the SFT training template")


        self.torch = torch
        self.input_device = self._find_input_device()

        #_commit_hash为配置对象上的内部属性，一般表示从 Hugging Face Hub 下载模型时实际解析到的 Git commit hash。
        #resolved_model_revision就是最终解析出的模型版本标识
        self.resolved_model_revision = getattr(self.model.config, "_commit_hash", None)

    #找到模型参数所在的一个真实设备，并把它作为模型输入数据应放置的设备。
    def _find_input_device(self) -> Any:
        for parameter in self.model.parameters():
            #跳过位于 meta 设备上的参数。meta 参数通常只是保存形状和数据类型等元信息，并没有实际分配内存，因此不能用来执行真实计算。
            if parameter.device.type != "meta":
                return parameter.device
        raise RuntimeError("Could not determine a non-meta model input device.")


    #该方法将模型的名称、请求与实际版本、数据类型及设备分布等信息整理成字典，作为当前模型加载与部署状态的快照返回。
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
        if model_config.get("adapter"):
            snapshot["adapter"] = model_config["adapter"]
        if self.model is not None:
            snapshot["device_map"] = getattr(self.model, "hf_device_map", None)
            snapshot["architecture"] = type(self.model).__name__
            generation = getattr(self.model, "generation_config", None)
            if generation is not None:
                snapshot["generation_defaults"] = {
                    key: getattr(generation, key, None) for key in
                    ("eos_token_id", "pad_token_id", "bos_token_id", "forced_eos_token_id")
                }
        if self.processor is not None:
            image_processor = self.processor.image_processor
            template = json.dumps(self.processor.chat_template, ensure_ascii=False, sort_keys=True)
            snapshot["processor"] = {
                "class": type(self.processor).__name__,
                "revision": self.resolved_model_revision or model_config.get("revision", "main"),
                "tokenizer_class": type(self.processor.tokenizer).__name__,
                "image_processor_class": type(image_processor).__name__,
                "size": dict(image_processor.size),
                "patch_size": image_processor.patch_size,
                "merge_size": image_processor.merge_size,
                "chat_template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
            }
        return snapshot

    #这个方法用于在模型推理前，清零所有 GPU 的显存峰值统计数据，方便准确统计本次推理的峰值显存
    def _reset_cuda_metrics(self) -> None:
        if not self.torch.cuda.is_available():
            return
        for index in range(self.torch.cuda.device_count()):
            self.torch.cuda.synchronize(index)          #让 CPU 停下来，等待编号为 index 的 GPU 把之前安排给它的任务全部做完
            self.torch.cuda.reset_peak_memory_stats(index)      #重置该 GPU 的显存峰值计数器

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
                        #返回编号为 index 的 GPU 上，PyTorch 张量实际占用显存的历史峰值，单位是字节，除是为了把单位换算成MiB
                        self.torch.cuda.max_memory_allocated(index) / 2**20,
                        2,
                    ),

                    #PyTorch 为了提高效率，张量不再使用某块显存后，通常不会立刻把它归还给 GPU，而是保留在缓存池中，方便后续重复利用
                    #reserved memory = 实际使用的显存 + PyTorch 缓存的显存
                    "peak_reserved_mib": round(
                        ##返回 PyTorch 显存分配器向 GPU 申请并保留的显存峰值
                        self.torch.cuda.max_memory_reserved(index) / 2**20,
                        2,
                    ),
                }
            )
        return metrics

    def infer(self, sample: InferenceSample) -> dict[str, Any]:
        """Run one sample and return a JSON-serializable success record."""
        self.load()     #防御性设计
        input_mode = section(self.config, "runtime").get("input_mode", "image")
        if input_mode not in ("image", "text_only"):
            raise ConfigurationError("runtime.input_mode must be image or text_only")
        if input_mode == "image" and sample.image_path is None:
            raise ConfigurationError("Image mode requires an image")
        image_path = validate_image(sample.image_path) if input_mode == "image" else None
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
            add_generation_prompt=True,         #在对话末尾添加“现在轮到 assistant 回答”的提示标记
            tokenize=True,          #不只生成格式化后的文本，还会把文本转换为 token ID
            return_dict=True,         #将处理结果以类似字典的结构返回，而不是只返回 input_ids
            return_tensors="pt",        #将结果转换为 PyTorch 张量
        )

        # input_tokens 就是当前这个样本送进模型的输入序列总长度，包括系统提示词、问题、聊天格式标记以及图片对应的视觉 token
        input_tokens = int(inputs["input_ids"].shape[-1])
        image_metrics = visual_input_metrics(
            inputs, self.processor, expect_image=input_mode == "image"
        )
        inputs = inputs.to(self.input_device)

        self._reset_cuda_metrics()

        started = time.perf_counter()       #这行代码用于记录当前的高精度时间点，通常作为计时的起点
        #time.perf_counter() 返回的数字本身通常没有实际日期含义，主要用来计算两个时间点之间的差值。它使用高精度、单调递增的计时器，
        # 不会受到系统时钟调整的影响，因此适合测量程序耗时

        #PyTorch 进入纯推理模式，不记录梯度，也不构建用于反向传播的计算图
        with self.torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                **generation_kwargs(self.config),
            )
        if self.torch.cuda.is_available():
            for index in range(self.torch.cuda.device_count()):
                self.torch.cuda.synchronize(index)
        elapsed = time.perf_counter() - started


        generated_ids = output_ids[:, input_tokens:]
        output_tokens = int(generated_ids.shape[-1])
        eos_ids = getattr(self.model.generation_config, "eos_token_id", None)
        last_token = int(generated_ids[0, -1].item()) if output_tokens else None
        stop_metrics = completion_stop_metrics(output_tokens, last_token, eos_ids, generation_kwargs(self.config)["max_new_tokens"])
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
            "image_path": str(image_path) if image_path is not None else None,
            "input_mode": input_mode,
            "question": sample.question.strip(),
            "prompt": prompt,
            "response": decoded[0].strip(),
            "metadata": dict(sample.metadata),
            "metrics": {
                "latency_seconds": round(elapsed, 6),       #四舍五入，最多保留小数点后 6 位
                "input_tokens": input_tokens,
                **image_metrics,
                "output_tokens": output_tokens,
                **stop_metrics,
                "output_tokens_per_second": (
                    round(output_tokens / elapsed, 4) if elapsed > 0 else None
                ),
                "cuda_memory": self._cuda_metrics(),
            },
        }
