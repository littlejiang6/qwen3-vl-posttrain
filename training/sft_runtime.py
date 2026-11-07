"""Cloud SFT helpers, importable without torch/PEFT for CPU data checks."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import yaml

from evaluation.inference_engine import PROJECT_ROOT, config_digest, load_config, processor_pixel_bounds
from evaluation.record_baseline import sha256_file


def load_sft_config(path, revision=None, model=None):
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    config = load_config(PROJECT_ROOT / raw["inference_config"])
    config["model"].update(raw["model"])
    config["model"].pop("device_map", None)
    config["model"].pop("adapter", None)
    config.update(lora=raw["lora"], training=raw["training"])
    tracking = {"mode": "disabled", "project": "evigrpo-vl", "workspace": None, "experiment_name": None}
    tracking.update(raw.get("tracking", {}))
    if tracking["mode"] not in ("online", "offline", "local", "disabled"):
        raise ValueError("tracking.mode must be online, offline, local or disabled")
    if set(tracking) - {"mode", "project", "workspace", "experiment_name"}:
        raise ValueError("Unknown tracking setting; use swanlab login or SWANLAB_API_KEY for credentials")
    if not isinstance(tracking["project"], str) or not tracking["project"].strip():
        raise ValueError("tracking.project must be a nonempty string")
    for key in ("workspace", "experiment_name"):
        if tracking[key] is not None and (not isinstance(tracking[key], str) or not tracking[key].strip()):
            raise ValueError(f"tracking.{key} must be a nonempty string or null")
    config["tracking"] = tracking
    if revision:
        config["model"]["revision"] = revision
    if model:
        config["model"]["name_or_path"] = model
    if config["model"]["dtype"] not in ("bfloat16", "float32"):
        raise ValueError("Initial SFT supports bfloat16 or float32")
    t, lora = config["training"], config["lora"]
    for key in ("micro_batch_size", "effective_batch_size", "max_total_tokens", "target_max_tokens", "logging_steps", "eval_steps", "save_steps", "save_total_limit"):
        if type(t[key]) is not int or t[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if t["effective_batch_size"] % t["micro_batch_size"]:
        raise ValueError("effective_batch_size must be divisible by micro_batch_size")
    if t["overlength_policy"] not in ("error", "filter"):
        raise ValueError("overlength_policy must be error or filter")
    for key in ("learning_rate", "epochs", "max_grad_norm"):
        if not isinstance(t[key], (float, int)) or isinstance(t[key], bool) or not math.isfinite(t[key]) or t[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    for key in ("warmup_ratio", "weight_decay"):
        if not isinstance(t[key], (float, int)) or not math.isfinite(t[key]) or t[key] < 0:
            raise ValueError(f"Invalid {key}")
    if t["warmup_ratio"] > 1 or type(t["seed"]) is not int or type(t["max_steps"]) is not int or t["max_steps"] == 0 or t["max_steps"] < -1:
        raise ValueError("Invalid warmup, seed or max_steps")
    if type(t["gradient_checkpointing"]) is not bool:
        raise ValueError("gradient_checkpointing must be boolean")
    if not lora["target_modules"] or set(lora["target_modules"]) - {"q_proj", "k_proj", "v_proj", "o_proj"}:
        raise ValueError("Only language-model attention projections are supported in stage 5")
    if any(type(lora[key]) is not int or lora[key] < 1 for key in ("r", "alpha")) or not 0 <= lora["dropout"] < 1:
        raise ValueError("Invalid LoRA rank, alpha or dropout")
    processor_pixel_bounds(config)
    return config


def require_revision(config):
    if not re.fullmatch(r"[0-9a-f]{40}", config["model"]["revision"]):
        #这句是在检查：模型的 revision 是否为一个完整的、40 位小写十六进制字符串
        raise ValueError("Processor/training requires --revision with a tested full lowercase 40-character model commit")


def load_processor(config):
    from transformers import AutoProcessor
    from evaluation.inference_engine import configure_image_processor
    require_revision(config)
    m = config["model"]
    processor = AutoProcessor.from_pretrained(m["name_or_path"], revision=m["revision"],
        cache_dir=m.get("cache_dir"), local_files_only=m.get("local_files_only", False), trust_remote_code=False)
    configure_image_processor(processor, processor_pixel_bounds(config))    #先读取并校验图片像素面积上下限，再把它们设置到已加载的 processor 上。
    processor.tokenizer.padding_side = "right"
    if processor.tokenizer.pad_token_id is None:
        raise ValueError("Processor tokenizer must define pad_token_id")
    return processor


def lora_targets(model, requested):
    """Resolve full module paths so visually named projections cannot match."""
    import torch

    #可以匹配类似：model.language_model.layers.0.self_attn.q_proj
    # model.language_model.layers.15.self_attn.v_proj的字符串
    pattern = re.compile(r"^model\.language_model\.layers\.\d+\.self_attn\.(" + "|".join(requested) + r")$")
    #用lora微调的目标模块/线性层
    targets = [name for name, module in model.named_modules() if pattern.fullmatch(name) and isinstance(module, torch.nn.Linear)]
    layers = len(model.model.language_model.layers)     #Decoder Block 的数量
    if len(targets) != layers * len(set(requested)):
        raise ValueError("Language-model LoRA target paths changed; inspect named_modules for the pinned Transformers version")
    return targets


def parameter_scope(model):
    rows, totals = [], {"language_lora": 0, "vision_encoder": 0, "main_merger": 0, "deepstack_mergers": 0, "other_frozen": 0}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if ".language_model.layers." not in name or not any(token in name for token in (".lora_A.", ".lora_B.")):
                raise ValueError(f"Unexpected trainable parameter: {name}")
            group = "language_lora"
            rows.append({"name": name, "shape": list(parameter.shape), "numel": parameter.numel(), "group": group})
        elif ".visual.deepstack_merger_list." in name:
            group = "deepstack_mergers"
        elif ".visual.merger." in name:
            group = "main_merger"
        elif ".visual." in name:
            group = "vision_encoder"
        else:
            group = "other_frozen"
        totals[group] += parameter.numel()
    if not rows or not all(totals[group] for group in ("vision_encoder", "main_merger", "deepstack_mergers")):
        raise ValueError("Expected Qwen3-VL trainable/frozen groups were not found")
    return {"trainable_parameters": rows, "numel_by_group": totals, "total_numel": sum(totals.values())}


        #把模型所有可训练参数的名称和权重数值，计算成一个 SHA-256“指纹”，用于判断训练前后参数是否发生了变化。
def trainable_digest(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().float().numpy().tobytes())
    return digest.hexdigest()


def gradient_audit(model):
    rows, norms = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad and p.grad is not None:
            raise ValueError(f"Frozen parameter has a gradient: {name}")
        if p.requires_grad:
            norm = float(p.grad.detach().float().norm()) if p.grad is not None else None
            if norm is None or not math.isfinite(norm):
                raise ValueError(f"Missing/nonfinite LoRA gradient: {name}")
            rows.append({"name": name, "norm": norm})
            norms.append(norm)
    # LoRA A can have zero gradients on the first batch while B starts at zero.
    if not norms or not any(norm > 0 for norm in norms):
        raise ValueError("All LoRA gradients are zero")
    return {"frozen_parameters_have_no_grad": True, "nonzero_lora_gradients": sum(n > 0 for n in norms), "parameters": rows}
    #所有冻结参数都通过了检查，因此返回 True
    #nonzero_lora_gradients	梯度范数大于零的参数张量数量，不是非零标量元素的数量
    #parameters	所有可训练参数的名称及梯度范数，包括范数为零的参数

#这个方法用于验证已经保存到磁盘的 LoRA 适配器，重新加载后是否与内存中的训练结果一致
#为了确认最终保存的 LoRA 文件，能够正确还原训练结果
def check_adapter_reload(model, adapter_dir, probe, *, accelerator=None):
    """Compare adapter weights and logits using the same inference precision."""
    import torch
    from accelerate.utils import extract_model_from_parallel
    from peft import PeftModel, get_peft_model_state_dict

    # Trainer/Accelerate leaves a BF16 autocast wrapper on the original model.
    # A freshly loaded PeftModel has no wrapper; remove it before comparing.
    if accelerator is None:

        #如果调用方没有提供 Accelerator 对象，就直接使用 Accelerate 的工具函数来移除模型包装
        #包装主要是两类，第一类是并行训练的外壳，第二类是 Accelerate 添加到 forward 上的混合精度包装
        model = extract_model_from_parallel(model, keep_fp32_wrapper=False)
    else:
        #调用accelerator的方法移除包装，作用一样
        model = accelerator.unwrap_model(model, keep_fp32_wrapper=False)
    #目的是为了让保存前和重新加载后的模型，在相同的计算条件下比较输出

    model.eval()
    inputs = {key: value for key, value in probe.items() if key != "labels"}

    def adapter_digest(current):
        # Stage 5 freezes embeddings and tunes only language attention LoRA.
        state = get_peft_model_state_dict(current, save_embedding_layers=False)
        if not state:
            raise ValueError("No adapter weights available for reload verification")
        digest = hashlib.sha256()
        for name, value in sorted(state.items()):
            digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
            digest.update(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
        return digest.hexdigest()

    def logits(current):
        with torch.no_grad(), torch.autocast(device_type=inputs["input_ids"].device.type, enabled=False):
            return current(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()

    before = adapter_digest(model)
    expected = logits(model)
    # Unload without merging to avoid allocating a second base model.
    base = model.unload()
    if hasattr(base, "peft_config"):
        del base.peft_config
    reloaded = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False).eval()
    after = adapter_digest(reloaded)
    actual = logits(reloaded)
    finite = bool(torch.isfinite(expected).all() and torch.isfinite(actual).all())
    logits_match = finite and torch.allclose(expected, actual, rtol=1e-3, atol=1e-3)
    weights_match = before == after
    return reloaded, {"passed": bool(logits_match and weights_match), "logits_match": bool(logits_match),
        "adapter_weights_match": weights_match, "adapter_state_sha256_before": before,
        "adapter_state_sha256_after": after,
        "max_abs_logit_error": float((expected - actual).abs().max()) if finite else None,
        "finite_logits": finite, "rtol": 1e-3, "atol": 1e-3, "autocast_enabled": False}
#返回重新加载后的模型和检查报告

def source_hashes():
    paths = list((PROJECT_ROOT / "training").glob("sft*.py")) + [PROJECT_ROOT / "training/train_sft.py", PROJECT_ROOT / "evaluation/inference_engine.py"]
    return {path.relative_to(PROJECT_ROOT).as_posix(): sha256_file(path) for path in paths}


def run_binding(config, data_root, processor):
    template = json.dumps(processor.chat_template, ensure_ascii=False, sort_keys=True)
    return {"config_digest": config_digest(config), "sft_data_sha256": sha256_file(Path(data_root) / "sft_data.json"),
            "source_hashes": source_hashes(), "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest()}
