"""Temporary Ray hooks for a validation-only stage-seven sync probe.

These hooks observe the real verl tensor loader and generation requests. They
never replace weights or probabilities, and reject optimizer/checkpoint updates.
"""
from functools import lru_cache, wraps
import inspect
import json
import os
from pathlib import Path
import re
import time


def emit(event, **values):
    path = Path(os.environ["STAGE7_SYNC_PROBE_DIR"]) / f"events_{os.getpid()}.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(event=event, pid=os.getpid(), monotonic_ns=time.monotonic_ns(), **values), allow_nan=False) + "\n")


def canonical(name):
    match = re.search(r"(?:^|\.)layers\.(\d+)\.self_attn\.([qkvo]_proj)\.lora_([AB])(?:\.default)?\.weight$", name)
    if not match:
        raise ValueError(f"Unexpected language LoRA tensor: {name}")
    return ".".join(match.groups())


@lru_cache(maxsize=1)
def expected_tensors():
    from safetensors.torch import load_file
    raw = load_file(str(Path(os.environ["STAGE7_SYNC_PROBE_ADAPTER"]) / "adapter_model.safetensors"), device="cpu")
    result = {canonical(k): v for k, v in raw.items()}
    if len(result) != len(raw) or len(result) != 288:
        raise ValueError("Expected exactly 288 unique reference LoRA tensors")
    return result


def check_input(tensors):
    import torch
    expected = expected_tensors()
    actual = {canonical(k): v for k, v in tensors.items()}
    if len(actual) != len(tensors) or actual.keys() != expected.keys():
        raise ValueError("Live transfer tensor names differ from final adapter")
    dtypes = set()
    for key, tensor in actual.items():
        if hasattr(tensor, "to_local"):
            if tensor.numel() != tensor.to_local().numel():
                raise ValueError("Probe only supports a single-rank complete tensor")
            tensor = tensor.to_local()
        reference = expected[key]
        if tensor.dtype != reference.dtype or not torch.equal(tensor.detach().cpu(), reference):
            raise ValueError(f"Live transfer differs from checkpoint: {key}")
        dtypes.add(str(tensor.dtype))
    return dict(tensors=len(actual), dtypes=sorted(dtypes), exact_match=True)


def check_loaded(actual, expected):
    import torch
    if actual.rank != expected.rank or actual.loras.keys() != expected.loras.keys():
        raise ValueError("vLLM loaded module names or rank differ from disk reference")
    count, dtypes = 0, set()
    for name in actual.loras:
        a, b = actual.loras[name], expected.loras[name]
        if a.scaling != b.scaling:
            raise ValueError(f"vLLM LoRA scaling differs: {name}")
        for attribute in ("lora_a", "lora_b"):
            x, y = getattr(a, attribute), getattr(b, attribute)
            if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
                raise ValueError(f"Incomplete vLLM LoRA tensors: {name}")
            if x.dtype != y.dtype or x.shape != y.shape or not torch.equal(x.cpu(), y.cpu()):
                raise ValueError(f"vLLM tensor differs from disk reference: {name}.{attribute}")
            count += 1
            dtypes.add(str(x.dtype))
    if count != 288 or len(actual.loras) != 144:
        raise ValueError(f"Expected 144 complete language modules; got {len(actual.loras)}")
    return dict(modules=len(actual.loras), tensors=count, dtypes=sorted(dtypes), exact_match=True)


def reject_update(*args, **kwargs):
    emit("forbidden_update")
    raise RuntimeError("Validation-only probe forbids optimizer updates and checkpoint saves")


def setup_worker():
    from training.verl_runtime import setup_worker as setup_logging
    setup_logging()
    # Import first so verl's own TensorLoRARequest loader patch is installed.
    from verl.workers.rollout.vllm_rollout.vllm_rollout import vLLMAsyncRollout, VLLM_LORA_INT_ID
    from verl.utils.vllm.utils import TensorLoRARequest
    from vllm.lora.request import LoRARequest
    from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager
    from vllm.v1.engine.async_llm import AsyncLLM
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from verl.workers.actor.dp_actor import DataParallelPPOActor

    if getattr(LRUCacheWorkerLoRAManager._load_adapter, "_stage7_probe", False):
        return
    loader = LRUCacheWorkerLoRAManager._load_adapter

    @wraps(loader)
    def load_adapter(self, request):
        if not isinstance(request, TensorLoRARequest):
            return loader(self, request)
        try:
            input_check = check_input(request.lora_tensors)
            loaded = loader(self, request)
            # Use the original loader's disk path only for an independent CPU
            # reference object. It is never added to the live adapter manager.
            reference = loader(self, LoRARequest("disk_reference_only", 999999,
                                                os.environ["STAGE7_SYNC_PROBE_ADAPTER"]))
            loaded_check = check_loaded(loaded, reference)
            emit("tensor_load", adapter_id=request.lora_int_id,
                 input_check=input_check, loaded_check=loaded_check)
            return loaded
        except Exception as exc:
            emit("probe_error", stage="tensor_load", message=str(exc))
            raise

    load_adapter._stage7_probe = True
    LRUCacheWorkerLoRAManager._load_adapter = load_adapter
    updater = vLLMAsyncRollout.update_weights

    @wraps(updater)
    async def update_weights(self, weights, **kwargs):
        result = await updater(self, weights, **kwargs)
        if kwargs.get("peft_config") and kwargs.get("base_sync_done"):
            ids = sorted(self.inference_engine.worker.list_loras())
            if VLLM_LORA_INT_ID not in ids:
                raise RuntimeError("Expected LoRA is absent after live weight update")
            emit("update_complete", loaded_ids=ids, expected_id=VLLM_LORA_INT_ID)
        return result

    vLLMAsyncRollout.update_weights = update_weights
    generate = AsyncLLM.generate
    signature = inspect.signature(generate)

    @wraps(generate)
    async def audited_generate(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        request = bound.arguments.get("lora_request")
        loaded_ids = sorted(await self.list_loras())
        if request is None or request.lora_int_id != VLLM_LORA_INT_ID or VLLM_LORA_INT_ID not in loaded_ids:
            emit("probe_error", stage="generate", message="Missing or incorrect live LoRA request")
            raise RuntimeError("Generation is not using the verified live LoRA")
        emit("generation_request", request_id=bound.arguments.get("request_id"),
             adapter_id=request.lora_int_id, loaded_ids=loaded_ids)
        async for output in generate(self, *args, **kwargs):
            yield output

    AsyncLLM.generate = audited_generate
    DataParallelPPOActor.update_policy = reject_update
    RayPPOTrainer._save_checkpoint = reject_update
    emit("hook_ready", expected_id=VLLM_LORA_INT_ID)
