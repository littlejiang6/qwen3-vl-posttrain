"""Single-rank online checks: updated actor -> transfer -> vLLM -> request.

Unlike the validation-only probe this permits training. Only LoRA digests are
persisted, not full model snapshots. A mismatch aborts generation.
"""
from functools import wraps
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import time

from training.pilot_state import atomic_json


def canonical(name):
    match = re.search(r"(?:^|\.)layers\.(\d+)\.self_attn\.([qkvo]_proj)\.lora_([AB])(?:\.default)?\.weight$", name)
    if not match:
        raise ValueError(f"Unexpected LoRA name: {name}")
    return ".".join(match.groups())


def tensor_digest(tensor):
    import torch
    if hasattr(tensor, "to_local"):
        if tensor.numel() != tensor.to_local().numel():
            raise ValueError("Online pilot audit requires single-rank full tensors")
        tensor = tensor.to_local()
    value = tensor.detach().cpu().contiguous()
    return dict(shape=list(value.shape), dtype=str(value.dtype),
                sha256=hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest())


def fingerprint(named):
    result = {}
    for name, value in named:
        if ".lora_" not in name:
            continue
        key = canonical(name)
        if key in result:
            raise ValueError("Duplicate canonical LoRA name")
        result[key] = tensor_digest(value)
    if len(result) != 288:
        raise ValueError(f"Expected 288 actor LoRA tensors, found {len(result)}")
    return result


def root():
    return Path(os.environ["STAGE7_PILOT_RUN"]) / "sync_events"


def emit(event, **values):
    root().mkdir(parents=True, exist_ok=True)
    with (root() / f"events_{os.getpid()}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(event=event, monotonic_ns=time.monotonic_ns(), pid=os.getpid(), **values)) + "\n")
        f.flush()


def audit_events(events, required_generation):
    """Validate every observed request, including the latest actor generation."""
    actor_generations = set()
    transfer = loaded = updated = None
    requests, seen = {}, set()
    for item in sorted(events, key=lambda x: x["monotonic_ns"]):
        kind = item["event"]
        generation = item.get("generation")
        if kind == "sync_error":
            raise ValueError("Online sync reported an error")
        if kind == "actor_update":
            actor_generations.add(generation)
        elif kind == "transfer":
            if generation > 0 and generation not in actor_generations:
                raise ValueError("Transfer has no preceding actor update")
            transfer, loaded, updated = generation, None, None
        elif kind == "tensor_load":
            if transfer != generation or not item["exact_match"] or item["tensors"] != 288:
                raise ValueError("Load has no matching exact transfer")
            loaded = generation
        elif kind == "update_complete":
            if loaded != generation:
                raise ValueError("Update completed before audited load")
            updated = generation
        elif kind == "generation_request":
            if updated != generation or item["adapter_id"] != 123 or item["request_id"] in seen:
                raise ValueError("Request precedes load/update or repeats an identity")
            seen.add(item["request_id"])
            requests[generation] = requests.get(generation, 0) + 1
    if requests.get(required_generation, 0) < 24:
        raise ValueError("Latest generation lacks a complete 24-request validation")
    return dict(passed=True, required_generation=required_generation,
                requests_by_generation=requests, actor_updates=len(actor_generations))


def setup_worker():
    from training.verl_runtime import setup_worker as setup_logging
    setup_logging()
    # Import verl before capturing vLLM's patched tensor adapter loader.
    from verl.workers.rollout.vllm_rollout.vllm_rollout import vLLMAsyncRollout, VLLM_LORA_INT_ID
    from verl.utils.vllm.utils import TensorLoRARequest
    from verl.workers.actor.dp_actor import DataParallelPPOActor
    from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager
    from vllm.v1.engine.async_llm import AsyncLLM
    import torch

    if getattr(vLLMAsyncRollout.update_weights, "_pilot_audit", False):
        return
    update_policy = DataParallelPPOActor.update_policy

    @wraps(update_policy)
    def audited_policy(self, *args, **kwargs):
        before = fingerprint(self.actor_module.named_parameters())
        result = update_policy(self, *args, **kwargs)
        after = fingerprint(self.actor_module.named_parameters())
        path = root() / "actor.json"
        previous = json.loads(path.read_text()) if path.exists() else {"generation": 0}
        state = dict(generation=previous["generation"] + 1, tensors=after,
                     changed_tensors=sum(before[k] != after[k] for k in before))
        atomic_json(path, state)
        emit("actor_update", generation=state["generation"], changed_tensors=state["changed_tensors"])
        return result

    DataParallelPPOActor.update_policy = audited_policy
    updater = vLLMAsyncRollout.update_weights

    @wraps(updater)
    async def audited_transfer(self, weights, **kwargs):
        if not (kwargs.get("peft_config") and kwargs.get("base_sync_done")):
            return await updater(self, weights, **kwargs)
        weights = dict(weights)
        hashes = fingerprint(weights.items())
        path = root() / "actor.json"
        actor = json.loads(path.read_text()) if path.exists() else dict(generation=0, tensors=hashes)
        if actor["tensors"] != hashes:
            emit("sync_error", stage="actor_to_transfer")
            raise ValueError("LoRA transfer differs from the updated actor")
        atomic_json(root() / "transfer.json", dict(generation=actor["generation"], tensors=hashes))
        emit("transfer", generation=actor["generation"], tensors=len(hashes))
        result = await updater(self, iter(weights.items()), **kwargs)
        emit("update_complete", generation=actor["generation"], adapter_id=VLLM_LORA_INT_ID)
        return result

    audited_transfer._pilot_audit = True
    vLLMAsyncRollout.update_weights = audited_transfer
    loader = LRUCacheWorkerLoRAManager._load_adapter

    @wraps(loader)
    def audited_load(self, request):
        if not isinstance(request, TensorLoRARequest):
            return loader(self, request)
        state = json.loads((root() / "transfer.json").read_text())
        if fingerprint(request.lora_tensors.items()) != state["tensors"]:
            raise ValueError("Received LoRA differs from audited transfer")
        loaded = loader(self, request)
        tensors = {canonical(k): v for k, v in request.lora_tensors.items()}
        cfg = request.peft_config
        if cfg.get("use_rslora") or cfg.get("use_dora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
            raise ValueError("Pilot only supports uniform ordinary LoRA")
        if loaded.rank != cfg["r"] or len(loaded.loras) != 144:
            raise ValueError("Loaded LoRA rank/modules differ")
        seen = set()
        for name, layer in loaded.loras.items():
            if layer.scaling != cfg["lora_alpha"] / cfg["r"]:
                raise ValueError("Loaded LoRA scaling differs")
            for letter, attr in (("A", "lora_a"), ("B", "lora_b")):
                key = canonical(name + f".lora_{letter}.weight")
                actual = getattr(layer, attr)
                expected = tensors[key].detach().to(device="cpu", dtype=actual.dtype)
                if actual.dtype != torch.bfloat16 or not torch.equal(actual.detach().cpu(), expected):
                    raise ValueError(f"Loaded LoRA tensor differs: {key}")
                seen.add(key)
        if seen != tensors.keys():
            raise ValueError("Incomplete loaded LoRA coverage")
        emit("tensor_load", generation=state["generation"], adapter_id=request.lora_int_id,
             modules=144, tensors=288, exact_match=True)
        return loaded

    LRUCacheWorkerLoRAManager._load_adapter = audited_load
    generate = AsyncLLM.generate
    signature = inspect.signature(generate)

    @wraps(generate)
    async def audited_generate(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        request = bound.arguments.get("lora_request")
        loaded_ids = sorted(await self.list_loras())
        if request is None or request.lora_int_id != VLLM_LORA_INT_ID or VLLM_LORA_INT_ID not in loaded_ids:
            raise ValueError("Generation request does not use the audited LoRA")
        state = json.loads((root() / "transfer.json").read_text())
        emit("generation_request", generation=state["generation"], request_id=bound.arguments.get("request_id"),
             adapter_id=request.lora_int_id)
        async for output in generate(self, *args, **kwargs):
            yield output

    AsyncLLM.generate = audited_generate
