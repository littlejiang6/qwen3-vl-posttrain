"""Export and reload the merged round-two B1 in the Linux RL environment."""
import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.adapters import adapter_identity
from evaluation.inference_engine import build_messages, build_prompt, configure_image_processor, load_config
from evaluation.record_baseline import sha256_file
from training.sft_runtime import lora_targets
from training.stage7 import (ADAPTER, BASE, B1_PROTOCOL, DATASET, FP32_MERGE_ATOL, REVISION,
                             ROOT, ROUND2_SHA, merge_for_export, new_directory, save_json, token_digest)


#`export_stage7_b1.py` 把**第五阶段第二轮 SFT 训练出的 LoRA 适配器合并到基础模型里**，导出一份可以独立加载的完整模型，叫 **B1**，供第七阶段强化学习作为起点。

#它还会保存配套的处理器，重新加载导出的模型，用四类任务样本检查合并和重载前后的输出是否符合预期，并把结果写入 `stage7_b1.json`。
# 你刚看的 `verify_b1()` 就是用这份报告核验 B1 的。


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=ADAPTER)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"

    config = load_config(ROOT / "configs/inference/base.yaml")
    config["model"].update(name_or_path=BASE, revision=REVISION)
    identity = adapter_identity(args.adapter, config)
    if identity["files"]["adapter_model.safetensors"] != ROUND2_SHA:
        raise ValueError("Adapter weight checksum differs from the archived round-two final")
    provenance = json.loads((args.adapter / "model_provenance.json").read_text(encoding="utf-8"))
    manifest = args.dataset / "splits/train.jsonl"
    probes = {}
    with manifest.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["split"] != "train":
                raise ValueError("Merge probes must be training prompts")
            if row["variant"] == "original":
                probes.setdefault(row["task_family"], row)
            if len(probes) == 4:
                break
    if len(probes) != 4:
        raise ValueError("Missing a task family for B1 verification")
    # Resolve the pinned cache entry before AutoProcessor probes optional files.
    # Loading a local directory also keeps those probes offline.
    base_snapshot = snapshot_download(repo_id=BASE, revision=REVISION, local_files_only=True)
    print(f"Using cached base snapshot: {base_snapshot}", flush=True)
    model_kwargs = dict(torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa",
                        local_files_only=True)
    with new_directory(args.output) as directory:
        processor = AutoProcessor.from_pretrained(base_snapshot, local_files_only=True)
        configure_image_processor(processor, config["processor"])
        template_hash = hashlib.sha256(json.dumps(processor.chat_template, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        if template_hash != provenance["training_binding"]["chat_template_sha256"]:
            raise ValueError("Chat template differs from round two")
        base = Qwen3VLForConditionalGeneration.from_pretrained(base_snapshot, **model_kwargs)
        projections = ["q_proj", "k_proj", "v_proj", "o_proj"]
        targets = lora_targets(base, projections)
        if set(targets) != {n for n, _ in base.named_modules() if n.split(".")[-1] in projections}:
            raise ValueError("Short LoRA names also match modules outside the language decoder")
        base_state_dtypes = {name: value.dtype for name, value in base.state_dict().items()}
        model = PeftModel.from_pretrained(base, str(args.adapter), is_trainable=False).eval()

        def state_digest(current, dtypes=None):
            state = current.state_dict()
            if dtypes is not None and set(state) != set(dtypes):
                raise ValueError("FP32 control changed the base model state layout")
            digest = hashlib.sha256()
            for name in sorted(state):
                value = state[name].detach()
                if dtypes is not None:
                    value = value.to(dtype=dtypes[name])
                digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
                digest.update(value.contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
            return digest.hexdigest()

        def encode(proc, row):
            image = manifest.parent / row["image_path"]
            if sha256_file(image) != row["image_sha256"]:
                raise ValueError(f"Image mismatch for {row['sample_id']}")
            prompt = build_prompt(row["question"], config["prompt"]["template"])
            messages = build_messages(image, prompt, config["prompt"]["system"])
            inputs = proc.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                              return_dict=True, return_tensors="pt")
            pixels = hashlib.sha256()
            for key in ("pixel_values", "image_grid_thw"):
                pixels.update(inputs[key].float().contiguous().numpy().tobytes())
            return dict(inputs=inputs.to("cuda"), ids=inputs.input_ids.tolist(), pixels=pixels.hexdigest())

        prepared = [encode(processor, row) for row in probes.values()]

        def observe(current, row, phase, encoded):
            print(f"{phase}: {row['task_family']} ({row['sample_id']})", flush=True)
            inputs = encoded["inputs"]
            with torch.inference_mode():
                logits = current(**inputs, logits_to_keep=1).logits[0, -1].float().cpu()
                generated = current.generate(**inputs, do_sample=False, max_new_tokens=16,
                                             return_dict_in_generate=True, output_logits=True)
            tokens = generated.sequences[0, inputs.input_ids.size(1):].tolist()
            generation_logits = torch.stack([value[0].float().cpu() for value in generated.logits])
            if len(tokens) != generation_logits.shape[0]:
                raise ValueError("Incomplete generation logit trace")
            return dict(ids=encoded["ids"], pixels=encoded["pixels"], logits=logits,
                        tokens=tokens, generation_logits=generation_logits)

        before = [observe(model, row, "before_merge_bf16", encoded)
                  for row, encoded in zip(probes.values(), prepared)]

        # Verify merge algebra in FP32 over all sampled generation prefixes.
        # The BF16 actor remains untouched until this independent control passes.
        control_base = Qwen3VLForConditionalGeneration.from_pretrained(
            base_snapshot, **dict(model_kwargs, torch_dtype=torch.float32))
        control = PeftModel.from_pretrained(control_base, str(args.adapter), is_trainable=False).eval()

        def prefix_logits(current, phase):
            values = []
            for row, encoded, observation in zip(probes.values(), prepared, before):
                print(f"{phase}: {row['task_family']} ({row['sample_id']})", flush=True)
                batch = dict(encoded["inputs"])
                target = torch.tensor([observation["tokens"]], device="cuda")
                batch["input_ids"] = torch.cat((batch["input_ids"], target), dim=1)
                batch["attention_mask"] = torch.cat((batch["attention_mask"], torch.ones_like(target)), dim=1)
                with torch.inference_mode():
                    values.append(current(**batch, logits_to_keep=target.shape[1]+1).logits[0, :-1].float().cpu())
            return values

        fp32_before = prefix_logits(control, "before_merge_fp32")
        control_merged = control.merge_and_unload(safe_merge=True).eval()
        fp32_after = prefix_logits(control_merged, "after_merge_fp32")
        fp32_checks = []
        for left, right in zip(fp32_before, fp32_after):
            delta = (left-right).abs().max().item()
            agreement = (left.argmax(-1) == right.argmax(-1)).float().mean().item()
            fp32_checks.append(dict(max_logit_error=delta, top1_agreement=agreement, positions=left.shape[0]))
        if not all(c["max_logit_error"] <= FP32_MERGE_ATOL and c["top1_agreement"] == 1.0 for c in fp32_checks):
            raise RuntimeError(f"FP32 merge comparison failed: {fp32_checks}")
        expected_state = state_digest(control_merged, base_state_dtypes)
        del control, control_base, control_merged, fp32_before, fp32_after
        gc.collect()
        torch.cuda.empty_cache()

        print("Merging LoRA with FP32 accumulation, then restoring original dtypes", flush=True)
        merged = merge_for_export(model).eval()
        merged_state = state_digest(merged)
        if merged_state != expected_state:
            raise RuntimeError("BF16 B1 weights differ from the rounded verified FP32 merge")
        in_memory = [observe(merged, row, "merged_bf16", encoded)
                     for row, encoded in zip(probes.values(), prepared)]
        merged.save_pretrained(directory, safe_serialization=True, max_shard_size="4GB")
        processor.save_pretrained(directory)
        del model, base, merged
        gc.collect()
        torch.cuda.empty_cache()
        reloaded = Qwen3VLForConditionalGeneration.from_pretrained(directory, **model_kwargs).eval()
        reloaded_state = state_digest(reloaded)
        if reloaded_state != merged_state:
            raise RuntimeError("Serialized B1 model state differs from the in-memory merge")
        processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
        checks = []
        for row, original, memory, fp32 in zip(probes.values(), before, in_memory, fp32_checks):
            actual = observe(reloaded, row, "after_reload_bf16", encode(processor, row))
            prompt_equal = original["ids"] == memory["ids"] == actual["ids"]
            pixels_equal = original["pixels"] == memory["pixels"] == actual["pixels"]
            tokens_equal = original["tokens"] == memory["tokens"] == actual["tokens"]
            matching_shape = memory["generation_logits"].shape == actual["generation_logits"].shape
            reload_delta = max((memory["logits"]-actual["logits"]).abs().max().item(),
                (memory["generation_logits"]-actual["generation_logits"]).abs().max().item()) if matching_shape else float("inf")
            reload_exact = torch.equal(memory["logits"], actual["logits"]) and torch.equal(
                memory["generation_logits"], actual["generation_logits"])
            legacy_delta = (original["logits"]-actual["logits"]).abs().max().item()
            passed = (prompt_equal and pixels_equal and tokens_equal and reload_exact
                      and reload_delta == 0.0 and fp32["max_logit_error"] <= FP32_MERGE_ATOL
                      and fp32["top1_agreement"] == 1.0)
            checks.append(dict(sample_id=row["sample_id"], task_family=row["task_family"],
                prompt_sha256=token_digest(original["ids"]), pixels_sha256=original["pixels"],
                prompt_identical=prompt_equal, pixels_identical=pixels_equal,
                fp32_merge_max_logit_error=fp32["max_logit_error"], fp32_top1_agreement=fp32["top1_agreement"],
                fp32_positions=fp32["positions"], bf16_reload_max_logit_error=reload_delta,
                bf16_reload_exact=reload_exact, legacy_bf16_max_logit_error=legacy_delta,
                legacy_bf16_passed=prompt_equal and tokens_equal and legacy_delta <= 0.5,
                before=original["tokens"], merged=memory["tokens"], after=actual["tokens"], passed=passed))
            print(f"Verified {row['task_family']}: FP32={fp32['max_logit_error']:.8f}, "
                  f"reload={reload_delta}, legacy_BF16={legacy_delta}, passed={passed}", flush=True)
        if not all(item["passed"] for item in checks):
            raise RuntimeError(f"B1 merge/reload comparison failed: {checks}")
        save_json(directory / "stage7_b1.json", dict(base=BASE, revision=REVISION, adapter_sha256=ROUND2_SHA,
                  adapter_files=identity["files"], prompt=config["prompt"], processor=config["processor"],
                  lora_targets=targets, merge_method="fp32_accumulation_single_rounding",
                  verification_protocol=B1_PROTOCOL,
                  verification_tolerances=dict(fp32_merge=FP32_MERGE_ATOL, bf16_reload=0.0),
                  model_state_sha256=dict(fp32_rounded=expected_state, bf16_before_save=merged_state,
                                          bf16_after_reload=reloaded_state), rounded_weights_identical=True,
                  legacy_bf16_logit_atol=0.5, peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20,
                  checks=checks, files={p.name: sha256_file(p) for p in directory.iterdir() if p.is_file()}))
    print(f"Verified B1: {args.output}")


if __name__ == "__main__":
    main()
