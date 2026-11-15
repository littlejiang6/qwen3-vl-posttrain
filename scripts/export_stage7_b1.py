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
from training.stage7 import ADAPTER, BASE, DATASET, REVISION, ROOT, ROUND2_SHA, new_directory, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=ADAPTER)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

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
    model_kwargs = dict(torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa",
                        local_files_only=True)
    with new_directory(args.output) as directory:
        processor = AutoProcessor.from_pretrained(BASE, revision=REVISION, local_files_only=True)
        configure_image_processor(processor, config["processor"])
        template_hash = hashlib.sha256(json.dumps(processor.chat_template, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        if template_hash != provenance["training_binding"]["chat_template_sha256"]:
            raise ValueError("Chat template differs from round two")
        base = Qwen3VLForConditionalGeneration.from_pretrained(BASE, revision=REVISION, **model_kwargs)
        projections = ["q_proj", "k_proj", "v_proj", "o_proj"]
        targets = lora_targets(base, projections)
        if set(targets) != {n for n, _ in base.named_modules() if n.split(".")[-1] in projections}:
            raise ValueError("Short LoRA names also match modules outside the language decoder")
        model = PeftModel.from_pretrained(base, str(args.adapter), is_trainable=False).eval()

        def observe(current, proc, row):
            image = manifest.parent / row["image_path"]
            if sha256_file(image) != row["image_sha256"]:
                raise ValueError(f"Image mismatch for {row['sample_id']}")
            prompt = build_prompt(row["question"], config["prompt"]["template"])
            messages = build_messages(image, prompt, config["prompt"]["system"])
            inputs = proc.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                              return_dict=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                logits = current(**inputs, logits_to_keep=1).logits[0, -1].float().cpu()
                tokens = current.generate(**inputs, do_sample=False, max_new_tokens=16)[0, inputs.input_ids.size(1):]
            return inputs.input_ids.tolist(), logits, tokens.tolist()

        before = [observe(model, processor, row) for row in probes.values()]
        merged = model.merge_and_unload(safe_merge=True).eval()
        merged.save_pretrained(directory, safe_serialization=True, max_shard_size="4GB")
        processor.save_pretrained(directory)
        del model, base, merged
        gc.collect()
        torch.cuda.empty_cache()
        reloaded = Qwen3VLForConditionalGeneration.from_pretrained(directory, **model_kwargs).eval()
        processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
        checks = []
        for row, (ids, logits, greedy) in zip(probes.values(), before):
            actual_ids, actual_logits, actual_greedy = observe(reloaded, processor, row)
            delta = (actual_logits - logits).abs().max().item()
            passed = ids == actual_ids and actual_greedy == greedy and delta <= 0.5
            checks.append(dict(sample_id=row["sample_id"], max_logit_error=delta, before=greedy,
                               after=actual_greedy, passed=passed))
        if not all(item["passed"] for item in checks):
            raise RuntimeError(f"B1 merge/reload comparison failed: {checks}")
        save_json(directory / "stage7_b1.json", dict(base=BASE, revision=REVISION, adapter_sha256=ROUND2_SHA,
                  adapter_files=identity["files"], prompt=config["prompt"], processor=config["processor"],
                  lora_targets=targets, checks=checks, files={p.name: sha256_file(p) for p in directory.iterdir() if p.is_file()}))
    print(f"Verified B1: {args.output}")


if __name__ == "__main__":
    main()
