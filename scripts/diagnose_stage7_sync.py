"""Save paired token-level sync diagnostics without changing sync acceptance.

This command runs HF teacher-forced inference, not training. Run it manually on
the GPU host. It creates a new diagnostic directory and preserves sync_check.json.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_records(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    by_id = {row["sample_id"]: row for row in rows}
    if not rows or len(by_id) != len(rows):
        raise ValueError(f"Empty trace or duplicate sample IDs: {path}")
    return by_id


def delta_metrics(observed, predicted):
    if not observed or len(observed) != len(predicted):
        raise ValueError("Delta vectors must be nonempty and have equal length")
    if not all(math.isfinite(x) for x in [*observed, *predicted]):
        raise ValueError("Non-finite logprob delta")
    dot = sum(a * b for a, b in zip(observed, predicted))
    oo = sum(x * x for x in observed)
    pp = sum(x * x for x in predicted)
    return {
        "tokens": len(observed),
        "zero_update_mae": mean(abs(x) for x in observed),
        "hf_update_mae": mean(abs(a - b) for a, b in zip(observed, predicted)),
        "opposite_update_mae": mean(abs(a + b) for a, b in zip(observed, predicted)),
        "hf_update_mean_abs": mean(abs(x) for x in predicted),
        "cosine": dot / math.sqrt(oo * pp) if oo and pp else None,
        "fitted_scale": dot / pp if pp else None,
    }


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("smoke2", "smoke4", "B3", "B4"))
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--common-prefix", action="store_true",
                        help="Compare only shared generated tokens up to the first divergence")
    parser.add_argument("--preflight-only", action="store_true",
                        help="Check saved traces and report coverage without loading a model")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from evaluation.inference_engine import build_messages, build_prompt
    from training.stage7 import DATASET, verify_b1

    run = args.work / "runs" / args.profile
    step = int((run / "checkpoints/latest_checkpointed_iteration.txt").read_text())
    if step <= 0:
        raise ValueError("A completed post-update checkpoint is required")
    before_path, after_path = [run / f"validation/{s}.jsonl" for s in (0, step)]
    before, after = read_records(before_path), read_records(after_path)
    if before.keys() != after.keys():
        raise ValueError("Initial and final validation sample sets differ")
    selected = sorted(before)[:args.limit]
    manifest = (args.dataset or DATASET) / "splits/validation.jsonl"
    source = read_records(manifest)
    pairs = []
    coverage = {}
    for sample_id in selected:
        old, new = before[sample_id], after[sample_id]
        ids, final_ids = [json.loads(row["generated_ids_json"]) for row in (old, new)]
        lp0, lp1 = [json.loads(row["logprobs_json"]) for row in (old, new)]
        if old["input"] != new["input"] or (ids != final_ids and not args.common_prefix):
            raise ValueError(f"Matched-prefix diagnostic is inapplicable: {sample_id}")
        if not ids or not final_ids or len(lp0) != len(ids) or len(lp1) != len(final_ids):
            raise ValueError(f"Incomplete logprob trace: {sample_id}")
        if not all(math.isfinite(x) for x in [*lp0, *lp1]):
            raise ValueError(f"Non-finite saved logprobs: {sample_id}")
        if sample_id not in source:
            raise ValueError(f"Source sample missing: {sample_id}")
        shared = next((i for i, (a, b) in enumerate(zip(ids, final_ids)) if a != b),
                      min(len(ids), len(final_ids)))
        coverage[sample_id] = {"initial_tokens": len(ids), "final_tokens": len(final_ids),
                               "compared_tokens": shared, "identical_sequence": ids == final_ids}
        if shared:
            pairs.append((sample_id, ids[:shared], lp0[:shared], lp1[:shared]))

    if not pairs:
        raise ValueError("No shared generated tokens in selected validation traces")
    identical = sum(row["identical_sequence"] for row in coverage.values())
    print(f"Trace coverage: {len(pairs)}/{len(selected)} samples, {identical} identical sequences, "
          f"{sum(len(ids) for _, ids, _, _ in pairs)} shared tokens", flush=True)
    if args.preflight_only:
        return

    b1 = args.work / "b1"
    binding = verify_b1(b1)
    adapter = run / f"checkpoints/global_step_{step}/actor/lora_adapter"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = run / "sync_diagnostics" / stamp
    output.mkdir(parents=True, exist_ok=False)
    paths = [Path(__file__), before_path, after_path, manifest, run / "binding.json",
             b1 / "stage7_b1.json", adapter / "adapter_config.json",
             adapter / "adapter_model.safetensors", run / "sync_check.json"]
    fingerprints = {str(path): sha256(path) for path in paths if path.is_file()}
    write_json(output / "provenance.json", {
        "diagnostic_only": True, "profile": args.profile, "step": step,
        "sample_ids": selected, "sha256": fingerprints, "common_prefix": args.common_prefix,
        "trace_coverage": coverage,
        "note": "Delta metrics are diagnostic; original sync acceptance is unchanged.",
    })

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this manual inference diagnostic")
    processor = AutoProcessor.from_pretrained(b1, local_files_only=True)
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        b1, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map="cuda:0", local_files_only=True)
    model = PeftModel.from_pretrained(base, adapter, local_files_only=True).eval()
    adapter_dtypes = Counter(str(p.dtype) for name, p in model.named_parameters()
                            if "lora_" in name)
    rows, all_observed, all_predicted = [], [], []

    def measure(inputs, width, target):
        logits = model(**inputs).logits[:, width - 1:-1].float()
        logp = logits.log_softmax(-1).gather(-1, target.unsqueeze(-1)).flatten()
        if not torch.isfinite(logp).all():
            raise ValueError("Non-finite HF logprobs")
        return logp.cpu().tolist(), float((logits.argmax(-1) == target).float().mean())

    with (output / "tokens.jsonl").open("x", encoding="utf-8") as handle:
        for index, (sample_id, ids, lp0, lp1) in enumerate(pairs, 1):
            sample = source[sample_id]
            image = manifest.parent / sample["image_path"]
            prompt = build_prompt(sample["question"], binding["prompt"]["template"])
            messages = build_messages(image, prompt, binding["prompt"]["system"])
            inputs = processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt")
            input_fingerprints = {}
            for name, value in inputs.items():
                if isinstance(value, torch.Tensor):
                    raw = value.detach().cpu().contiguous()
                    input_fingerprints[name] = {
                        "shape": list(raw.shape), "dtype": str(raw.dtype),
                        "sha256": hashlib.sha256(raw.view(torch.uint8).numpy().tobytes()).hexdigest(),
                    }
            inputs = inputs.to("cuda:0")
            width = inputs.input_ids.shape[-1]
            target = torch.tensor([ids], device="cuda:0")
            inputs["input_ids"] = torch.cat((inputs.input_ids, target), dim=1)
            inputs["attention_mask"] = torch.cat((inputs.attention_mask, torch.ones_like(target)), dim=1)
            with torch.inference_mode():
                with model.disable_adapter():
                    hf0, match0 = measure(inputs, width, target)
                hf1, match1 = measure(inputs, width, target)
            observed = [b - a for a, b in zip(lp0, lp1)]
            predicted = [b - a for a, b in zip(hf0, hf1)]
            metrics = delta_metrics(observed, predicted)
            row = {
                "sample_id": sample_id, **metrics,
                "b1_error": mean(abs(a - b) for a, b in zip(hf0, lp1)),
                "trained_error": mean(abs(a - b) for a, b in zip(hf1, lp1)),
                "greedy_agreement_b1": match0, "greedy_agreement_trained": match1,
            }
            rows.append(row)
            all_observed.extend(observed)
            all_predicted.extend(predicted)
            record = {
                **row, "prompt_tokens": width, "input_fingerprints": input_fingerprints,
                "image_sha256": sha256(image), "generated_ids": ids,
                "vllm_step0_logprobs": lp0, "vllm_final_logprobs": lp1,
                "hf_b1_logprobs": hf0, "hf_final_logprobs": hf1,
                "vllm_delta": observed, "hf_delta": predicted,
                "largest_delta_errors": sorted(range(len(ids)),
                    key=lambda i: abs(observed[i] - predicted[i]), reverse=True)[:10],
            }
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            print(f"[{index}/{len(pairs)}] {sample_id}: {json.dumps(row)}", flush=True)

    summary = {
        "diagnostic_only": True, "step": step, "samples": len(rows),
        "trace_coverage": coverage,
        "hf_adapter_dtypes": dict(adapter_dtypes),
        "token_weighted_delta": delta_metrics(all_observed, all_predicted),
        "sample_mean_delta_mae": mean(r["hf_update_mae"] for r in rows),
        "sample_mean_zero_update_mae": mean(r["zero_update_mae"] for r in rows),
        "final_mean_b1_error": mean(r["b1_error"] for r in rows),
        "final_mean_trained_error": mean(r["trained_error"] for r in rows),
        "samples_trained_closer": sum(r["trained_error"] < r["b1_error"] for r in rows),
        "worst_samples": sorted(rows, key=lambda r: r["trained_error"] - r["b1_error"], reverse=True)[:5],
        "source_files_unchanged": all(sha256(path) == digest for path, digest in fingerprints.items()),
        "note": "No pass/fail decision. Retain and inspect original sync_check.json.",
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"DIAGNOSTIC_OUTPUT={output}", flush=True)
    if not summary["source_files_unchanged"]:
        raise RuntimeError("Source files changed during the diagnostic; inspect provenance")


if __name__ == "__main__":
    main()
