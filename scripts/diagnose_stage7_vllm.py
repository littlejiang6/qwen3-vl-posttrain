"""Manually replay validation in one vLLM engine with zero-B and final LoRA.

Diagnostic only: preserve original checkpoints and sync acceptance. --preflight-only
checks input reconstruction on CPU without starting a model or GPU inference.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
from io import BytesIO
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.diagnose_stage7_sync import delta_metrics, read_records, sha256, write_json


def compare(left, right):
    if left.keys() != right.keys():
        raise ValueError("Sample sets differ")
    rows, errors, mismatched = [], [], []
    for sid in left:
        a, b = left[sid], right[sid]
        if a["ids"] != b["ids"]:
            mismatched.append(sid)
            continue
        delta = [abs(x - y) for x, y in zip(a["logprobs"], b["logprobs"])]
        if not delta or len(delta) != len(a["ids"]):
            raise ValueError(f"Incomplete logprobs: {sid}")
        rows.append({"sample_id": sid, "mae": mean(delta), "max_error": max(delta)})
        errors.extend(delta)
    return {
        "total_samples": len(left), "identical_sequence_samples": len(rows),
        "mismatched_samples": mismatched, "compared_tokens": len(errors),
        "sample_mean_mae": mean(r["mae"] for r in rows) if rows else None,
        "token_mean_mae": mean(errors) if errors else None,
        "max_token_error": max(errors) if errors else None,
        "per_sample": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("smoke2", "smoke4", "B3", "B4"))
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--hf-diagnostic", required=True, type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    import pyarrow.parquet as pq
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from training.stage7 import token_digest, verify_b1

    work = args.work.resolve()
    run = work / "runs" / args.profile
    previous = json.loads((args.hf_diagnostic / "provenance.json").read_text())
    if previous["profile"] != args.profile:
        raise ValueError("HF diagnostic profile differs")
    for path, digest in previous["sha256"].items():
        if sha256(path) != digest:
            raise ValueError(f"HF diagnostic source has changed: {path}")
    step = int((run / "checkpoints/latest_checkpointed_iteration.txt").read_text())
    if step != previous["step"]:
        raise ValueError("Checkpoint changed since HF diagnostic")
    b1 = work / "b1"
    verify_b1(b1)
    parquet = work / "data" / ("smoke_validation.parquet" if args.profile.startswith("smoke")
                                else "validation.parquet")
    data_report = json.loads((work / "data/dataset.json").read_text())
    if sha256(parquet) != data_report["files"][parquet.name]:
        raise ValueError("Prepared validation parquet checksum changed")
    old_traces = [read_records(run / f"validation/{s}.jsonl") for s in (0, step)]
    selected = previous["sample_ids"]
    saved = []
    for traces in old_traces:
        records = {}
        for sid in selected:
            row = traces[sid]
            ids, lp = json.loads(row["generated_ids_json"]), json.loads(row["logprobs_json"])
            if not ids or len(ids) != len(lp) or not all(math.isfinite(x) for x in lp):
                raise ValueError(f"Invalid historical trace: {sid}")
            records[sid] = {"ids": ids, "logprobs": lp}
        saved.append(records)

    processor = AutoProcessor.from_pretrained(b1, local_files_only=True)
    source_rows = pq.read_table(parquet, columns=["prompt", "images", "extra_info"]).to_pylist()
    by_id = {r["extra_info"]["sample_id"]: r for r in source_rows}
    if len(by_id) != len(source_rows):
        raise ValueError("Duplicate parquet sample IDs")
    prompts, expanded_ids, input_checks = [], [], []
    for sid in selected:
        row = by_id[sid]
        image_bytes = row["images"][0]["bytes"]
        if len(row["images"]) != 1 or sha256_bytes(image_bytes) != row["extra_info"]["image_sha256"]:
            raise ValueError(f"Image checksum differs: {sid}")
        with Image.open(BytesIO(image_bytes)) as image_file:
            image = image_file.convert("RGB")
        messages, image_count = [], 0
        for message in row["prompt"]:
            content = []
            for index, text in enumerate(message["content"].split("<image>")):
                if index:
                    content.append({"type": "image", "image": image})
                    image_count += 1
                if text:
                    content.append({"type": "text", "text": text})
            messages.append({"role": message["role"], "content": content})
        if image_count != 1:
            raise ValueError("Expected exactly one image placeholder")
        rendered = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=[rendered], images=[image], return_tensors="pt", do_sample_frames=False)
        ids = inputs.input_ids[0].tolist()
        if token_digest(ids) != row["extra_info"]["prompt_sha256"]:
            raise ValueError(f"Reconstructed prompt differs from prepared data: {sid}")
        # Match the deduplication used by the installed verl async server.
        engine_ids = ids
        if "Qwen2VLImageProcessor" in processor.image_processor.__class__.__name__:
            specials = {processor.image_token_id, processor.video_token_id}
            engine_ids = [x for i, x in enumerate(ids) if not (i and x in specials and ids[i - 1] in specials)]
        prompts.append({"prompt_token_ids": engine_ids, "multi_modal_data": {"image": [image]}})
        expanded_ids.append(ids)
        input_checks.append({"sample_id": sid, "prompt_tokens": len(ids),
                             "prompt_sha256": token_digest(ids), "image_sha256": sha256_bytes(image_bytes)})
    print(f"CPU_PREFLIGHT_OK: {len(prompts)} prompts match prepared token/image checksums", flush=True)
    if args.preflight_only:
        return

    from safetensors.torch import load_file, save_file
    adapter = run / f"checkpoints/global_step_{step}/actor/lora_adapter"
    weights = load_file(adapter / "adapter_model.safetensors", device="cpu")
    counts = Counter("A" if ".lora_A." in k else "B" if ".lora_B." in k else "other" for k in weights)
    if counts != {"A": 144, "B": 144}:
        raise ValueError(f"Unexpected adapter tensors: {dict(counts)}")
    nonzero_b = sum(bool(torch.count_nonzero(t)) for k, t in weights.items() if ".lora_B." in k)
    if nonzero_b != 144:
        raise ValueError("Expected all 144 trained B matrices to be nonzero")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = run / "vllm_sync_diagnostics" / stamp
    output.mkdir(parents=True, exist_ok=False)
    zero = output / "zero_B_adapter"
    zero.mkdir()
    for key in weights:
        if ".lora_B." in key:
            weights[key] = torch.zeros_like(weights[key])
    save_file(weights, zero / "adapter_model.safetensors")
    zero_config = json.loads((adapter / "adapter_config.json").read_text())
    write_json(zero / "adapter_config.json", zero_config)
    del weights

    paths = [Path(__file__), Path(__file__).with_name("diagnose_stage7_sync.py"), parquet,
             args.hf_diagnostic / "summary.json", args.hf_diagnostic / "tokens.jsonl",
             zero / "adapter_model.safetensors", zero / "adapter_config.json"]
    fingerprints = dict(previous["sha256"])
    fingerprints.update({str(p.resolve()): sha256(p) for p in paths})
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    engine_args = dict(model=str(b1), tokenizer=str(b1), dtype="bfloat16", load_format="safetensors",
        max_model_len=4096, max_num_seqs=4, max_num_batched_tokens=4096,
        gpu_memory_utilization=0.48, tensor_parallel_size=1, enforce_eager=True,
        enable_chunked_prefill=True, enable_prefix_caching=False, disable_custom_all_reduce=True,
        disable_log_stats=True, enable_lora=True, max_loras=1, max_cpu_loras=2, max_lora_rank=16,
        logprobs_mode="processed_logprobs", seed=0,
        hf_overrides={"max_position_embeddings": 4096},
        override_generation_config={"temperature": 0.8, "top_k": -1, "top_p": 1.0,
                                    "repetition_penalty": 1.0, "max_new_tokens": 256})
    write_json(output / "provenance.json", {"diagnostic_only": True, "step": step,
        "sha256": fingerprints, "input_checks": input_checks, "engine_args": engine_args,
        "trained_nonzero_B_matrices": nonzero_b})
    llm = LLM(**engine_args)
    requests = {"zero": LoRARequest("zero_B_control", 1, str(zero)),
                "trained": LoRARequest("step_final", 2, str(adapter))}
    passes = {}
    for name, request in [("zero", requests["zero"]), ("trained", requests["trained"]),
                          ("trained_repeat", requests["trained"]), ("zero_repeat", requests["zero"])]:
        sampling = SamplingParams(temperature=0, top_k=-1, top_p=1, max_tokens=256,
                                  repetition_penalty=1.0, logprobs=0)
        outputs = llm.generate(prompts, sampling, lora_request=request, use_tqdm=True)
        records = {}
        if len(outputs) != len(selected):
            raise ValueError("Incomplete vLLM output batch")
        for sid, expected, result in zip(selected, expanded_ids, outputs):
            if list(result.prompt_token_ids) != expected:
                raise ValueError(f"vLLM expanded prompt differs: {sid}")
            completion = result.outputs[0]
            ids = list(completion.token_ids)
            lp = [values[token].logprob for token, values in zip(ids, completion.logprobs or [])]
            if not ids or len(lp) != len(ids) or not all(math.isfinite(x) for x in lp):
                raise ValueError(f"Incomplete vLLM logprobs: {sid}")
            records[sid] = {"ids": ids, "logprobs": lp, "finish_reason": completion.finish_reason}
        write_json(output / f"{name}.json", records)
        passes[name] = records
        print(f"PASS_COMPLETE {name}", flush=True)

    summary = {"diagnostic_only": True, "step": step, "samples": len(selected),
        "zero_repeat": compare(passes["zero"], passes["zero_repeat"]),
        "trained_repeat": compare(passes["trained"], passes["trained_repeat"]),
        "zero_vs_trained": compare(passes["zero"], passes["trained"]),
        "saved_initial_vs_zero": compare(saved[0], passes["zero"]),
        "saved_final_vs_zero": compare(saved[1], passes["zero"]),
        "saved_final_vs_trained": compare(saved[1], passes["trained"])}
    observed, predicted, matched = [], [], []
    for sid in selected:
        records = [saved[0][sid], saved[1][sid], passes["zero"][sid], passes["trained"][sid]]
        if any(r["ids"] != records[0]["ids"] for r in records[1:]):
            continue
        matched.append(sid)
        observed.extend(y - x for x, y in zip(records[0]["logprobs"], records[1]["logprobs"]))
        predicted.extend(y - x for x, y in zip(records[2]["logprobs"], records[3]["logprobs"]))
    summary["matched_delta_samples"] = matched
    summary["unmatched_delta_samples"] = [sid for sid in selected if sid not in matched]
    summary["matched_delta_metrics"] = delta_metrics(observed, predicted) if observed else None
    summary["source_files_unchanged"] = all(sha256(p) == digest for p, digest in fingerprints.items())
    summary["note"] = "Replay evidence only; no new pass/fail threshold and original sync_check.json is preserved."
    write_json(output / "summary.json", summary)
    print(json.dumps({k: ({a: b for a, b in v.items() if a != 'per_sample'} if isinstance(v, dict) else v)
                      for k, v in summary.items()}, ensure_ascii=False, indent=2), flush=True)
    print(f"VLLM_DIAGNOSTIC_OUTPUT={output}", flush=True)
    if not summary["source_files_unchanged"]:
        raise RuntimeError("Source files changed during replay; inspect provenance")


def sha256_bytes(value):
    import hashlib
    return hashlib.sha256(value).hexdigest()


if __name__ == "__main__":
    main()
