"""Run each frozen HF implementation in its own process, with independent model loads."""
import argparse
import json
import os
from pathlib import Path

from peft import PeftModel, get_peft_model_state_dict
import torch
from transformers import AutoProcessor, GenerationConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed

from evaluation.evaluate_accuracy import score_answer
from evaluation.evaluate_evidence import score_evidence
from evaluation.parse_output import parse_output
from protocol import (B1, FROZEN, base_model, check_frozen, fingerprints, model_inputs,
                      prepare, read_json, require, rows_by_id, save_json, sha256_file, token_digest)


@torch.inference_mode()
def evaluate_case(model, proc, inputs, case, device, smoke):
    args = {k: v.to(device) for k, v in inputs.items()}
    width = args["input_ids"].shape[1]
    ref_ids = case["reference_ids"][:2] if smoke else case["reference_ids"]
    targets = torch.tensor([ref_ids], device=device)
    teacher = dict(args, input_ids=torch.cat([args["input_ids"], targets], dim=1),
                   attention_mask=torch.cat([args["attention_mask"], torch.ones_like(targets)], dim=1))
    defaults = model.generation_config
    budget = 1 if smoke else 256
    config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=budget, use_cache=True,
                              bos_token_id=defaults.bos_token_id, pad_token_id=defaults.pad_token_id,
                              eos_token_id=defaults.eos_token_id)
    with torch.autocast(device, dtype=torch.bfloat16):
        # The final prompt position predicts the first target token.
        logits = model(**teacher, use_cache=False).logits[:, width-1:-1].float()
        lp = logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).flatten()
        top = logits.argmax(-1).flatten().tolist()
        require(lp.numel() == len(ref_ids) and torch.isfinite(lp).all().item(), "Invalid teacher-forced scores")
        logprobs = lp.tolist()
        del logits, lp
        # This B1's generation_config.json enables sampling. HF 4.57 can fill
        # "default-valued" fields from that file even in a supplied GenerationConfig.
        rollout = model.generate(**args, generation_config=config, use_model_defaults=False,
                                 do_sample=False, num_beams=1, return_dict_in_generate=True, output_scores=True)
        generated = rollout.sequences[0]
    require(torch.equal(generated[:width], args["input_ids"][0]), "Generation prefix changed")
    ids = generated[width:].tolist()
    require(0 < len(ids) <= budget, "Invalid greedy completion length")
    argmax_ids = torch.stack([score[0].argmax() for score in rollout.scores]).tolist()
    require(ids == argmax_ids, "HF returned a non-greedy token")
    eos = config.eos_token_id
    truncated = len(ids) == budget and ids[-1] not in (eos if isinstance(eos, list) else [eos])
    response = proc.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
    parsed = parse_output(response)
    g = case["gold"]
    evidence = [] if {"missing_evidence_tag", "duplicate_evidence_tag"}.intersection(parsed["errors"]) else parsed["evidence"]
    return dict(**case["identity"], reference_sha256=token_digest(ref_ids), reference_ids=ref_ids,
                target_logprobs=logprobs, teacher_top1=top, generated_ids=ids, response=response,
                parsed=parsed, truncated=truncated, question=g["question"], split=g["split"],
                difficulty=g["difficulty"], gold_answer=g["answer"], **score_answer(parsed, g["answer"]),
                **score_evidence(evidence, g["evidence_object_ids"], g["object_regions"]))


def branch(kind, out, smoke):
    manifest = check_frozen()
    device = "cpu" if smoke else "cuda"
    require(torch.cuda.is_available() == (device == "cuda"), f"Expected {device} mode")
    out.mkdir()
    os.environ["STAGE7_SPEED_RUN"] = str(out)
    if kind == "linear":
        from linear_trial_hook import install
        install()
    require(bool(getattr(Qwen3VLVisionPatchEmbed.forward, "_linear_trial", False)) == (kind == "linear"),
            "Wrong patch implementation")
    model = PeftModel.from_pretrained(base_model(), FROZEN / "adapter", is_trainable=False).eval().to(device)
    prints = fingerprints(get_peft_model_state_dict(model))
    require(prints == read_json(FROZEN / "fingerprints.json"), f"{kind}: loaded adapter differs from frozen weights")
    save_json(out / "loaded_adapter.json", prints)
    embed = model.get_base_model().model.visual.patch_embed
    require(isinstance(embed, Qwen3VLVisionPatchEmbed), "Unexpected model patch module")
    calls = []
    handle = embed.register_forward_hook(lambda module, args, result: calls.append(list(result.shape)))
    rows = rows_by_id()
    proc = AutoProcessor.from_pretrained(B1, local_files_only=True)
    panel = read_json(FROZEN / "panel.json")
    if smoke:
        panel = panel[:1]
    with (out / "cases.jsonl").open("x", encoding="utf8") as log:
        for i, case in enumerate(panel, 1):
            sid = case["identity"]["sample_id"]
            inputs, ident = model_inputs(rows[sid], proc)
            require(ident == case["identity"] and token_digest(case["reference_ids"]) == case["reference_sha256"],
                    f"Frozen case differs: {sid}")
            before = len(calls)
            record = evaluate_case(model, proc, inputs, case, device, smoke)
            require(len(calls) - before >= 2, f"Expected vision calls in both scoring and generation: {sid}")
            log.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            log.flush()
            print(f"{kind} {i}/{len(panel)} {sid}", flush=True)
    handle.remove()
    require(bool(list(out.glob("patch_used_*.txt"))) == (kind == "linear"), "Patch marker mismatch")
    save_json(out / "complete.json", dict(kind=kind, device=device, cases=len(panel), patch_calls=len(calls),
              adapter=manifest["files"]["adapter/adapter_model.safetensors"], b1=manifest["b1_manifest"],
              panel=manifest["files"]["panel.json"], protocol=sha256_file(FROZEN / "protocol.json")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "check", "conv", "linear"))
    p.add_argument("--out", type=Path)
    p.add_argument("--cpu-smoke", action="store_true")
    args = p.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "check":
        check_frozen(full=True)
    else:
        if args.out is None:
            p.error("--out is required for a branch")
        branch(args.action, args.out, args.cpu_smoke)
