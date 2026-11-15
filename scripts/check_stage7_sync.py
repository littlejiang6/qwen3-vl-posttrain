"""Compare saved vLLM validation tokens/logprobs with B1 and the final HF adapter."""
import argparse
import json
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.inference_engine import build_messages, build_prompt
from training.stage7 import DATASET, save_json, verify_b1
from training.train_grpo import PROFILES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    run = args.work / "runs" / args.profile
    b1 = args.work / "b1"
    binding = verify_b1(b1)
    step = int((run / "checkpoints/latest_checkpointed_iteration.txt").read_text())
    manifest = args.dataset / "splits/validation.jsonl"
    source = {r["sample_id"]: r for r in map(json.loads, manifest.read_text(encoding="utf-8").splitlines())}
    processor = AutoProcessor.from_pretrained(b1, local_files_only=True)
    base = Qwen3VLForConditionalGeneration.from_pretrained(b1, torch_dtype=torch.bfloat16,
                    attn_implementation="sdpa", device_map="cuda:0", local_files_only=True)
    model = PeftModel.from_pretrained(base, run / f"checkpoints/global_step_{step}/actor/lora_adapter").eval()

    def measure(inputs, width, ids):
        logits = model(**inputs).logits[:, width-1:-1].float()
        logp = logits.log_softmax(-1).gather(-1, ids.unsqueeze(-1)).flatten()
        return logp.cpu(), float((logits.argmax(-1) == ids).float().mean())

    checks = []
    for index in (0, step):
        records = [json.loads(line) for line in (run / f"validation/{index}.jsonl").read_text(encoding="utf-8").splitlines()]
        for row in sorted(records, key=lambda r: r["sample_id"])[:args.limit]:
            s = source[row["sample_id"]]
            prompt = build_prompt(s["question"], binding["prompt"]["template"])
            messages = build_messages(manifest.parent / s["image_path"], prompt, binding["prompt"]["system"])
            inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                   return_dict=True, return_tensors="pt").to("cuda")
            target = json.loads(row["generated_ids_json"])
            logged = json.loads(row["logprobs_json"])
            if not target or len(target) != len(logged):
                raise ValueError("Incomplete validation logprob trace")
            width = inputs.input_ids.shape[-1]
            ids = torch.tensor([target], device="cuda")
            inputs["input_ids"] = torch.cat((inputs.input_ids, ids), dim=1)
            inputs["attention_mask"] = torch.cat((inputs.attention_mask, torch.ones_like(ids)), dim=1)
            with torch.inference_mode():
                with model.disable_adapter():
                    original, original_match = measure(inputs, width, ids)
                current, current_match = measure(inputs, width, ids)
            observed = torch.tensor(logged)
            expected = original if index == 0 else current
            checks.append(dict(step=index, sample_id=s["sample_id"], token_count=len(target),
                greedy_token_agreement=original_match if index == 0 else current_match,
                mean_abs_logprob_error=(expected-observed).abs().mean().item(),
                b1_error=(original-observed).abs().mean().item(), trained_error=(current-observed).abs().mean().item()))
    after = [r for r in checks if r["step"] == step]
    tracks_update = mean(r["trained_error"] for r in after) < mean(r["b1_error"] for r in after)
    passed = tracks_update and all(r["greedy_token_agreement"] >= 0.90 and r["mean_abs_logprob_error"] <= 0.15 for r in checks)
    save_json(run / "sync_check.json", dict(passed=passed, post_update_closer_to_trained=tracks_update, checks=checks))
    print(f"Sync evidence passed={passed}. Details: {run / 'sync_check.json'}")
    if not passed:
        raise SystemExit("Sync evidence inconclusive or out of tolerance. Inspect the per-prompt results.")


if __name__ == "__main__":
    main()
