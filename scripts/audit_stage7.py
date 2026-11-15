"""Replay saved B3/B4 rewards and summarize groups, validation and checkpoint evidence."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.stage7 import read_json, save_json
from training.train_grpo import PROFILES
from training.verl_reward import score_response


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def audit_step(records, method, g):
    groups = defaultdict(list)
    completions = set()
    for row in records:
        gold = json.loads(row["gts"])
        if row["sample_id"] != gold["sample_id"] or row["completion_uid"] in completions:
            raise ValueError("Invalid prompt identity or duplicated completion")
        completions.add(row["completion_uid"])
        replay = score_response(gold, row["output"].strip(), row["body_tokens"], row["truncated"], method)
        if any(not math.isclose(value, row[key], abs_tol=1e-6) for key, value in replay.items()):
            raise ValueError(f"Reward replay failed for {row['sample_id']}")
        groups[row["group_uid"]].append(row)
    for group in groups.values():
        if len(group) != g or len({r["sample_id"] for r in group}) != 1:
            raise ValueError("Missing or incorrectly grouped completions")
    if not groups:
        raise ValueError("No completed groups")
    correct = [sum(r["answer_reward"] for r in group) for group in groups.values()]
    mixed = sum(len({r["score"] for r in group}) > 1 for group in groups.values())
    return dict(groups=len(groups), all_correct_rate=correct.count(g)/len(groups),
                all_wrong_rate=correct.count(0)/len(groups), mixed_reward_rate=mixed/len(groups),
                zero_std_rate=1-mixed/len(groups), accuracy=mean(r["answer_reward"] for r in records),
                reward=mean(r["score"] for r in records), format_rate=mean(r["format_valid"] for r in records),
                truncation_rate=mean(r["truncated"] for r in records), evidence_f1=mean(r["evidence_f1"] for r in records),
                **{key: sum(r[key] for r in records) for key in ("visual_tokens", "text_prompt_tokens", "response_tokens")})


def checkpoint_scope(checkpoint):
    from safetensors import safe_open
    with safe_open(str(checkpoint / "actor/lora_adapter/adapter_model.safetensors"), framework="pt", device="cpu") as tensors:
        keys = list(tensors.keys())
        if not keys or any(".language_model.layers." not in k or ".self_attn." not in k or
                           not k.endswith((".lora_A.weight", ".lora_B.weight")) for k in keys):
            raise ValueError("Checkpoint contains missing or unexpected LoRA keys")
        updated = sum(bool(tensors.get_tensor(k).count_nonzero()) for k in keys if k.endswith(".lora_B.weight"))
    return dict(tensors=len(keys), nonzero_B_matrices=updated, parameter_update_observed=updated > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    run = args.work / "runs" / args.profile
    attempts = sorted(run.glob("attempt_*"))
    done = read_json(attempts[-1] / "finished.json")
    step = done["steps"]
    checkpoint = run / "checkpoints" / f"global_step_{step}"
    if int((run / "checkpoints/latest_checkpointed_iteration.txt").read_text()) != step:
        raise ValueError("Final checkpoint missing")
    method = "B4" if args.profile == "B4" else "B3"
    training = {i: audit_step(rows(run / f"rollouts/{i}.jsonl"), method, PROFILES[args.profile][0])
                for i in range(1, step + 1)}
    val = {int(p.stem): audit_step(rows(p), method, 1) for p in (run / "validation").glob("*.jsonl")}
    if step not in val or 0 not in val:
        raise ValueError("Missing initial/final validation")
    metrics = {}
    for attempt in attempts:
        path = attempt / "metrics.jsonl"
        if path.exists():
            for item in rows(path):
                metrics.setdefault(item["step"], {}).update(item["data"])
    ranges = {}
    for name in ("actor/grad_norm", "actor/kl_loss", "actor/entropy", "training/rollout_probs_diff_mean"):
        values = [metrics.get(i, {}).get(name) for i in range(1, step + 1)]
        if any(x is None or not math.isfinite(x) for x in values):
            raise ValueError(f"Missing or nonfinite step metric: {name}")
        ranges[name] = dict(min=min(values), max=max(values), mean=mean(values))
    scope = checkpoint_scope(checkpoint)
    report = dict(profile=args.profile, steps=step, checkpoint=str(checkpoint), update=scope,
                  resumed_from=done["resumed_from"], by_step=training, validation=val, metrics=ranges,
                  generated_train_tokens=sum(s["response_tokens"] for s in training.values()),
                  validation_accuracy_change=val[step]["accuracy"]-val[0]["accuracy"])
    save_json(run / "audit.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("by_step", "validation")}, indent=2))
    if not scope["parameter_update_observed"]:
        raise RuntimeError("All saved LoRA B matrices are zero")


if __name__ == "__main__":
    main()
