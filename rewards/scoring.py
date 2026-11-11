"""Offline scoring of manifest-bound completions. No model or tensor dependencies."""

from collections import defaultdict

from evaluation.parse_output import parse_output
from rewards.answer_reward import answer_reward
from rewards.counterfactual_reward import counterfactual_reward
from rewards.evidence_reward import evidence_reward
from rewards.format_reward import format_reward, has_ordered_sections
from rewards.length_reward import overlong_penalty


# Format and length are shared by B4, M1 and M2. Each row is an independent contrast.
WEIGHTS = {
    "B3": {"answer_reward": 1.0},
    "B4": {"answer_reward": 1.0, "format_reward": 0.05, "overlong_penalty": -0.10},
}
WEIGHTS["M1"] = {**WEIGHTS["B4"], "evidence_reward": 0.30}
WEIGHTS["M2"] = {**WEIGHTS["M1"], "counterfactual_reward": 0.20}


def score_completion(sample, response, *, token_length, truncated, rollout_index=0):
    if type(rollout_index) is not int or rollout_index < 0 or type(truncated) is not bool:
        raise ValueError("Expected a nonnegative rollout index and a boolean truncation flag")
    missing_text = not isinstance(response, str)
    if missing_text:
        response = ""
    parsed = parse_output(response)
    if missing_text:
        parsed["errors"].append("non_text_completion")
    ordered = parsed["parse_success"] or has_ordered_sections(response)
    evidence = evidence_reward(parsed, sample["evidence_object_ids"], sample["object_regions"], ordered=ordered)
    return {
        **{key: sample[key] for key in ("sample_id", "counterfactual_group", "variant", "question", "split")},
        "parent_sample_id": sample.get("parent_sample_id"), "gold_answer": sample["answer"],
        "rollout_index": rollout_index, "parsed_answer": parsed["answer"], "errors": parsed["errors"],
        "format_valid": parsed["parse_success"], "truncated": truncated, "token_length": token_length,
        "answer_reward": answer_reward(parsed, sample["answer"], ordered=ordered, truncated=truncated,
                                       task_family=sample.get("task_family")),
        **evidence, "format_reward": format_reward(parsed, ordered=ordered),
        "overlong_penalty": overlong_penalty(token_length), "counterfactual_reward": None,
    }


def score_rollouts(samples, completions, *, method):
    """Return scores in completion order. M2 requires the declared pair/triple at each index."""
    if method not in WEIGHTS:
        raise ValueError(f"Unknown reward method: {method}")
    by_id = {}
    expected = defaultdict(set)
    for sample in samples:
        sid, group, variant = (sample[k] for k in ("sample_id", "counterfactual_group", "variant"))
        if sid in by_id or variant in expected[group]:
            raise ValueError(f"Duplicate manifest ID or variant: {sid}")
        by_id[sid] = sample
        expected[group].add(variant)
    records, by_group = [], defaultdict(dict)
    for completion in completions:
        sid = completion["sample_id"]
        if sid not in by_id:
            raise ValueError(f"Unknown completion sample ID: {sid}")
        sample = by_id[sid]
        row = score_completion(sample, **{key: completion[key] for key in
                               ("response", "token_length", "truncated", "rollout_index")})
        group = by_group[row["counterfactual_group"], row["rollout_index"]]
        if row["variant"] in group:
            raise ValueError("Duplicate completion for sample and rollout index")
        group[row["variant"]] = row
        records.append(row)
    if method == "M2":
        for (group_id, index), variants in by_group.items():
            if (variants.keys() != expected[group_id] or "original" not in variants or len(variants) < 2):
                raise ValueError(f"Incomplete counterfactual pair at {group_id}/{index}")
            base = variants["original"]
            pairs = {}
            for kind, other in variants.items():
                if kind != "original":
                    pairs[kind] = counterfactual_reward(base, other)
                    other["counterfactual_reward"] = pairs[kind]
            base["pair_rewards"] = pairs
            base["counterfactual_reward"] = sum(pairs.values()) / len(pairs)
    for row in records:
        row["method"] = method
        row["total_reward"] = sum(weight * row[key] for key, weight in WEIGHTS[method].items())
    return records
