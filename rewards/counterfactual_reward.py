"""Counterfactual sensitivity and invariance reward."""

from evaluation.evaluate_accuracy import answer_key


def counterfactual_reward(base, other):
    """Score one explicitly bound original/intervention pair at the same rollout index."""
    kind = other["variant"]
    if (base["variant"] != "original" or kind not in ("relevant", "irrelevant")
            or base["sample_id"] == other["sample_id"] or other["parent_sample_id"] != base["sample_id"]
            or any(base[key] != other[key] for key in
                   ("question", "split", "counterfactual_group", "rollout_index"))):
        raise ValueError("Counterfactual pair identity mismatch")
    same_target = answer_key(base["gold_answer"]) == answer_key(other["gold_answer"])
    if same_target != (kind == "irrelevant"):
        raise ValueError("Intervention disagrees with gold answers")
    correct = int(base["answer_reward"]) + int(other["answer_reward"])
    if kind == "relevant":
        return (0.0, 0.25, 1.0)[correct]
    agree = answer_key(base["parsed_answer"]) == answer_key(other["parsed_answer"])
    return float(correct == 2 and agree)
