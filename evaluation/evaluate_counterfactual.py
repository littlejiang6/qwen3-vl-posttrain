"""Counterfactual metrics over complete manifest triples, including failures."""

from collections import defaultdict

from evaluation.evaluate_accuracy import answer_key


def counterfactual_records(records):
    groups = defaultdict(dict)
    for row in records:
        group, variant = row["counterfactual_group"], row["variant"]
        if variant not in ("original", "relevant", "irrelevant") or variant in groups[group]:
            raise ValueError(f"Unknown or duplicate counterfactual variant in {group}")
        groups[group][variant] = row
    result = []
    for group, variants in sorted(groups.items()):
        if set(variants) != {"original", "relevant", "irrelevant"}:
            raise ValueError(f"Incomplete counterfactual manifest group: {group}")
        base, relevant, irrelevant = [variants[key] for key in ("original", "relevant", "irrelevant")]
        if answer_key(base["gold_answer"]) == answer_key(relevant["gold_answer"]) or answer_key(base["gold_answer"]) != answer_key(irrelevant["gold_answer"]):
            raise ValueError(f"Invalid counterfactual gold answers: {group}")
        for other in (relevant, irrelevant):
            if any(base[key] != other[key] for key in ("question", "split", "task_family", "difficulty")):
                raise ValueError(f"Counterfactual group crosses question or evaluation strata: {group}")

        def agreement(other):
            if not base["answer_valid"] or not other["answer_valid"]:
                return None
            return answer_key(base["parsed"]["answer"]) == answer_key(other["parsed"]["answer"])

        result.append({"counterfactual_group": group, "split": base["split"],
                       "task_family": base["task_family"], "difficulty": base["difficulty"],
                       "relevant_sensitivity": agreement(relevant) is False,
                       "irrelevant_invariance": agreement(irrelevant) is True,
                       "relevant_pair_accuracy": base["exact_match"] and relevant["exact_match"],
                       "irrelevant_pair_accuracy": base["exact_match"] and irrelevant["exact_match"],
                       "triplet_accuracy": all(row["exact_match"] for row in variants.values()),
                       "both_pairs_available": all(row["answer_valid"] for row in variants.values())})
    return result


def summarize_counterfactual(groups):
    keys = ("relevant_sensitivity", "irrelevant_invariance", "relevant_pair_accuracy",
            "irrelevant_pair_accuracy", "triplet_accuracy", "both_pairs_available")
    return {"group_count": len(groups), **{key: sum(row[key] for row in groups) / len(groups) if groups else None for key in keys}}
