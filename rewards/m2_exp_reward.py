"""Cross-rollout expected counterfactual reward and partner-consistency gate (M2-exp-gate).

Eliminates same-index single-rollout pairing noise while preserving cross-variant
anti-overfitting regularization under std-normalized GRPO (norm_adv_by_std_in_grpo=True).
"""

from collections import defaultdict
import math

from evaluation.evaluate_accuracy import answer_key
from rewards.scoring import WEIGHTS, score_completion

M2_EXP_CF_WEIGHT = 0.08
M2_EXP_GATE_ALPHA = 0.35
VARIANTS = {"original", "relevant", "irrelevant"}


def counterfactual_pair_score(base, other):
    """Score one (original, intervention) pair without requiring matching rollout_index."""
    kind = other["variant"]
    if (
        base["variant"] != "original"
        or kind not in ("relevant", "irrelevant")
        or base["sample_id"] == other["sample_id"]
        or other["parent_sample_id"] != base["sample_id"]
        or any(base[key] != other[key] for key in ("question", "split", "counterfactual_group"))
    ):
        raise ValueError("Counterfactual pair identity mismatch")
    same_target = answer_key(base["gold_answer"]) == answer_key(other["gold_answer"])
    if same_target != (kind == "irrelevant"):
        raise ValueError("Intervention disagrees with gold answers")
    correct = int(base["answer_reward"]) + int(other["answer_reward"])
    if kind == "relevant":
        return (0.0, 0.25, 1.0)[correct]
    agree = answer_key(base["parsed_answer"]) == answer_key(other["parsed_answer"])
    return float(correct == 2 and agree)


def partner_gate_value(partner_pass_rate, alpha=M2_EXP_GATE_ALPHA):
    """Map partner expected pass rate in [0, 1] to prompt-level advantage gate in [1-alpha, 1]."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"Gate alpha must be in [0, 1], got {alpha}")
    if not (0.0 - 1e-9 <= partner_pass_rate <= 1.0 + 1e-9):
        raise ValueError(f"Partner pass rate out of [0, 1]: {partner_pass_rate}")
    p = min(max(float(partner_pass_rate), 0.0), 1.0)
    return (1.0 - alpha) + alpha * p


def score_rollouts_m2_exp(
    samples,
    completions,
    *,
    cf_weight=M2_EXP_CF_WEIGHT,
    gate_alpha=M2_EXP_GATE_ALPHA,
):
    """Score rollouts with cross-rollout expected counterfactual reward and partner gate.

    Returns records in completion order. Each record includes:
      - all standard fields from score_completion
      - counterfactual_reward: cross-rollout expected pairwise CF score in [0, 1]
      - cf_partner_pass_rate: partner variant(s) expected answer_reward in [0, 1]
      - cf_partner_gate: (1 - gate_alpha) + gate_alpha * cf_partner_pass_rate
      - total_reward: M1_reward + cf_weight * counterfactual_reward
    """
    if cf_weight < 0.0 or not math.isfinite(cf_weight):
        raise ValueError(f"Invalid cf_weight: {cf_weight}")
    by_id = {}
    expected = defaultdict(set)
    for sample in samples:
        sid, group, variant = (sample[k] for k in ("sample_id", "counterfactual_group", "variant"))
        if sid in by_id or variant in expected[group]:
            raise ValueError(f"Duplicate manifest ID or variant: {sid}")
        by_id[sid] = sample
        expected[group].add(variant)

    records = []
    by_group_variant = defaultdict(lambda: defaultdict(list))
    seen_slots = defaultdict(set)
    for completion in completions:
        sid = completion["sample_id"]
        if sid not in by_id:
            raise ValueError(f"Unknown completion sample ID: {sid}")
        sample = by_id[sid]
        row = score_completion(
            sample,
            **{key: completion[key] for key in ("response", "token_length", "truncated", "rollout_index")},
        )
        slot = row["rollout_index"]
        if slot in seen_slots[sid]:
            raise ValueError("Duplicate completion for sample and rollout index")
        seen_slots[sid].add(slot)
        by_group_variant[row["counterfactual_group"]][row["variant"]].append(row)
        records.append(row)

    for group_id, vmap in by_group_variant.items():
        if vmap.keys() != expected[group_id] or "original" not in vmap or len(vmap) < 2:
            raise ValueError(f"Incomplete counterfactual group: {group_id}")
        slot_counts = {len(rows) for rows in vmap.values()}
        if len(slot_counts) != 1:
            raise ValueError(f"Mismatched rollout counts across variants in group {group_id}: {slot_counts}")
        originals = vmap["original"]
        pass_rate = {
            v: sum(float(r["answer_reward"]) for r in rows) / len(rows)
            for v, rows in vmap.items()
        }
        other_variants = sorted(k for k in vmap if k != "original")

        # Score intervention variants against ALL G original rollouts
        for kind in other_variants:
            p_partner = pass_rate["original"]
            gate = partner_gate_value(p_partner, alpha=gate_alpha)
            for other_row in vmap[kind]:
                exp_cf = sum(counterfactual_pair_score(base_row, other_row) for base_row in originals) / len(originals)
                other_row["counterfactual_reward"] = exp_cf
                other_row["cf_partner_pass_rate"] = p_partner
                other_row["cf_partner_gate"] = gate

        # Score original rollouts against ALL G rollouts of each intervention variant
        p_partner_orig = sum(pass_rate[k] for k in other_variants) / len(other_variants)
        gate_orig = partner_gate_value(p_partner_orig, alpha=gate_alpha)
        for base_row in originals:
            pair_means = {}
            for kind in other_variants:
                others = vmap[kind]
                pair_means[kind] = sum(counterfactual_pair_score(base_row, other_row) for other_row in others) / len(others)
            base_row["pair_rewards"] = pair_means
            base_row["counterfactual_reward"] = sum(pair_means.values()) / len(pair_means)
            base_row["cf_partner_pass_rate"] = p_partner_orig
            base_row["cf_partner_gate"] = gate_orig

    m1_weights = WEIGHTS["M1"]
    for row in records:
        row["method"] = "M2-exp-gate"
        m1_total = sum(weight * row[key] for key, weight in m1_weights.items())
        row["total_reward"] = m1_total + cf_weight * row["counterfactual_reward"]
    return records
