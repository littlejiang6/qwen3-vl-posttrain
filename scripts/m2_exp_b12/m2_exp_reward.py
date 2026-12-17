"""M2-exp-gate reward manager: cross-rollout expected CF reward + partner-consistency gate.

Drop-in replacement for GroupRewardManager under verl 0.7.0.
Eliminates same-index single-rollout pairing noise (pure_noise=0, rank_inv=0) while
emitting a prompt-constant partner-consistency gate `cf_partner_gate` in [1-alpha, 1]
that is applied to GRPO advantages inside `train_probe.install_partner_gate`.
"""

from collections import Counter, defaultdict
import json
import math
from statistics import mean

from evaluation.evaluate_accuracy import answer_key
from rewards.scoring import WEIGHTS, score_completion

CF_WEIGHT = 0.08
GATE_ALPHA = 0.35
VARIANTS = {"original", "relevant", "irrelevant"}
EVIDENCE = (
    "evidence_reward",
    "evidence_precision",
    "evidence_recall",
    "evidence_f1",
    "predicted_evidence_count",
    "all_objects_listed",
)
EXTRA_CF_FIELDS = ("counterfactual_reward", "cf_partner_pass_rate", "cf_partner_gate")


def check(condition, message):
    if not condition:
        raise ValueError(message)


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


def partner_gate_value(partner_pass_rate, alpha=GATE_ALPHA):
    check(0.0 <= alpha <= 1.0, f"Gate alpha out of [0, 1]: {alpha}")
    check(-1e-9 <= partner_pass_rate <= 1.0 + 1e-9, f"Partner pass rate out of [0, 1]: {partner_pass_rate}")
    p = min(max(float(partner_pass_rate), 0.0), 1.0)
    return (1.0 - alpha) + alpha * p


def score_rollouts_m2_exp(samples, completions, *, cf_weight=CF_WEIGHT, gate_alpha=GATE_ALPHA):
    """Score rollouts in completion order with cross-rollout expected CF + partner gate."""
    check(cf_weight >= 0.0 and math.isfinite(cf_weight), f"Invalid cf_weight: {cf_weight}")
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
        check(
            vmap.keys() == expected[group_id] and "original" in vmap and len(vmap) >= 2,
            f"Incomplete counterfactual group: {group_id}",
        )
        slot_counts = {len(rows) for rows in vmap.values()}
        check(len(slot_counts) == 1, f"Mismatched rollout counts in group {group_id}: {slot_counts}")
        originals = vmap["original"]
        pass_rate = {
            v: sum(float(r["answer_reward"]) for r in rows) / len(rows)
            for v, rows in vmap.items()
        }
        other_variants = sorted(k for k in vmap if k != "original")

        for kind in other_variants:
            p_partner = pass_rate["original"]
            gate = partner_gate_value(p_partner, alpha=gate_alpha)
            for other_row in vmap[kind]:
                other_row["counterfactual_reward"] = (
                    sum(counterfactual_pair_score(base_row, other_row) for base_row in originals)
                    / len(originals)
                )
                other_row["cf_partner_pass_rate"] = p_partner
                other_row["cf_partner_gate"] = gate

        p_partner_orig = sum(pass_rate[k] for k in other_variants) / len(other_variants)
        gate_orig = partner_gate_value(p_partner_orig, alpha=gate_alpha)
        for base_row in originals:
            pair_means = {}
            for kind in other_variants:
                others = vmap[kind]
                pair_means[kind] = (
                    sum(counterfactual_pair_score(base_row, other_row) for other_row in others)
                    / len(others)
                )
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


def offline_batch(records, method, copies, *, cf_weight=CF_WEIGHT, gate_alpha=GATE_ALPHA):
    """Validate all identities before scoring with M2-exp-gate."""
    check(method == "M2", f"M2ExpGroupRewardManager only supports M2, got {method}")
    samples, completions = {}, []
    slots, variants, batches = defaultdict(set), defaultdict(set), defaultdict(set)
    seen, uid_to_sample, sample_to_uid = set(), {}, {}
    for row in records:
        gold = json.loads(row["gts"])
        sid, gid, variant = gold["sample_id"], gold["counterfactual_group"], gold["variant"]
        uid, cid, index, batch = row["group_uid"], row["completion_uid"], row["rollout_index"], row["sampling_batch"]
        check(gold == samples.setdefault(sid, gold) and sid == row["sample_id"], "Gold/sample mismatch")
        check(row.get("variant", variant) == variant and row.get("counterfactual_group", gid) == gid,
              "Logged pair identity differs")
        check(uid and cid and batch and cid not in seen, "Missing or duplicate completion identity")
        check(uid_to_sample.setdefault(uid, sid) == sid and sample_to_uid.setdefault(sid, uid) == uid,
              "GRPO prompt UID is not one-to-one with sample ID")
        check(type(index) is int and index in range(copies) and index not in slots[sid],
              "Duplicate or invalid rollout slot")
        seen.add(cid)
        slots[sid].add(index)
        variants[gid].add(variant)
        batches[gid].add(batch)
        completions.append(dict(
            sample_id=sid,
            response=row["output"].strip(),
            token_length=row["body_tokens"],
            truncated=bool(row["truncated"]),
            rollout_index=index,
        ))
    check(samples and all(len(s) == copies for s in slots.values()), "Missing rollout slot")
    check(all(v == VARIANTS and len(batches[g]) == 1 for g, v in variants.items()),
          "Incomplete or cross-batch triple")
    check(all(n == 3 for n in Counter(s["counterfactual_group"] for s in samples.values()).values()),
          "Duplicate variant in manifest group")

    result = score_rollouts_m2_exp(
        samples.values(), completions, cf_weight=cf_weight, gate_alpha=gate_alpha
    )
    out = []
    for r in result:
        values = {k: r[k] for k in (*EVIDENCE, *EXTRA_CF_FIELDS)}
        values["score"] = r["total_reward"]
        out.append(values)
    return out


def replay(records, method, copies, *, cf_weight=CF_WEIGHT, gate_alpha=GATE_ALPHA):
    from scripts.audit_stage7 import audit_step
    from training.verl_reward import score_response

    expected = offline_batch(records, method, copies, cf_weight=cf_weight, gate_alpha=gate_alpha)
    base_rows = []
    for row, scores in zip(records, expected, strict=True):
        check(
            all(math.isclose(row[k], val, abs_tol=1e-6) for k, val in scores.items()),
            "M2-exp-gate reward replay failed",
        )
        base = score_response(json.loads(row["gts"]), row["output"].strip(), row["body_tokens"], row["truncated"], "B4")
        base_rows.append(dict(row, score=base["score"]))
    result = audit_step(base_rows, "B4", copies)
    for key in (*EVIDENCE, *EXTRA_CF_FIELDS):
        result[key] = mean(r[key] for r in records)
    pairs = defaultdict(dict)
    for row in records:
        pairs[row["counterfactual_group"], row["rollout_index"]][row["variant"]] = bool(row["answer_reward"])
    result["pair_accuracy"] = mean(
        v["original"] and v[k] for v in pairs.values() for k in ("relevant", "irrelevant")
    )
    return result


class M2ExpGroupRewardManager:
    def __init__(self, tokenizer, num_examine, compute_score, reward_fn_key, method, eos_ids,
                 cf_weight=CF_WEIGHT, gate_alpha=GATE_ALPHA):
        from training.verl_reward import Stage7RewardManager

        self.base = Stage7RewardManager(tokenizer, num_examine, compute_score, reward_fn_key, "B4", eos_ids)
        self.method = method
        self.tokenizer = tokenizer
        self.cf_weight = float(cf_weight)
        self.gate_alpha = float(gate_alpha)

    def __call__(self, data, return_dict=False):
        base = self.base(data, return_dict=True)
        extra = base["reward_extra_info"]
        records, positions = [], []
        for i in range(len(data)):
            item = data[i]
            meta = item.non_tensor_batch
            width = item.batch["prompts"].numel()
            valid = item.batch["attention_mask"][width:].nonzero().flatten()
            positions.append(valid[-1].item())
            text = self.tokenizer.decode(
                item.batch["responses"][valid].tolist(),
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            records.append(dict(
                sample_id=extra["sample_id"][i],
                group_uid=extra["group_uid"][i],
                completion_uid=extra["completion_uid"][i],
                gts=meta["reward_model"]["ground_truth"],
                rollout_index=int(meta["generated_slot"]),
                sampling_batch=str(meta["generated_batch"]),
                output=text,
                body_tokens=extra["body_tokens"][i],
                truncated=extra["truncated"][i],
            ))
        splits = {json.loads(r["gts"])["split"] for r in records}
        check(len(splits) == 1 and splits <= {"train", "validation"}, "Mixed splits")
        check(len({r["sampling_batch"] for r in records}) == 1, "Mixed generation dispatches")
        scores = offline_batch(
            records,
            self.method,
            4 if splits == {"train"} else 1,
            cf_weight=self.cf_weight,
            gate_alpha=self.gate_alpha,
        )
        for k in scores[0]:
            extra[k] = [s[k] for s in scores]
        for k in ("rollout_index", "sampling_batch"):
            extra[k] = [r[k] for r in records]
        reward = base["reward_tensor"]
        for i, pos in enumerate(positions):
            reward[i, pos] = scores[i]["score"]
        return base if return_dict else reward
