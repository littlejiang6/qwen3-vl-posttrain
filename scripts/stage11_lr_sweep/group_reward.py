"""Score a complete original/relevant/irrelevant batch in its returned completion order."""
from collections import Counter, defaultdict
import json
import math
from statistics import mean

from rewards.scoring import score_rollouts

VARIANTS = {"original", "relevant", "irrelevant"}
EVIDENCE = ("evidence_reward", "evidence_precision", "evidence_recall", "evidence_f1",
            "predicted_evidence_count", "all_objects_listed")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def offline_batch(records, method, copies):
    """Validate all identities before scoring. Indexes originate before generation dispatch."""
    samples, completions = {}, []
    slots, variants, batches = defaultdict(set), defaultdict(set), defaultdict(set)
    seen, uid_to_sample, sample_to_uid = set(), {}, {}
    for row in records:
        gold = json.loads(row["gts"])
        sid, gid, variant = gold["sample_id"], gold["counterfactual_group"], gold["variant"]
        uid, cid, index, batch = row["group_uid"], row["completion_uid"], row["rollout_index"], row["sampling_batch"]
        check(gold == samples.setdefault(sid, gold) and sid == row["sample_id"], "Gold/sample mismatch")
        check(row.get("variant",variant) == variant and row.get("counterfactual_group",gid) == gid, "Logged pair identity differs")
        check(uid and cid and batch and cid not in seen, "Missing or duplicate completion identity")
        check(uid_to_sample.setdefault(uid, sid) == sid and sample_to_uid.setdefault(sid, uid) == uid,
              "GRPO prompt UID is not one-to-one with sample ID")
        check(type(index) is int and index in range(copies) and index not in slots[sid], "Duplicate or invalid rollout slot")
        seen.add(cid)
        slots[sid].add(index)
        variants[gid].add(variant)
        batches[gid].add(batch)
        completions.append(dict(sample_id=sid, response=row["output"].strip(), token_length=row["body_tokens"],
                                truncated=bool(row["truncated"]), rollout_index=index))
    check(samples and all(len(s) == copies for s in slots.values()), "Missing rollout slot")
    check(all(v == VARIANTS and len(batches[g]) == 1 for g,v in variants.items()), "Incomplete or cross-batch triple")
    check(all(n == 3 for n in Counter(s["counterfactual_group"] for s in samples.values()).values()),
          "Duplicate variant in manifest group")
    # Always compute paired diagnostics with the validated stage-six scorer. Only M2 uses them for training.
    from rewards.scoring import WEIGHTS
    result = score_rollouts(samples.values(), completions, method="M2")
    out = []
    for r in result:
        values = {k:r[k] for k in (*EVIDENCE, "counterfactual_reward")}
        values["score"] = sum(w*r[k] for k,w in WEIGHTS[method].items())
        out.append(values)
    return out


def replay(records, method, copies):
    from scripts.audit_stage7 import audit_step
    from training.verl_reward import score_response
    expected = offline_batch(records, method, copies)
    base_rows = []
    for row, scores in zip(records, expected, strict=True):
        check(all(math.isclose(row[k], val, abs_tol=1e-6) for k,val in scores.items()), "Grouped reward replay failed")
        base = score_response(json.loads(row["gts"]), row["output"].strip(), row["body_tokens"], row["truncated"], "B4")
        base_rows.append(dict(row, score=base["score"]))
    result = audit_step(base_rows, "B4", copies)
    for key in (*EVIDENCE, "counterfactual_reward"):
        result[key] = mean(r[key] for r in records)
    pairs = defaultdict(dict)
    for row in records:
        pairs[row["counterfactual_group"],row["rollout_index"]][row["variant"]] = bool(row["answer_reward"])
    result["pair_accuracy"] = mean(v["original"] and v[k] for v in pairs.values() for k in ("relevant","irrelevant"))
    return result


class GroupRewardManager:
    def __init__(self, tokenizer, num_examine, compute_score, reward_fn_key, method, eos_ids):
        from training.verl_reward import Stage7RewardManager
        self.base = Stage7RewardManager(tokenizer, num_examine, compute_score, reward_fn_key, "B4", eos_ids)
        self.method = method
        self.tokenizer = tokenizer

    def __call__(self, data, return_dict=False):
        # Pinned manager checks decoded prompt, pixels, generated sample/UID and terminal response position.
        base = self.base(data, return_dict=True)
        extra = base["reward_extra_info"]
        records, positions = [], []
        for i in range(len(data)):
            item = data[i]
            meta = item.non_tensor_batch
            width = item.batch["prompts"].numel()
            valid = item.batch["attention_mask"][width:].nonzero().flatten()
            positions.append(valid[-1].item())
            text = self.tokenizer.decode(item.batch["responses"][valid].tolist(), skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)
            records.append(dict(sample_id=extra["sample_id"][i], group_uid=extra["group_uid"][i],
                                completion_uid=extra["completion_uid"][i], gts=meta["reward_model"]["ground_truth"],
                                rollout_index=int(meta["generated_slot"]), sampling_batch=str(meta["generated_batch"]),
                                output=text, body_tokens=extra["body_tokens"][i], truncated=extra["truncated"][i]))
        splits = {json.loads(r["gts"])["split"] for r in records}
        check(len(splits) == 1 and splits <= {"train","validation"}, "Mixed splits")
        check(len({r["sampling_batch"] for r in records}) == 1, "Mixed generation dispatches")
        scores = offline_batch(records, self.method, 4 if splits == {"train"} else 1)
        for k in scores[0]:
            extra[k] = [s[k] for s in scores]
        for k in ("rollout_index","sampling_batch"):
            extra[k] = [r[k] for r in records]
        reward = base["reward_tensor"]
        for i, pos in enumerate(positions):
            reward[i,pos] = scores[i]["score"]
        return base if return_dict else reward
