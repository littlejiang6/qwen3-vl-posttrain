"""Visual evidence precision, recall, and faithfulness reward."""

from evaluation.evaluate_evidence import score_evidence


def evidence_reward(parsed, gold_ids, visible_ids, *, ordered):
    gold, visible = set(gold_ids), set(visible_ids)
    metrics = score_evidence(parsed["evidence"], gold, visible)
    count = metrics["predicted_evidence_count"]
    # Keep raw F1 within the gold budget. Above it, taper the maximum to zero
    # when the list is as long as the scene, including hallucinated IDs.
    cap = 1.0
    if count > len(gold):
        cap = max(len(visible) - count, 0) / max(len(visible) - len(gold), 1)
    reasons = []
    if not ordered or not parsed["evidence"] or "duplicate_evidence_tag" in parsed["errors"]:
        reasons.append("invalid_section")
    if "duplicate_evidence" in parsed["errors"]:
        reasons.append("duplicate_id")
    if cap == 0:
        reasons.append("excess_count")
    return {**metrics, "evidence_count_cap": cap,
            "evidence_reward": 0.0 if reasons else min(metrics["evidence_f1"], cap),
            "evidence_zero_reasons": reasons}
