"""Set metrics; unknown IDs remain false positives, never silently filtered."""


def score_evidence(prediction, gold, object_ids):
    predicted, target, universe = set(prediction), set(gold), set(object_ids)
    if not target <= universe:
        raise ValueError("Gold evidence references an unknown visible object")
    hits = len(predicted & target)
    # Empty/empty is a complete match; empty predictions with nonempty gold score 0.
    precision = hits / len(predicted) if predicted else float(not target)
    recall = hits / len(target) if target else float(not predicted)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"evidence_precision": precision, "evidence_recall": recall, "evidence_f1": f1,
            "evidence_exact_match": predicted == target, "predicted_evidence_count": len(predicted),
            "all_objects_listed": bool(universe and universe <= predicted),
            "unknown_evidence_ids": sorted(predicted - universe),
            "missing_evidence_ids": sorted(target - predicted), "extra_evidence_ids": sorted(predicted - target)}


def summarize_evidence(records):
    keys = ("evidence_precision", "evidence_recall", "evidence_f1", "evidence_exact_match",
            "predicted_evidence_count", "all_objects_listed")
    return {"count": len(records), **{key: sum(row[key] for row in records) / len(records) if records else None for key in keys},
            "unknown_id_rate": sum(bool(row["unknown_evidence_ids"]) for row in records) / len(records) if records else None}
