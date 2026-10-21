"""成对汇总有图/无图输出；将答案正确率与证据格式合法率分开报告。"""

from __future__ import annotations

from collections import defaultdict

from evaluation.parse_output import parse_output
from evaluation.record_baseline import answers_match


def _index(rows, expected, mode):
    indexed, successful = {}, set()
    for row in rows:
        sid = row["sample_id"]
        if sid not in expected or sid in successful:
            raise ValueError("Unexpected ID or duplicate successful prediction")
        if row.get("input_mode", "image") != mode:
            raise ValueError(f"Expected {mode} predictions")
        if row.get("status") not in ("ok", "error"):
            raise ValueError("Unknown inference status")
        if row["question"] != expected[sid]["question"]:
            raise ValueError("Prediction question differs from manifest")
        if row["status"] == "ok":
            if not isinstance(row.get("response"), str) or not row.get("model") or not row.get("prompt"):
                raise ValueError("Successful predictions need response, model and prompt for a fair comparison")
            successful.add(sid)
        indexed[sid] = row
    return indexed


def compare_predictions(manifest, image_rows, text_rows):
    expected = {row["sample_id"]: row for row in manifest}
    if not expected or len(expected) != len(manifest):
        raise ValueError("Manifest is empty or has duplicate IDs")
    if any(row.get("split") == "train" for row in manifest):
        raise ValueError("Leakage evaluation requires held-out samples")
    images, texts = _index(image_rows, expected, "image"), _index(text_rows, expected, "text_only")
    records = []
    for sid, gold in expected.items():
        image, text = images.get(sid), texts.get(sid)
        if image and text and image["status"] == text["status"] == "ok":
            if image["model"] != text["model"] or image["prompt"] != text["prompt"]:
                raise ValueError("Paired inference must use the same model and prompt")
        result = {"sample_id": sid, "task_family": gold.get("task_family", "unknown"),
                  "difficulty": gold.get("difficulty"), "variant": gold.get("variant", "original"),
                  "split": gold.get("split", "unknown")}
        for mode, prediction in (("image", image), ("text_only", text)):
            parsed = parse_output(prediction["response"]) if prediction and prediction["status"] == "ok" else None
            answer_valid = bool(parsed and parsed["answer"] and not set(parsed["errors"]) & {
                "empty_answer", "multiple_answers", "duplicate_answer_tag", "missing_answer_tag"})
            correct = bool(answer_valid and answers_match(parsed["answer"], str(gold["answer"]), parsed["answer_unit"]))
            result[mode] = {"available": parsed is not None, "answer_correct": correct,
                            "strict_correct": bool(correct and parsed["parse_success"]),
                            "format_valid": bool(parsed and parsed["parse_success"])}
        records.append(result)

    def summarize(subset):
        count = len(subset)
        metrics = {"count": count}
        for mode in ("image", "text_only"):
            metrics[mode] = {key: sum(row[mode][key] for row in subset) / count
                             for key in ("available", "answer_correct", "strict_correct", "format_valid")}
        metrics["answer_accuracy_gap"] = metrics["image"]["answer_correct"] - metrics["text_only"]["answer_correct"]
        metrics["both_complete"] = all(row[mode]["available"] for row in subset for mode in ("image", "text_only"))
        return metrics

    originals = [row for row in records if row["variant"] == "original"]
    grouped = defaultdict(list)
    for row in originals:
        grouped[(row["split"], row["task_family"], row["difficulty"])].append(row)
    return {"all_variants": summarize(records), "originals": summarize(originals) if originals else None,
            "by_split_family_difficulty_original": [{"split": key[0], "task_family": key[1], "difficulty": key[2],
                                                      **summarize(value)} for key, value in sorted(grouped.items())],
            "note": "answer_correct scores a unique answer tag independently of evidence formatting; missing/errors count wrong. No statistical significance is implied by a positive gap.",
            "records": records}
