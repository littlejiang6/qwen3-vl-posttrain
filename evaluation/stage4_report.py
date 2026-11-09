"""Auditable stage 4 reports from real predictions; no model dependencies."""

from __future__ import annotations

import csv
import html
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from evaluation.bootstrap_ci import bootstrap_ci, paired_bootstrap_ci
from evaluation.evaluate_accuracy import score_answer, summarize_accuracy
from evaluation.evaluate_counterfactual import counterfactual_records, summarize_counterfactual
from evaluation.evaluate_evidence import score_evidence, summarize_evidence
from evaluation.inference_engine import build_prompt, config_digest
from evaluation.parse_output import parse_output
from evaluation.record_baseline import _index_inference, gold_answer, read_jsonl, sha256_file
from evaluation.stage4_protocol import CONDITIONS, load_protocol, relative, write_json, write_rows


ERROR_TYPES = ("visual_reading", "relation", "arithmetic", "multistep_reasoning", "evidence_missing",
               "evidence_excess", "format", "refusal", "truncation", "template_guessing", "other")


def evaluate_rows(manifest, predictions, settings):
    indexed = _index_inference(predictions, {row["sample_id"] for row in manifest})
    records = []
    for index, source in enumerate(manifest, 1):
        prediction = indexed.get(source["sample_id"])
        status = prediction["status"] if prediction else "missing"
        parsed = parse_output(prediction["response"]) if status == "ok" else None
        if parsed and "parsed" in prediction and prediction["parsed"] != parsed:
            raise ValueError("Saved parsed output differs from response")
        evidence = parsed["evidence"] if parsed and not {"missing_evidence_tag", "duplicate_evidence_tag"}.intersection(parsed["errors"]) else []
        answer = score_answer(parsed, gold_answer(source, index), atol=settings["numeric_atol"], rtol=settings["numeric_rtol"])
        observed = []
        if status != "ok":
            observed.append(status if status == "missing" else "inference_error")
        elif not answer["format_valid"]:
            observed.append("format")
        if not answer["exact_match"]:
            observed.append("answer_incorrect")
        evidence_score = score_evidence(evidence, source["evidence_object_ids"], source["object_regions"])
        if evidence_score["missing_evidence_ids"]:
            observed.append("evidence_missing")
        if evidence_score["extra_evidence_ids"]:
            observed.append("evidence_excess")
        if prediction and prediction.get("metrics", {}).get("truncated"):
            observed.append("truncation")
        records.append({**{key: source[key] for key in ("sample_id", "question", "image_path", "split",
                        "task_family", "difficulty", "variant", "counterfactual_group", "evidence_object_ids")},
                        "gold_answer": gold_answer(source, index), "status": status,
                        **answer, **evidence_score, "parsed": parsed, "observed_errors": observed,
                        "inference_record": prediction})
    return records


def clusters(records, key):
    grouped = defaultdict(list)
    for row in records:
        grouped[row["counterfactual_group"]].append(float(row[key]))
    return [grouped[key] for key in sorted(grouped)]


def summarize(records, settings):
    groups = counterfactual_records(records)

    def subset(rows, pairs):
        original = [row for row in rows if row["variant"] == "original"]
        report = {"originals": {"accuracy": summarize_accuracy(original), "evidence": summarize_evidence(original)},
                  "all_variants": {"accuracy": summarize_accuracy(rows), "evidence": summarize_evidence(rows)},
                  "counterfactual": summarize_counterfactual(pairs)}
        if original:
            report["originals"]["exact_match_ci95"] = bootstrap_ci(clusters(original, "exact_match"),
                samples=settings["bootstrap_samples"], seed=settings["seed"])
        return report

    report = subset(records, groups)
    report["all_variants"]["exact_match_ci95"] = bootstrap_ci(clusters(records, "exact_match"),
        samples=settings["bootstrap_samples"], seed=settings["seed"])
    for key in ("relevant_pair_accuracy", "irrelevant_pair_accuracy", "triplet_accuracy"):
        report["counterfactual"][key + "_ci95"] = bootstrap_ci([[float(row[key])] for row in groups],
            samples=settings["bootstrap_samples"], seed=settings["seed"])
    for dimension in ("split", "task_family", "difficulty"):
        report["by_" + dimension] = {str(value): subset([row for row in records if row[dimension] == value],
            [row for row in groups if row[dimension] == value]) for value in sorted({row[dimension] for row in records}, key=str)}
    strata = sorted({(row["split"], row["task_family"], row["difficulty"]) for row in records})
    report["by_split_task_difficulty"] = [{"split": split, "task_family": family, "difficulty": difficulty,
        **subset([row for row in records if (row["split"], row["task_family"], row["difficulty"]) == (split, family, difficulty)],
                 [row for row in groups if (row["split"], row["task_family"], row["difficulty"]) == (split, family, difficulty)])}
        for split, family, difficulty in strata]
    report["status_counts"] = dict(Counter(row["status"] for row in records))
    report["complete"] = all(row["status"] == "ok" for row in records)
    report["observed_error_counts"] = dict(Counter(error for row in records for error in row["observed_errors"]))
    report["parse_error_counts"] = dict(Counter(error for row in records if row["parsed"] for error in row["parsed"]["errors"]))
    return report


def distribution(values):
    values = sorted(values)
    if not values:
        return None
    return {"count": len(values), "min": values[0], "max": values[-1], "mean": sum(values) / len(values),
            "p50": values[(len(values) - 1) // 2], "p95": values[int((len(values) - 1) * .95)]}


def efficiency(records, run):
    metrics = [row["inference_record"].get("metrics", {}) for row in records if row["status"] == "ok"]
    latencies = [item["latency_seconds"] for item in metrics if item.get("latency_seconds") is not None]
    tokens = [item["output_tokens"] for item in metrics if item.get("output_tokens") is not None]
    attempts = run.get("attempt_history", []) + [run]
    wall = sum(item.get("wall_seconds", 0) for item in attempts)
    timed = all(isinstance(item.get("wall_seconds"), (int, float)) for item in attempts)
    gpu_counts = [item.get("environment", {}).get("cuda", {}).get("device_count") for item in attempts]
    peaks = defaultdict(list)
    for item in metrics:
        for device in item.get("cuda_memory", []):
            peaks[str(device["index"])].append(device["peak_allocated_mib"])
    return {"successful_generation_seconds": sum(latencies) if latencies else None,
            "generation_latency_seconds": distribution(latencies), "eval_output_tokens": sum(tokens) if tokens else None,
            "output_tokens_per_second": sum(tokens) / sum(latencies) if len(tokens) == len(latencies) == len(metrics) and sum(latencies) else None,
            "wall_seconds_including_load_and_retries": wall if timed else None,
            "allocated_gpu_hours": sum(item["wall_seconds"] * count for item, count in zip(attempts, gpu_counts)) / 3600
                if timed and all(count is not None for count in gpu_counts) else None,
            "peak_allocated_mib_by_gpu": {key: max(values) for key, values in peaks.items()},
            "visual_tokens": distribution([item["visual_tokens"] for item in metrics if "visual_tokens" in item]),
            "truncation_rate": sum(item["truncated"] for item in metrics) / len(metrics)
                if metrics and all("truncated" in item for item in metrics) else None,
            "attempt_count": len(attempts), "rollout_tokens": None, "gpu_hours_per_accuracy_point": None,
            "note": "GPU hours use visible allocated device count and include recorded load/retry time. Interrupted processes killed before sidecar finalization may have unrecorded cost. Training rollout and improvement cost require later training logs/comparison."}


def validate_predictions(path, manifest, config, *, allow_incomplete=False):
    path = Path(path)
    sidecar = path.with_name(path.stem + ".run.json")
    if not path.exists() or not sidecar.exists():
        if allow_incomplete and not path.exists() and not sidecar.exists():
            return [], None
        raise FileNotFoundError(f"Prediction and .run.json sidecar required: {path}")
    run = json.loads(sidecar.read_text(encoding="utf-8"))
    if config_digest(run["effective_config"]) != config_digest(config) or run["config_digest"] != config_digest(config):
        raise ValueError("Inference configuration differs from frozen protocol")
    if run.get("input", {}).get("sha256") != sha256_file(manifest):
        raise ValueError("Inference used a different manifest")
    inputs = {row["sample_id"]: row for row in read_jsonl(manifest, "condition")}
    rows = read_jsonl(path, "predictions") if path.stat().st_size else []
    _index_inference(rows, set(inputs))
    identity = None
    for row in rows:
        source = inputs[row["sample_id"]]
        if row.get("question") != source["question"] or row.get("config_digest") != config_digest(config):
            raise ValueError("Prediction question/config does not match frozen input")
        if row.get("input_mode") != config["runtime"]["input_mode"]:
            raise ValueError("Prediction input mode does not match frozen condition")
        expected_image = (Path(manifest).parent / source["image_path"]).resolve() if "image_path" in source else None
        if (Path(row["image_path"]).resolve() if row.get("image_path") else None) != expected_image:
            raise ValueError("Prediction image does not match frozen assignment")
        if row["status"] != "ok":
            continue
        if row.get("prompt") != build_prompt(source["question"], config["prompt"]["template"]):
            raise ValueError("Prediction prompt differs from protocol")
        snapshot = row.get("model", {})
        if snapshot.get("adapter") != config["model"].get("adapter"):
            raise ValueError("Prediction adapter identity differs from evaluation binding")
        if snapshot.get("resolved_revision") != config["model"]["revision"] or snapshot.get("name_or_path") != config["model"]["name_or_path"]:
            raise ValueError("Prediction model identity differs from protocol")
        if not snapshot.get("processor", {}).get("chat_template_sha256"):
            raise ValueError("Processor/template snapshot required")
        current = {key: snapshot.get(key) for key in ("name_or_path", "resolved_revision", "processor", "generation_defaults", "adapter")}
        if identity is not None and current != identity:
            raise ValueError("Model/processor/stop configuration changed within one run")
        identity = current
    run["verified_identity"] = identity
    return rows, run


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fields} for row in rows)


def review_samples(records, count, seed):
    """Seeded round robin over split/task/difficulty/variant, including successes."""
    strata = defaultdict(list)
    for row in records:
        if row["status"] == "ok":
            strata[(row["split"], row["task_family"], row["difficulty"], row["variant"])].append(row)
    rng, selected = random.Random(seed), []
    queues = [strata[key] for key in sorted(strata)]
    for queue in queues:
        rng.shuffle(queue)
    rng.shuffle(queues)
    while queues and len(selected) < count:
        for queue in queues:
            if len(selected) < count:
                selected.append(queue.pop())
        queues = [queue for queue in queues if queue]
    return selected


def read_reviews(path, expected):
    if path is None:
        return {}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    result = {}
    for row in rows:
        sid = row.get("sample_id")
        if sid not in expected or sid in result:
            raise ValueError("Review contains an unknown/duplicate sample ID")
        if row.get("reviewed", "").strip().lower() not in ("", "false", "0", "true", "1"):
            raise ValueError("reviewed must be true/false")
        reviewed = row.get("reviewed", "").strip().lower() in ("true", "1")
        categories = [value.strip() for value in row.get("error_types", "").split(";") if value.strip()]
        if set(categories) - set(ERROR_TYPES):
            raise ValueError("Unknown manual error category")
        if reviewed and (not row.get("reviewer", "").strip() or expected[sid]["status"] != "ok"):
            raise ValueError("Reviewed samples require a reviewer and a successful inference")
        result[sid] = {"reviewed": reviewed, "reviewer": row.get("reviewer", ""),
                       "error_types": categories, "notes": row.get("notes", "")}
    return result


def write_report(protocol_path, predictions_dir, output_dir, *, reviews_path=None, allow_incomplete=False):
    protocol_path, predictions_dir, root = Path(protocol_path).resolve(), Path(predictions_dir).resolve(), Path(output_dir).resolve()
    if root.exists():
        raise FileExistsError(f"Report already exists: {root}")
    protocol, manifest = load_protocol(protocol_path)
    binding = json.loads((predictions_dir / "evaluation_binding.json").read_text(encoding="utf-8"))
    if binding["protocol_sha256"] != sha256_file(protocol_path):
        raise ValueError("Predictions belong to another protocol")
    settings, condition_records, conditions, inputs, identities = protocol["settings"], {}, {}, {}, []
    for condition in CONDITIONS:
        config = json.loads((protocol_path.parent / f"{condition}.config.json").read_text(encoding="utf-8"))
        if binding.get("adapter"):
            from evaluation.adapters import verify_adapter
            config["model"]["adapter"] = binding["adapter"]
            verify_adapter(config)
        path = predictions_dir / condition / "predictions.jsonl"
        rows, run = validate_predictions(path, protocol_path.parent / f"{condition}.jsonl", config, allow_incomplete=allow_incomplete)
        if run is None:
            conditions[condition] = None
            continue
        records = evaluate_rows(manifest, rows, settings)
        condition_records[condition] = records
        conditions[condition] = {**summarize(records, settings), "efficiency": efficiency(records, run)}
        inputs[condition] = {"predictions_sha256": sha256_file(path), "sidecar_sha256": sha256_file(path.with_name("predictions.run.json"))}
        if run["verified_identity"]:
            identities.append(run["verified_identity"])
    if identities and any(identity != identities[0] for identity in identities[1:]):
        raise ValueError("Model/processor/stop defaults differ between controls")
    if "image" not in condition_records:
        raise ValueError("Normal-image predictions are required")
    records = condition_records["image"]
    reviews = read_reviews(reviews_path, {row["sample_id"]: row for row in records})
    for row in records:
        row["manual_review"] = reviews.get(row["sample_id"])
    reviewed = sum(row["reviewed"] for row in reviews.values())
    complete = all(conditions[key] and conditions[key]["complete"] for key in CONDITIONS)
    report = {"schema": "stage4-v1", "created_at": datetime.now(timezone.utc).isoformat(),
              "protocol_sha256": sha256_file(protocol_path), "evaluation_binding": binding,
              "model_identity": identities[0] if identities else None, "settings": settings, "input_hashes": inputs,
              "reviews_sha256": sha256_file(reviews_path) if reviews_path else None,
              "conditions": conditions, "image_drop": {"alias_of": "text_only", "reason": "Both remove the image while preserving identical text; share one inference run."},
              "manual_review": {"required": settings["review_count"], "reviewed": reviewed,
                                "error_type_counts": dict(Counter(category for row in reviews.values() if row["reviewed"] for category in row["error_types"]))},
              "acceptance": {"inference_complete": bool(complete), "manual_review_complete": reviewed >= settings["review_count"],
                             "stage4_complete": bool(complete and reviewed >= settings["review_count"])},
              "visual_dependence": {}}
    for control in ("text_only", "random_image"):
        if control not in condition_records:
            report["visual_dependence"][control] = None
            continue
        image_originals = [row for row in records if row["variant"] == "original"]
        control_originals = [row for row in condition_records[control] if row["variant"] == "original"]
        report["visual_dependence"][control] = {
            "image_minus_control_exact_match_ci95": paired_bootstrap_ci(clusters(image_originals, "exact_match"),
                clusters(control_originals, "exact_match"), samples=settings["bootstrap_samples"], seed=settings["seed"])}
    root.mkdir(parents=True)
    for condition, scored in condition_records.items():
        write_rows(root / f"{condition}.records.jsonl", scored)
    write_json(root / "metrics.json", report)
    errors = [{**row, "observed_errors": ";".join(row["observed_errors"]),
               "response": row["inference_record"].get("response", "") if row["inference_record"] else ""}
              for row in records if row["observed_errors"]]
    write_csv(root / "errors.csv", errors, ("sample_id", "split", "task_family", "difficulty", "variant", "gold_answer", "observed_errors", "response"))
    selected = review_samples(records, settings["review_count"], settings["seed"])
    review_rows = [{"sample_id": row["sample_id"], "split": row["split"], "task_family": row["task_family"],
                    "difficulty": row["difficulty"], "gold_answer": row["gold_answer"],
                    "reviewed": "", "reviewer": "", "error_types": "", "notes": ""} for row in selected]
    write_csv(root / "b1_review_filled.csv", review_rows, ("sample_id", "split", "task_family", "difficulty", "gold_answer", "reviewed", "reviewer", "error_types", "notes"))
    examples = root / "examples"
    examples.mkdir()
    cards = []
    for row in selected:
        image = (protocol_path.parent / row["image_path"]).resolve()
        cards.append(f'<article><h2>{html.escape(row["sample_id"])}</h2><img src="{html.escape(relative(image, examples), quote=True)}">'
                     f'<p>{html.escape(row["question"])}</p><p>Gold: {html.escape(row["gold_answer"])}; evidence: {html.escape(str(row["evidence_object_ids"]))}</p>'
                     f'<pre>{html.escape(row["inference_record"]["response"])}</pre><p>Observed: {html.escape(str(row["observed_errors"]))}</p></article>')
    (examples / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Stage 4 review</title><style>body{max-width:1000px;margin:24px auto;font-family:sans-serif}img{max-width:100%}pre{white-space:pre-wrap}article{border-bottom:1px solid #ccc;padding:24px}</style>' + "".join(cards), encoding="utf-8")
    lines = ["# Stage 4 evaluation", "", "Primary population: original questions; variants and pairs reported separately.", "",
             "| Condition | Original EM | Strict EM | Evidence F1 | Relevant pair | Irrelevant pair |", "|---|---:|---:|---:|---:|---:|"]
    for name, value in conditions.items():
        if value is None:
            lines.append(f"| {name} | pending | pending | pending | pending | pending |")
        else:
            accuracy, evidence, pairs = value["originals"]["accuracy"], value["originals"]["evidence"], value["counterfactual"]
            lines.append(f'| {name} | {accuracy["exact_match"]:.4f} | {accuracy["strict_exact_match"]:.4f} | {evidence["evidence_f1"]:.4f} | {pairs["relevant_pair_accuracy"]:.4f} | {pairs["irrelevant_pair_accuracy"]:.4f} |')
    lines += ["", f"Inference complete: {bool(complete)}. Human reviews: {reviewed}/{settings['review_count']}.",
              "", "image-drop shares text-only predictions. A positive gap alone does not establish statistical significance or causal faithfulness.",
              "", "Automatic errors record observable symptoms. Visual reading, reasoning, refusal and template guessing require human review.",
              "", "See metrics.json for denominators, task/difficulty/split breakdowns, group bootstrap intervals and efficiency."]
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
