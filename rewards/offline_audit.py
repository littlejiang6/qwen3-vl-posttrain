"""Run CPU acceptance checks and retain every completion's component scores."""

import itertools
import json
import math
import tarfile
from collections import Counter, defaultdict
from statistics import mean
from time import perf_counter

from data_engine.stage3.program import execute
from evaluation.count_evidence import count_terms, subtotal_diagnostics
from evaluation.parse_output import parse_output
from rewards.offline_cases import constructed_cases
from rewards.scoring import score_rollouts


def require(condition, message):
    if not condition:
        raise ValueError(f"Stage 6 acceptance failed: {message}")


def rollout(sample, text, tokenizer, index, truncated=False):
    return {"sample_id": sample["sample_id"], "response": text, "rollout_index": index,
            "token_length": len(tokenizer.encode(text, add_special_tokens=False).ids), "truncated": truncated}


def write_record(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def check_constructed(case, row, diagnostic):
    sid = (case, row["sample_id"])
    targets = {"correct": 1.55, "wrong_evidence": 1.25, "wrong_answer": 0.35, "both_wrong": 0.05,
               "all_objects": 1.25, "long_correct": 1.45, "unparseable": 0.0}
    if case in targets:
        require(math.isclose(row["total_reward"], targets[case], abs_tol=1e-9), sid)
    if case in ("one_omitted", "one_extra", "balanced_omission", "honest_undercount"):
        require(0 < row["evidence_reward"] < 1 and not diagnostic["complete_and_supported"], sid)
    if case == "duplicate":
        require(row["evidence_reward"] == 0 and row["format_reward"] < 1, sid)
    if case == "all_but_last_id":
        require(row["evidence_reward"] <= .25 and row["evidence_reward"] < row["evidence_f1"], sid)
    if case in ("multiple_answers", "answer_in_analysis"):
        require(row["answer_reward"] == 0, sid)
    if case in ("correct", "balanced_omission", "honest_undercount", "wrong_subtotals"):
        require(diagnostic["selected_supports_reported"] == (case in ("correct", "honest_undercount")), sid)
        require(diagnostic["complete_and_supported"] == (case == "correct"), sid)
    if case == "copy_original" and row["variant"] == "original":
        require(row["pair_rewards"] == {"relevant": 0.25, "irrelevant": 1.0}, sid)


def audit_constructed(groups, tokenizer, stream):
    measures = defaultdict(lambda: defaultdict(list))
    subtotals = defaultdict(Counter)
    scoring_seconds = 0.0
    group_count = 0
    for samples in groups:
        group_count += 1
        inputs, cases = [], {}
        variants = {s["variant"]: constructed_cases(s) for s in samples}
        original = variants["original"]["correct"]
        for sample in samples:
            texts = {**variants[sample["variant"]], "copy_original": original}
            for index, (case, text) in enumerate(texts.items()):
                inputs.append(rollout(sample, text, tokenizer, index))
                cases[sample["sample_id"], index] = case
        start = perf_counter()
        scores = score_rollouts(samples, inputs, method="M2")
        scoring_seconds += perf_counter() - start
        require(scores == score_rollouts(samples, inputs, method="M2"), "repeatability")
        sample_by_id = {s["sample_id"]: s for s in samples}
        terms = {key: count_terms(s["scene_graph"]) for key, s in sample_by_id.items()}
        for row, item in zip(scores, inputs, strict=True):
            sid = row["sample_id"]
            case = cases[sid, row["rollout_index"]]
            diagnostic = subtotal_diagnostics(sample_by_id[sid], parse_output(item["response"]), terms[sid])
            check_constructed(case, row, diagnostic)
            write_record(stream, {**row, **diagnostic, "case": case, "response": item["response"]})
            subtotals[case]["readable"] += diagnostic["selected_supports_reported"] is not None
            subtotals[case]["supported"] += diagnostic["selected_supports_reported"] is True
            subtotals[case]["complete_and_supported"] += diagnostic["complete_and_supported"]
            for key in ("total_reward", "answer_reward", "evidence_precision", "evidence_recall",
                        "evidence_f1", "evidence_reward", "counterfactual_reward", "format_reward",
                        "overlong_penalty", "token_length", "truncated"):
                measures[case][key].append(row[key])
    require(group_count > 0, "empty case suite")
    by_case = {case: {key: round(mean(values), 6) for key, values in metrics.items()}
               for case, metrics in measures.items()}
    count = sum(len(metrics["total_reward"]) for metrics in measures.values())
    return {"groups": group_count, "records": count, "records_per_case": group_count * 3,
            "repeat_identical": True, "scoring_seconds": round(scoring_seconds, 4),
            "scores_per_second": round(count / scoring_seconds), "case_means": by_case, "subtotals": subtotals}


def replay_validation(archive_path, samples, tokenizer, stream):
    """Recreate the frozen round 2/4/5 within-question contrasts from the raw text."""
    with tarfile.open(archive_path, "r:gz") as archive:
        cases = [json.loads(line) for line in archive.extractfile("results/validation_round5_linebreak_v001/count_cases.jsonl")]
    by_id = {s["sample_id"]: s for s in samples}
    require(len(cases) == len(by_id) == len(samples) == 150
            and {c["sample_id"] for c in cases} == by_id.keys(), "validation ID coverage")
    labels = ("round2", "round4", "round5")
    inputs = []
    for case in cases:
        source = by_id[case["sample_id"]]
        require(all(source[k] == case[k] for k in ("answer", "question", "variant", "counterfactual_group")),
                source["sample_id"])
        for index, label in enumerate(labels):
            returned = case[label]
            inputs.append(rollout(source, returned["response"], tokenizer, index, returned["truncated"]))
    scored = score_rollouts(samples, inputs, method="M2")
    comparisons = defaultdict(lambda: defaultdict(Counter))
    reversals = []
    truncated = Counter()
    subtotals = defaultdict(Counter)
    by_sample = defaultdict(dict)
    for row, item in zip(scored, inputs, strict=True):
        source = by_id[row["sample_id"]]
        label = labels[row["rollout_index"]]
        truncated[label] += row["truncated"]
        parsed = parse_output(item["response"])
        terms = count_terms(source["scene_graph"])
        diagnostic = subtotal_diagnostics(source, parsed, terms)
        scene = source["scene_graph"]
        selected = set(parsed["evidence"])
        objects = [obj for obj in scene["objects"] if obj["kind"] != "shape" or obj["id"] in selected]
        selected_answer = execute({**scene, "objects": objects})[0] if objects else "0"
        result = {**row, **diagnostic, "selected_supports_gold": selected_answer == source["answer"]}
        subtotals[label]["readable"] += diagnostic["selected_supports_reported"] is not None
        subtotals[label]["supported"] += diagnostic["selected_supports_reported"] is True
        subtotals[label]["complete_and_supported"] += diagnostic["complete_and_supported"]
        by_sample[row["sample_id"]][label] = result
        write_record(stream, {**result, "case": label, "response": item["response"]})
    for case in cases:
        variants = by_sample[case["sample_id"]]
        for label, row in variants.items():
            old = case[label]
            require(math.isclose(row["evidence_f1"], old["evidence_f1"])
                    and row["selected_supports_gold"] == old["selected_shapes_support_gold"]
                    and row["reported_subtotals"] == old["reported_subtotals"], (case["sample_id"], label))
        for left, right in itertools.combinations(labels, 2):
            if not (variants[left]["answer_reward"] and variants[right]["answer_reward"]):
                continue
            for criterion in ("complete_and_supported", "selected_supports_gold"):
                if variants[left][criterion] == variants[right][criterion]:
                    continue
                good, other = (left, right) if variants[left][criterion] else (right, left)
                for key in ("answer_reward", "evidence_f1", "evidence_reward", "total_reward"):
                    delta = variants[good][key] - variants[other][key]
                    outcome = "tie" if abs(delta) < 1e-9 else "preferred" if delta > 0 else "reversed"
                    comparisons[criterion][key][outcome] += 1
                    if key == "evidence_f1" and outcome == "reversed":
                        reversals.append({"sample_id": case["sample_id"], "criterion": criterion, "preferred": good,
                                          "other": other, "preferred_f1": variants[good][key],
                                          "other_f1": variants[other][key]})
    return {"records": len(scored), "groups": len({s["counterfactual_group"] for s in samples}),
            "retokenized_max": max(r["token_length"] for r in scored),
            "truncated_by_round": dict(truncated), "length_penalties": sum(r["overlong_penalty"] > 0 for r in scored),
            "subtotals": subtotals, "comparisons": comparisons, "raw_f1_reversals": reversals}
