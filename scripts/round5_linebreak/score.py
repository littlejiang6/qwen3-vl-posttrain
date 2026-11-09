"""Score frozen validation predictions and retain all paired count responses."""

import argparse
import copy
import json
import re
import unicodedata
from pathlib import Path

from data_engine.config import COLOR_NAMES, SHAPE_NAMES
from data_engine.stage3.program import execute
from evaluation.adapters import adapter_identity
from evaluation.record_baseline import read_jsonl, sha256_file
from evaluation.stage4_report import evaluate_rows, validate_predictions

ROOT = Path.cwd()
BUNDLE = Path(__file__).resolve().parent
LOCATIONS = {
    "round2": ("validation_round2_v001", "qwen3vl4b_sft_round2_lora_v001"),
    "round4": ("validation_round4_ordered_v001", "qwen3vl4b_sft_round4_ordered_v001"),
    "round5": ("validation_round5_linebreak_v001", "qwen3vl4b_sft_round5_linebreak_v001"),
}
LABELS = {"round2": "第二轮", "round4": "第四轮", "round5": "第五轮"}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_results(labels):
    gold = read_jsonl(ROOT / "datasets/generated/stage3_train7200_v002/splits/validation.jsonl", "validation")
    if len(gold) != 600 or len({r["sample_id"] for r in gold}) != 600 or any(r["split"] != "validation" for r in gold):
        raise ValueError("Expected the complete frozen validation split")
    inputs = ROOT / "results/validation_round2_v001/inputs.jsonl"
    assigned = {r["sample_id"]: r for r in read_jsonl(inputs, "inputs")}
    if len(assigned) != 600 or set(assigned) != {r["sample_id"] for r in gold}:
        raise ValueError("Validation inputs differ from gold IDs")
    manifest = ROOT / "datasets/generated/stage3_train7200_v002/splits/validation.jsonl"
    for source in gold:
        row = assigned[source["sample_id"]]
        image = (inputs.parent / row["image_path"]).resolve()
        if (row["question"] != source["question"] or image != (manifest.parent / source["image_path"]).resolve()
                or sha256_file(image) != source["image_sha256"]):
            raise ValueError("Validation question/image differs from the frozen source")
    base = json.loads((BUNDLE / "validation.json").read_text(encoding="utf-8"))
    results, identities = {}, {"inputs": sha256_file(inputs)}
    processor_identity = None
    for label in labels:
        folder, model = LOCATIONS[label]
        location = ROOT / "results" / folder
        config = copy.deepcopy(base)
        config["model"]["adapter"] = adapter_identity(ROOT / "outputs" / model / "final_adapter", config)
        path = location / "predictions_256.jsonl"
        predictions, run = validate_predictions(path, inputs, config)
        records = evaluate_rows(gold, predictions, {"numeric_atol": 0, "numeric_rtol": 0})
        if any(r["status"] != "ok" for r in records):
            raise ValueError(f"Incomplete validation for {label}")
        identity = {k: run["verified_identity"][k] for k in ("processor", "generation_defaults")}
        if processor_identity is not None and identity != processor_identity:
            raise ValueError("Processor or generation defaults differ between rounds")
        processor_identity = identity
        identities[label] = {"predictions_sha256": sha256_file(path),
                             "sidecar_sha256": sha256_file(path.with_name("predictions_256.run.json")),
                             "adapter": config["model"]["adapter"]}
        results[label] = records
    return gold, results, identities


def summary(rows):
    result = {}
    originals = [r for r in rows if r["variant"] == "original"]
    for family in ["all", *sorted({r["task_family"] for r in originals})]:
        part = [r for r in originals if family == "all" or r["task_family"] == family]
        result[family] = dict(records=len(part), answer=sum(r["exact_match"] for r in part),
            evidence_exact=sum(r["evidence_exact_match"] for r in part),
            both=sum(r["exact_match"] and r["evidence_exact_match"] for r in part),
            format_valid=sum(r["format_valid"] for r in part),
            mean_evidence_f1=sum(r["evidence_f1"] for r in part) / len(part))
    result["all_variants"] = dict(records=len(rows), answer=sum(r["exact_match"] for r in rows),
        evidence_exact=sum(r["evidence_exact_match"] for r in rows),
        both=sum(r["exact_match"] and r["evidence_exact_match"] for r in rows),
        format_valid=sum(r["format_valid"] for r in rows),
        mean_evidence_f1=sum(r["evidence_f1"] for r in rows) / len(rows),
        truncated=sum(r["inference_record"]["metrics"]["truncated"] for r in rows),
        truncated_in_evidence=sum(r["inference_record"]["metrics"]["truncated"]
            and "<evidence>" in r["inference_record"]["response"].lower()
            and "</evidence>" not in r["inference_record"]["response"].lower() for r in rows))
    return result


def count_detail(record, source):
    scene = source["scene_graph"]
    program = scene["program"]
    nodes = [program] if program["op"] == "count" else [program["left"], program["right"]]
    terms = []
    for node in nodes:
        value, ids = execute(scene, node)
        terms.append(dict(category=COLOR_NAMES[node["color"]] + SHAPE_NAMES[node["shape"]],
                          subtotal=int(value), ids=[oid for oid in ids if oid != node.get("region")]))
    parsed = record["parsed"]
    analysis = unicodedata.normalize("NFKC", parsed["analysis"])
    reported = []
    for term in terms:
        matches = re.findall(re.escape(term["category"]) + r"\s*(?:有|为|共|为数)?\s*(\d+)\s*个", analysis)
        reported.append(int(matches[0]) if len(matches) == 1 else None)
    selected = set(parsed["evidence"])
    filtered = dict(scene, objects=[o for o in scene["objects"] if o["kind"] != "shape" or o["id"] in selected])
    selected_answer = execute(filtered)[0] if filtered["objects"] else "0"
    grouped = None
    correctly_split = None
    if len(terms) == 2:
        ranks = {oid: rank for rank, term in enumerate(terms, 1) for oid in term["ids"]}
        regions = {node.get("region") for node in nodes} - {None}
        ranks.update({oid: 0 for oid in regions})
        sequence = [ranks.get(oid, -1) for oid in parsed["evidence"]]
        grouped = record["evidence_exact_match"] and sequence == sorted(sequence) and len(sequence) == len(selected)
        block = re.search(r"<evidence>\s*\n?(.*?)</evidence>", record["inference_record"]["response"], re.S | re.I)
        lines = block.group(1).strip().splitlines() if block else []
        line_ids = [re.findall(r"\bo\d+\b", line) for line in lines]
        expected_first = set(terms[0]["ids"]) | regions
        correctly_split = bool(grouped and len(line_ids) == 2 and set(line_ids[0]) == expected_first
                               and set(line_ids[1]) == set(terms[1]["ids"]))
    readable = None not in reported
    return dict(answer_correct=record["exact_match"], evidence_exact=record["evidence_exact_match"],
        both=record["exact_match"] and record["evidence_exact_match"],
        exact_evidence_wrong_answer=record["evidence_exact_match"] and not record["exact_match"],
        selected_shapes_answer=selected_answer, selected_shapes_support_gold=selected_answer == source["answer"],
        correct_answer_unsupported_by_selected_shapes=record["exact_match"] and selected_answer != source["answer"],
        terms=terms, reported_subtotals=reported, subtotals_readable=readable,
        subtotals_correct=reported == [t["subtotal"] for t in terms] if readable else None,
        two_categories=len(terms) == 2, grouped_in_question_order=grouped, correctly_split=correctly_split,
        format_valid=record["format_valid"], evidence_f1=record["evidence_f1"],
        truncated=record["inference_record"]["metrics"]["truncated"],
        response=record["inference_record"]["response"])


def count_summary(cases, label):
    details = [c[label] for c in cases]
    keys = ("answer_correct", "evidence_exact", "both", "exact_evidence_wrong_answer",
            "correct_answer_unsupported_by_selected_shapes", "subtotals_readable", "two_categories")
    result = {key: sum(bool(d[key]) for d in details) for key in keys}
    result.update(records=len(details), selected_shapes_do_not_support_gold=sum(not d["selected_shapes_support_gold"] for d in details),
        subtotals_correct=sum(d["subtotals_correct"] is True for d in details),
        grouped_in_question_order=sum(d["grouped_in_question_order"] is True for d in details),
        correctly_split=sum(d["correctly_split"] is True for d in details),
        exact_evidence_wrong_answer_groups=len({c["counterfactual_group"] for c in cases if c[label]["exact_evidence_wrong_answer"]}))
    return result


def transitions(cases, baseline, key):
    fixed = [c for c in cases if not c[baseline][key] and c["round5"][key]]
    lost = [c for c in cases if c[baseline][key] and not c["round5"][key]]
    return dict(fixed=len(fixed), fixed_groups=len({c["counterfactual_group"] for c in fixed}),
                new_errors=len(lost), new_error_groups=len({c["counterfactual_group"] for c in lost}),
                fixed_ids=[c["sample_id"] for c in fixed], new_error_ids=[c["sample_id"] for c in lost])


def report_markdown(result, cases):
    labels = list(result["rounds"])
    lines = ["# 第五轮 validation 评分", "", "| 指标 | " + " | ".join(LABELS[l] for l in labels) + " |",
             "|---|" + "---:|" * len(labels)]
    for family, name in (("all", "全部原题"), ("count_by_color_shape", "计数原题"),
                         ("spatial_relation", "空间原题"), ("supplementary_angle", "补角原题"),
                         ("visual_arithmetic", "视觉算术原题")):
        for key, text in (("answer", "答对"), ("evidence_exact", "证据全对"), ("both", "两项都对"),
                          ("format_valid", "格式通过"), ("mean_evidence_f1", "平均证据 F1")):
            values = []
            for label in labels:
                item = result["rounds"][label][family]
                values.append(f"{item[key]:.4f}" if key == "mean_evidence_f1" else f"{item[key]}/{item['records']}")
            lines.append(f"| {name}{text} | " + " | ".join(values) + " |")
    for key, name in (("format_valid", "全变体格式通过 / 600"), ("truncated", "全变体截断 / 600"), ("truncated_in_evidence", "证据段截断 / 600")):
        lines.append(f"| {name} | " + " | ".join(str(result["rounds"][l]["all_variants"][key]) for l in labels) + " |")
    lines.append("| 全变体平均证据 F1 | " + " | ".join(f"{result['rounds'][l]['all_variants']['mean_evidence_f1']:.4f}" for l in labels) + " |")
    names = {"answer_correct": "计数全变体答对", "evidence_exact": "计数全变体证据全对", "both": "计数全变体两项都对",
        "exact_evidence_wrong_answer": "证据全对却答错", "exact_evidence_wrong_answer_groups": "上述错误独立组数",
        "correct_answer_unsupported_by_selected_shapes": "答对但所选图形不支持正确答案",
        "selected_shapes_do_not_support_gold": "所选图形不支持正确答案（全部）", "subtotals_readable": "小计可判读",
        "subtotals_correct": "小计全对（分母为可判读条数）", "two_categories": "双类别题数",
        "grouped_in_question_order": "证据全对且按问题顺序分组", "correctly_split": "正确自行分行（分母为双类别题数）"}
    lines += ["", "| 150 条计数全变体诊断 | " + " | ".join(LABELS[l] for l in labels) + " |", "|---|" + "---:|" * len(labels)]
    for key, name in names.items():
        lines.append(f"| {name} | " + " | ".join(str(result["rounds"][l]["count_diagnostics_all_variants"][key]) for l in labels) + " |")
    lines += ["", "正确自行分行要求证据集合完整、无重复，按问题顺序恰好两行。区域框保留在第一行。小计按类别名称提取唯一的‘N 个’表述，其余计入需读原文。", "",
              "初筛与第四轮收益参考分别记录。正式阶段五验收仍需后续诊断和既定协议评测。", "", "```json",
              json.dumps({k: result[k] for k in ("screening", "round4_reference", "count_transitions", "round4_old_errors")}, ensure_ascii=False, indent=2), "```", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines-only", action="store_true")
    args = parser.parse_args()
    labels = ["round2", "round4"] if args.baselines_only else ["round2", "round4", "round5"]
    gold, records, identities = load_results(labels)
    if args.baselines_only:
        return identities
    output = ROOT / "results/validation_round5_linebreak_v001"
    frozen = json.loads((output / "baseline_binding.json").read_text(encoding="utf-8"))
    if any(identities[k] != frozen[k] for k in frozen):
        raise ValueError("Baseline inputs or predictions changed after check")
    paired, cases = [], []
    for index, source in enumerate(gold):
        row = {k: source[k] for k in ("sample_id", "variant", "task_family", "counterfactual_group", "difficulty", "question", "answer")}
        for label in labels:
            record = records[label][index]
            row[label] = {k: record[k] for k in ("exact_match", "evidence_exact_match", "format_valid", "evidence_f1")}
        paired.append(row)
        if source["task_family"] == "count_by_color_shape":
            case = {k: row[k] for k in row if k not in labels}
            case.update({label: count_detail(records[label][index], source) for label in labels})
            cases.append(case)
    if len(cases) != 150:
        raise ValueError("Expected 150 count variants")
    rounds = {label: {**summary(records[label]), "count_diagnostics_all_variants": count_summary(cases, label)} for label in labels}
    current = rounds["round5"]
    count = current["count_by_color_shape"]
    screening = dict(count_both_gt_29=count["both"] > 29, count_answer_ge_39=count["answer"] >= 39,
                     all_original_answer_ge_168=current["all"]["answer"] >= 168)
    old = [c for c in cases if c["round4"]["exact_evidence_wrong_answer"]]
    fixed = [c for c in old if c["round5"]["answer_correct"]]
    new_errors = [c for c in cases if not c["round4"]["exact_evidence_wrong_answer"] and c["round5"]["exact_evidence_wrong_answer"]]
    result = dict(rounds=rounds, identities=identities,
        screening={**screening, "passed": all(screening.values())},
        round4_reference=dict(count_both_ge_31=count["both"] >= 31, count_evidence_exact_ge_34=count["evidence_exact"] >= 34),
        count_transitions={label: {key: transitions(cases, label, key) for key in ("answer_correct", "evidence_exact", "both")} for label in ("round2", "round4")},
        round4_old_errors=dict(records=len(old), groups=len({c["counterfactual_group"] for c in old}),
            answer_fixed=len(fixed), answer_fixed_groups=len({c["counterfactual_group"] for c in fixed}),
            both_fixed=sum(c["round5"]["both"] for c in old),
            still_exact_evidence_wrong_answer=sum(c["round5"]["exact_evidence_wrong_answer"] for c in old),
            newly_exact_evidence_wrong_answer=len(new_errors),
            newly_exact_evidence_wrong_answer_groups=len({c["counterfactual_group"] for c in new_errors}),
            newly_exact_evidence_wrong_answer_ids=[c["sample_id"] for c in new_errors],
            case_ids=[c["sample_id"] for c in old]))
    write_json(output / "summary.json", result)
    for name, rows in (("paired.jsonl", paired), ("count_cases.jsonl", cases)):
        (output / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    markdown = report_markdown(result, cases)
    (output / "中文评分汇总.md").write_text(markdown, encoding="utf-8")
    details = ["# 第二、四、五轮计数错题对照", ""]
    for case in cases:
        if all(case[label]["both"] for label in labels):
            continue
        details += [f"## {case['sample_id']}", "", case["question"], "", f"标准答案为 {case['answer']}。", "",
                    "```json", json.dumps(case["round5"]["terms"], ensure_ascii=False, indent=2), "```", ""]
        for label in labels:
            details += [LABELS[label], "", "```text", case[label]["response"], "```", ""]
    (output / "计数错题对照.md").write_text("\n".join(details), encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
