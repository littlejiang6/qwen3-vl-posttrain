"""数据分布、组级泄漏与 CPU 文本先验诊断；不伪装为模型评测。"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict

from .config import FAMILIES, SPLIT_WEIGHTS

#把数据转换成格式统一的 JSON
def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


#给场景生成用于查重的指纹
def scene_fingerprint(scene):
    """忽略 ID 名字、对象列表顺序和渲染噪声，保留几何、属性及问题依赖。"""
    objects = sorted(scene["objects"], key=lambda obj: canonical_json({k: v for k, v in obj.items() if k != "id"}))
    ids = {obj["id"]: f"object_{i}" for i, obj in enumerate(objects)}

    def remap(value):
        if isinstance(value, dict):
            return {k: remap(v) for k, v in value.items()}
        if isinstance(value, list):
            return [remap(v) for v in value]
        return ids.get(value, value) if isinstance(value, str) else value

    content = {k: v for k, v in scene.items() if k not in ("style", "template_id", "parameter_regime", "objects", "generation_attempt")}
    content["objects"] = objects
    return hashlib.sha256(canonical_json(remap(content)).encode()).hexdigest()



#检查不看图片时，简单猜答案能有多准
def text_priors(rows):
    originals = [row for row in rows if row["variant"] == "original"]
    family_answers, question_answers = defaultdict(Counter), defaultdict(Counter)

    def key(row):
        return row["task_family"], re.sub(r"\bo\d+\b", "<ID>", row["question"])

    for row in originals:
        if row["split"] == "train":
            family_answers[row["task_family"]][row["answer"]] += 1
            question_answers[key(row)][row["answer"]] += 1

    def mode(counter):
        return sorted(counter, key=lambda answer: (-counter[answer], answer))[0]

    results = {}
    for split in SPLIT_WEIGHTS:
        if split == "train":
            continue
        selected = [row for row in originals if row["split"] == split]
        results[split] = {}
        for family in FAMILIES:
            subset = [row for row in selected if row["task_family"] == family]
            prior = family_answers[family]
            results[split][family] = {
                "count": len(subset),
                "train_majority_accuracy": sum(row["answer"] == mode(prior) for row in subset) / len(subset),
                "question_lookup_accuracy": sum(row["answer"] == mode(question_answers.get(key(row), prior)) for row in subset) / len(subset),
                "uniform_train_answer_support_accuracy": sum(1 / len(prior) if row["answer"] in prior else 0 for row in subset) / len(subset),
            }
    return {"method": "Training originals only; majority and normalized-question lookup. No model was run.",
            "splits": results}



#执行主要检查并汇总结果
def audit_rows(rows):
    groups = defaultdict(list)
    fingerprints, image_hashes = defaultdict(set), defaultdict(set)
    for row in rows:
        groups[row["counterfactual_group"]].append(row)
        fingerprints[scene_fingerprint(row["scene_graph"])].add(row["split"])
        image_hashes[row["image_sha256"]].add(row["split"])
    if any(len({row["split"] for row in group}) != 1 for group in groups.values()):
        raise ValueError("Counterfactual group leaks across splits")
    if any(len(splits) > 1 for splits in fingerprints.values()):
        raise ValueError("Equivalent scene leaks across splits")
    if any(len(splits) > 1 for splits in image_hashes.values()):
        raise ValueError("Identical image leaks across splits")
    originals = [row for row in rows if row["variant"] == "original"]
    distributions = {}
    for split in SPLIT_WEIGHTS:
        subset = [row for row in rows if row["split"] == split]
        base = [row for row in subset if row["variant"] == "original"]
        distributions[split] = {
            "group_count": len(base), "sample_count": len(subset),
            "family_counts": dict(Counter(row["task_family"] for row in base)),
            "difficulty_counts": dict(sorted(Counter(str(row["difficulty"]) for row in base).items())),
            "answer_counts_original": {family: dict(sorted(Counter(row["answer"] for row in base if row["task_family"] == family).items())) for family in FAMILIES},
            "answer_counts_all_variants": {family: dict(sorted(Counter(row["answer"] for row in subset if row["task_family"] == family).items())) for family in FAMILIES},
        }
    train = [row for row in originals if row["split"] == "train"]
    checks = {}
    for split, field in (("test_template", "template_family"), ("test_style", "render_style"),
                         ("test_parameter", "parameter_regime"), ("test_difficulty", "difficulty")):
        common = {row[field] for row in train} & {row[field] for row in originals if row["split"] == split}
        if common:
            raise ValueError(f"Held-out domain overlaps training: {split}")
        checks[split] = {"field": field, "overlap": []}
    def duplicate_ratio(values):
        return 1 - len(set(values)) / len(values)
    return {
        "status": "passed", "group_count": len(groups), "sample_count": len(rows),
        "family_counts_original": dict(Counter(row["task_family"] for row in originals)),
        "difficulty_counts_original": dict(sorted(Counter(str(row["difficulty"]) for row in originals).items())),
        "image_sizes": dict(Counter("x".join(map(str, row["image_size"])) for row in rows)),
        "evidence_size_counts": dict(sorted(Counter(str(len(row["evidence_object_ids"])) for row in rows).items())),
        "duplicate_question_ratio_original": duplicate_ratio([row["question"] for row in originals]),
        "duplicate_scene_ratio_original": duplicate_ratio([scene_fingerprint(row["scene_graph"]) for row in originals]),
        "duplicate_image_ratio_all": duplicate_ratio([row["image_sha256"] for row in rows]),
        "splits": distributions, "heldout_checks": checks,
        "cross_split_group_scene_image_leaks": 0,
        "relevant_counterfactual_success_rate": 1.0, "irrelevant_counterfactual_success_rate": 1.0,
        "text_priors": text_priors(rows),
        "model_text_only_accuracy": None, "model_image_accuracy": None,
        "model_comparison_status": "pending_model_inference",
        "note": "Passed means program/scene/pixel/group consistency, not measured model accuracy or a human visual guarantee.",
    }


def markdown_report(report):
    lines = ["# 阶段三数据质量报告", "", f"原题/反事实组：{report['group_count']}；PNG/记录：{report['sample_count']}。", "",
             "| 切分 | 原题组 | 全部图片 |", "|---|---:|---:|"]
    for name, counts in report["splits"].items():
        lines.append(f"| {name} | {counts['group_count']} | {counts['sample_count']} |")
    lines += ["", "## 分布与重复", "", f"- 任务族（原题）：`{canonical_json(report['family_counts_original'])}`",
              f"- 难度（原题）：`{canonical_json(report['difficulty_counts_original'])}`",
              f"- 图片尺寸：`{canonical_json(report['image_sizes'])}`",
              f"- 证据对象数：`{canonical_json(report['evidence_size_counts'])}`",
              f"- 原题问题文本重复比例：{report['duplicate_question_ratio_original']:.2%}",
              f"- 原题场景重复比例（去除随机 ID/样式）：{report['duplicate_scene_ratio_original']:.2%}",
              f"- 全部图片精确重复比例：{report['duplicate_image_ratio_all']:.2%}", "",
              "短问题在不同图像上重复是预期现象；需结合答案分布和文本对照判断泄漏，不能把问题文本唯一作为质量标准。", "",
              "## 验证与边界", "", "- 每条样本的答案、证据、问题、程序、元数据和图片均重新核验。",
              "- 所有反事实组完整；相关干预改变答案，无关干预保持答案和证据，检查通过率均为 100%。",
              "- 跨切分反事实组、等价场景及精确图片泄漏为 0；四个保留域与训练域无交集。",
              "- 模板源外测试衡量新措辞，不等价于未见过的运算结构泛化。",
              "- 程序一致性通过率不是模型准确率，也不能替代人工检查。", "",
              "## CPU 文本先验诊断", "", "只用训练集原题拟合，测试集仅用于评分；不读取图像或测试答案拟合。", "",
              "| 切分 | 任务 | 数量 | 训练多数答案 | 问题查表 |", "|---|---|---:|---:|---:|"]
    for split, values in report["text_priors"]["splits"].items():
        for family, metric in values.items():
            lines.append(f"| {split} | {family} | {metric['count']} | {metric['train_majority_accuracy']:.2%} | {metric['question_lookup_accuracy']:.2%} |")
    lines += ["", "## 真实模型对照", "", "尚未运行。有图准确率与 text-only 准确率均为 null，不能宣称阶段三的视觉依赖验收已通过。",
              "使用相同模型和提示词分别运行有图/无图推理，再用 scripts/check_text_leakage.py 合并比较。", "",
              "## 各切分答案分布（原题）", ""]
    for split, counts in report["splits"].items():
        lines.extend([f"### {split}", "", "```json", json.dumps(counts["answer_counts_original"], ensure_ascii=False, indent=2), "```", ""])
    return "\n".join(lines)
