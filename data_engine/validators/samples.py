"""答案、证据、问题和反事实组的运行时验证；不使用可被 -O 禁用的 assert。"""

from __future__ import annotations

import copy

from data_engine.config import DATA_VERSION
from data_engine.generators.evidence import extract_evidence
from data_engine.generators.executor import execute_answer
from data_engine.generators.questions import generate_question
from data_engine.scene_graph.schema import object_index, validate_scene


#检查场景、问题、推理程序、答案和证据是否一致，并核对元数据及物体区域坐标
def validate_sample(sample: dict) -> None:
    scene = sample["scene_graph"]
    validate_scene(scene)
    question, program, answer_type = generate_question(scene)
    if (sample["question"] != question or sample["reasoning_program"] != program
            or sample["answer_type"] != answer_type):
        raise ValueError("Question/program/type is inconsistent with the scene")
    if sample["answer"] != execute_answer(scene, program):
        raise ValueError("Answer does not match the executed program")
    evidence = sample["evidence_object_ids"]
    if not evidence or evidence != extract_evidence(scene, program):
        raise ValueError("Evidence is not the minimal program dependency set")
    if not set(evidence) <= set(object_index(scene)):
        raise ValueError("Evidence refers to missing objects")
    if sample["template_family"] != scene["task_family"] or sample["render_style"] != scene["style"]["name"]:
        raise ValueError("Family/style metadata does not match the scene")
    if (sample["data_version"] != DATA_VERSION or sample["difficulty"] not in (1, 2)
            or sample["difficulty"] != scene["difficulty"]):
        raise ValueError("Unsupported data version or difficulty")
    if set(sample["object_regions"]) != set(object_index(scene)):
        raise ValueError("Object-region map does not cover every visible object")
    for regions in sample["object_regions"].values():
        for box in regions.values():
            if len(box) != 4 or not (0 <= box[0] <= box[2] < scene["width"]
                                     and 0 <= box[1] <= box[3] < scene["height"]):
                raise ValueError("Object-region map is outside the image")


#检查一组“原始、相关改动、无关改动”三个样本是否符合预期：相关改动应改变答案，无关改动应保持答案和证据不变
def validate_counterfactual_group(samples: list[dict]) -> None:
    if len(samples) != 3 or {s["variant"] for s in samples} != {"original", "relevant", "irrelevant"}:
        raise ValueError("A counterfactual group must contain exactly three variants")
    by_kind = {s["variant"]: s for s in samples}
    original, relevant, irrelevant = (by_kind[k] for k in ("original", "relevant", "irrelevant"))
    for sample in samples:
        validate_sample(sample)
        for field in ("counterfactual_group", "question", "reasoning_program", "template_family", "difficulty", "seed"):
            if sample[field] != original[field]:
                raise ValueError(f"Counterfactual changed the shared {field}")
        if sample["parent_sample_id"] != (None if sample is original else original["sample_id"]):
            raise ValueError("Invalid counterfactual parent")
    if original["intervention"] != {"kind": "original", "operation": "none"}:
        raise ValueError("Original sample must not have an intervention")
    if original["answer"] == relevant["answer"] or original["answer"] != irrelevant["answer"]:
        raise ValueError("Counterfactual answer relation is incorrect")
    original_scene = original["scene_graph"]
    expected = copy.deepcopy(original_scene)
    change = irrelevant["intervention"]
    if change["kind"] != "irrelevant" or change["operation"] != "change_background":
        raise ValueError("Unexpected irrelevant intervention")
    if change["before"] != expected["style"]["background"] or change["before"] == change["after"]:
        raise ValueError("Background intervention is inconsistent")
    expected["style"].update(background=change["after"], name="style_02")
    if irrelevant["scene_graph"] != expected or irrelevant["evidence_object_ids"] != original["evidence_object_ids"]:
        raise ValueError("Irrelevant intervention changed more than the rendering style")
    expected = copy.deepcopy(original_scene)
    change = relevant["intervention"]
    if change["kind"] != "relevant":
        raise ValueError("Unexpected relevant intervention kind")
    index = object_index(expected)
    family = original["template_family"]
    if family == "count_by_color_shape":
        if change["operation"] != "add_target_object" or change["object_id"] in index:
            raise ValueError("Invalid counting intervention")
        added = object_index(relevant["scene_graph"])[change["object_id"]]
        if any(added[key] != value for key, value in expected["query"].items()):
            raise ValueError("Added object does not match the count query")
        expected["objects"].append(added)
    elif family == "spatial_relation":
        subject_id, reference_id = expected["query"]["subject_id"], expected["query"]["reference_id"]
        if change["operation"] != "swap_positions" or change["object_ids"] != [subject_id, reference_id]:
            raise ValueError("Invalid spatial intervention")
        a, b = index[subject_id], index[reference_id]
        a["position"], b["position"] = b["position"], a["position"]
    else:
        known = index[expected["relations"]["known_id"]]
        if (change["operation"] != "change_known_angle" or change["object_id"] != known["id"]
                or change["before"] != known["degrees"] or change["before"] == change["after"]):
            raise ValueError("Invalid angle intervention")
        known["degrees"] = change["after"]
    if relevant["scene_graph"] != expected:
        raise ValueError("Relevant intervention changed unexpected scene fields")
