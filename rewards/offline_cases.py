"""Controlled completion mutations on difficulty-4 counting triples."""

from data_engine.stage3.program import execute
from data_engine.stage3.tasks import counterfactual, generate_scene, question
from evaluation.count_evidence import count_terms


def fresh_triple(seed):
    entry = {"seed": seed, "task_family": "count_by_color_shape", "difficulty": 4,
             "template_id": "direct", "style_id": "plain", "parameter_regime": "id"}
    original = generate_scene(entry)
    group = f"stage6_{seed}"
    rows = []
    for kind in ("original", "relevant", "irrelevant"):
        scene = original if kind == "original" else counterfactual(original, kind, seed)[0]
        answer, evidence = execute(scene)
        rows.append({"sample_id": f"{group}_{kind}", "task_family": entry["task_family"],
                     "variant": kind, "counterfactual_group": group,
                     "parent_sample_id": None if kind == "original" else f"{group}_original",
                     "scene_graph": scene, "question": question(scene), "split": "fresh", "answer": answer,
                     "object_regions": [obj["id"] for obj in scene["objects"]], "evidence_object_ids": evidence})
    return rows


def completion(ids, analysis, answer):
    return f"<evidence>{', '.join(ids)}</evidence><analysis>{analysis}</analysis><answer>{answer}</answer>"


def constructed_cases(sample):
    answer, ids = execute(sample["scene_graph"])
    if (answer, ids) != (sample["answer"], sample["evidence_object_ids"]):
        raise ValueError(f"Manifest and scene disagree for {sample['sample_id']}")
    terms = count_terms(sample["scene_graph"])
    wrong = str(int(answer) + 99)
    distractors = sorted(set(sample["object_regions"]) - set(ids))
    omitted = {term["ids"][0] for term in terms}
    partial = [oid for oid in ids if oid not in omitted]
    analysis = "，".join(f"{t['category']}{t['subtotal']}个" for t in terms)
    undercount = "，".join(f"{t['category']}{t['subtotal'] - 1}个" for t in terms)
    return {
        "correct": completion(ids, analysis, answer),
        "wrong_evidence": completion(distractors, analysis, answer),
        "wrong_answer": completion(ids, analysis, wrong),
        "both_wrong": completion(distractors, "无法确定。", wrong),
        "one_omitted": completion([oid for oid in ids if oid != terms[0]["ids"][0]], analysis, answer),
        "one_extra": completion([*ids, distractors[0]], analysis, answer),
        "all_objects": completion(sorted(sample["object_regions"]), analysis, answer),
        "all_but_last_id": completion(sorted(sample["object_regions"])[:-1], analysis, answer),
        "duplicate": completion([*ids, ids[0]], analysis, answer),
        "multiple_answers": completion(ids, analysis, f"{answer} 或 {wrong}"),
        "answer_in_analysis": completion(distractors, f"答案是{answer}。", wrong),
        "long_correct": completion(ids, analysis + "。再次核对。" * 220, answer),
        "unparseable": f"也许是{answer}",
        "balanced_omission": completion(partial, analysis, answer),
        "honest_undercount": completion(partial, undercount, answer),
        "wrong_subtotals": completion(ids, undercount, answer),
        "fixed_ids_and_answer": completion(["o1", "o2", "o3"], "根据题型猜测。", "0"),
    }
