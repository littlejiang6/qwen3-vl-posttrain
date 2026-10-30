"""每个场景生成相关干预和无关干预，保留问题及原对象 ID。"""

from __future__ import annotations

import copy
import math
import random

from data_engine.scene_graph.schema import object_index, validate_scene


def make_counterfactual(scene: dict, kind: str, seed: int) -> tuple[dict, dict]:
    result = copy.deepcopy(scene)
    rng = random.Random(seed)
    if kind == "irrelevant":

        #就是换一个背景色
        before = result["style"]["background"]
        after = "#f1f4f8" if before != "#f1f4f8" else "#ffffff"
        result["style"].update(background=after, name="style_02")
        intervention = {"kind": kind, "operation": "change_background", "before": before, "after": after}
    elif kind == "relevant":
        family = scene["task_family"]
        index = object_index(result)
        #如果题目是“有多少个红色圆形”，这段代码就会尝试新增一个红色圆形
        if family == "count_by_color_shape":
            cells = [(round(scene["width"] * (col + .5) / 4),
                      round(scene["height"] * (row + .5) / 3))
                     for row in range(3) for col in range(4)]
            radius = result["objects"][0]["radius"]
            available = [p for p in cells if all(math.dist(p, obj["position"]) >= radius + obj["radius"] + 50
                                                for obj in result["objects"])]
            if not available:
                raise ValueError("No unoccupied position for counting intervention")
            new_id = next(f"obj_{i}" for i in range(1, 100) if f"obj_{i}" not in index)
            added = {"id": new_id, "kind": "shape", **scene["query"],
                     "position": list(rng.choice(available)), "radius": radius}
            result["objects"].append(added)
            intervention = {"kind": kind, "operation": "add_target_object", "object_id": new_id}
        #交换两个对象的位置
        elif family == "spatial_relation":
            subject = index[scene["query"]["subject_id"]]
            reference = index[scene["query"]["reference_id"]]
            subject["position"], reference["position"] = reference["position"], subject["position"]
            intervention = {"kind": kind, "operation": "swap_positions",
                            "object_ids": [subject["id"], reference["id"]]}
        #修改图中已知角的度数，让对应的问号角答案也随之变化
        elif family == "supplementary_angle":
            known = index[scene["relations"]["known_id"]]
            before = known["degrees"]
            values = range(40, 141, 10) if scene["difficulty"] == 1 else range(30, 151)
            after = rng.choice([value for value in values if value != before])
            known["degrees"] = after
            intervention = {"kind": kind, "operation": "change_known_angle",
                            "object_id": known["id"], "before": before, "after": after}
        else:
            raise ValueError(f"Unknown task family: {family}")
    else:
        raise ValueError("Counterfactual kind must be relevant or irrelevant")
    validate_scene(result)
    return result, intervention
