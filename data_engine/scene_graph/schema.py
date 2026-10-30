"""JSON 原生场景图的几何检查，避免图片中对象越界或遮挡。"""

from __future__ import annotations

import math

from data_engine.config import COLORS, SHAPES


#它检查场景中的对象是否非空且 ID 唯一，并返回一个可通过 ID 查找对象的字典。
def object_index(scene: dict) -> dict[str, dict]:
    objects = scene["objects"]          #[{"id": "obj_1", "color": "red"}, {"id": "obj_2", "color": "blue"}]
    result = {obj["id"]: obj for obj in objects}
#result=
#     {
#     "obj_1": {"id": "obj_1", "color": "red"},
#     "obj_2": {"id": "obj_2", "color": "blue"},
# }
    if not objects or len(result) != len(objects):
        raise ValueError("Scene must contain objects with unique IDs")
    return result

#validate_scene(scene) 用来检查生成的场景是否有效：对象 ID 是否唯一、图片和图形的位置是否合理、图形是否重叠，
# 以及补角题中的对象关系是否正确；发现问题就抛出 ValueError
def validate_scene(scene: dict) -> None:
    object_index(scene)
    width, height = scene["width"], scene["height"]
    if width < 640 or height < 480:
        raise ValueError("Scene canvas is too small")
    shapes = []
    for obj in scene["objects"]:
        if obj["kind"] == "shape":
            x, y = obj["position"]
            r = obj["radius"]
            if obj["shape"] not in SHAPES or obj["color"] not in COLORS:
                raise ValueError("Unsupported shape/color")
            if not (r + 40 <= x <= width - r - 40 and r + 10 <= y <= height - r - 40):
                raise ValueError("Shape or ID label is outside canvas")
            shapes.append(obj)
        elif obj["kind"] == "straight_line":
            points = obj["points"]
            if len(points) != 3 or not (points[0][1] == points[1][1] == points[2][1]
                                      and points[0][0] < points[1][0] < points[2][0]):
                raise ValueError("Straight-line constraint is not satisfied")
            if any(not (0 <= x < width and 0 <= y < height) for x, y in points):
                raise ValueError("Line is outside canvas")
        elif obj["kind"] == "angle":
            if type(obj["degrees"]) is not int or not 30 <= obj["degrees"] <= 150:
                raise ValueError("Known angle must be an integer in [30, 150]")
        elif obj["kind"] != "target_angle":
            raise ValueError(f"Unsupported object kind: {obj['kind']}")
    for i, first in enumerate(shapes):
        for second in shapes[i + 1:]:
            if math.dist(first["position"], second["position"]) < first["radius"] + second["radius"] + 50:
                raise ValueError("Shapes or their labels overlap")
    if scene["task_family"] == "supplementary_angle":
        index = object_index(scene)
        relation = scene["relations"]
        if (index[relation["line_id"]]["kind"] != "straight_line"
                or index[relation["known_id"]]["kind"] != "angle"
                or index[relation["target_id"]]["kind"] != "target_angle"):
            raise ValueError("Invalid supplementary-angle relation")
