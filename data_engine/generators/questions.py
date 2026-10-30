"""问题只指向图中可见属性；角度已知数不写入问题文本。"""

from data_engine.config import COLOR_NAMES, SHAPE_NAMES
from data_engine.scene_graph.schema import object_index


def generate_question(scene: dict) -> tuple[str, list[dict], str]:
    family = scene["task_family"]

    if family == "count_by_color_shape":
        query = scene["query"]
        return (f"图中有多少个{COLOR_NAMES[query['color']]}{SHAPE_NAMES[query['shape']]}？",
                [{"op": "filter", "color": query["color"], "shape": query["shape"]},
                 {"op": "count"}], "integer")

    if family == "spatial_relation":
        index = object_index(scene)
        subject = index[scene["query"]["subject_id"]]
        reference = index[scene["query"]["reference_id"]]
        describe = lambda obj: COLOR_NAMES[obj["color"]] + SHAPE_NAMES[obj["shape"]]
        question = (f"{describe(subject)}位于{describe(reference)}的哪一侧？"
                    "请回答 left、right、above 或 below。")
        return question, [{"op": "relative_position", "subject_id": subject["id"],
                           "reference_id": reference["id"]}], "categorical"

    if family == "supplementary_angle":
        relation = scene["relations"]
        return ("图中标有问号的角与已标出度数的角互为邻补角，问号角是多少度？",
                [{"op": "read_angle", "object_id": relation["known_id"]},
                 {"op": "supplement", "line_id": relation["line_id"],
                  "target_id": relation["target_id"]}], "integer")
    raise ValueError(f"Unknown task family: {family}")
