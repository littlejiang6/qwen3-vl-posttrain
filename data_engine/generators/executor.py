"""受限答案执行器：执行显式操作，不使用 eval/exec。"""

from data_engine.scene_graph.schema import object_index



#execute_program 根据 program（由多个操作字典组成的推理步骤列表）分析 scene（包含对象及其关系的场景字典）
# 执行计数、方位判断或补角计算，并返回答案和作为依据的对象 ID 列表
def execute_program(scene: dict, program: list[dict]) -> tuple[str, list[str]]:
    index = object_index(scene)
    operations = [step.get("op") for step in program]

    if operations == ["filter", "count"]:
        query = program[0]
        evidence = sorted(obj["id"] for obj in index.values() if obj["kind"] == "shape"
                          and obj["color"] == query["color"] and obj["shape"] == query["shape"])
        return str(len(evidence)), evidence


    if operations == ["relative_position"]:
        step = program[0]
        subject, reference = index[step["subject_id"]], index[step["reference_id"]]
        dx = subject["position"][0] - reference["position"][0]
        dy = subject["position"][1] - reference["position"][1]
        # 第一版只接受严格水平/垂直关系，拒绝含糊的对角关系。
        if dx and dy == 0:
            answer = "right" if dx > 0 else "left"
        elif dy and dx == 0:
            answer = "below" if dy > 0 else "above"
        else:
            raise ValueError("Spatial relation is coincident or diagonal")
        return answer, sorted([subject["id"], reference["id"]])

    if operations == ["read_angle", "supplement"]:
        known = index[program[0]["object_id"]]
        line = index[program[1]["line_id"]]
        target = index[program[1]["target_id"]]
        relation = scene["relations"]
        if (known["kind"] != "angle" or line["kind"] != "straight_line"
                or target["kind"] != "target_angle" or relation["type"] != "supplementary"
                or relation["known_id"] != known["id"] or relation["line_id"] != line["id"]
                or relation["target_id"] != target["id"]):
            raise ValueError("Program does not match the supplementary-angle relation")
        return str(180 - known["degrees"]), sorted([known["id"], line["id"]])
    raise ValueError(f"Unsupported reasoning program: {operations}")


def execute_answer(scene: dict, program: list[dict]) -> str:
    return execute_program(scene, program)[0]
