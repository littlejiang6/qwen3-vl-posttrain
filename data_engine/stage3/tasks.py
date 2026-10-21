"""四个任务族的生成、提问和最小干预；逻辑坐标统一为 960×720。"""

from __future__ import annotations

import copy
import itertools
import math
import random

from data_engine.config import COLORS, SHAPES, COLOR_NAMES, SHAPE_NAMES
from .config import PARAMETERS, STYLES, stable_seed
from .program import binary, execute, nodes, object_index, sum_nodes

DIRECTIONS = {"left": "左侧", "right": "右侧", "above": "上方", "below": "下方"}


def slots(side=None):
    columns = (100, 235, 370) if side == "left" else (590, 725, 860) if side == "right" else (100, 235, 370, 590, 725, 860)
    return [[x, y] for x in columns for y in (115, 220, 325, 430, 535)]


def generate_scene(entry, attempt=0):
    rng = random.Random(stable_seed(entry["seed"], "scene", attempt))
    scene = {"task_family": entry["task_family"], "difficulty": entry["difficulty"], "generation_attempt": attempt,
             "template_id": entry["template_id"], "parameter_regime": entry["parameter_regime"],
             "style": {"id": entry["style_id"], "background": STYLES[entry["style_id"]]["background"],
                       "noise_seed": rng.getrandbits(64)}, "objects": []}
    ids = iter(rng.sample(range(1, 100), 90))

    def oid():
        return f"o{next(ids)}"

    family, level = scene["task_family"], scene["difficulty"]
    low, high = PARAMETERS[family][scene["parameter_regime"]]
    objects = scene["objects"]
    if family == "count_by_color_shape":
        combos = list(itertools.product(COLORS, SHAPES))
        first, second = rng.sample(combos, 2)
        regions = {}
        if level >= 4:
            for side, box in (("left", [35, 60, 435, 625]), ("right", [525, 60, 925, 625])):
                regions[side] = oid()
                objects.append({"id": regions[side], "kind": "region", "name": side, "bbox": box})
        available = {side: slots(side) for side in ("left", "right", None)}
        for positions in available.values():
            rng.shuffle(positions)

        def make_count(combo, side=None):
            for _ in range(rng.randint(low, high)):
                objects.append({"id": oid(), "kind": "shape", "color": combo[0], "shape": combo[1],
                                "position": available[side].pop(), "radius": 20})
            node = {"op": "count", "color": combo[0], "shape": combo[1]}
            if side:
                node["region"] = regions[side]
            return node

        if level <= 2:
            program = make_count(first)
        elif level == 3:
            program = binary("add", make_count(first), make_count(second))
        elif level == 4:
            program = binary("sub", make_count(first, "left"), make_count(second, "left"))
        else:
            program = binary("sub", binary("add", make_count(first, "left"), make_count(second, "left")),
                             binary("add", make_count(first, "right"), make_count(second, "right")))
        if level > 1:
            alternatives = [combo for combo in combos if combo not in (first, second)]
            similar = [combo for combo in alternatives if combo[0] == first[0] or combo[1] == first[1]]
            for i in range(2 if level == 2 else 4):
                side = ("left" if i % 2 == 0 else "right") if level >= 4 else None
                color, shape = rng.choice(similar if i % 2 == 0 else alternatives)
                objects.append({"id": oid(), "kind": "shape", "color": color, "shape": shape,
                                "position": available[side].pop(), "radius": 20})
    elif family == "spatial_relation":
        gap = rng.randint(low, high)
        scene["grid_gap"] = gap
        grid = {}
        for row in range(4):
            for col in range(4):
                obj = {"id": oid(), "kind": "shape", "color": rng.choice(list(COLORS)),
                       "shape": rng.choice(SHAPES), "position": [480 + (col - 1.5) * gap, 330 + (row - 1.5) * gap],
                       "radius": 20}
                grid[row, col] = obj
        direction = rng.choice(list(DIRECTIONS))
        if direction in ("left", "right"):
            row = rng.randrange(4)
            a, b = sorted(rng.sample(range(4), 2))
            subject, reference = (row, a), (row, b)
        else:
            col = rng.randrange(4)
            a, b = sorted(rng.sample(range(4), 2))
            subject, reference = (a, col), (b, col)
        if direction in ("right", "below"):
            subject, reference = reference, subject

        def selector(endpoint, depth, used=()):
            if depth == 0:
                return {"op": "object", "id": grid[endpoint]["id"]}
            row, col = endpoint
            neighbors = [((row, col - 1), "right"), ((row, col + 1), "left"),
                         ((row - 1, col), "below"), ((row + 1, col), "above")]
            candidates = [(pos, rel) for pos, rel in neighbors if pos in grid and pos not in used]
            anchor, rel = rng.choice(candidates)
            return {"op": "neighbor", "anchor": selector(anchor, depth - 1, (*used, endpoint)), "direction": rel}

        program = binary("direction", selector(subject, 2 if level == 5 else int(level >= 3)),
                         selector(reference, 2 if level == 5 else int(level >= 4)))
        if level <= 2:
            chosen = {subject, reference}
            if level == 2:
                chosen.update(rng.sample([p for p in grid if p not in chosen], 4))
            objects.extend(grid[p] for p in sorted(chosen))
        else:
            objects.extend(grid.values())
    elif family == "supplementary_angle":
        count = max(1, level - 1)
        total = rng.choice(list(range(low, high + 1, 10))) if level == 1 else rng.randint(low, high)
        values = [10] * count
        for _ in range(total - 10 * count):
            values[rng.randrange(count)] += 1
        line_id, target_id = oid(), oid()
        scene["center"] = [rng.randint(445, 515), rng.randint(345, 385)]
        scene["ray_radius"] = rng.randint(205, 230)
        objects.append({"id": line_id, "kind": "line"})
        known = []
        for value in values:
            obj = {"id": oid(), "kind": "angle", "value": value}
            objects.append(obj)
            known.append(obj["id"])
        objects.append({"id": target_id, "kind": "target_angle"})
        scene["angle_order"] = known + [target_id]
        scene["line_id"] = line_id
        program = binary("sub", {"op": "line_total", "id": line_id},
                         sum_nodes([{"op": "read", "id": name} for name in known]))
        if level > 1:
            objects.append({"id": oid(), "kind": "angle_note", "value": rng.randint(25, 155)})
    elif family == "visual_arithmetic":
        count = 2 if level <= 2 else level
        values = [rng.randint(low, high) for _ in range(count)]
        if level >= 4:
            values[2], values[3] = sorted(rng.sample(range(low, high + 1), 2), reverse=True)
        positions = slots()
        rng.shuffle(positions)
        reads = []
        for i in range(count + (0 if level == 1 else 2 if level == 2 else 4)):
            obj = {"id": oid(), "kind": "number", "value": values[i] if i < count else rng.randint(low, high),
                   "position": positions.pop(), "radius": 28}
            objects.append(obj)
            if i < count:
                reads.append({"op": "read", "id": obj["id"]})
        program = binary("add", reads[0], reads[1])
        if level == 3:
            program = binary("sub", program, reads[2])
        elif level >= 4:
            program = binary("mul", program, binary("sub", reads[2], reads[3]))
            if level == 5:
                program = binary("add", program, reads[4])
    else:
        raise ValueError(f"Unsupported family {family}")
    if family in ("count_by_color_shape", "visual_arithmetic"):
        jitter = 3 if family == "visual_arithmetic" else 7
        for obj in objects:
            if "position" in obj:
                obj["position"] = [coordinate + rng.randint(-jitter, jitter) for coordinate in obj["position"]]
    elif family == "spatial_relation":
        shift = [rng.randint(-15, 15), rng.randint(-15, 15)]
        for obj in objects:
            obj["position"] = [obj["position"][i] + shift[i] for i in (0, 1)]
    rng.shuffle(objects)
    scene["program"] = program
    if family == "spatial_relation":
        # 排除“找 A 左边的图形，再问它在 A 哪边”这类文字已决定答案的退化题。
        # 固定问题下必须存在只交换两个位置就能改变答案的合法图像。
        try:
            counterfactual(scene, "relevant", entry["seed"])
        except ValueError:
            if attempt >= 50:
                raise ValueError("Unable to construct a nondegenerate spatial question")
            return generate_scene(entry, attempt + 1)
    return scene


def question(scene):
    index = object_index(scene)

    def describe(node):
        op = node["op"]
        if op == "count":
            region = index[node["region"]]["name"] if node.get("region") else None
            location = {None: "图中", "left": "左框内", "right": "右框内"}[region]
            return location + COLOR_NAMES[node["color"]] + SHAPE_NAMES[node["shape"]] + "的数量"
        if op == "object":
            return node["id"]
        if op == "read":
            return node["id"] + "标出的数"
        if op == "neighbor":
            axis = "同一行" if node["direction"] in ("left", "right") else "同一列"
            return f"与（{describe(node['anchor'])}）在{axis}、位于其{DIRECTIONS[node['direction']]}且最近的图形"
        if op in ("add", "sub", "mul"):
            return f"（{describe(node['left'])} { {'add': '+', 'sub': '−', 'mul': '×'}[op]} {describe(node['right'])}）"
        raise ValueError("Unsupported question expression")

    family = scene["task_family"]
    if family == "supplementary_angle":
        body = "主图中直线上的相邻角合计为180度，求标有问号的角的度数（独立小图不属于主图）"
    elif family == "spatial_relation":
        body = f"判断（{describe(scene['program']['left'])}）位于（{describe(scene['program']['right'])}）的哪一侧"
    else:
        body = "计算" + describe(scene["program"])
    templates = {"direct": "{body}。", "instruction": "请观察图片，{body}。",
                 "question": "根据图中可见信息，{body}，结果是什么？",
                 "heldout_a": "这张图给出了所需条件。你的任务是：{body}。请给出结果。",
                 "heldout_b": "仅依据图片完成下面的问题：{body}；写出最终结果。"}
    result = templates[scene["template_id"]].format(body=body)
    if family == "spatial_relation":
        result += "只回答 left、right、above 或 below。"
    return result


def counterfactual(scene, kind, seed):
    result = copy.deepcopy(scene)
    rng = random.Random(stable_seed(seed, kind))
    if kind == "irrelevant":
        style = STYLES[result["style"]["id"]]
        result["style"]["background"] = style["alternate_background"]
        return result, {"kind": kind, "operation": "change_background"}
    if kind != "relevant":
        raise ValueError("Unknown intervention kind")
    family = scene["task_family"]
    index = object_index(result)
    low, high = PARAMETERS[family][scene["parameter_regime"]]
    if family == "count_by_color_shape":
        query = next(node for node in nodes(scene["program"]) if node["op"] == "count")
        count = int(execute(scene, query)[0])
        remove = count == high or (count > low and rng.choice((True, False)))
        if remove:
            candidates = [obj for obj in result["objects"] if obj["kind"] == "shape"
                          and obj["id"] in execute(scene, query)[1]]
            obj = rng.choice(candidates)
            result["objects"].remove(obj)
            operation = "remove_target"
        else:
            side = index[query["region"]]["name"] if query.get("region") else None
            occupied = [obj["position"] for obj in result["objects"] if "position" in obj]
            available = [pos for pos in slots(side) if all(math.dist(pos, other) >= 90 for other in occupied)]
            if not available:
                raise ValueError("No free counting position")
            identifier = rng.choice([f"o{i}" for i in range(1, 100) if f"o{i}" not in index])
            obj = {"id": identifier, "kind": "shape", "color": query["color"], "shape": query["shape"],
                   "position": rng.choice(available), "radius": 20}
            result["objects"].append(obj)
            operation = "add_target"
        change = {"kind": kind, "operation": operation, "object_id": obj["id"]}
    elif family == "spatial_relation":
        before = execute(scene)[0]
        pairs = list(itertools.combinations(result["objects"], 2))
        rng.shuffle(pairs)
        for first, second in pairs:
            first["position"], second["position"] = second["position"], first["position"]
            try:
                after = execute(result)[0]
            except ValueError:
                after = before
            if after != before:
                break
            first["position"], second["position"] = second["position"], first["position"]
        else:
            raise ValueError("Cannot find an answer-changing spatial intervention")
        change = {"kind": kind, "operation": "swap_positions", "object_ids": [first["id"], second["id"]]}
    else:
        ref = next(node for node in nodes(scene["program"]) if node["op"] == "read")
        obj = index[ref["id"]]
        if family == "supplementary_angle":
            total = sum(index[name]["value"] for name in scene["angle_order"][:-1])
            step = 10 if scene["difficulty"] == 1 else 1
            changes = [delta for delta in (-step, step) if low <= total + delta <= high and obj["value"] + delta >= 10]
        else:
            changes = [delta for delta in (-1, 1) if low <= obj["value"] + delta <= high]
        before = obj["value"]
        obj["value"] += rng.choice(changes)
        change = {"kind": kind, "operation": "change_value", "object_id": obj["id"], "before": before, "after": obj["value"]}
    return result, change
