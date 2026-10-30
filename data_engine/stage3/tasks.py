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


#用来生成图中可放置对象的候选坐标
def slots(side=None):
    columns = (100, 235, 370) if side == "left" else (590, 725, 860) if side == "right" else (100, 235, 370, 590, 725, 860)
    return [[x, y] for x in columns for y in (115, 220, 325, 430, 535)]


#entry是这一道题的生成计划，是一个字典。里面指定了任务类型、难度、随机种子、问题模板、图像样式和参数范围等
#attempt为生成尝试次数，默认从 0 开始。如果生成的空间关系题不合要求，函数会把它加 1 再试。它也参与随机种子的计算，所以重试时会产生不同的场景
def generate_scene(entry, attempt=0):

    #用括号里的整数创建一个独立的随机数生成器 rng
    #种子并不是把每次结果固定成同一个数，而是确定整条伪随机序列的起点，也就是同样的种子生成的rng，每次重新运行，得到的随机数序列是一样的
    rng = random.Random(stable_seed(entry["seed"], "scene", attempt))

    scene = {"task_family": entry["task_family"], "difficulty": entry["difficulty"], "generation_attempt": attempt,
             "template_id": entry["template_id"], "parameter_regime": entry["parameter_regime"],
             "style": {"id": entry["style_id"], "background": STYLES[entry["style_id"]]["background"],
                       "noise_seed": rng.getrandbits(64)}, "objects": []}
    #rng.getrandbits(64)是从 rng 中生成一个随机的 64 位非负整数，取值范围是 0 到 2⁶⁴−1

    #rng.sample(range(1, 100), 90)从中随机抽出 90 个不重复的整数，并放进列表
    ids = iter(rng.sample(range(1, 100), 90))

    def oid():
        return f"o{next(ids)}"

    family, level = scene["task_family"], scene["difficulty"]
    low, high = PARAMETERS[family][scene["parameter_regime"]]
    objects = scene["objects"]


    #难度一：全图	统计一种图形的数量
    #难度二：全图	统计一种图形的数量
    #难度三：全图	两种图形分别计数，再求和
    #难度四：只看左框	两种图形分别计数，再求差
    #难度五：左右两框	每框内两种图形数量相加，再用左框结果减右框结果

    #总结：这段代码先生成所有颜色与形状的组合，并随机选出两种作为目标类别；如果难度为4或5，就创建左右两个区域。随后准备并打乱图形的候选位置，
    # 通过 make_count 函数随机生成指定类别的图形，同时构造对应的计数程序。难度1和2只统计一种图形，难度3统计两种图形并求和，难度4计算左框内两种图形的数量之差，
    # 难度5则分别计算左右框内两种图形的数量之和，再用左框结果减去右框结果。最后，难度2额外加入2个干扰图形，难度3至5加入4个，其中部分与第一种目标类别颜色相同或形状相同，
    # 但都不属于选定的两种目标类别；所有图形通过取出候选位置放置，避免位置重复。
    if family == "count_by_color_shape":
        combos = list(itertools.product(COLORS, SHAPES))#生成所有“颜色 × 形状”的组合
        first, second = rng.sample(combos, 2)
        regions = {}

        #在难度 4、5 时，给场景添加左、右两个矩形区域，供后面的区域计数使用
        if level >= 4:
            #box 的四个数表示 [左上角 x, 左上角 y, 右下角 x, 右下角 y]
            for side, box in (("left", [35, 60, 435, 625]), ("right", [525, 60, 925, 625])):
                regions[side] = oid()#给区域生成一个唯一 ID，并记录到 regions
                objects.append({"id": regions[side], "kind": "region", "name": side, "bbox": box})
        #保存三套候选放置位置
        available = {side: slots(side) for side in ("left", "right", None)}

        for positions in available.values():
            rng.shuffle(positions)

        #随机生成若干个指定颜色、形状的图形，放进场景，并返回一个用于统计这些图形数量的 program 节点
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
        elif level == 3:        #分别数两种图形，再把数量相加
            program = binary("add", make_count(first), make_count(second))
        elif level == 4:        #只看左框，将两种图形的数量相减
            program = binary("sub", make_count(first, "left"), make_count(second, "left"))
        else:                   #左框两种图形数量之和，减去右框两种图形数量之和
            program = binary("sub", binary("add", make_count(first, "left"), make_count(second, "left")),
                             binary("add", make_count(first, "right"), make_count(second, "right")))
        #对于难度大于1的情况加干扰图形
        if level > 1:
            alternatives = [combo for combo in combos if combo not in (first, second)]      #所有干扰项
            similar = [combo for combo in alternatives if combo[0] == first[0] or combo[1] == first[1]]     #形状或颜色和目标图形相同的干扰项
            for i in range(2 if level == 2 else 4):
                side = ("left" if i % 2 == 0 else "right") if level >= 4 else None
                color, shape = rng.choice(similar if i % 2 == 0 else alternatives)
                objects.append({"id": oid(), "kind": "shape", "color": color, "shape": shape,
                                "position": available[side].pop(), "radius": 20})





    #难度一：图中只有要比较的两个对象，直接判断 A 在 B 的哪一侧。
    #难度二：仍然直接比较 A 和 B，但图中增加 4 个干扰对象。Program 与 1 级相同
    #难度三：通过相对位置找到主体，再与参考体比较
    #难度四：两边都要各找一次最近邻，再比较找到的两个对象（两个物体都需要通过相对位置找到，再比较）
    #难度五：两边都要各连续找两次最近邻，再比较最终找到的两个对象（两个物体都需要通过两层相对位置找到，再比较）
    elif family == "spatial_relation":
        gap = rng.randint(low, high)
        scene["grid_gap"] = gap
        grid = {}

        #这段代码生成一个 4×4 的图形网格：给每个位置创建一个有唯一 ID、随机颜色和随机形状的对象，再用 `(row, col)` 作键存入 `grid`。
        for row in range(4):
            for col in range(4):
                obj = {"id": oid(), "kind": "shape", "color": rng.choice(list(COLORS)),
                       "shape": rng.choice(SHAPES), "position": [480 + (col - 1.5) * gap, 330 + (row - 1.5) * gap],
                       "radius": 20}        #中心点 (480, 330)、最大间距、最大平移量和图形半径是配套选定的,使得坐标不会超出范围
                grid[row, col] = obj


        direction = rng.choice(list(DIRECTIONS))
        #从网格坐标中选出主体和参考体的坐标
        if direction in ("left", "right"):
            row = rng.randrange(4)      #randrange() 是从指定的整数范围中随机选一个整数（这里是0~3）
            a, b = sorted(rng.sample(range(4), 2))
            subject, reference = (row, a), (row, b)
        else:
            col = rng.randrange(4)
            a, b = sorted(rng.sample(range(4), 2))
            subject, reference = (a, col), (b, col)
        if direction in ("right", "below"):
            subject, reference = reference, subject


        #这个方法是把某个物体的位置 endpoint，转换成一段描述，用来“找到这个物体”。
        #depth表示还要嵌套多少层相对位置描述（由level决定）
        #used表示这次递归中已经走过的坐标，用来避免重复走回去；默认是空元组
        def selector(endpoint, depth, used=()):
            if depth == 0:
                return {"op": "object", "id": grid[endpoint]["id"]}
            row, col = endpoint

            #方向表示的是“当前目标相对于参考物体的方向”。
            #列表里的坐标是准备选作参考物体的位置，字符串则表示如何从这个参考物体描述当前目标
            neighbors = [((row, col - 1), "right"), ((row, col + 1), "left"),
                         ((row - 1, col), "below"), ((row + 1, col), "above")]
            candidates = [(pos, rel) for pos, rel in neighbors if pos in grid and pos not in used]
            anchor, rel = rng.choice(candidates)
            return {"op": "neighbor", "anchor": selector(anchor, depth - 1, (*used, endpoint)), "direction": rel}


        program = binary("direction", selector(subject, 2 if level == 5 else int(level >= 3)),
                         selector(reference, 2 if level == 5 else int(level >= 4)))
        if level <= 2:      #难度一和难度二的情况
            chosen = {subject, reference}   #难度一则只有主体和参考体
            if level == 2:      #难度二则加四个干扰体
                chosen.update(rng.sample([p for p in grid if p not in chosen], 4))
            objects.extend(grid[p] for p in sorted(chosen))
        else:
            objects.extend(grid.values())       #所有物体都加入

    #难度一：已知角为一个整十度数的角
    #难度二：已知角为一个，整数，不要求整十。一个干扰角
    #难度三：已知角为两个，整数，不要求整十。一个干扰角
    #难度四：已知角为三个，整数，不要求整十。一个干扰角
    #难度五：已知角为四个，整数，不要求整十。一个干扰角
    elif family == "supplementary_angle":
        count = max(1, level - 1)
        #total是所有已知角的度数之和
        total = rng.choice(list(range(low, high + 1, 10))) if level == 1 else rng.randint(low, high)

        #先给每个已知角分配了 10°
        values = [10] * count

        #把剩余的 total - 10 * count 度，每次随机分配 1° 给某个角
        for _ in range(total - 10 * count):
            values[rng.randrange(count)] += 1

        line_id, target_id = oid(), oid()
        scene["center"] = [rng.randint(445, 515), rng.randint(345, 385)]

        #控制补角图中，从角的顶点到射线端点的距离，也就是射线画多长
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


    #难度一：两数相加A + B，无干扰
    #难度二：两数相加A + B，2个干扰
    #难度三：先加后减(A + B) − C，4个干扰
    #难度四：两组运算后相乘(A + B) × (C − D)，4个干扰
    #难度五：在 4 级基础上再加一个数(A + B) × (C − D) + E，4个干扰
    elif family == "visual_arithmetic":
        count = 2 if level <= 2 else level
        values = [rng.randint(low, high) for _ in range(count)]

        #保证：难度达到 4 或 5 时，第 3 个数字大于第 4 个数字，使 values[2] − values[3] 的结果为正数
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

    #给图中对象的位置加一点随机偏移，让布局不那么整齐固定。视觉算术的偏移范围为 −3～3，图形计数为 −7～7
    if family in ("count_by_color_shape", "visual_arithmetic"):
        jitter = 3 if family == "visual_arithmetic" else 7
        for obj in objects:
            if "position" in obj:
                obj["position"] = [coordinate + rng.randint(-jitter, jitter) for coordinate in obj["position"]]

    #随机偏移。这里的 shift 在循环外生成，因此所有对象的 x、y 都加上相同的偏移，相对位置和距离保持不变，不会影响左右、上下和最近邻判断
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

    #不同模板就是话术不一但是主题一致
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

    #无关反事实只改个背景
    if kind == "irrelevant":
        style = STYLES[result["style"]["id"]]
        result["style"]["background"] = style["alternate_background"]
        return result, {"kind": kind, "operation": "change_background"}

    if kind != "relevant":
        raise ValueError("Unknown intervention kind")
    family = scene["task_family"]
    index = object_index(result)
    low, high = PARAMETERS[family][scene["parameter_regime"]]

    #找到程序中的第一个计数目标，增加或删除 1 个符合颜色、形状及区域要求的图形，保证数量在参数范围内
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

    #交换两个对象的位置，重新计算答案；只有答案发生变化才保留，否则撤销并尝试其他对象对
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

        #修改程序中第一个读取的已知角：1 级增减 10°，其他级增减 1°；保证已知角总和在参数范围内，且修改后的角至少为 10°
        if family == "supplementary_angle":
            total = sum(index[name]["value"] for name in scene["angle_order"][:-1])
            step = 10 if scene["difficulty"] == 1 else 1
            changes = [delta for delta in (-step, step) if low <= total + delta <= high and obj["value"] + delta >= 10]

        #将程序中第一个读取的数字 加 1 或减 1，保证修改后的数字仍在参数范围内。
        else:
            changes = [delta for delta in (-1, 1) if low <= obj["value"] + delta <= high]
        before = obj["value"]
        obj["value"] += rng.choice(changes)
        change = {"kind": kind, "operation": "change_value", "object_id": obj["id"], "before": before, "after": obj["value"]}
    return result, change
