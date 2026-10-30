"""使用局部随机数生成器生成三个任务族；对象 ID 与答案无固定对应。"""

from __future__ import annotations

import random

from data_engine.config import COLORS, SHAPES, GeneratorConfig
from data_engine.scene_graph.schema import validate_scene


#就是根据传参生成场景
def generate_scene(family: str, seed: int, difficulty: int, config: GeneratorConfig) -> dict:
    if family not in config.task_families or difficulty not in config.difficulties:
        raise ValueError("Task family or difficulty is not enabled")
    rng = random.Random(seed)
    scene = {
        "task_family": family, "difficulty": difficulty, "width": config.width, "height": config.height,
        "objects": [], "relations": {},
        "style": {"name": "style_01", "background": "#ffffff",
                  "line_width": config.line_width, "font_size": config.font_size,
                  "font_path": config.font_path, "noise_points": config.noise_points,
                  "noise_seed": rng.getrandbits(32)},
    }

    #程序会创建一条水平直线和两个相邻角，随机指定哪个是已知角、哪个是待求角，再按难度随机生成已知角的度数，并在 relations 中记录它们的补角关系
    if family == "supplementary_angle":
        known_id, target_id = rng.sample(["angle_1", "angle_2"], 2)
        w, h = config.width, config.height
        scene["objects"] = [
            {"id": "line_1", "kind": "straight_line",
             "points": [[round(w * .12), round(h * .72)],#round把括号内的值取整为像素坐标
                        [round(w * .5), round(h * .72)], [round(w * .88), round(h * .72)]]},#这就是三个同一条线上的点
            {"id": known_id, "kind": "angle", "degrees": rng.choice(
                list(range(40, 141, 10)) if difficulty == 1 else list(range(30, 151)))},#根据难度随机选角度
            {"id": target_id, "kind": "target_angle"},
        ]
        scene["relations"] = {"type": "supplementary", "line_id": "line_1",
                              "known_id": known_id, "target_id": target_id}

    #程序会随机选定要统计的颜色和形状，生成 1～5 个符合条件的图形；难度 2 还会加入 2～5 个颜色或形状不匹配的干扰图形。
    # 它把图形随机放在网格位置附近，并将目标颜色、形状记录到 scene["query"]，供后续生成问题和计算答案
    elif family == "count_by_color_shape":
        target_color, target_shape = rng.choice(list(COLORS)), rng.choice(SHAPES)
        count = rng.randint(1, 5)
        distractors = 0 if difficulty == 1 else rng.randint(2, 5)       #添加干扰图形的数量

        #这段代码把图片划分为 3 行、4 列的网格，并算出每个格子的中心坐标，最终得到 12 个候选位置
        cells = [(round(config.width * (col + .5) / 4),
                  round(config.height * (row + .5) / 3))
                 for row in range(3) for col in range(4)]

        rng.shuffle(cells)
        ids = rng.sample(range(1, 13), count + distractors)
        alternatives = [(c, s) for c in COLORS for s in SHAPES
                        if (c, s) != (target_color, target_shape)]
        for i in range(count + distractors):
            color, shape = ((target_color, target_shape) if i < count else rng.choice(alternatives))
            x, y = cells[i]
            scene["objects"].append({"id": f"obj_{ids[i]}", "kind": "shape",
                                     "shape": shape, "color": color,
                                     "position": [x + rng.randint(-6, 6), y + rng.randint(-6, 6)],#给图片位置随机加偏移
                                     "radius": config.object_radius})
        rng.shuffle(scene["objects"])
        #场景的提问目标
        scene["query"] = {"color": target_color, "shape": target_shape}


    elif family == "spatial_relation":
        color_a, color_b = rng.sample(list(COLORS), 2)
        shape_a, shape_b = rng.sample(SHAPES, 2)
        ids = rng.sample(range(1, 13), 4)
        cx, cy = config.width // 2, config.height // 2

        #horizontal 用来决定两个目标图形是左右排列还是上下排列
        horizontal = rng.choice([True, False])
        offset = config.width // 5 if horizontal else config.height // 5
        direction = rng.choice([-1, 1])
        positions = ([[cx + direction * offset, cy], [cx - direction * offset, cy]]
                     if horizontal else [[cx, cy + direction * offset], [cx, cy - direction * offset]])
        for i, (color, shape) in enumerate(((color_a, shape_a), (color_b, shape_b))):
            scene["objects"].append({"id": f"obj_{ids[i]}", "kind": "shape",
                                     "shape": shape, "color": color, "position": positions[i],
                                     "radius": config.object_radius})
        scene["query"] = {"subject_id": f"obj_{ids[0]}", "reference_id": f"obj_{ids[1]}"}
        if difficulty == 2:
            other_colors = [c for c in COLORS if c not in (color_a, color_b)]
            for i, (x, y) in enumerate(((.16, .16), (.84, .84)), 2):
                scene["objects"].append({"id": f"obj_{ids[i]}", "kind": "shape",
                                         "shape": rng.choice(SHAPES), "color": rng.choice(other_colors),
                                         "position": [round(config.width * x), round(config.height * y)],
                                         "radius": config.object_radius})
        rng.shuffle(scene["objects"])
    else:
        raise ValueError(f"Unknown task: {family}")
    validate_scene(scene)
    return scene
