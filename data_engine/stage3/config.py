"""冻结的发布配额和域定义。计数单位是完整反事实组。"""

from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

VERSION = "stage3-v1"
ROOT = Path(__file__).resolve().parents[2]
FONT_DIR = ROOT / "assets" / "fonts"        #存放 Stage 3 生成图片时使用的字体资源
FAMILIES = ("count_by_color_shape", "spatial_relation", "supplementary_angle", "visual_arithmetic")
SPLIT_WEIGHTS = {"train": 60, "validation": 10, "test_iid": 10,
                 "test_template": 5, "test_style": 5, "test_parameter": 5, "test_difficulty": 5}
DIFFICULTY_WEIGHTS = {1: 15, 2: 25, 3: 35, 4: 20, 5: 5}
STYLES = {
    "plain": {"width": 960, "height": 720, "font": "DejaVuSans.ttf", "font_size": 17,
              "background": "#ffffff", "alternate_background": "#f2f4f6", "line_width": 2,
              "noise": "points", "palette": {"red": "#d9363e", "blue": "#2468cf", "green": "#278342", "yellow": "#efbd26"}},
    "soft": {"width": 1056, "height": 792, "font": "DejaVuSans.ttf", "font_size": 18,
             "background": "#fffaf0", "alternate_background": "#f4f0e7", "line_width": 3,
             "noise": "points", "palette": {"red": "#d9363e", "blue": "#2468cf", "green": "#278342", "yellow": "#efbd26"}},
    "heldout_serif": {"width": 1120, "height": 840, "font": "DejaVuSerif.ttf", "font_size": 19,
                      "background": "#eef4fa", "alternate_background": "#e5eef7", "line_width": 4,
                      "noise": "strokes", "palette": {"red": "#bf2534", "blue": "#2250b1", "green": "#167452", "yellow": "#d4aa18"}},
}
# 每种域的边界对原图和两个变体都成立。

#id指常规范围，ood指测试集范围
PARAMETERS = {
    "count_by_color_shape": {"id": [1, 4], "ood": [5, 6]},      #物体数量
    "spatial_relation": {"id": [105, 125], "ood": [145, 155]},      #物体距离
    "supplementary_angle": {"id": [80, 140], "ood": [150, 160]},        #已知角角度的综合
    "visual_arithmetic": {"id": [1, 9], "ood": [11, 19]},       #图中参与运算的单个数字
}


@dataclass(frozen=True)
class Stage3Config:
    seed: int = 42
    num_base_samples: int = 2000
    extra_train_groups: int = 0

    def __post_init__(self):
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if (type(self.num_base_samples) is not int or not 80 <= self.num_base_samples <= 50000
                or self.num_base_samples % 80):
            raise ValueError("num_base_samples must be a multiple of 80 in [80, 50000]")
        if (type(self.extra_train_groups) is not int or self.extra_train_groups < 0
                or self.extra_train_groups % len(FAMILIES)
                or self.num_base_samples + self.extra_train_groups > 50000):
            raise ValueError("extra_train_groups must be a nonnegative multiple of 4; total groups <= 50000")

    def to_dict(self):
        return asdict(self)


def load_config(path: Path) -> Stage3Config:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or set(payload) - {"seed", "num_base_samples", "extra_train_groups"}:
        raise ValueError("Stage 3 config accepts only seed, num_base_samples and extra_train_groups")
    return Stage3Config(**payload)

#它把任意多个参数拼接后计算哈希，生成一个可重复的整数随机种子：相同参数总会得到相同种子。
def stable_seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "big")


def generation_plan(config: Stage3Config) -> list[dict]:
    """先指定域与组，再生成图；不对已有样本随机 train_test_split。"""
    per_family = config.num_base_samples // len(FAMILIES)
    entries = []
    for family in FAMILIES:
        levels = [d for d, weight in DIFFICULTY_WEIGHTS.items() if d < 5
                  for _ in range(per_family * weight // 100)]
        #原地通过种子随机打乱levels（每个样本对应的难度列表）
        random.Random(stable_seed(config.seed, family, "levels")).shuffle(levels)
        cursor = 0
        for split, weight in SPLIT_WEIGHTS.items():
            count = per_family * weight // 100
            for index in range(count):
                level = 5 if split == "test_difficulty" else levels[cursor]
                if split != "test_difficulty":
                    cursor += 1
                seed = stable_seed(config.seed, family, split, index)
                rng = random.Random(stable_seed(seed, "presentation"))
                template = rng.choice(("heldout_a", "heldout_b") if split == "test_template"
                                      else ("direct", "instruction", "question"))
                # 扩容会重新分配难度；把难度纳入 ID，防止不同内容复用同一个组 ID。
                identity = stable_seed(VERSION, seed, level)
                entries.append({"group_id": f"s3_{identity:016x}", "seed": seed, "task_family": family,
                                "split": split, "difficulty": level, "template_id": template,
                                "style_id": "heldout_serif" if split == "test_style" else rng.choice(("plain", "soft")),
                                "parameter_regime": "ood" if split == "test_parameter" else "id"})
    # Append training-only groups after the frozen base plan. A separate seed
    # namespace leaves every existing question, image and held-out split intact.
    # Cycle the base training levels to retain its difficulty mix when doubled.
    for family in FAMILIES:
        training = [entry for entry in entries if entry["task_family"] == family and entry["split"] == "train"]
        for index in range(config.extra_train_groups // len(FAMILIES)):
            level = training[index % len(training)]["difficulty"]
            seed = stable_seed(config.seed, family, "train_extension_v1", index)
            rng = random.Random(stable_seed(seed, "presentation"))
            identity = stable_seed(VERSION, seed, level)
            entries.append({"group_id": f"s3_{identity:016x}", "seed": seed, "task_family": family,
                            "split": "train", "difficulty": level,
                            "template_id": rng.choice(("direct", "instruction", "question")),
                            "style_id": rng.choice(("plain", "soft")), "parameter_regime": "id"})
    return entries
