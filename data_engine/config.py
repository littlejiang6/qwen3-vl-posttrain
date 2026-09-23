"""阶段二的轻量配置；数据生成不依赖 Torch 或模型权重。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml


TASK_FAMILIES = ("count_by_color_shape", "spatial_relation", "supplementary_angle")
COLORS = {"red": "#d9363e", "blue": "#2468cf", "green": "#278342", "yellow": "#efbd26"}
SHAPES = ("circle", "square", "triangle")
COLOR_NAMES = {"red": "红色", "blue": "蓝色", "green": "绿色", "yellow": "黄色"}
SHAPE_NAMES = {"circle": "圆形", "square": "正方形", "triangle": "三角形"}
DATA_VERSION = "stage2-v1"


@dataclass(frozen=True)
class GeneratorConfig:
    seed: int = 42
    num_base_samples: int = 100
    task_families: tuple[str, ...] = TASK_FAMILIES
    difficulties: tuple[int, ...] = (1, 2)
    width: int = 800
    height: int = 640
    object_radius: int = 28
    line_width: int = 3
    font_size: int = 18
    font_path: str | None = None
    noise_points: int = 80

    def __post_init__(self) -> None:
        for name in ("seed", "num_base_samples", "width", "height", "object_radius",
                     "line_width", "font_size", "noise_points"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if not 1 <= self.num_base_samples <= 2000:
            raise ValueError("num_base_samples must be in [1, 2000] for this prototype")
        if (not self.task_families or len(set(self.task_families)) != len(self.task_families)
                or any(x not in TASK_FAMILIES for x in self.task_families)):
            raise ValueError(f"task_families must be a unique nonempty subset of {TASK_FAMILIES}")
        if (not self.difficulties or len(set(self.difficulties)) != len(self.difficulties)
                or any(type(x) is not int or x not in (1, 2) for x in self.difficulties)):
            raise ValueError("Stage 2 supports unique difficulties 1 and/or 2")
        if not (640 <= self.width <= 2048 and 480 <= self.height <= 2048):
            raise ValueError("width must be in [640, 2048], height in [480, 2048]")
        if not (18 <= self.object_radius <= 30 and 1 <= self.line_width <= 5
                and 12 <= self.font_size <= 20 and 0 <= self.noise_points <= 2000):
            raise ValueError("Unsafe rendering dimensions or noise_points")
        if self.font_path is not None and (not isinstance(self.font_path, str)
                                           or not Path(self.font_path).is_file()):
            raise ValueError("font_path must refer to an existing TrueType font")

    def to_dict(self) -> dict:
        result = asdict(self)
        result["task_families"] = list(self.task_families)
        result["difficulties"] = list(self.difficulties)
        return result


def load_config(path: Path) -> GeneratorConfig:
    with path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Generator config must be a YAML mapping")
    unknown = set(payload) - {f.name for f in fields(GeneratorConfig)}
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    for name in ("task_families", "difficulties"):
        if name in payload:
            if not isinstance(payload[name], list):
                raise ValueError(f"{name} must be a list")
            payload[name] = tuple(payload[name])
    if payload.get("font_path"):
        payload["font_path"] = str((path.resolve().parent / payload["font_path"]).resolve())
    return GeneratorConfig(**payload)
