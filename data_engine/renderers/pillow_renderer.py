"""确定性的 Pillow 渲染器，同时返回对象 ID 到图像区域的映射。"""

#把 scene 字典描述的场景画成图片

from __future__ import annotations

import math
import random

from PIL import Image, ImageDraw, ImageFont

from data_engine.config import COLORS
from data_engine.scene_graph.schema import object_index, validate_scene


def render_scene(scene: dict) -> tuple[Image.Image, dict]:
    validate_scene(scene)
    style = scene["style"]
    image = Image.new("RGB", (scene["width"], scene["height"]), style["background"])
    draw = ImageDraw.Draw(image)
    font = (ImageFont.truetype(style["font_path"], style["font_size"])
            if style["font_path"] else ImageFont.load_default(size=style["font_size"]))
    rng = random.Random(style["noise_seed"])
    for _ in range(style["noise_points"]):
        draw.point((rng.randrange(image.width), rng.randrange(image.height)), fill="#e1e5e9")
    mapping = {}
    labels = []
    line_width = style["line_width"]

    def label(text: str, center: tuple[float, float]) -> list[int]:
        bounds = draw.textbbox((0, 0), text, font=font)
        x = round(center[0] - (bounds[2] - bounds[0]) / 2 - bounds[0])
        y = round(center[1] - (bounds[3] - bounds[1]) / 2 - bounds[1])
        box = list(draw.textbbox((x, y), text, font=font))
        if not (2 <= box[0] < box[2] <= image.width - 2
                and 2 <= box[1] < box[3] <= image.height - 2):
            raise ValueError(f"Label is clipped: {text}; use a smaller font")
        for other in labels:
            if box[0] < other[2] and box[2] > other[0] and box[1] < other[3] and box[3] > other[1]:
                raise ValueError(f"Labels overlap: {text}; use a smaller font")
        labels.append(box)
        draw.rectangle((box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2), fill=style["background"])
        draw.text((x, y), text, font=font, fill="#20252b")
        return box

    if scene["task_family"] == "supplementary_angle":
        index = object_index(scene)
        relation = scene["relations"]
        line = index[relation["line_id"]]
        known = index[relation["known_id"]]
        points = [tuple(p) for p in line["points"]]
        cx, cy = points[1]
        scale = min(image.size)
        theta = known["degrees"]

        def polar(radius: float, degrees: float) -> tuple[float, float]:
            radians = math.radians(degrees)
            return cx + radius * math.cos(radians), cy - radius * math.sin(radians)

        draw.line(points, fill="#20252b", width=line_width)
        draw.line([points[1], polar(scale * .44, theta)], fill="#20252b", width=line_width)
        draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill="#20252b")
        for obj_id, start, end, radius, text in (
            (known["id"], 0, theta, scale * .14, f"{known['id']}: {theta} deg"),
            (relation["target_id"], theta, 180, scale * .11, f"{relation['target_id']}: ?"),
        ):
            arc = [polar(radius, start + (end - start) * i / 100) for i in range(101)]
            draw.line(arc, fill="#53616f", width=line_width)
            box = label(text, polar(scale * .30, (start + end) / 2))
            mapping[obj_id] = {"geometry_bbox": [round(min(p[0] for p in arc)),
                                                 round(min(p[1] for p in arc)),
                                                 round(max(p[0] for p in arc)),
                                                 round(max(p[1] for p in arc))], "label_bbox": box}
        mapping[line["id"]] = {"geometry_bbox": [points[0][0], cy - line_width,
                                                  points[2][0], cy + line_width],
                               "label_bbox": label(line["id"], (cx, cy + 45))}
    else:
        for obj in scene["objects"]:
            x, y = obj["position"]
            r = obj["radius"]
            box = [x - r, y - r, x + r, y + r]
            kwargs = {"fill": COLORS[obj["color"]], "outline": "#20252b", "width": line_width}
            if obj["shape"] == "circle":
                draw.ellipse(box, **kwargs)
            elif obj["shape"] == "square":
                draw.rectangle(box, **kwargs)
            else:
                draw.polygon([(x, y - r), (x - r, y + r), (x + r, y + r)], **kwargs)
            mapping[obj["id"]] = {"geometry_bbox": box,
                                   "label_bbox": label(obj["id"], (x, y + r + 18))}
    return image, mapping
#image 是 Pillow 图片对象，mapping 是对象 ID 到图形区域、文字区域的对应表。它本身不负责把图片保存到文件