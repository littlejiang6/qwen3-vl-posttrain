"""可复现的阶段三渲染；检查文字裁切与重叠，字体随仓库发布。"""

from __future__ import annotations

import math
import random
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from .config import FONT_DIR, PARAMETERS, STYLES
from .program import execute, nodes, object_index


def validate_scene(scene):
    index = object_index(scene)
    if scene["difficulty"] not in range(1, 6) or scene["style"]["id"] not in STYLES:
        raise ValueError("Unsupported difficulty/style")
    low, high = PARAMETERS[scene["task_family"]][scene["parameter_regime"]]
    shapes = []
    for obj in index.values():
        kind = obj["kind"]
        if kind in ("shape", "number"):
            x, y = obj["position"]
            if not (40 <= x <= 920 and 65 <= y <= 625):
                raise ValueError("Object outside safe canvas")
            shapes.append(obj)
            if kind == "number" and (type(obj["value"]) is not int or not low <= obj["value"] <= high):
                raise ValueError("Number outside its parameter domain")
        elif kind == "region":
            x0, y0, x1, y1 = obj["bbox"]
            if not (0 <= x0 < x1 <= 960 and 0 <= y0 < y1 <= 720):
                raise ValueError("Invalid region")
        elif kind not in ("line", "angle", "target_angle", "angle_note"):
            raise ValueError("Unknown object kind")
    for i, a in enumerate(shapes):
        for b in shapes[i + 1:]:
            if math.dist(a["position"], b["position"]) < a["radius"] + b["radius"] + 40:
                raise ValueError("Overlapping objects or labels")
    family = scene["task_family"]
    if family == "count_by_color_shape":
        for node in nodes(scene["program"]):
            if node["op"] == "count" and not low <= int(execute(scene, node)[0]) <= high:
                raise ValueError("Count outside its parameter domain")
    elif family == "spatial_relation":
        if not low <= scene["grid_gap"] <= high:
            raise ValueError("Grid spacing outside its parameter domain")
    elif family == "supplementary_angle":
        order = scene["angle_order"]
        known = [index[name]["value"] for name in order[:-1]]
        if any(type(value) is not int or value < 10 for value in known) or not low <= sum(known) <= high:
            raise ValueError("Invalid angle partition/domain")
        if index[order[-1]]["kind"] != "target_angle" or index[scene["line_id"]]["kind"] != "line":
            raise ValueError("Invalid angle relation")
    _, evidence = execute(scene)
    if not evidence or not set(evidence) <= set(index):
        raise ValueError("Missing evidence")


@lru_cache(maxsize=32)
def font(name, size):
    # The original Windows release used BASIC. Do not switch to RAQM merely
    # because a Linux Pillow wheel happens to include it.
    return ImageFont.truetype(str(FONT_DIR / name), size, layout_engine=ImageFont.Layout.BASIC)


def render_scene(scene):
    validate_scene(scene)
    style = STYLES[scene["style"]["id"]]
    scale = style["width"] / 960
    image = Image.new("RGB", (style["width"], style["height"]), scene["style"]["background"])
    draw = ImageDraw.Draw(image)
    ink = "#253039"
    mapping, label_boxes, occupied_geometry = {}, [], []
    rng = random.Random(scene["style"]["noise_seed"])
    for _ in range(70):
        x, y = rng.randrange(image.width), rng.randrange(image.height)
        if style["noise"] == "points":
            draw.point((x, y), fill="#dfe5e9")
        else:
            draw.line((x, y, min(image.width - 1, x + 4), y), fill="#dae1e7", width=1)

    def point(p):
        return tuple(round(v * scale) for v in p)

    def box(values):
        return [round(v * scale) for v in values]

    def label(text, center, size=None, owner=None):
        face = font(style["font"], size or style["font_size"])
        left, top, right, bottom = draw.textbbox((0, 0), text, font=face)
        cx, cy = point(center)
        pos = (round(cx - (right - left) / 2 - left), round(cy - (bottom - top) / 2 - top))
        bounds = list(draw.textbbox(pos, text, font=face))
        if not (2 <= bounds[0] < bounds[2] < image.width - 2 and 2 <= bounds[1] < bounds[3] < image.height - 2):
            raise ValueError(f"Clipped label {text}")
        for previous, previous_owner in label_boxes:
            if bounds[0] < previous[2] and bounds[2] > previous[0] and bounds[1] < previous[3] and bounds[3] > previous[1]:
                raise ValueError(f"Overlapping labels {text} / {previous_owner}")
        label_boxes.append((bounds, owner))
        draw.rectangle((bounds[0] - 1, bounds[1] - 1, bounds[2] + 1, bounds[3] + 1), fill=scene["style"]["background"])
        draw.text(pos, text, font=face, fill=ink)
        return bounds

    for obj in scene["objects"]:
        if obj["kind"] == "region":
            draw.rectangle(box(obj["bbox"]), outline="#8996a3", width=style["line_width"])
            x0, y0, x1, _ = obj["bbox"]
            mapping[obj["id"]] = {"geometry_bbox": box(obj["bbox"]),
                                   "label_bbox": label(f"{obj['name'].upper()} ({obj['id']})", ((x0 + x1) / 2, y0 + 17), owner=obj["id"])}
    for obj in scene["objects"]:
        if obj["kind"] not in ("shape", "number"):
            continue
        x, y = obj["position"]
        r = obj["radius"]
        bounds = box([x - r, y - r, x + r, y + r])
        occupied_geometry.append((bounds, obj["id"]))
        if obj["kind"] == "number":
            draw.rounded_rectangle(bounds, radius=5, outline=ink, fill="#ffffff", width=style["line_width"])
            label(str(obj["value"]), (x, y), size=round(23 * scale), owner=obj["id"])
        else:
            kwargs = {"fill": style["palette"][obj["color"]], "outline": ink, "width": style["line_width"]}
            if obj["shape"] == "circle":
                draw.ellipse(bounds, **kwargs)
            elif obj["shape"] == "square":
                draw.rectangle(bounds, **kwargs)
            else:
                draw.polygon([point((x, y - r)), point((x - r, y + r)), point((x + r, y + r))], **kwargs)
        mapping[obj["id"]] = {"geometry_bbox": bounds, "label_bbox": label(obj["id"], (x, y + r + 18), owner=obj["id"])}
    if scene["task_family"] == "supplementary_angle":
        index = object_index(scene)
        cx, cy = scene["center"]
        radius = scene["ray_radius"]

        def polar(r, degrees):
            angle = math.radians(degrees)
            return cx + r * math.cos(angle), cy - r * math.sin(angle)

        line_id = scene["line_id"]
        draw.line([point((cx - radius, cy)), point((cx + radius, cy))], fill=ink, width=style["line_width"])
        mapping[line_id] = {"geometry_bbox": box([cx - radius, cy - 3, cx + radius, cy + 3]),
                            "label_bbox": label("MAIN " + line_id, (cx, cy + 30), owner=line_id)}
        start = 0
        for i, identifier in enumerate(scene["angle_order"]):
            obj = index[identifier]
            end = start + obj["value"] if obj["kind"] == "angle" else 180
            if end != 180:
                draw.line([point((cx, cy)), point(polar(radius, end))], fill=ink, width=style["line_width"])
            arc = [polar(72 + 10 * (i % 2), start + (end - start) * n / 80) for n in range(81)]
            draw.line([point(p) for p in arc], fill="#62768a", width=2)
            arc_label = label(identifier + (" ?" if obj["kind"] == "target_angle" else ""),
                              polar(radius + 45, (start + end) / 2), owner=identifier)
            label_box = arc_label
            if obj["kind"] == "angle":
                label_box = label(f"{identifier} = {obj['value']} deg", (140 + 180 * i, 475), owner=identifier)
            mapping[identifier] = {"geometry_bbox": box([min(p[0] for p in arc), min(p[1] for p in arc),
                                                          max(p[0] for p in arc), max(p[1] for p in arc)]), "label_bbox": label_box}
            start = end
        for obj in scene["objects"]:
            if obj["kind"] == "angle_note":
                x, y, r = 775, 605, 65
                radians = math.radians(obj["value"])
                draw.line([point((x + r, y)), point((x, y)), point((x + r * math.cos(radians), y - r * math.sin(radians)))], fill=ink, width=style["line_width"])
                mapping[obj["id"]] = {"geometry_bbox": box([x - r, y - r, x + r, y + 2]),
                                       "label_bbox": label(f"SEPARATE {obj['id']} = {obj['value']} deg", (760, 660), owner=obj["id"])}
    for bounds, owner in label_boxes:
        for geometry, geometry_owner in occupied_geometry:
            if owner != geometry_owner and bounds[0] < geometry[2] and bounds[2] > geometry[0] and bounds[1] < geometry[3] and bounds[3] > geometry[1]:
                raise ValueError("Label obscures another object")
    if set(mapping) != set(object_index(scene)):
        raise ValueError("Missing object-region mapping")
    for regions in mapping.values():
        for bounds in regions.values():
            if not (0 <= bounds[0] <= bounds[2] < image.width and 0 <= bounds[1] <= bounds[3] < image.height):
                raise ValueError("Invalid rendered bounding box")
    return image, mapping
