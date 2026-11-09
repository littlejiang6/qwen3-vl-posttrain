"""Paired full-image and crop short answers from the existing round-two adapter."""

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

from PIL import Image

from data_engine.config import COLOR_NAMES, SHAPE_NAMES
from data_engine.stage3.config import stable_seed
from data_engine.stage3.render import render_scene
from data_engine.stage3.tasks import generate_scene
from evaluation.adapters import adapter_identity
from evaluation.inference_engine import QwenVLInferenceEngine, build_messages, generation_kwargs, visual_input_metrics
from evaluation.record_baseline import sha256_file

REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
OUTPUT = Path("results/round2_single_object_v001")
ARMS = (("full", "attributes"), ("crop", "attributes"), ("full", "id"), ("crop", "id"), ("full", "region"))


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def make_case(index, directory):
    level = 4 + index % 2
    side = ("left", "right")[(index // 2) % 2]
    style = ("plain", "soft")[(index // 4) % 2]
    for attempt in range(200):
        seed = stable_seed("round2-single-object-v001", index, attempt)
        scene = generate_scene(dict(task_family="count_by_color_shape", difficulty=level, seed=seed,
                                    template_id="direct", style_id=style, parameter_regime="id"))
        shapes = [o for o in scene["objects"] if o["kind"] == "shape"]
        freq = Counter((o["color"], o["shape"]) for o in shapes)
        box = next(o["bbox"] for o in scene["objects"] if o.get("name") == side)
        choices = [o for o in shapes if freq[o["color"], o["shape"]] == 1
                   and box[0] < o["position"][0] < box[2] and box[1] < o["position"][1] < box[3]]
        if choices:
            break
    else:
        raise ValueError("Unable to find unique color/shape target")
    target = random.Random(seed).choice(choices)
    img, regions = render_scene(scene)
    oid = target["id"]
    geometry, label = regions[oid]["geometry_bbox"], regions[oid]["label_bbox"]
    crop = [min(geometry[0], label[0])-5, min(geometry[1], label[1])-5,
            max(geometry[2], label[2])+6, max(geometry[3], label[3])+6]
    if not (0 <= crop[0] < crop[2] <= img.width and 0 <= crop[1] < crop[3] <= img.height):
        raise ValueError("Crop outside image")
    for obj in scene["objects"]:
        if obj["id"] == oid:
            continue
        boxes = [regions[obj["id"]]["label_bbox"]]
        if obj["kind"] == "shape":
            boxes.append(regions[obj["id"]]["geometry_bbox"])
        if any(max(crop[0], b[0]) < min(crop[2], b[2]) and max(crop[1], b[1]) < min(crop[3], b[3]) for b in boxes):
            raise ValueError("Crop overlaps another label or shape")
    category = COLOR_NAMES[target["color"]] + SHAPE_NAMES[target["shape"]]
    images = {}
    for view, image in (("full", img), ("crop", img.crop(crop))):
        path = directory / f"{index:02d}_{view}.png"
        image.save(path)
        images[view] = dict(name=path.name, sha256=sha256_file(path), size=image.size)
    return dict(index=index, seed=seed, difficulty=level, images=images, shape_count=len(shapes),
                label_bbox=label, crop_bbox=crop, gold=dict(attributes=category, id=oid, region={"left":"左框","right":"右框"}[side]),
                questions=dict(attributes=f"编号 {oid} 的图形是什么颜色、什么形状？只回答颜色和形状。",
                               id=f"图中唯一的{category}的编号是什么？只回答编号。",
                               region=f"编号 {oid} 的图形在哪个框？只回答左框或右框。"))


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=False)
    cases = [make_case(i, directory) for i in range(48)]
    if len({c["images"]["full"]["sha256"] for c in cases}) != len(cases):
        raise ValueError("Duplicate full images")
    save(directory / "cases.json", cases)


def extract(raw, task):
    reply = unicodedata.normalize("NFKC", raw).strip().lower()
    answers = re.findall(r"<answer>\s*([^<>]+?)\s*</answer>", reply)
    if len(answers) == 1:
        reply = answers[0]
    reply = re.sub(r"^(?:答案|编号)\s*[:：]\s*", "", reply).strip(" \t\n。.!！")
    if task == "id":
        return reply if re.fullmatch(r"o\d+", reply) else None
    if task == "region":
        return {"左":"左框", "右":"右框", "左框":"左框", "右框":"右框"}.get(reply)
    match = re.fullmatch(r"(红|蓝|绿|黄)色?[\s,、]*(?:的)?\s*(圆形|圆|方形|正方形|三角形)", reply)
    if match:
        shape = {"圆":"圆形", "方形":"正方形"}.get(match[2], match[2])
        return match[1] + "色" + shape
    return None


def encode(processor, system, question, path):
    messages = build_messages(path.resolve(), question, system)
    return processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                         return_dict=True, return_tensors="pt")


def preview(inputs, processor, path):
    import torch
    ip = processor.image_processor
    t, h, w = inputs["image_grid_thw"][0].tolist()
    if t != 1:
        raise ValueError("Expected one still image")
    p, m = ip.patch_size, ip.merge_size
    patches = inputs["pixel_values"].reshape(h//m, w//m, m, m, 3, ip.temporal_patch_size, p, p)
    rgb = patches[:, :, :, :, :, 0].permute(0, 2, 5, 1, 3, 6, 4).reshape(h*p, w*p, 3)
    rgb = (rgb * torch.tensor(ip.image_std) + torch.tensor(ip.image_mean)) * 255
    Image.fromarray(rgb.round().clamp(0, 255).byte().numpy()).save(path)


def summarize(rows):
    def rate(data):
        return dict(条数=len(data), 答对=sum(r["correct"] for r in data),
                    可判读=sum(r["parsed"] is not None for r in data), 截断=sum(r["truncated"] for r in data))
    result = {}
    for view, task in ARMS:
        selected = [r for r in rows if (r["view"], r["task"]) == (view, task)]
        result[f"{view}_{task}"] = rate(selected)
    for task in ("attributes", "id"):
        full = {r["index"]:r for r in rows if r["view"] == "full" and r["task"] == task}
        crop = {r["index"]:r for r in rows if r["view"] == "crop" and r["task"] == task}
        result[f"{task}_配对"] = dict(原图错裁图对=sum(not r["correct"] and crop[i]["correct"] for i,r in full.items()),
            原图对裁图错=sum(r["correct"] and not crop[i]["correct"] for i,r in full.items()))
    for key in ("shape_count", "processed_label_width_px"):
        data = [r for r in rows if r["view"] == "full" and r["task"] == "id"]
        cutoff = sorted(r[key] for r in data)[len(data)//2]
        result[f"原图读编号按_{key}_分组"] = dict(切分值=cutoff, 小于等于=rate([r for r in data if r[key]<=cutoff]),
                                                   大于=rate([r for r in data if r[key]>cutoff]))
    return result


def run(directory):
    cfg = json.loads(Path("round5_linebreak_v001/validation.json").read_text(encoding="utf-8"))
    if cfg["model"]["revision"] != REVISION:
        raise ValueError("Unexpected base revision")
    adapter = adapter_identity(Path("outputs/qwen3vl4b_sft_round2_lora_v001/final_adapter"), cfg)
    cfg["model"]["adapter"] = adapter
    cfg["generation"].update(max_new_tokens=48, do_sample=False, num_beams=1)
    cases = json.loads((directory / "cases.json").read_text(encoding="utf-8"))
    if [c["index"] for c in cases] != list(range(48)):
        raise ValueError("Incomplete diagnostic data")
    for case in cases:
        for img in case["images"].values():
            if sha256_file(directory / img["name"]) != img["sha256"]:
                raise ValueError("Image digest mismatch")
    binding = dict(cases=sha256_file(directory/"cases.json"), code=sha256_file(Path(__file__)), config=cfg,
                   user_prompt="literal case question", system=cfg["prompt"]["system"])
    key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    run_path = OUTPUT / "binding.json"
    if run_path.exists() and json.loads(run_path.read_text(encoding="utf-8")) != binding:
        raise ValueError("Saved results belong to a different probe")
    save(run_path, binding)
    engine = QwenVLInferenceEngine(cfg)
    rows = []
    for c in cases:
        dest = OUTPUT / f"case_{c['index']:02d}.json"
        if dest.exists():
            saved = json.loads(dest.read_text(encoding="utf-8"))
            if saved["binding"] != key or [(r["view"],r["task"]) for r in saved["rows"]] != list(ARMS):
                raise ValueError(f"Incompatible saved case {dest}")
            rows.extend(saved["rows"])
            continue
        engine.load()
        batch = []
        for view, task in ARMS:
            img = c["images"][view]
            q = c["questions"][task]
            inputs = encode(engine.processor, cfg["prompt"]["system"], q, directory/img["name"])
            metrics = visual_input_metrics(inputs, engine.processor, expect_image=True)
            if task == "attributes" and c["index"] < 8:
                preview(inputs, engine.processor, OUTPUT / f"processor_{c['index']:02d}_{view}.png")
            inputs = inputs.to(engine.input_device)
            with engine.torch.inference_mode():
                generated = engine.model.generate(**inputs, **generation_kwargs(cfg))[0,inputs["input_ids"].shape[1]:].tolist()
            response = engine.processor.tokenizer.decode(generated, skip_special_tokens=True)
            from evaluation.inference_engine import completion_stop_metrics
            stop = completion_stop_metrics(len(generated), generated[-1] if generated else None,
                                          engine.model.generation_config.eos_token_id, 48)
            parsed = extract(response, task)
            width = c["label_bbox"][2] - c["label_bbox"][0]
            batch.append(dict(index=c["index"], view=view, task=task, question=q, gold=c["gold"][task], response=response,
                parsed=parsed, correct=parsed == c["gold"][task], shape_count=c["shape_count"], **stop, **metrics,
                processed_label_width_px=round(width * metrics["processed_image_sizes"][0]["width"]/img["size"][0], 1)))
        save(dest, dict(binding=key, rows=batch))
        rows.extend(batch)
        print(f"已完成 {c['index']+1}/48 张原图及其配对裁图", flush=True)
    result = summarize(rows)
    save(OUTPUT/"summary.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["prepare", "run"])
    ap.add_argument("directory", type=Path)
    args = ap.parse_args()
    (prepare if args.action == "prepare" else run)(args.directory)
