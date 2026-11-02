"""阶段三发布、组级切分、完整复核与确定性重建。"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import platform
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import PIL
from PIL import Image

from data_engine.dataset import _git_snapshot
from .audit import audit_rows, canonical_json, markdown_report
from .config import FONT_DIR, SPLIT_WEIGHTS, VERSION, Stage3Config, generation_plan
from .program import execute
from .render import render_scene
from .tasks import counterfactual, generate_scene, question

GOLD_FIELDS = ("data_version", "task_family", "template_family", "difficulty", "split", "answer",
               "answer_type", "evidence_object_ids", "reasoning_program", "counterfactual_group", "variant",
               "render_style", "parameter_regime", "seed")

#读取 JSONL 文件，把每行的 JSON 对象转换成字典，最终返回字典列表
def read_rows(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Expected JSON object")
                rows.append(row)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}: line {number}: {exc}") from exc
    return rows

#用来保存多条样本记录
def write_rows(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(canonical_json(row) + "\n")

#用来保存配置、统计报告
def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

#为两个字体文件分别计算 SHA-256 哈希值，返回一个字典
def font_hashes():
    return {name: hashlib.sha256((FONT_DIR / name).read_bytes()).hexdigest()
            for name in ("DejaVuSans.ttf", "DejaVuSerif.ttf")}

#这个方法会计算当前文件所在目录中所有 .py 文件的 SHA-256 哈希值，返回“文件名 → 哈希值”的字典
def source_hashes():
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(Path(__file__).parent.glob("*.py"))}


def generate_group(entry):
    original = generate_scene(entry)
    result = []
    for variant in ("original", "relevant", "irrelevant"):
        scene, intervention = ((original, {"kind": "original", "operation": "none"}) if variant == "original"
                               else counterfactual(original, variant, entry["seed"]))
        answer, evidence = execute(scene)
        #这里的evidence不同人物情况不同
        #对于数图形：这里证据包括被计数的目标图形，以及计数时使用的框。干扰图形不加入证据
        #对于位置关系，这里证据包括起始对象、定位链中的中间对象和最终比较的对象。如果两条链经过同一个对象，它只出现一次
        #对于补角计算，这里证据包括主直线和参与求和的已知角。当前实现中，未知角 o91 不加入证据，独立小图中的干扰角也不加入。
        #对于视觉算术，这里证据就是算式实际读取的数字对象，干扰数字不加入

        image, regions = render_scene(scene)
        #regions 是一个字典，记录每个对象在最终图片中的位置范围
        #一个对象包括两个键。
        # geometry_bbox：对象本身的包围框，例如图形或数字卡片所在范围。
        # label_bbox：对象编号等文字标签的包围框

        buffer = io.BytesIO()   #在内存中创建一个存放二进制数据的缓冲区
        image.save(buffer, format="PNG")
        pixels = buffer.getvalue()      #取出全部内容，得到 bytes 类型的数据

        identifier = f"{entry['group_id']}_{variant}"
        sample = {
            "data_version": VERSION, "sample_id": identifier, "counterfactual_group": entry["group_id"],
            "parent_sample_id": None if variant == "original" else f"{entry['group_id']}_original",
            "variant": variant, "seed": entry["seed"], "task_family": entry["task_family"],
            "template_family": entry["task_family"] + "." + entry["template_id"], "template_id": entry["template_id"],
            "difficulty": entry["difficulty"], "split": entry["split"], "parameter_regime": entry["parameter_regime"],
            "render_style": entry["style_id"], "question": question(scene), "answer": answer,
            "answer_type": "categorical" if entry["task_family"] == "spatial_relation" else "integer",
            "evidence_object_ids": evidence, "reasoning_program": scene["program"], "scene_graph": scene,
            "intervention": intervention, "object_regions": regions, "image_size": list(image.size),
            "image_path": f"images/{identifier}.png", "image_sha256": hashlib.sha256(pixels).hexdigest(),
        }
        sample["metadata"] = {key: copy.deepcopy(sample[key]) for key in GOLD_FIELDS}
        result.append((sample, pixels))
    first, relevant, irrelevant = [row for row, _ in result]
    if first["answer"] == relevant["answer"] or first["answer"] != irrelevant["answer"]:
        raise ValueError("Invalid counterfactual answers")
    if first["evidence_object_ids"] != irrelevant["evidence_object_ids"]:
        raise ValueError("Irrelevant intervention changed evidence")
    if len({row["question"] for row, _ in result}) != 1 or len({canonical_json(row["reasoning_program"]) for row, _ in result}) != 1:
        raise ValueError("Counterfactual changed the question/program")
    if len({row["image_sha256"] for row, _ in result}) != 3:
        raise ValueError("Counterfactual is not visible")
    return result

#筛选出指定数据集划分的样本，并调整它们的图片相对路径
#rows：所有样本组成的列表，每个样本是一个字典。
def split_rows(rows, split):
    result = []
    for row in rows:
        if row["split"] == split:
            item = dict(row)
            item["image_path"] = "../" + row["image_path"]      #"../" 在相对路径中表示上一级目录，也就是父目录
            result.append(item)
    return result


def text_only_rows(rows, split):
    # 只给模型问题；无图片、答案、程序、难度或真值证据。
    return [{"sample_id": row["sample_id"], "question": row["question"]} for row in rows if row["split"] == split]


def generate_dataset(config: Stage3Config, output_dir: Path, progress=None):
    root = Path(output_dir).resolve()
    fonts = font_hashes()
    root.mkdir(parents=True, exist_ok=False)
    for folder in ("images", "splits", "text_only"):
        (root / folder).mkdir()
    plan = generation_plan(config)
    run = {"status": "running", "data_version": VERSION, "config": config.to_dict(),
           "started_at": datetime.now(timezone.utc).isoformat(), "git": _git_snapshot(),
           "python": platform.python_version(), "pillow": PIL.__version__, "fonts": fonts,
           "generator_sha256": source_hashes(), "count_unit": "base counterfactual groups; 3 image records each"}
    write_json(root / "run.json", run)
    write_rows(root / "generation_plan.jsonl", plan)
    rows = []
    try:
        with (root / "samples.jsonl.partial").open("w", encoding="utf-8", newline="\n") as handle:
            for i, entry in enumerate(plan, 1):
                for row, png in generate_group(entry):
                    (root / row["image_path"]).write_bytes(png)
                    handle.write(canonical_json(row) + "\n")
                    rows.append(row)
                if progress and (i % 100 == 0 or i == len(plan)):
                    progress(f"Generated {i}/{len(plan)} groups")
        (root / "samples.jsonl.partial").rename(root / "samples.jsonl")
        for split in SPLIT_WEIGHTS:
            write_rows(root / "splits" / f"{split}.jsonl", split_rows(rows, split))
            write_rows(root / "text_only" / f"{split}.jsonl", text_only_rows(rows, split))
        report = validate_dataset(root, progress)
        write_json(root / "validation_report.json", report)
        (root / "data_report_v001.md").write_text(markdown_report(report), encoding="utf-8")
        run["status"] = "completed"
        run["group_count"], run["sample_count"] = len(plan), len(rows)
        return report
    except BaseException as exc:
        run.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        run["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(root / "run.json", run)


def validate_dataset(root: Path, progress=None, *, image_comparison="bytes"):
    if image_comparison not in ("bytes", "pixels"):
        raise ValueError("image_comparison must be bytes or pixels")
    root = Path(root).resolve()
    run = json.loads((root / "run.json").read_text(encoding="utf-8"))
    if run["data_version"] != VERSION or run["fonts"] != font_hashes():
        raise ValueError("Data version or font digest differs")
    config = Stage3Config(**run["config"])
    plan = read_rows(root / "generation_plan.jsonl")
    if plan != generation_plan(config):
        raise ValueError("Generation plan does not match saved configuration")
    rows = read_rows(root / "samples.jsonl")
    if len(rows) != len(plan) * 3:
        raise ValueError("Dataset is incomplete")
    ids = {row["sample_id"] for row in rows}
    if len(ids) != len(rows):
        raise ValueError("Duplicate sample ID")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["counterfactual_group"]].append(row)
    expected_paths = set()
    for i, entry in enumerate(plan, 1):
        saved = grouped.get(entry["group_id"], [])
        expected = generate_group(entry)
        # PNG compression can differ across zlib builds while decoded pixels
        # remain identical. Only its regenerated hash may differ in pixel mode;
        # the saved hash is still checked against the actual uploaded file.
        expected_rows = [row for row, _ in expected]
        comparison_rows = saved
        if image_comparison == "pixels" and len(saved) == len(expected_rows):
            comparison_rows = [{**row, "image_sha256": current["image_sha256"]}
                               for row, current in zip(saved, expected_rows)
                               if "image_sha256" in row]
        if comparison_rows != expected_rows:
            raise ValueError(f"Record/group differs from saved scene generation: {entry['group_id']}")
        for original_row, (row, png) in zip(saved, expected):
            path = root / row["image_path"]
            if path.is_symlink() or not path.resolve().is_relative_to(root / "images"):
                raise ValueError("Image escapes dataset directory")
            expected_paths.add(path)
            actual = path.read_bytes()
            if hashlib.sha256(actual).hexdigest() != original_row["image_sha256"]:
                raise ValueError(f"Image checksum differs from saved manifest: {row['sample_id']}")
            if image_comparison == "bytes":
                if actual != png:
                    raise ValueError(f"Image checksum/pixels differ: {row['sample_id']}")
            else:
                with Image.open(io.BytesIO(actual)) as uploaded, Image.open(io.BytesIO(png)) as regenerated:
                    if (uploaded.format != "PNG" or getattr(uploaded, "n_frames", 1) != 1
                            or uploaded.mode != regenerated.mode or uploaded.size != regenerated.size
                            or uploaded.tobytes() != regenerated.tobytes()):
                        raise ValueError(f"Image pixels differ from regenerated scene: {row['sample_id']}")
        if progress and (i % 100 == 0 or i == len(plan)):
            progress(f"Verified {i}/{len(plan)} groups")
    if expected_paths != set((root / "images").iterdir()):
        raise ValueError("Images and records are not one-to-one")
    for folder, expected_names in (("splits", SPLIT_WEIGHTS), ("text_only", SPLIT_WEIGHTS)):
        if {p.name for p in (root / folder).iterdir()} != {f"{name}.jsonl" for name in expected_names}:
            raise ValueError("Unexpected or missing split manifest")
    for split in SPLIT_WEIGHTS:
        if read_rows(root / "splits" / f"{split}.jsonl") != split_rows(rows, split):
            raise ValueError(f"Split view changed: {split}")
        if read_rows(root / "text_only" / f"{split}.jsonl") != text_only_rows(rows, split):
            raise ValueError(f"Text-only view changed or contains gold data: {split}")
    report = audit_rows(rows)
    report["image_validation"] = {"comparison": image_comparison, "saved_sha256_checked": True,
                                  "font_layout": "BASIC"}
    return report


def rebuild_dataset(source: Path, destination: Path, progress=None):
    """从保存的计划/种子重建；无需原 PNG 存在，拒绝不同代码/字体偷偷重建。"""
    run = json.loads((source / "run.json").read_text(encoding="utf-8"))
    if run["data_version"] != VERSION or run["generator_sha256"] != source_hashes() or run["fonts"] != font_hashes():
        raise ValueError("Rebuild requires the recorded generator version and fonts")
    config = Stage3Config(**run["config"])
    if read_rows(source / "generation_plan.jsonl") != generation_plan(config):
        raise ValueError("Source plan is corrupt")
    # 先核对清单，避免在来源已被修改时创建一个貌似成功的重建数据集。
    expected = [row for entry in generation_plan(config) for row, _ in generate_group(entry)]
    if read_rows(source / "samples.jsonl") != expected:
        raise ValueError("Source manifest is corrupt")
    return generate_dataset(config, destination, progress)
