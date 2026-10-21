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

from data_engine.dataset import _git_snapshot
from .audit import audit_rows, canonical_json, markdown_report
from .config import FONT_DIR, SPLIT_WEIGHTS, VERSION, Stage3Config, generation_plan
from .program import execute
from .render import render_scene
from .tasks import counterfactual, generate_scene, question

GOLD_FIELDS = ("data_version", "task_family", "template_family", "difficulty", "split", "answer",
               "answer_type", "evidence_object_ids", "reasoning_program", "counterfactual_group", "variant",
               "render_style", "parameter_regime", "seed")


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


def write_rows(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(canonical_json(row) + "\n")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def font_hashes():
    return {name: hashlib.sha256((FONT_DIR / name).read_bytes()).hexdigest()
            for name in ("DejaVuSans.ttf", "DejaVuSerif.ttf")}


def source_hashes():
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(Path(__file__).parent.glob("*.py"))}


def generate_group(entry):
    original = generate_scene(entry)
    result = []
    for variant in ("original", "relevant", "irrelevant"):
        scene, intervention = ((original, {"kind": "original", "operation": "none"}) if variant == "original"
                               else counterfactual(original, variant, entry["seed"]))
        answer, evidence = execute(scene)
        image, regions = render_scene(scene)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        pixels = buffer.getvalue()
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


def split_rows(rows, split):
    result = []
    for row in rows:
        if row["split"] == split:
            item = dict(row)
            item["image_path"] = "../" + row["image_path"]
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


def validate_dataset(root: Path, progress=None):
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
        if saved != [row for row, _ in expected]:
            raise ValueError(f"Record/group differs from saved scene generation: {entry['group_id']}")
        for row, png in expected:
            path = root / row["image_path"]
            if path.is_symlink() or not path.resolve().is_relative_to(root / "images"):
                raise ValueError("Image escapes dataset directory")
            expected_paths.add(path)
            if path.read_bytes() != png:
                raise ValueError(f"Image checksum/pixels differ: {row['sample_id']}")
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
    return audit_rows(rows)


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
