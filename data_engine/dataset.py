"""串联生成、验证、序列化，并提供已有数据集的独立复核入口。"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import PIL
from PIL import Image

from data_engine.config import DATA_VERSION, GeneratorConfig
from data_engine.counterfactuals.transforms import make_counterfactual
from data_engine.generators.evidence import extract_evidence
from data_engine.generators.executor import execute_answer
from data_engine.generators.questions import generate_question
from data_engine.generators.scenes import generate_scene
from data_engine.renderers.pillow_renderer import render_scene
from data_engine.validators.samples import validate_counterfactual_group, validate_sample


GOLD_FIELDS = ("answer", "answer_type", "evidence_object_ids", "reasoning_program",
               "template_family", "difficulty", "counterfactual_group", "variant",
               "parent_sample_id", "data_version")


#把 value 转成 JSON 字符串
def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

#相同的 seed 和 index 总会得到相同结果；改变其中任意一个，通常会得到不同结果。因此它适合给每个样本生成可复现的独立随机种子
def _seed(seed: int, index: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{index}".encode()).digest()[:8], "big")



def generate_group(config: GeneratorConfig, index: int) -> list[tuple[dict, Image.Image]]:
    """返回一个原图 + 两个反事实；index 从 0 开始，不读写磁盘。"""
    if type(index) is not int or index < 0:
        raise ValueError("Group index must be a nonnegative integer")
    family = config.task_families[index % len(config.task_families)]#根据样本序号交替生成任务类别

    #例如有 3 种任务类型，难度为 [1, 2]，那么 index 为 0–2 时选难度 1，3–5 时选难度 2，6–8 时又选难度 1。
    difficulty = config.difficulties[(index // len(config.task_families)) % len(config.difficulties)]
    seed = _seed(config.seed, index)
    scene = generate_scene(family, seed, difficulty, config)
    original_id = f"{family}_{index + 1:06d}_original"
    result = []
    for variant in ("original", "relevant", "irrelevant"):
        if variant == "original":
            variant_scene, intervention = scene, {"kind": "original", "operation": "none"}
        else:
            variant_scene, intervention = make_counterfactual(scene, variant, seed + 1)
        question, program, answer_type = generate_question(variant_scene)
        image, regions = render_scene(variant_scene)
        sample_id = f"{family}_{index + 1:06d}_{variant}"
        sample = {
            "sample_id": sample_id, "data_version": DATA_VERSION, "seed": seed,
            "template_family": family, "difficulty": difficulty, "question": question,
            "answer": execute_answer(variant_scene, program), "answer_type": answer_type,
            "evidence_object_ids": extract_evidence(variant_scene, program),
            "reasoning_program": program, "counterfactual_group": f"cf_{index + 1:06d}",
            "variant": variant, "parent_sample_id": None if variant == "original" else original_id,
            "intervention": intervention, "render_style": variant_scene["style"]["name"],
            "image_path": f"images/{sample_id}.png", "scene_graph": variant_scene,
            "object_regions": regions,
        }
        # 现有推理入口只转存 metadata；这里显式复制真值，避免推理后丢失。
        #把它们再复制到 metadata，是为了适配现有推理流程：该流程会把 sample.metadata 转存到推理结果中。
        # 这样结果里仍保留正确答案和分组信息，便于后续评估；数据集复核时也会检查这份副本与顶层字段一致
        sample["metadata"] = {key: sample[key] for key in GOLD_FIELDS}
        validate_sample(sample)
        result.append((sample, image))
    validate_counterfactual_group([sample for sample, _ in result])
    return result


#读取当前项目的 Git 提交编号，并判断工作目录有没有未提交的改动
def _git_snapshot() -> dict:
    root = Path(__file__).resolve().parents[1]
    def git(*args: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", "-c", f"safe.directory={root.as_posix()}", *args], cwd=root,
                stderr=subprocess.DEVNULL, text=True, timeout=10,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return None
    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def generate_dataset(config: GeneratorConfig, output_dir: Path) -> dict:
    """新建输出目录；中断/失败的目录留存 failed/running 状态，拒绝静默覆盖。"""
    output_dir = output_dir.expanduser().resolve()

    #创建输出目录，exist_ok=False表示已存在则报错，避免覆盖
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "images").mkdir()

    #run 是一次数据集生成任务的运行记录
    run = {"status": "running", "data_version": DATA_VERSION,
           "started_at": datetime.now(timezone.utc).isoformat(), "finished_at": None,
           "config": config.to_dict(), "git": _git_snapshot(),
           "environment": {"python": platform.python_version(), "pillow": PIL.__version__},
           "font_sha256": (hashlib.sha256(Path(config.font_path).read_bytes()).hexdigest()
                           if config.font_path else None)}
    _save_json(output_dir / "run.json", run)
    try:
        partial = output_dir / "samples.jsonl.partial"
        with partial.open("w", encoding="utf-8", newline="\n") as handle:
            for index in range(config.num_base_samples):
                for sample, image in generate_group(config, index):
                    image_path = output_dir / sample["image_path"]
                    image.save(image_path, format="PNG")
                    sample["image_sha256"] = hashlib.sha256(image_path.read_bytes()).hexdigest()
                    handle.write(_json(sample) + "\n")
                handle.flush()
        partial.rename(output_dir / "samples.jsonl")
        report = validate_dataset(output_dir)
        _save_json(output_dir / "validation_report.json", report)
        run.update(status="completed", counts={"original": config.num_base_samples,
                                                "relevant": config.num_base_samples,
                                                "irrelevant": config.num_base_samples})
    except BaseException as exc:
        run.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        run["finished_at"] = datetime.now(timezone.utc).isoformat()
        _save_json(output_dir / "run.json", run)
    return report


def validate_dataset(output_dir: Path) -> dict:
    """从磁盘逐条复核，包括重新渲染比对像素，不能把生成标签本身当作正确性证明。"""
    output_dir = output_dir.expanduser().resolve()
    run = json.loads((output_dir / "run.json").read_text(encoding="utf-8"))
    config = GeneratorConfig(**run["config"])
    if run["data_version"] != DATA_VERSION:
        raise ValueError("Unsupported dataset version")
    if config.font_path and hashlib.sha256(Path(config.font_path).read_bytes()).hexdigest() != run["font_sha256"]:
        raise ValueError("Custom font changed since generation")
    groups = defaultdict(list)
    seen_ids, seen_images = set(), set()
    families, difficulties, variants = Counter(), Counter(), Counter()
    answers = defaultdict(Counter)
    with (output_dir / "samples.jsonl").open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                sample = json.loads(line)
                validate_sample(sample)
                sample_id = sample["sample_id"]
                if not isinstance(sample_id, str) or not sample_id or sample_id in seen_ids:
                    raise ValueError("Empty or duplicate sample ID")
                seen_ids.add(sample_id)
                if sample["metadata"] != {key: sample[key] for key in GOLD_FIELDS}:
                    raise ValueError("Inference metadata does not match ground truth")
                image_path = (output_dir / sample["image_path"]).resolve()
                if (not image_path.is_relative_to(output_dir / "images") or image_path.suffix != ".png"
                        or image_path in seen_images):
                    raise ValueError("Image path is duplicated or outside the images directory")
                seen_images.add(image_path)
                if hashlib.sha256(image_path.read_bytes()).hexdigest() != sample["image_sha256"]:
                    raise ValueError("Image checksum mismatch")
                expected, regions = render_scene(sample["scene_graph"])
                if regions != sample["object_regions"]:
                    raise ValueError("Object mapping does not match the renderer")
                with Image.open(image_path) as image:
                    image.load()
                    if image.size != expected.size or image.convert("RGB").tobytes() != expected.tobytes():
                        raise ValueError("Image pixels do not match the scene graph")
                groups[sample["counterfactual_group"]].append(sample)
                families[sample["template_family"]] += 1
                difficulties[str(sample["difficulty"])] += 1
                variants[sample["variant"]] += 1
                answers[sample["template_family"]][sample["answer"]] += 1
            except (KeyError, TypeError, ValueError, OSError) as exc:
                raise ValueError(f"Manifest line {line_number}: {exc}") from exc
    if not seen_ids:
        raise ValueError("Dataset is empty")
    if len(seen_ids) != 3 * config.num_base_samples or len(groups) != config.num_base_samples:
        raise ValueError("Dataset is incomplete or does not match run.json sample counts")
    for group_id, group in groups.items():
        try:
            validate_counterfactual_group(group)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Group {group_id}: {exc}") from exc
    if seen_images != {path.resolve() for path in (output_dir / "images").glob("*.png")}:
        raise ValueError("Images and manifest are not one-to-one")
    return {"status": "passed", "sample_count": len(seen_ids), "group_count": len(groups),
            "family_counts": dict(families), "difficulty_counts": dict(difficulties),
            "variant_counts": dict(variants), "answer_distributions": {k: dict(v) for k, v in answers.items()},
            "checks": {"answer_program": len(seen_ids), "evidence": len(seen_ids),
                       "image_scene_match": len(seen_ids), "relevant_changes_answer": len(groups),
                       "irrelevant_keeps_answer": len(groups)},
            "note": "Program/scene consistency checks; not a model accuracy or human visual-audit score."}
