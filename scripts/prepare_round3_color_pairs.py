"""Build the round-three color-only counterfactuals on round-two training data."""

import copy
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_engine.config import COLORS
from data_engine.stage3.config import STYLES
from data_engine.stage3.program import execute
from evaluation.parse_output import parse_output
from evaluation.record_baseline import sha256_file
from scripts.prepare_round2_sft import count_analysis
from training.sft_data import load_sft


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def recolor_pair(original, old):
    scene = copy.deepcopy(original["scene_graph"])
    left, right = scene["program"]["left"], scene["program"]["right"]
    left_before, _ = execute(scene, left)
    right_before, _ = execute(scene, right)
    left_after, _ = execute(old["scene_graph"], left)
    expected_delta = int(left_after) - int(left_before)
    if abs(expected_delta) != 1:
        raise ValueError("Unexpected original intervention")
    rng = random.Random(original["sample_id"])
    shapes = [o for o in scene["objects"] if o["kind"] == "shape" and o["shape"] == left["shape"]]
    rng.shuffle(shapes)
    for obj in shapes:
        previous = obj["color"]
        colors = sorted(set(COLORS) - {previous})
        rng.shuffle(colors)
        for color in colors:
            obj["color"] = color
            after_left, _ = execute(scene, left)
            after_right, _ = execute(scene, right)
            answer, evidence = execute(scene)
            if (after_left == left_after and after_right == right_before and answer == old["answer"]
                    and (set(evidence) ^ set(original["evidence_object_ids"])) == {obj["id"]}):
                return scene, obj["id"], previous, color, expected_delta
        obj["color"] = previous
    return None


def paint_shape(source, output, bounds, palette, previous, color):
    # Reuse the original raster so text, placement and every non-target pixel are identical.
    with Image.open(source) as original:
        image = original.convert("RGB")
    x0, y0, x1, y1 = bounds
    before, after = (ImageColor.getrgb(palette[c]) for c in (previous, color))
    changed = 0
    pixels = image.load()
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            if pixels[x, y] == before:
                pixels[x, y] = after
                changed += 1
    if changed < 100:
        raise ValueError("Target fill was not found inside its annotated bounding box")
    image.save(output)
    return changed


def prepare():
    parent = ROOT / "datasets/generated/stage5_sft_round2_v001"
    dest = parent.with_name("stage5_sft_round3_color_v001")
    if dest.exists():
        raise FileExistsError(dest)
    card, _ = load_sft(parent)
    if card["files"]["train.jsonl"] != "3c72df919780cd50b8fcf5ade318e4d4bc8060f9dcee5fbd3236b60a17c3d98a":
        raise ValueError("Expected the frozen round-two train release")
    splits = (parent / card["dataset"] / "splits").resolve()
    manifest = {r["sample_id"]: r for r in read_jsonl(splits / "train.jsonl")}
    image_hashes = {r["image_sha256"] for p in splits.glob("*.jsonl") for r in read_jsonl(p)}
    heldout_groups = {r["counterfactual_group"] for p in splits.glob("*.jsonl") if p.stem != "train" for r in read_jsonl(p)}
    counts = Counter()
    with TemporaryDirectory(dir=parent.parent) as tmp:
        stage = Path(tmp) / dest.name
        (stage / "images").mkdir(parents=True)
        with (stage/"pair_changes.jsonl").open("w", encoding="utf-8", newline="\n") as changes, (parent/"train.jsonl").open("rb") as source, (stage/"train.jsonl").open("wb") as out:
            for line in source:
                row = json.loads(line)
                if row["task_family"] != "count_by_color_shape" or row["difficulty"] not in (3, 4) or row["variant"] != "relevant":
                    out.write(line)
                    continue
                group = row["counterfactual_group"]
                old = manifest[row["sample_id"]]
                original = manifest[group + "_original"]
                if group in heldout_groups or original["question"] != row["question"]:
                    raise ValueError("Group or question mismatch")
                change = recolor_pair(original, old)
                if not change:
                    out.write(line)
                    continue
                scene, oid, previous, color, delta = change
                sid = group + "_recolor_relevant"
                img = "images/" + sid + ".png"
                changed_pixels = paint_shape(splits / original["image_path"], stage / img,
                    original["object_regions"][oid]["geometry_bbox"], STYLES[original["render_style"]]["palette"], previous, color)
                digest = sha256_file(stage / img)
                if digest in image_hashes or sid in manifest:
                    raise ValueError("Duplicate sample or image")
                image_hashes.add(digest)
                answer, evidence = execute(scene)
                analysis = count_analysis(scene)
                if analysis != parse_output(row["target"])["analysis"]:
                    raise ValueError("The matched condition changed the compact subtotals")
                target = f"<evidence>\n{', '.join(evidence)}\n</evidence>\n<analysis>\n{analysis}\n</analysis>\n<answer>\n{answer}\n</answer>"
                if not parse_output(target)["parse_success"]:
                    raise ValueError("Invalid derived supervision")
                record = dict(sample_id=sid, replaced_sample_id=row["sample_id"], parent_sample_id=original["sample_id"],
                    object_id=oid, old_color=previous, new_color=color, left_count_delta=delta, changed_pixels=changed_pixels,
                    answer=answer, evidence=evidence, image_sha256=digest)
                print(json.dumps(record, ensure_ascii=False), file=changes)
                row.update(sample_id=sid, image_sha256=digest, image_path=img, target=target,
                           target_source="verified_count_compact_recolor_v1")
                out.write((json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode())
                counts[f"d{row['difficulty']}_delta{delta:+d}"] += 1
        if not counts:
            raise ValueError("No counterfactuals selected")
        shutil.copyfile(parent/"validation.jsonl", stage/"validation.jsonl")
        for name in ("train.jsonl", "pair_changes.jsonl"):
            card["files"][name] = sha256_file(stage/name)
        card["target_source"] = "round2_compact_with_train_color_counterfactuals"
        card["derivation"] = dict(parent=parent.name, parent_card_sha256=sha256_file(parent/"sft_data.json"),
            parent_train_sha256=sha256_file(parent/"train.jsonl"), train_overlay="pair_changes.jsonl",
            source_manifests_role="Base release; rebuild each changed scene from its original and the overlay.",
            counts=dict(sorted(counts.items())))
        (stage/"sft_data.json").write_bytes((json.dumps(card, ensure_ascii=False, indent=2) + "\n").encode())
        stage.rename(dest)
    print(dest, dict(sorted(counts.items())))


if __name__ == "__main__":
    prepare()
