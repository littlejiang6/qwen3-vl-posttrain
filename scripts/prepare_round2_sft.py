"""Derive the compact counting targets for round two from the verified round-one release."""

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_engine.config import COLOR_NAMES, SHAPE_NAMES
from data_engine.stage3.program import execute, object_index
from evaluation.parse_output import parse_output
from evaluation.record_baseline import sha256_file
from training.sft_data import load_sft


def count_analysis(scene):
    """Describe only the count operations present in the round-one training split."""
    objects = object_index(scene)

    def describe(node):
        if node["op"] != "count":
            raise ValueError(f"Unexpected counting operand: {node}")
        region = node.get("region")
        location = {"left": "左框", "right": "右框"}[objects[region]["name"]] if region else "全图"
        category = COLOR_NAMES[node["color"]] + SHAPE_NAMES[node["shape"]]
        value, _ = execute(scene, node)
        return location, f"{category}{value}个", value

    program = scene["program"]
    if program["op"] == "count":
        location, description, _ = describe(program)
        return f"{location}中{description}。"
    if program["op"] not in ("add", "sub"):
        raise ValueError(f"Unexpected round-one count operation: {program}")
    location, left, a = describe(program["left"])
    right_location, right, b = describe(program["right"])
    if location != right_location:
        raise ValueError("Unexpected cross-region operation in the training split")
    sign = "+" if program["op"] == "add" else "-"
    answer, _ = execute(scene)
    return f"{location}中{left}，{right}；{a} {sign} {b} = {answer}。"


def prepare(source, destination):
    source, destination = source.resolve(), destination.resolve()
    if destination.exists() or destination.parent != source.parent:
        raise ValueError("Choose a new sibling of the round-one SFT directory")
    card, _ = load_sft(source)  # Verify both manifests, trajectory files and image digests.
    dataset = (source / card["dataset"]).resolve()
    counts = Counter()
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / destination.name
        stage.mkdir()
        manifest = dataset / "splits" / "train.jsonl"
        with manifest.open(encoding="utf-8") as scenes, (source / "train.jsonl").open("rb") as original, (stage / "train.jsonl").open("wb") as output:
            for scene_line, old_line in zip(scenes, original, strict=True):
                entry, row = json.loads(scene_line), json.loads(old_line)
                for key in ("sample_id", "split", "variant", "question", "image_sha256", "counterfactual_group", "task_family", "difficulty"):
                    if entry[key] != row[key]:
                        raise ValueError(f"Source mismatch for {row['sample_id']}: {key}")
                if row["split"] != "train" or (source / row["image_path"]).resolve() != (manifest.parent / entry["image_path"]).resolve():
                    raise ValueError(f"Unexpected split or image: {row['sample_id']}")
                if row["task_family"] != "count_by_color_shape":
                    output.write(old_line)
                    continue
                scene = entry["scene_graph"]
                answer, evidence = execute(scene)
                old = parse_output(row["target"])
                if (not old["parse_success"] or answer != old["answer"] or evidence != old["evidence"]
                        or (answer, evidence) != (entry["answer"], entry["evidence_object_ids"])):
                    raise ValueError(f"Unverified original supervision: {row['sample_id']}")
                start = row["target"].index("<analysis>") + len("<analysis>")
                end = row["target"].index("</analysis>", start)
                row["target"] = row["target"][:start] + "\n" + count_analysis(scene) + "\n" + row["target"][end:]
                new = parse_output(row["target"])
                if not new["parse_success"] or new["answer"] != answer or new["evidence"] != evidence:
                    raise ValueError(f"Invalid compact target: {row['sample_id']}")
                row["target_source"] = "verified_count_compact_v1"
                newline = b"\r\n" if old_line.endswith(b"\r\n") else b"\n"
                output.write(json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8") + newline)
                counts[row["difficulty"]] += 1
        if sum(counts.values()) != card["counts"]["train"]["tasks"]["count_by_color_shape"]:
            raise ValueError("Number of changed count targets differs from the source card")
        shutil.copyfile(source / "validation.jsonl", stage / "validation.jsonl")
        card["files"]["train.jsonl"] = sha256_file(stage / "train.jsonl")
        card["target_source"] = "verified_program_v1_with_compact_train_counts"
        card["derivation"] = {"parent": source.name, "parent_card_sha256": sha256_file(source / "sft_data.json"),
                              "changed_count_targets_by_difficulty": dict(sorted(counts.items()))}
        (stage / "sft_data.json").write_bytes((json.dumps(card, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        stage.rename(destination)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "datasets/generated/stage5_sft_v002")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "datasets/generated/stage5_sft_round2_v001")
    args = parser.parse_args()
    print("Rewritten training count targets by difficulty:", dict(sorted(prepare(args.source, args.output_dir).items())))
