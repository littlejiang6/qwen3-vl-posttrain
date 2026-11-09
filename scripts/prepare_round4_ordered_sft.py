"""Derive class-ordered count evidence from the frozen round-two SFT release."""

import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_engine.stage3.program import execute
from evaluation.parse_output import parse_output
from evaluation.record_baseline import sha256_file
from scripts.prepare_round2_sft import count_analysis
from training.sft_data import load_sft


def ordered_ids(scene):
    program = scene["program"]
    if program["op"] == "count":
        operands = [program]
    elif program["op"] in ("add", "sub"):
        operands = [program["left"], program["right"]]
    else:
        raise ValueError(f"Unsupported training count program: {program}")
    regions = list(dict.fromkeys(node["region"] for node in operands if node.get("region")))
    ids = regions.copy()
    for node in operands:
        if node["op"] != "count":
            raise ValueError("Expected a single category per operand")
        subtotal, evidence = execute(scene, node)
        shapes = [oid for oid in evidence if oid != node.get("region")]
        if len(shapes) != int(subtotal):
            raise ValueError("Category subtotal and evidence disagree")
        ids.extend(shapes)
    if len(ids) != len(set(ids)):
        raise ValueError("Training categories overlap")
    return ids


def prepare():
    parent = ROOT / "datasets/generated/stage5_sft_round2_v001"
    dest = parent.with_name("stage5_sft_round4_ordered_v001")
    if dest.exists():
        raise FileExistsError(dest)
    card_sha = sha256_file(parent / "sft_data.json")
    if card_sha != "ea960d0b33f5b573491e43e1bbfd6a05213083480792d0c2f730307ac9442d19":
        raise ValueError("Expected the archived round-two SFT data card")
    card, _ = load_sft(parent)
    manifest = parent / card["dataset"] / "splits/train.jsonl"
    changed = Counter()
    with TemporaryDirectory(dir=parent.parent) as tmp:
        stage = Path(tmp) / dest.name
        stage.mkdir()
        with (parent / "train.jsonl").open("rb") as train, manifest.open("rb") as scenes, (stage / "train.jsonl").open("wb") as out:
            for line, scene_line in zip(train, scenes, strict=True):
                row, source = json.loads(line), json.loads(scene_line)
                if row["sample_id"] != source["sample_id"] or row["split"] != "train":
                    raise ValueError("Training manifest differs from the source release")
                if row["task_family"] == "count_by_color_shape":
                    scene = source["scene_graph"]
                    answer, evidence = execute(scene)
                    parsed = parse_output(row["target"])
                    order = ordered_ids(scene)
                    if (not parsed["parse_success"] or parsed["answer"] != answer or parsed["evidence"] != evidence
                            or sorted(order) != evidence or parsed["analysis"] != count_analysis(scene)):
                        raise ValueError(f"Invalid count target for {row['sample_id']}")
                    if order != evidence:
                        before = "<evidence>\n" + ", ".join(evidence) + "\n</evidence>"
                        after = "<evidence>\n" + ", ".join(order) + "\n</evidence>"
                        if not row["target"].startswith(before):
                            raise ValueError("Unexpected parent target format")
                        row["target"] = after + row["target"][len(before):]
                        row["target_source"] = "verified_count_compact_ordered_v1"
                        newline = b"\r\n" if line.endswith(b"\r\n") else b"\n"
                        line = json.dumps(row, ensure_ascii=False, sort_keys=True).encode() + newline
                        changed[row["difficulty"]] += 1
                out.write(line)
        shutil.copyfile(parent / "validation.jsonl", stage / "validation.jsonl")
        card["files"]["train.jsonl"] = sha256_file(stage / "train.jsonl")
        card["target_source"] = "round2_with_class_ordered_train_count_ids"
        card["derivation"] = {"parent": parent.name, "parent_card_sha256": card_sha,
                              "order": "region once first, then operands in question order; lexical IDs within category",
                              "changed_targets_by_difficulty": dict(sorted(changed.items()))}
        (stage / "sft_data.json").write_bytes((json.dumps(card, ensure_ascii=False, indent=2) + "\n").encode())
        stage.rename(dest)
    print(dest, dict(sorted(changed.items())))


if __name__ == "__main__":
    prepare()
