"""Derive and audit round five by changing only the two-category separator."""

import argparse
import copy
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
from scripts.prepare_round4_ordered_sft import ordered_ids
from training.sft_data import load_sft

PARENT = "stage5_sft_round4_ordered_v001"
DESTINATION = "stage5_sft_round5_linebreak_v001"
PARENT_SHA = "1d95ad7116b18a0839ad3ba68511ce9e55cc59408b2968fee2abc83ba2f9dad7"


def rewritten_target(row, source):
    scene = source["scene_graph"]
    answer, evidence = execute(scene)
    parsed = parse_output(row["target"])
    if (not parsed["parse_success"] or parsed["answer"] != answer
            or sorted(parsed["evidence"]) != evidence
            or (answer, evidence) != (source["answer"], source["evidence_object_ids"])):
        raise ValueError(f"Invalid supervision for {row['sample_id']}")
    if row["task_family"] != "count_by_color_shape":
        return row["target"], None
    if parsed["evidence"] != ordered_ids(scene) or parsed["analysis"] != count_analysis(scene):
        raise ValueError(f"Unexpected round-four count order or analysis for {row['sample_id']}")
    program = scene["program"]
    if program["op"] == "count":
        return row["target"], None
    if program["op"] not in ("add", "sub"):
        raise ValueError("Expected a two-category add/sub program")
    left, right = program["left"], program["right"]
    if left.get("region") != right.get("region"):
        raise ValueError("Unexpected cross-region count program")
    region = left.get("region")
    blocks, subtotals = [], []
    for node in (left, right):
        subtotal, ids = execute(scene, node)
        shapes = [oid for oid in ids if oid != region]
        if not shapes or len(shapes) != int(subtotal):
            raise ValueError("Expected nonempty verified category members")
        blocks.append(shapes)
        subtotals.append(int(subtotal))
    head = ([region] if region else []) + blocks[0]
    before = "<evidence>\n" + ", ".join(head + blocks[1]) + "\n</evidence>"
    after = "<evidence>\n" + ", ".join(head) + "\n" + ", ".join(blocks[1]) + "\n</evidence>"
    if not row["target"].startswith(before):
        raise ValueError("Unexpected parent evidence serialization")
    target = after + row["target"][len(before):]
    new = parse_output(target)
    if (not new["parse_success"] or new["evidence"] != parsed["evidence"]
            or new["analysis"] != parsed["analysis"] or new["answer"] != parsed["answer"]):
        raise ValueError("Linebreak changed supervision semantics")
    return target, dict(sample_id=row["sample_id"], difficulty=row["difficulty"],
                        region=region, category_ids=blocks, subtotals=subtotals,
                        boundary=[blocks[0][-1], blocks[1][0]])


def derive(parent, output):
    if sha256_file(parent / "sft_data.json") != PARENT_SHA:
        raise ValueError("Expected the frozen round-four data card")
    card, _ = load_sft(parent)
    manifest = parent / card["dataset"] / "splits/train.jsonl"
    counts, audits, payload = Counter(), [], []
    with (parent / "train.jsonl").open("rb") as training, manifest.open("rb") as scenes:
        for line, scene_line in zip(training, scenes, strict=True):
            row, source = json.loads(line), json.loads(scene_line)
            for key in ("sample_id", "split", "variant", "question", "image_sha256",
                        "counterfactual_group", "task_family", "difficulty"):
                if row[key] != source[key]:
                    raise ValueError(f"Source mismatch for {row['sample_id']}: {key}")
            if (row["split"] != "train" or (parent / row["image_path"]).resolve()
                    != (manifest.parent / source["image_path"]).resolve()):
                raise ValueError("Training source image or split differs")
            target, audit = rewritten_target(row, source)
            if audit:
                old = json.dumps(row["target"], ensure_ascii=False).encode("utf-8")
                new = json.dumps(target, ensure_ascii=False).encode("utf-8")
                if line.count(old) != 1:
                    raise ValueError("Target must have a unique byte representation")
                changed = line.replace(old, new, 1)
                expected = dict(row, target=target)
                if json.loads(changed) != expected:
                    raise ValueError("A field outside target changed")
                line = changed
                counts[row["difficulty"]] += 1
                audits.append(audit)
            payload.append(line)
    if len(payload) != 7200 or counts != {3: 672, 4: 324}:
        raise ValueError(f"Unexpected round-five rewrite counts: {counts}")
    (output / "train.jsonl").write_bytes(b"".join(payload))
    shutil.copyfile(parent / "validation.jsonl", output / "validation.jsonl")
    card = copy.deepcopy(card)
    card["files"]["train.jsonl"] = sha256_file(output / "train.jsonl")
    card["target_source"] = "round4_with_two_category_train_count_linebreak"
    card["derivation"] = dict(parent=parent.name, parent_card_sha256=PARENT_SHA,
        separator_change="Only comma-space between count operand categories becomes LF",
        region_separator="Keep comma-space after the leading region ID",
        changed_targets_by_difficulty=dict(sorted(counts.items())), changed_targets=996,
        unchanged_training_rows_byte_identical=6204, validation_byte_identical=True,
        row_metadata_preserved=True)
    (output / "sft_data.json").write_bytes((json.dumps(card, ensure_ascii=False, indent=2) + "\n").encode())
    return audits


def prepare(parent, destination, report_dir, check_only=False):
    parent, destination = parent.resolve(), destination.resolve()
    if parent.name != PARENT or destination.parent != parent.parent or destination.name != DESTINATION:
        raise ValueError("Use the frozen round-four parent and round-five sibling destination")
    if destination.exists() and not check_only:
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=parent.parent) as temporary:
        staged = Path(temporary) / destination.name
        staged.mkdir()
        audits = derive(parent, staged)
        if check_only:
            for name in ("train.jsonl", "validation.jsonl", "sft_data.json"):
                if (destination / name).read_bytes() != (staged / name).read_bytes():
                    raise ValueError(f"Derived release differs: {name}")
        else:
            staged.rename(destination)
    card, rows = load_sft(destination)
    for key in ("sample_id", "counterfactual_group", "image_sha256"):
        if {r[key] for r in rows["train"]} & {r[key] for r in rows["validation"]}:
            raise ValueError(f"Train/validation leakage: {key}")
    result = dict(status="passed", parent_card_sha256=PARENT_SHA,
                  data_card_sha256=sha256_file(destination / "sft_data.json"),
                  files=card["files"], train_records=7200, count_targets_verified=1800,
                  rewritten=996, rewritten_by_difficulty={3: 672, 4: 324},
                  unchanged_training_rows_byte_identical=6204, validation_records=600,
                  validation_byte_identical=True, all_7800_image_hashes_verified=True,
                  all_7200_program_answers_and_evidence_verified=True,
                  count_analysis_and_subtotals_verified=True, train_validation_disjoint=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "data_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (report_dir / "changed_targets.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in audits), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=ROOT / "datasets/generated" / PARENT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "datasets/generated" / DESTINATION)
    parser.add_argument("--report-dir", type=Path, default=ROOT / "artifacts/round5/verification")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(args.parent, args.output_dir, args.report_dir, args.check_only), indent=2))
