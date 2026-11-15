"""Export complete train/validation groups and check their real multimodal input lengths."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.inference_engine import build_messages, build_prompt, visual_input_metrics
from evaluation.record_baseline import read_jsonl, sha256_file
from training.stage7 import DATASET, PROMPT_LIMIT, new_directory, save_json, token_digest, verify_b1


def encode_sample(row, manifest, prompt_config, processor, index):
    from PIL import Image
    image_path = (manifest.parent / row["image_path"]).resolve()
    pixels = image_path.read_bytes()
    if sha256(pixels).hexdigest() != row["image_sha256"]:
        raise ValueError("Image SHA256 mismatch")
    prompt = build_prompt(row["question"], prompt_config["template"])
    if "<image>" in prompt or "<video>" in prompt:
        raise ValueError("Unexpected media placeholder in the question")
    messages = build_messages(image_path, prompt, prompt_config["system"])
    rendered = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    with Image.open(BytesIO(pixels)) as img:
        inputs = processor(text=[rendered], images=[img.convert("RGB")], return_tensors="pt")
    ids = inputs["input_ids"].tolist()[0]
    visual = visual_input_metrics(inputs, processor, expect_image=True)
    if len(ids) > PROMPT_LIMIT:
        raise ValueError(f"Expanded prompt has {len(ids)} tokens, budget {PROMPT_LIMIT}")
    gold = {k: row[k] for k in ("sample_id", "counterfactual_group", "variant", "split", "question",
            "answer", "evidence_object_ids", "task_family", "difficulty", "parent_sample_id")}
    gold["object_regions"] = list(row["object_regions"])
    metadata = {k: gold[k] for k in ("sample_id", "counterfactual_group", "variant", "parent_sample_id", "split", "difficulty")}
    metadata.update(index=index, prompt_tokens=len(ids), visual_tokens=visual["visual_tokens"],
                    prompt_sha256=token_digest(ids), image_sha256=row["image_sha256"],
                    pixels_sha256=sha256(inputs["pixel_values"].float().contiguous().numpy().tobytes()).hexdigest())
    return dict(data_source=row["task_family"], ability=row["task_family"],
                prompt=[{"role": "system", "content": prompt_config["system"]},
                        {"role": "user", "content": "<image>" + prompt}],
                images=[{"bytes": pixels}], extra_info=metadata,
                reward_model={"style": "rule", "ground_truth": json.dumps(gold, ensure_ascii=False)})


def export_dataset(dataset, destination, prompt, processor, b1_hash):
    import pyarrow as pa
    import pyarrow.parquet as pq

    seen_ids, seen_groups = set(), set()
    audit = {"b1_binding_sha256": b1_hash, "splits": {}, "files": {}, "rejected": []}
    with new_directory(destination) as stage:
        for split in ("train", "validation"):
            manifest = dataset / "splits" / f"{split}.jsonl"
            groups = defaultdict(list)
            rows = read_jsonl(manifest, split)
            for index, row in enumerate(rows):
                if row["split"] != split or row["sample_id"] in seen_ids:
                    raise ValueError(f"Split or sample ID conflict: {row['sample_id']}")
                seen_ids.add(row["sample_id"])
                groups[row["counterfactual_group"]].append((index, row))
            if seen_groups.intersection(groups):
                raise ValueError("Counterfactual group crosses train/validation boundary")
            seen_groups.update(groups)
            # Hash ordering supplies a deterministic smoke subset across the mixed task pool.
            ordered = sorted(groups, key=lambda group: sha256(group.encode()).hexdigest())
            smoke_limit = 40 if split == "train" else 8
            full_path = stage / f"{split}.parquet"
            small_path = stage / f"smoke_{split}.parquet"
            accepted = maximum = 0
            with ExitStack() as stack:
                for group in ordered:
                    members = groups[group]
                    variants = {row["variant"]: row for _, row in members}
                    if len(members) != 3 or set(variants) != {"original", "relevant", "irrelevant"}:
                        raise ValueError(f"Invalid variant set in {group}")
                    if any(variants[v]["parent_sample_id"] != variants["original"]["sample_id"]
                           for v in ("relevant", "irrelevant")):
                        raise ValueError(f"Invalid parent sample in {group}")
                    try:
                        encoded = [encode_sample(row, manifest, prompt, processor, i) for i, row in members]
                    except (OSError, ValueError) as exc:
                        audit["rejected"].append({"split": split, "group": group, "reason": str(exc)})
                        continue
                    table = pa.Table.from_pylist(encoded)
                    if not accepted:
                        full = stack.enter_context(pq.ParquetWriter(full_path, table.schema))
                        small = stack.enter_context(pq.ParquetWriter(small_path, table.schema))
                    full.write_table(table)
                    if accepted < smoke_limit:
                        small.write_table(table)
                    accepted += 1
                    maximum = max(maximum, *(r["extra_info"]["prompt_tokens"] for r in encoded))
            if not accepted:
                raise ValueError(f"All {split} groups rejected: {audit['rejected'][:3]}")
            for path, n in [(full_path, accepted), (small_path, min(accepted, smoke_limit))]:
                if pq.ParquetFile(path).metadata.num_rows != n * 3:
                    raise ValueError("Incomplete parquet write")
                audit["files"][path.name] = sha256_file(path)
            audit["splits"][split] = dict(source_sha256=sha256_file(manifest), source_rows=len(rows),
                                          accepted_groups=accepted, rows=accepted*3, max_prompt_tokens=maximum)
        save_json(stage / "dataset.json", audit)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--b1", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoProcessor
    b1 = verify_b1(args.b1)
    processor = AutoProcessor.from_pretrained(args.b1, local_files_only=True)
    report = export_dataset(args.dataset, args.output, b1["prompt"], processor, sha256_file(args.b1 / "stage7_b1.json"))
    print(json.dumps(report["splits"], indent=2), f"Rejected groups: {len(report['rejected'])}")


if __name__ == "__main__":
    main()
