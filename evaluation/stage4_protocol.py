"""Freeze held-out manifests, controls, images and greedy inference before training."""

from __future__ import annotations

import copy
import json
import math
import os
import random
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from evaluation.inference_engine import PROJECT_ROOT, generation_kwargs, load_config, processor_pixel_bounds
from evaluation.record_baseline import _index_manifest, read_jsonl, sha256_file


CONDITIONS = ("image", "text_only", "random_image")
TEST_SPLITS = ("test_iid", "test_template", "test_style", "test_parameter", "test_difficulty")


def validate_settings(settings):
    if settings.get("schema") != "stage4-v1" or settings.get("test_splits") != list(TEST_SPLITS) or settings.get("conditions") != list(CONDITIONS):
        raise ValueError("Stage 4 requires the five test splits and three fixed conditions")
    if settings.get("image_drop") != "alias_of_text_only" or settings.get("primary_population") != "originals":
        raise ValueError("Stage 4 uses original questions as primary population and removes images for image-drop")
    for key in ("numeric_atol", "numeric_rtol"):
        value = settings.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    for key, minimum in (("bootstrap_samples", 1), ("review_count", 100)):
        if type(settings.get(key)) is not int or settings[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if type(settings.get("seed")) is not int:
        raise ValueError("seed must be an integer")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_rows(path, rows):
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in rows), encoding="utf-8")


def relative(path, root):
    return Path(os.path.relpath(Path(path).resolve(), Path(root).resolve())).as_posix()


def field(row, name):
    metadata = row.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    if name in row and name in metadata and row[name] != metadata[name]:
        raise ValueError(f"Conflicting {name} in manifest metadata")
    return row.get(name, metadata.get(name))


def validate_manifest(rows):
    _index_manifest(rows)
    groups = defaultdict(dict)
    for row in rows:
        if row["sample_id"] != row["sample_id"].strip():
            raise ValueError("sample_id must not contain leading/trailing whitespace")
        for key in ("split", "task_family", "difficulty", "counterfactual_group", "variant", "evidence_object_ids"):
            if field(row, key) is None:
                raise ValueError(f"Missing {key}: {row['sample_id']}")
            row[key] = field(row, key)
        if not isinstance(row["question"], str) or not row["question"].strip():
            raise ValueError("Manifest needs a question")
        evidence = row["evidence_object_ids"]
        if not isinstance(evidence, list) or any(not isinstance(v, str) or not v for v in evidence) or len(evidence) != len(set(evidence)):
            raise ValueError("Gold evidence must be a list of unique IDs")
        objects = row.get("object_regions")
        if not isinstance(objects, dict) or not objects or not set(evidence) <= set(objects):
            raise ValueError("Manifest needs visible object_regions covering gold evidence")
        group, variant = row["counterfactual_group"], row["variant"]
        if not isinstance(group, str) or not group or variant not in ("original", "relevant", "irrelevant"):
            raise ValueError("Invalid counterfactual group/variant")
        if variant in groups[group]:
            raise ValueError(f"Duplicate counterfactual variant: {group}")
        groups[group][variant] = row
    # Reuse the metric's truth/stratum checks without predictions.
    from evaluation.evaluate_counterfactual import counterfactual_records
    counterfactual_records([{**row, "gold_answer": str(field(row, "answer")), "answer_valid": False,
                             "exact_match": False} for row in rows])
    return groups


def prepare_protocol(dataset, output_dir, *, revision, config_path=None, model=None):
    dataset, root = Path(dataset).resolve(), Path(output_dir).resolve()
    if root.exists():
        raise FileExistsError(f"Protocol directory already exists: {root}")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("--revision must be a full 40-character Hugging Face commit, not main")
    settings = json.loads((PROJECT_ROOT / "configs/evaluation/stage4.json").read_text(encoding="utf-8"))
    validate_settings(settings)
    config = load_config(Path(config_path or PROJECT_ROOT / "configs/inference/base.yaml"))
    config["model"]["revision"] = revision.lower()
    if model:
        config["model"]["name_or_path"] = model
    if config["generation"].get("do_sample") is not False or config["generation"].get("num_beams", 1) != 1:
        raise ValueError("Stage 4 requires greedy decoding: do_sample=false, num_beams=1")
    generation_kwargs(config)
    processor_pixel_bounds(config)
    sources, all_rows, heldout, image_hashes = {}, [], [], {}
    for split in ("train", "validation", *TEST_SPLITS):
        path = dataset / "splits" / f"{split}.jsonl"
        rows = read_jsonl(path, split)
        if any(field(row, "split") != split for row in rows):
            raise ValueError(f"Wrong split field in {path}")
        sources[relative(path, root)] = sha256_file(path)
        all_rows.extend(rows)
        if split not in TEST_SPLITS:
            continue
        validate_manifest(rows)
        for source in rows:
            row = copy.deepcopy(source)
            image = (path.parent / row["image_path"]).resolve()
            digest = sha256_file(image)
            if digest != row.get("image_sha256"):
                raise ValueError(f"Image checksum differs from dataset: {image}")
            row["image_path"] = relative(image, root)
            image_hashes[row["image_path"]] = digest
            heldout.append(row)
    _index_manifest(all_rows)
    # Never permit the same group or exact PNG in different splits, including training/validation.
    for key in ("counterfactual_group", "image_sha256"):
        owners = {}
        for row in all_rows:
            value = field(row, key)
            if not isinstance(value, str) or not value:
                raise ValueError(f"Missing {key}")
            if value in owners and owners[value] != row["split"]:
                raise ValueError(f"Cross-split leakage in {key}: {value}")
            owners[value] = row["split"]
    groups = validate_manifest(heldout)
    rng = random.Random(settings["seed"])
    donors = {}
    for split in TEST_SPLITS:
        identifiers = sorted(key for key, variants in groups.items() if variants["original"]["split"] == split)
        if len(identifiers) < 2:
            raise ValueError("Random-image control needs at least two independent groups per split")
        rng.shuffle(identifiers)
        for source, donor in zip(identifiers, identifiers[1:] + identifiers[:1]):
            for variant in ("original", "relevant", "irrelevant"):
                donors[groups[source][variant]["sample_id"]] = groups[donor][variant]
    payloads = {"heldout.jsonl": heldout}
    controls = {}
    for condition in CONDITIONS:
        rows = []
        for source in heldout:
            row = {"sample_id": source["sample_id"], "question": source["question"]}
            if condition != "text_only":
                donor = donors[source["sample_id"]] if condition == "random_image" else source
                row["image_path"] = donor["image_path"]
                if condition == "random_image":
                    controls[source["sample_id"]] = donor["sample_id"]
            rows.append(row)
        payloads[f"{condition}.jsonl"] = rows
    root.mkdir(parents=True)
    for filename, rows in payloads.items():
        write_rows(root / filename, rows)
    for condition in CONDITIONS:
        condition_config = copy.deepcopy(config)
        condition_config.setdefault("runtime", {}).update(
            input_mode="text_only" if condition == "text_only" else "image", evaluation_condition=condition)
        write_json(root / f"{condition}.config.json", condition_config)
    files = {path.name: sha256_file(path) for path in sorted(root.iterdir()) if path.is_file()}
    protocol = {"schema": "stage4-v1", "created_at": datetime.now(timezone.utc).isoformat(),
                "settings": settings, "inference_config": config, "files": files, "source_manifests": sources,
                "images": image_hashes, "random_image_donors": controls,
                "sample_count": len(heldout), "group_count": len(groups),
                "scoring_sources": {path.name: sha256_file(path) for path in sorted(Path(__file__).parent.glob("*.py"))}}
    write_json(root / "protocol.json", protocol)
    return protocol


def load_protocol(path, *, verify_images=True):
    path = Path(path).resolve()
    root = path.parent
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("schema") != "stage4-v1":
        raise ValueError("Unsupported evaluation protocol")
    validate_settings(protocol["settings"])
    for table in ("files", "source_manifests", "images") if verify_images else ("files", "source_manifests"):
        for filename, digest in protocol[table].items():
            if sha256_file(root / filename) != digest:
                raise ValueError(f"Frozen {table} changed: {filename}")
    for filename, digest in protocol["scoring_sources"].items():
        if sha256_file(Path(__file__).parent / filename) != digest:
            raise ValueError(f"Evaluation source changed after freezing: {filename}; create a new protocol")
    rows = read_jsonl(root / "heldout.jsonl", "heldout")
    validate_manifest(rows)
    return protocol, rows


def run_protocol(protocol_path, output_dir, *, condition="all", resume=False, dry_run=False, adapter_path=None):
    from evaluation.run_inference import main
    protocol_path, output_dir = Path(protocol_path).resolve(), Path(output_dir).resolve()
    protocol, _ = load_protocol(protocol_path)
    root = protocol_path.parent
    if condition not in (*CONDITIONS, "all"):
        raise ValueError("Unknown evaluation condition")
    binding = {"protocol_sha256": sha256_file(protocol_path), "schema": protocol["schema"]}
    if adapter_path:
        from evaluation.adapters import adapter_identity
        binding["adapter"] = adapter_identity(adapter_path, protocol["inference_config"])
    binding_path = output_dir / "evaluation_binding.json"
    if not dry_run:
        if binding_path.exists():
            if json.loads(binding_path.read_text(encoding="utf-8")) != binding:
                raise ValueError("Output directory belongs to a different frozen protocol")
        else:
            if output_dir.exists() and any(output_dir.iterdir()):
                raise FileExistsError("Nonempty output directory has no protocol binding")
            output_dir.mkdir(parents=True, exist_ok=True)
            write_json(binding_path, binding)
    failed = False
    for mode in CONDITIONS if condition == "all" else (condition,):
        args = ["--config", str(root / f"{mode}.config.json"), "--input-jsonl", str(root / f"{mode}.jsonl")]
        if adapter_path:
            args += ["--adapter", str(Path(adapter_path).resolve())]
        if mode == "text_only":
            args.append("--text-only")
        if dry_run:
            args.append("--dry-run")
        else:
            args += ["--output-jsonl", str(output_dir / mode / "predictions.jsonl")]
            if resume and (output_dir / mode / "predictions.jsonl").exists():
                args.append("--resume")
        code = main(args)
        if code == 130:
            return 130
        failed |= code != 0
    return 1 if failed else 0
