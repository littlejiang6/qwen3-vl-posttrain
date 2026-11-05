"""Verify and re-score historical B0 predictions without loading a model.

Only dataset locations may change. Original predictions and provenance are archived;
responses, model snapshots, timings and inference configuration are never replaced.
"""

import argparse
import copy
import json
import ntpath
import posixpath
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.inference_engine import config_digest
from evaluation.record_baseline import read_jsonl, sha256_file
from evaluation.stage4_protocol import CONDITIONS, load_protocol, validate_manifest, write_json, write_rows
from evaluation.stage4_report import validate_predictions, write_report


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(value, message):
    if not value:
        raise ValueError(message)


def index(rows):
    result = {row["sample_id"]: row for row in rows}
    require(len(result) == len(rows), "Duplicate sample IDs")
    return result


def historical_image(input_path, relative_image):
    """Interpret the recorded server path even when auditing on another OS."""
    paths = ntpath if ntpath.splitdrive(input_path)[0] else posixpath
    require(paths.isabs(input_path), "Historical input.path must be absolute")
    return paths.normpath(paths.join(paths.dirname(input_path), relative_image))


def reuse(old_protocol_path, new_protocol_path, predictions_dir, output_dir, *, reviews=None, check_only=False):
    reviews = Path(reviews).resolve() if reviews else None
    old_path, new_path, source, output = map(lambda p: Path(p).resolve(),
                                          (old_protocol_path, new_protocol_path, predictions_dir, output_dir))
    require(not output.exists(), "Reuse output already exists; preserve it and use a new directory")
    new, new_rows = load_protocol(new_path)
    old = read(old_path)
    require(old.get("schema") == new["schema"], "Protocol schemas differ")
    # Historical code is intentionally not checked against today's code. Its hashes
    # remain in the archive; current scoring validates and parses the raw responses.
    for name, digest in old["files"].items():
        path = (old_path.parent / name).resolve()
        require(path.parent == old_path.parent, "Unexpected historical protocol file path")
        require(sha256_file(path) == digest, f"Historical frozen file changed: {name}")
    require(old["settings"] == new["settings"], "Evaluation settings differ")
    require(old["inference_config"] == new["inference_config"], "Inference configuration differs")
    require(old["random_image_donors"] == new["random_image_donors"], "Random-image donors differ")
    old_rows = read_jsonl(old_path.parent / "heldout.jsonl", "old heldout")
    validate_manifest(old_rows)
    before, after = index(old_rows), index(new_rows)
    require(before.keys() == after.keys(), "Held-out sample IDs differ")
    for sid, row in before.items():
        other = after[sid]
        require({k: v for k, v in row.items() if k != "image_path"} ==
                {k: v for k, v in other.items() if k != "image_path"}, f"Held-out content differs: {sid}")
        require(old["images"][row["image_path"]] == new["images"][other["image_path"]],
                f"Image bytes differ: {sid}")
    binding = read(source / "evaluation_binding.json")
    require(binding["protocol_sha256"] == sha256_file(old_path) and not binding.get("adapter"),
            "Source predictions are not B0 bound to the old protocol")
    prepared, identities, hashes = {}, [], {}
    for condition in CONDITIONS:
        name = f"{condition}.jsonl"
        old_inputs = index(read_jsonl(old_path.parent / name, name))
        new_inputs = index(read_jsonl(new_path.parent / name, name))
        require(old_inputs.keys() == new_inputs.keys() == before.keys(), "Condition sample IDs differ")
        config = read(new_path.parent / f"{condition}.config.json")
        require(read(old_path.parent / f"{condition}.config.json") == config, "Condition configs differ")
        pred_path = source / condition / "predictions.jsonl"
        run_path = source / condition / "predictions.run.json"
        run, rows = read(run_path), read_jsonl(pred_path, condition)
        require(run["effective_config"] == config and run["config_digest"] == config_digest(config),
                "Historical effective config differs")
        require(run["input"]["sha256"] == sha256_file(old_path.parent / name), "Historical input hash differs")
        require(index(rows).keys() == old_inputs.keys(), "Historical predictions are incomplete")
        for row in rows:
            sid = row["sample_id"]
            a, b = old_inputs[sid], new_inputs[sid]
            require({k: v for k, v in a.items() if k != "image_path"} ==
                    {k: v for k, v in b.items() if k != "image_path"}, "Condition inputs differ")
            require(row["status"] == "ok", f"Historical prediction failed: {sid}")
            snapshot = row.get("model", {})
            require(bool(snapshot.get("generation_defaults")), "Missing historical generation defaults")
            require(snapshot.get("processor", {}).get("revision") == config["model"]["revision"],
                    "Missing or different historical processor revision")
            if condition == "text_only":
                require("image_path" not in a and "image_path" not in b and not row.get("image_path"),
                        "Text-only condition contains an image")
            else:
                require(old["images"][a["image_path"]] == new["images"][b["image_path"]], "Condition image differs")
                require(row.get("image_path") == historical_image(run["input"]["path"], a["image_path"]),
                        f"Historical prediction image assignment differs: {sid}")
                row["image_path"] = str((new_path.parent / b["image_path"]).resolve())
        migrated = copy.deepcopy(run)
        migrated["input"] = {**run["input"], "path": str(new_path.parent / name),
                             "sha256": sha256_file(new_path.parent / name)}
        migrated["config_path"] = str(new_path.parent / f"{condition}.config.json")
        migrated["output_jsonl"] = str(output / condition / "predictions.jsonl")
        migrated["reuse_note"] = "Historical inference; only file locations/input manifest hash rebased. See reuse.json."
        prepared[condition] = rows, migrated
        hashes[condition] = {"predictions_sha256": sha256_file(pred_path), "sidecar_sha256": sha256_file(run_path)}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".b0_reuse_", dir=output.parent) as directory:
        stage = Path(directory)
        for condition, (rows, run) in prepared.items():
            folder = stage / condition
            folder.mkdir()
            write_rows(folder / "predictions.jsonl", rows)
            write_json(folder / "predictions.run.json", run)
            _, checked = validate_predictions(folder / "predictions.jsonl", new_path.parent / f"{condition}.jsonl",
                                               read(new_path.parent / f"{condition}.config.json"))
            identities.append(checked["verified_identity"])
        require(identities[0] and all(i == identities[0] for i in identities), "Model identities differ between conditions")
        evidence = {"schema": "stage4-b0-reuse-v1", "old_protocol_sha256": sha256_file(old_path),
                    "new_protocol_sha256": sha256_file(new_path), "source_predictions": hashes,
                    "source_directory": str(source), "model_identity": identities[0],
                    "new_inference_performed": False, "sample_count_per_condition": len(before),
                    "reviews_sha256": sha256_file(reviews) if reviews else None,
                    "note": "Exact held-out content, image hashes, control assignments and configs checked. "
                            "Historical code hashes archived, not asserted equal to current code. "
                            "Responses and model snapshots preserved; re-scored with current evaluator."}
        if check_only:
            return evidence
        archive = stage / "source"
        archive.mkdir()
        shutil.copytree(old_path.parent, archive / "protocol")
        shutil.copy2(source / "evaluation_binding.json", archive / "evaluation_binding.json")
        for condition in CONDITIONS:
            (archive / condition).mkdir()
            for filename in ("predictions.jsonl", "predictions.run.json"):
                shutil.copy2(source / condition / filename, archive / condition / filename)
        if reviews:
            shutil.copy2(reviews, archive / "reviews.csv")
        write_json(stage / "reuse.json", evidence)
        write_json(stage / "evaluation_binding.json", {"schema": new["schema"],
                   "protocol_sha256": sha256_file(new_path), "reuse_sha256": sha256_file(stage / "reuse.json")})
        report = write_report(new_path, stage, stage / "report", reviews_path=reviews)
        require(report["acceptance"]["inference_complete"], "Re-scored B0 is incomplete")
        # A sibling staging directory keeps relative HTML links correct after rename.
        stage.rename(output)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old-protocol", "protocol", "predictions-dir", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    try:
        result = reuse(args.old_protocol, args.protocol, args.predictions_dir, args.output_dir,
                       reviews=args.reviews, check_only=args.check_only)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
