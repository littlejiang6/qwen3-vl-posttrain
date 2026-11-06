"""Compare checkpoint-100 with existing final-adapter validation predictions at 256 tokens."""

import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.adapters import adapter_identity, verify_adapter
from evaluation.bootstrap_ci import paired_bootstrap_ci
from evaluation.evaluate_accuracy import summarize_accuracy
from evaluation.evaluate_evidence import summarize_evidence
from evaluation.record_baseline import _index_inference, read_jsonl, sha256_file
from evaluation.stage4_protocol import validate_manifest, write_json, write_rows
from evaluation.stage4_report import evaluate_rows, validate_predictions
from scripts import validate_generation_budget as previous

read, require = previous.read, previous.require


def scored(root, name, settings):
    config = read(root / f"config_{name}.json")
    path = root / f"predictions_{name}.jsonl"
    gold = read_jsonl(root / "gold.jsonl", "validation gold")
    require(gold and all(r["split"] == "validation" for r in gold), "Only validation samples are allowed")
    validate_manifest(gold)
    rows, metadata = validate_predictions(path, root / "inputs.jsonl", config)
    rows = list(_index_inference(rows, {r["sample_id"] for r in gold}).values())
    require(len(rows) == len(gold) and all(r["status"] == "ok" for r in rows),
            f"{name} predictions are incomplete; resume inference before scoring")
    require(all(type(r.get("metrics", {}).get("truncated")) is bool and
                type(r.get("metrics", {}).get("output_tokens")) is int for r in rows), "Missing generation metrics")
    records = evaluate_rows(gold, rows, settings)
    originals = [r for r in records if r["variant"] == "original"]
    summary = {"originals": summarize_accuracy(originals), "all_variants": summarize_accuracy(records),
               "evidence": summarize_evidence(originals), "truncated_count": sum(r["metrics"]["truncated"] for r in rows),
               "truncation_rate": sum(r["metrics"]["truncated"] for r in rows) / len(rows),
               "mean_output_tokens": sum(r["metrics"]["output_tokens"] for r in rows) / len(rows)}
    return records, summary, metadata["verified_identity"]


def prepare(validation_dir, training_dir, output_dir):
    source, training, root = map(lambda p: Path(p).resolve(), (validation_dir, training_dir, output_dir))
    require(not root.exists(), "Output exists; use run/score to continue")
    print("Verifying previous validation results and checkpoint-100...", flush=True)
    old = previous.verify(source)  # Keep the old script byte-identical to its frozen binding.
    run = read(training / "run.json")
    require(sha256_file(training / "run.json") == old["training_run_sha256"], "Validation used a different training run")
    require(run.get("status") == "completed" and run.get("global_step", 0) > 100 and
            run.get("reload_check", {}).get("passed") and run.get("parameters_updated"), "Completed final training run required")
    checkpoint = training / "checkpoint-100"
    require(checkpoint.is_dir(), f"Checkpoint not found: {checkpoint}")
    require(read(checkpoint / "trainer_state.json")["global_step"] == 100, "Checkpoint is not step 100")
    require(read(checkpoint / "model_provenance.json")["training_binding"] == run["binding"],
            "Checkpoint belongs to a different training configuration/data")
    final = read(source / "config_256.json")
    require(final["generation"]["max_new_tokens"] == 256 and final["generation"]["do_sample"] is False,
            "Expected the existing 256-token greedy validation experiment")
    require(final["model"]["adapter"] == adapter_identity(training / "final_adapter", final), "Final adapter differs")
    candidate = copy.deepcopy(final)
    candidate["model"]["adapter"] = adapter_identity(checkpoint, candidate)
    # Validate all existing final predictions before creating a new experiment.
    scored(source, "256", old["settings"])
    root.mkdir(parents=True)
    for filename in ("inputs.jsonl", "gold.jsonl"):
        shutil.copy2(source / filename, root / filename)
    for suffix in (".jsonl", ".run.json"):
        shutil.copy2(source / f"predictions_256{suffix}", root / f"predictions_final{suffix}")
    shutil.copy2(source / "binding.json", root / "source_binding.json")
    shutil.copy2(source / "config_256.json", root / "config_final.json")
    write_json(root / "config_checkpoint100.json", candidate)
    write_json(root / "binding.json", {"schema": "validation-checkpoint-v1", "source_validation_dir": str(source),
        "files": {p.name: sha256_file(p) for p in root.iterdir() if p.is_file()},
        "images": old["images"], "evaluation_sources": old["evaluation_sources"],
        "scripts": {p.name: sha256_file(p) for p in (Path(__file__), Path(previous.__file__))},
        "settings": old["settings"], "counts": old["counts"], "training_run_sha256": old["training_run_sha256"],
        "checkpoint_state_sha256": sha256_file(checkpoint / "trainer_state.json"),
        "note": "Validation-only checkpoint comparison. Final 256-token predictions reused byte-for-byte. "
                "Does not replace the preselected final adapter or change frozen test acceptance."})
    return {"output_dir": str(root), "new_generations": old["counts"]["records"],
            "checkpoint": str(checkpoint), "max_new_tokens": 256, "final_predictions_reused": True}


def verify(root):
    binding = read(root / "binding.json")
    require(binding.get("schema") == "validation-checkpoint-v1", "Unsupported checkpoint comparison")
    for filename, digest in binding["files"].items():
        require(sha256_file(root / filename) == digest, f"Frozen diagnostic file changed: {filename}")
    for path, digest in binding["images"].items():
        require(sha256_file(Path(path)) == digest, f"Image changed: {path}")
    for name, digest in binding["evaluation_sources"].items():
        require(sha256_file(ROOT / "evaluation" / name) == digest, f"Evaluation code changed: {name}")
    for name, digest in binding["scripts"].items():
        require(sha256_file(ROOT / "scripts" / name) == digest, f"Diagnostic script changed: {name}")
    for name in ("final", "checkpoint100"):
        verify_adapter(read(root / f"config_{name}.json"))
    return binding


def run_checkpoint(root):
    binding = verify(root)
    print(f"Evaluating checkpoint-100 on {binding['counts']['records']} validation records; final is reused.", flush=True)
    return subprocess.run([sys.executable, "-u", str(ROOT / "scripts/run_inference.py"),
        "--config", str(root / "config_checkpoint100.json"), "--input-jsonl", str(root / "inputs.jsonl"),
        "--output-jsonl", str(root / "predictions_checkpoint100.jsonl"), "--resume"], cwd=ROOT, check=False).returncode


def score(root):
    binding = verify(root)
    output = root / "report"
    require(not output.exists(), "Report already exists; read report/summary.md")
    records, summaries, identities, hashes = {}, {}, {}, {}
    for name in ("final", "checkpoint100"):
        rows, summaries[name], identities[name] = scored(root, name, binding["settings"])
        records[name] = {r["sample_id"]: r for r in rows}
        hashes[name] = {suffix: sha256_file(root / f"predictions_{name}{suffix}") for suffix in (".jsonl", ".run.json")}
    require(identities["final"] and identities["checkpoint100"] and
            {k: v for k, v in identities["final"].items() if k != "adapter"} ==
            {k: v for k, v in identities["checkpoint100"].items() if k != "adapter"},
            "Base model, processor or stop defaults differ")
    require(records["final"].keys() == records["checkpoint100"].keys(), "Sample IDs differ")
    ids = sorted(k for k, r in records["final"].items() if r["variant"] == "original")
    ci = paired_bootstrap_ci([[float(records["checkpoint100"][k]["exact_match"])] for k in ids],
                            [[float(records["final"][k]["exact_match"])] for k in ids],
                            samples=binding["settings"]["bootstrap_samples"], seed=binding["settings"]["seed"])
    changes = {"original_correct_only_checkpoint100": 0, "original_correct_only_final": 0,
               "final_truncations_resolved_by_checkpoint100": 0, "new_truncations_at_checkpoint100": 0}
    cases = []
    for sid, a in records["final"].items():
        b = records["checkpoint100"][sid]
        ta, tb = [r["inference_record"]["metrics"]["truncated"] for r in (a, b)]
        changes["final_truncations_resolved_by_checkpoint100"] += int(ta and not tb)
        changes["new_truncations_at_checkpoint100"] += int(tb and not ta)
        if a["variant"] == "original":
            changes["original_correct_only_checkpoint100"] += int(b["exact_match"] and not a["exact_match"])
            changes["original_correct_only_final"] += int(a["exact_match"] and not b["exact_match"])
        if ta or tb or a["exact_match"] != b["exact_match"]:
            cases.append({"sample_id": sid, "question": a["question"], "gold_answer": a["gold_answer"],
                "gold_evidence": a["evidence_object_ids"], **{name: {"response": r["inference_record"]["response"],
                "metrics": r["inference_record"]["metrics"], "exact_match": r["exact_match"], "format_valid": r["format_valid"]}
                for name, r in (("final", a), ("checkpoint100", b))}})
    result = {"schema": "validation-checkpoint-report-v1", "binding_sha256": sha256_file(root / "binding.json"),
              "counts": binding["counts"], "models": summaries, "changes": changes,
              "checkpoint100_minus_final_original_accuracy_ci95": ci, "identities": identities,
              "prediction_hashes": hashes, "note": binding["note"]}
    output.mkdir()
    write_json(output / "metrics.json", result)
    write_rows(output / "cases.jsonl", cases)
    lines = ["# Checkpoint-100 versus final: validation, 256 tokens", "", binding["note"], "",
        "| Model | Original accuracy | Original format rate | Original evidence F1 | All-record truncation | Mean output tokens |",
        "|---|---:|---:|---:|---:|---:|"]
    for name, s in summaries.items():
        lines.append(f"| {name} | {s['originals']['exact_match']:.2%} | {s['originals']['format_valid_rate']:.2%} | "
                     f"{s['evidence']['evidence_f1']:.4f} | {s['truncation_rate']:.2%} ({s['truncated_count']}/{binding['counts']['records']}) | {s['mean_output_tokens']:.1f} |")
    lines += ["", f"Original accuracy difference (checkpoint-100 minus final): {ci['estimate']:+.2%}; "
              f"paired 95% CI [{ci['low']:+.2%}, {ci['high']:+.2%}].", ""]
    lines += [f"- {key}: {value}" for key, value in changes.items()]
    lines += ["", "A resolved truncation does not necessarily mean a correct answer; see cases.jsonl. "
              "This exploratory validation comparison does not automatically select a checkpoint or pass stage 5."]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    for name in ("validation-dir", "training-dir", "output-dir"):
        prepare_parser.add_argument("--" + name, type=Path, required=True)
    for name in ("run", "score"):
        commands.add_parser(name).add_argument("--dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            result = prepare(args.validation_dir, args.training_dir, args.output_dir)
        elif args.command == "run":
            return run_checkpoint(args.dir.resolve())
        else:
            result = score(args.dir.resolve())
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
