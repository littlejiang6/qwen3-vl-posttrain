"""Compare 256/512-token generation on validation only, with a fixed final adapter."""

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.adapters import adapter_identity, verify_adapter
from evaluation.evaluate_accuracy import summarize_accuracy
from evaluation.evaluate_evidence import summarize_evidence
from evaluation.record_baseline import _index_inference, read_jsonl, sha256_file
from evaluation.stage4_protocol import load_protocol, validate_manifest, write_json, write_rows
from evaluation.stage4_report import evaluate_rows, validate_predictions
from training.sft_data import load_sft

BUDGETS = (256, 512)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(value, message):
    if not value:
        raise ValueError(message)


def prepare(data, training_dir, protocol_path, output_dir):
    data, training, protocol_path, root = map(lambda p: Path(p).resolve(),
                                            (data, training_dir, protocol_path, output_dir))
    require(not root.exists(), "Output already exists; use run/score to continue this experiment")
    print("Checking training provenance and validation data...", flush=True)
    run = read(training / "run.json")
    require(run.get("status") == "completed" and run.get("reload_check", {}).get("passed")
            and run.get("parameters_updated"), "A completed, updated, reload-verified training run is required")
    require(run["binding"]["sft_data_sha256"] == sha256_file(data / "sft_data.json"), "Training used different SFT data")
    card, sft = load_sft(data)
    protocol, _ = load_protocol(protocol_path)
    for split in ("train", "validation"):
        a = [v for k, v in card["source_manifests"].items() if k.endswith(f"/splits/{split}.jsonl")]
        b = [v for k, v in protocol["source_manifests"].items() if k.endswith(f"/splits/{split}.jsonl")]
        require(len(a) == 1 and a == b, "Protocol and SFT data releases differ")
    manifest = next(data / k for k in card["source_manifests"] if k.endswith("/splits/validation.jsonl"))
    gold = read_jsonl(manifest, "validation")
    require(gold and all(r["split"] == "validation" for r in gold), "Only validation is allowed")
    validate_manifest(gold)
    require({r["sample_id"] for r in gold} == {r["sample_id"] for r in sft["validation"]}, "Validation IDs differ")
    images, inputs = {}, []
    for row in gold:
        path = (manifest.parent / row["image_path"]).resolve()
        require(sha256_file(path) == row["image_sha256"], "Validation image changed")
        row["image_path"] = str(path)
        images[str(path)] = row["image_sha256"]
        inputs.append({k: row[k] for k in ("sample_id", "question", "image_path")})
    config = copy.deepcopy(protocol["inference_config"])
    require(config["generation"]["do_sample"] is False and config["generation"].get("num_beams", 1) == 1,
            "This diagnostic requires greedy decoding")
    config["model"]["adapter"] = adapter_identity(training / "final_adapter", config)
    require(read(training / "final_adapter/model_provenance.json")["training_binding"] == run["binding"],
            "Adapter does not belong to this training run")
    config["runtime"].update(input_mode="image", evaluation_condition="validation_budget")
    root.mkdir(parents=True)
    write_rows(root / "inputs.jsonl", inputs)
    write_rows(root / "gold.jsonl", gold)
    for budget in BUDGETS:
        config["generation"]["max_new_tokens"] = budget
        write_json(root / f"config_{budget}.json", config)
    files = {p.name: sha256_file(p) for p in root.iterdir() if p.is_file()}
    sources = {p.name: sha256_file(p) for p in (ROOT / "evaluation").glob("*.py")}
    write_json(root / "binding.json", {"schema": "validation-budget-v1", "files": files, "images": images,
        "evaluation_sources": sources, "script_sha256": sha256_file(Path(__file__)),
        "training_run_sha256": sha256_file(training / "run.json"), "protocol_sha256": sha256_file(protocol_path),
        "settings": protocol["settings"], "counts": {"records": len(gold),
        "groups": len({r["counterfactual_group"] for r in gold})},
        "note": "Validation diagnostic only. Does not change the frozen test protocol or stage 5 acceptance."})
    return {"output_dir": str(root), "records_per_budget": len(inputs), "budgets": BUDGETS}


def verify(root):
    binding = read(root / "binding.json")
    require(binding.get("schema") == "validation-budget-v1", "Unsupported diagnostic binding")
    for name, digest in binding["files"].items():
        require(sha256_file(root / name) == digest, f"Diagnostic file changed: {name}")
    for path, digest in binding["images"].items():
        require(sha256_file(Path(path)) == digest, f"Validation image changed: {path}")
    for name, digest in binding["evaluation_sources"].items():
        require(sha256_file(ROOT / "evaluation" / name) == digest, f"Evaluation code changed: {name}")
    require(binding["script_sha256"] == sha256_file(Path(__file__)), "Diagnostic script changed")
    for budget in BUDGETS:
        verify_adapter(read(root / f"config_{budget}.json"))
    return binding


def run_budgets(root):
    verify(root)
    for budget in BUDGETS:
        print(f"Running validation with max_new_tokens={budget}; existing successful samples are skipped.", flush=True)
        result = subprocess.run([sys.executable, "-u", str(ROOT / "scripts/run_inference.py"),
            "--config", str(root / f"config_{budget}.json"), "--input-jsonl", str(root / "inputs.jsonl"),
            "--output-jsonl", str(root / f"predictions_{budget}.jsonl"), "--resume"], cwd=ROOT, check=False)
        if result.returncode:
            return result.returncode
    return 0


def score(root):
    binding = verify(root)
    destination = root / "report"
    require(not destination.exists(), "Report already exists; read report/summary.md")
    gold = read_jsonl(root / "gold.jsonl", "validation gold")
    require(all(r["split"] == "validation" for r in gold), "Only validation is allowed")
    scores, summaries, identities, hashes = {}, {}, [], {}
    for budget in BUDGETS:
        path = root / f"predictions_{budget}.jsonl"
        predictions, metadata = validate_predictions(path, root / "inputs.jsonl", read(root / f"config_{budget}.json"))
        predictions = list(_index_inference(predictions, {r["sample_id"] for r in gold}).values())
        require(len(predictions) == len(gold) and all(r["status"] == "ok" for r in predictions),
                f"Budget {budget} is incomplete; run again to resume/retry")
        require(all(type(r.get("metrics", {}).get("truncated")) is bool and
                    type(r.get("metrics", {}).get("output_tokens")) is int for r in predictions),
                "Missing truncation/token metrics")
        records = evaluate_rows(gold, predictions, binding["settings"])
        originals = [r for r in records if r["variant"] == "original"]
        scores[budget] = {r["sample_id"]: r for r in records}
        identities.append(metadata["verified_identity"])
        hashes[str(budget)] = {"predictions": sha256_file(path), "sidecar": sha256_file(path.with_suffix(".run.json"))}
        summaries[str(budget)] = {"originals": summarize_accuracy(originals), "all_variants": summarize_accuracy(records),
            "evidence": summarize_evidence(originals),
            "truncated_count": sum(p["metrics"]["truncated"] for p in predictions),
            "truncation_rate": sum(p["metrics"]["truncated"] for p in predictions) / len(predictions),
            "mean_output_tokens": sum(p["metrics"]["output_tokens"] for p in predictions) / len(predictions)}
    require(identities[0] and identities[0] == identities[1], "Model/processor/stop defaults differ between budgets")
    cases, transitions = [], {"truncated_at_256": 0, "still_truncated_at_512": 0,
                             "finished_at_512": 0, "finished_correct_and_valid_at_512": 0}
    for sid, a in scores[256].items():
        b = scores[512][sid]
        pa, pb = a["inference_record"], b["inference_record"]
        if pa["metrics"]["truncated"]:
            transitions["truncated_at_256"] += 1
            transitions["still_truncated_at_512"] += int(pb["metrics"]["truncated"])
            transitions["finished_at_512"] += int(not pb["metrics"]["truncated"])
            transitions["finished_correct_and_valid_at_512"] += int(not pb["metrics"]["truncated"] and b["strict_exact_match"])
        if pa["metrics"]["truncated"] or pb["metrics"]["truncated"] or a["exact_match"] != b["exact_match"]:
            cases.append({"sample_id": sid, "question": a["question"], "task_family": a["task_family"],
                          "difficulty": a["difficulty"], "gold_answer": a["gold_answer"],
                          "gold_evidence": a["evidence_object_ids"],
                          **{str(n): {"response": p["response"], "metrics": p["metrics"],
                                      "exact_match": r["exact_match"], "format_valid": r["format_valid"],
                                      "unknown_evidence_ids": r["unknown_evidence_ids"]}
                             for n, p, r in ((256, pa, a), (512, pb, b))}})
    result = {"schema": "validation-budget-report-v1", "binding_sha256": sha256_file(root / "binding.json"),
              "counts": binding["counts"], "budgets": summaries, "transitions": transitions,
              "prediction_hashes": hashes, "model_identity": identities[0], "note": binding["note"]}
    destination.mkdir()
    write_json(destination / "metrics.json", result)
    write_rows(destination / "cases.jsonl", cases)
    lines = ["# Validation generation budget comparison", "", binding["note"], "",
             "| Budget | Original accuracy | Original format rate | Original evidence F1 | All-record truncation | Mean output tokens |",
             "|---|---:|---:|---:|---:|---:|"]
    for budget, s in summaries.items():
        lines.append(f"| {budget} | {s['originals']['exact_match']:.2%} | {s['originals']['format_valid_rate']:.2%} | "
                     f"{s['evidence']['evidence_f1']:.4f} | {s['truncation_rate']:.2%} ({s['truncated_count']}/{len(gold)}) | {s['mean_output_tokens']:.1f} |")
    lines += ["", "256-token truncated cases followed at 512:"]
    lines += [f"- {key}: {value}" for key, value in transitions.items()]
    lines += ["", "See cases.jsonl for full paired outputs. A finished answer is not necessarily correct."]
    (destination / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    for name in ("data", "training-dir", "protocol", "output-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("run", "score"):
        commands.add_parser(name).add_argument("--dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            result = prepare(args.data, args.training_dir, args.protocol, args.output_dir)
        elif args.command == "run":
            return run_budgets(args.dir.resolve())
        else:
            result = score(args.dir.resolve())
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
