"""Paired B0/B1 comparison; thresholds come from the pre-training SFT data card."""

import json
from pathlib import Path

from evaluation.adapters import adapter_identity
from evaluation.bootstrap_ci import paired_bootstrap_ci
from evaluation.record_baseline import read_jsonl, sha256_file
from evaluation.stage4_protocol import load_protocol, write_json
from training.sft_data import load_sft


def compare_sft(protocol_path, b0_report, b1_report, training_dir, data_root, output_dir, *, smoke_dir=None):
    root = Path(output_dir).resolve()
    if root.exists():
        raise FileExistsError(f"Comparison already exists: {root}")
    protocol, manifest = load_protocol(protocol_path)
    card, _ = load_sft(data_root)
    for split in ("train", "validation"):
        suffix = f"/splits/{split}.jsonl"
        sft_sources = [digest for name, digest in card["source_manifests"].items() if name.endswith(suffix)]
        eval_sources = [digest for name, digest in protocol["source_manifests"].items() if name.endswith(suffix)]
        if len(sft_sources) != 1 or sft_sources != eval_sources:
            raise ValueError("SFT and held-out protocol must come from the same stage 3 release")
    thresholds = card["acceptance"]
    reports, records = [], []
    for directory in (Path(b0_report), Path(b1_report)):
        report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        if report["protocol_sha256"] != sha256_file(protocol_path):
            raise ValueError("B0/B1 must use the same frozen stage 4 protocol")
        rows = read_jsonl(directory / "image.records.jsonl", "scored records")
        if len(rows) != len(manifest) or {r["sample_id"] for r in rows} != {r["sample_id"] for r in manifest}:
            raise ValueError("Comparison records differ from frozen held-out population")
        records.append({r["sample_id"]: r for r in rows})
        reports.append(report)
    b0, b1 = reports
    identity0, identity1 = b0.get("model_identity"), b1.get("model_identity")
    if not identity0 or not identity1 or identity0.get("adapter") or not identity1.get("adapter"):
        raise ValueError("Comparison requires an unadapted B0 and a verified SFT-adapter B1")
    if {k: v for k, v in identity0.items() if k != "adapter"} != {k: v for k, v in identity1.items() if k != "adapter"}:
        raise ValueError("B0/B1 base model, processor or stop defaults differ")
    train_root = Path(training_dir).resolve()
    training = json.loads((train_root / "run.json").read_text(encoding="utf-8"))
    if training["binding"]["sft_data_sha256"] != sha256_file(Path(data_root) / "sft_data.json"):
        raise ValueError("Training run used different SFT data/acceptance thresholds")
    if adapter_identity(train_root / "final_adapter", protocol["inference_config"]) != identity1["adapter"]:
        raise ValueError("B1 predictions are not from the supplied training run's final adapter")
    if training["binding"] != json.loads((train_root / "final_adapter/model_provenance.json").read_text(encoding="utf-8"))["training_binding"]:
        raise ValueError("Training binding differs from adapter provenance")
    if training["binding"]["chat_template_sha256"] != identity1["processor"]["chat_template_sha256"]:
        raise ValueError("Training/evaluation chat templates differ")

    differences = {}
    for split in ("all", *protocol["settings"]["test_splits"]):
        ids = sorted(r["sample_id"] for r in manifest if r["variant"] == "original" and (split == "all" or r["split"] == split))
        differences[split] = paired_bootstrap_ci([[float(records[1][key]["exact_match"])] for key in ids],
            [[float(records[0][key]["exact_match"])] for key in ids],
            samples=protocol["settings"]["bootstrap_samples"], seed=protocol["settings"]["seed"])
    image = b1["conditions"]["image"]
    accuracy, evidence = image["originals"]["accuracy"], image["originals"]["evidence"]
    visual = b1["visual_dependence"].get("text_only")
    visual_ci = visual["image_minus_control_exact_match_ci95"] if visual else None
    smoke = json.loads((Path(smoke_dir) / "run.json").read_text(encoding="utf-8")) if smoke_dir else None
    resumed = bool(smoke and smoke.get("status") == "completed" and smoke.get("resume_from_checkpoint")
                   and smoke.get("parameters_updated") and smoke.get("reload_check", {}).get("passed")
                   and smoke["effective_config"]["model"] == training["effective_config"]["model"])
    gates = {"all_conditions_complete": bool(b0["acceptance"]["inference_complete"] and b1["acceptance"]["inference_complete"]),
             "training_completed": training.get("status") == "completed",
             "parameters_updated": bool(training.get("parameters_updated")),
             "reload_passed": bool(training.get("reload_check", {}).get("passed")),
             "resume_smoke_passed": resumed,
             "validation_loss_improved": training.get("final_validation", {}).get("eval_loss", float("inf")) < training.get("initial_validation", {}).get("eval_loss", -1),
             "format_rate": accuracy["format_valid_rate"] > thresholds["min_format_rate"],
             "evidence_f1": evidence["evidence_f1"] >= thresholds["min_evidence_f1"],
             "accuracy_noninferiority": all(differences[split]["low"] >= -thresholds["max_accuracy_drop"] for split in ("all", "test_iid", "test_template")),
             "visual_dependence": bool(visual_ci and visual_ci["estimate"] >= thresholds["min_image_drop"] and visual_ci["low"] > 0),
             "truncation_rate": image["efficiency"]["truncation_rate"] is not None and image["efficiency"]["truncation_rate"] <= thresholds["max_truncation_rate"]}
    result = {"schema": "stage5-comparison-v1", "protocol_sha256": sha256_file(protocol_path),
              "thresholds": thresholds, "b1_minus_b0_original_accuracy_ci95": differences,
              "gates": gates, "stage5_complete": all(gates.values()),
              "training_run_sha256": sha256_file(train_root / "run.json"),
              "report_hashes": [sha256_file(Path(p) / "metrics.json") for p in (b0_report, b1_report)],
              "note": "Inconclusive paired confidence intervals do not pass noninferiority. Test results must not select checkpoints; use validation before running this comparison."}
    root.mkdir(parents=True)
    write_json(root / "comparison.json", result)
    lines = ["# Stage 5 B0/B1 comparison", "", "| Gate | Passed |", "|---|---|"]
    lines += [f"| {key} | {value} |" for key, value in gates.items()]
    lines += ["", f"Stage 5 complete: {result['stage5_complete']}", "", result["note"]]
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
