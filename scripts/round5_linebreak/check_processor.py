"""Exercise real multimodal SFT encoding on changed training targets."""

import argparse
import json
from pathlib import Path

from evaluation.record_baseline import sha256_file
from training.sft_data import SFTEncoder, load_sft
from training.sft_runtime import load_processor, load_sft_config


def check(data, config_path, report, processor_path=None):
    import torch
    from transformers import AutoProcessor

    torch.set_num_threads(2)
    config = load_sft_config(config_path)
    _, rows = load_sft(data)
    if processor_path:
        provenance = json.loads((processor_path / "model_provenance.json").read_text(encoding="utf-8"))
        if provenance["model"] != {k: config["model"][k] for k in ("name_or_path", "revision")}:
            raise ValueError("Archived processor belongs to another model revision")
        if provenance["processor"] != config["processor"] or provenance["prompt"] != config["prompt"]:
            raise ValueError("Archived processor settings or prompt differ")
        processor = AutoProcessor.from_pretrained(processor_path, local_files_only=True, trust_remote_code=False)
        from evaluation.inference_engine import configure_image_processor, processor_pixel_bounds
        configure_image_processor(processor, processor_pixel_bounds(config))
        processor.tokenizer.padding_side = "right"
    else:
        processor = load_processor(config)
    encoder = SFTEncoder(processor, config)
    selected = []
    for difficulty in (3, 4):
        pool = [r for r in rows["train"] if r["task_family"] == "count_by_color_shape" and r["difficulty"] == difficulty]
        for variant in ("original", "relevant", "irrelevant"):
            selected.append(max((r for r in pool if r["variant"] == variant), key=lambda r: len(r["target"])))
        selected.append(min((r for r in pool if r["variant"] == "original"), key=lambda r: len(r["target"])))
    audits = []
    for row in selected:
        inputs, metrics = encoder.encode(row)
        target_ids = inputs["input_ids"][0, metrics["prompt_tokens"]:]
        decoded = processor.tokenizer.decode(target_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if not decoded.startswith(row["target"]) or "\\n" in decoded:
            raise ValueError("Actual target newlines changed during encoding")
        labels = inputs["labels"][0]
        if not torch.all(labels[:metrics["prompt_tokens"]] == -100):
            raise ValueError("User/image tokens received supervision")
        if not torch.equal(labels[metrics["prompt_tokens"]:], target_ids):
            raise ValueError("Assistant target tokens are missing from the loss mask")
        if metrics["total_tokens"] > config["training"]["max_total_tokens"] or metrics["target_tokens"] > config["training"]["target_max_tokens"]:
            raise ValueError("Sample exceeds frozen length budget")
        evidence = row["target"].split("<evidence>\n", 1)[1].split("\n</evidence>", 1)[0]
        if len(evidence.splitlines()) != 2:
            raise ValueError("Expected exactly two category lines")
        audits.append({**metrics, "evidence": evidence,
                       "target_token_ids": target_ids.tolist(), "target_roundtrip_and_mask_passed": True})
    template = json.dumps(processor.chat_template, ensure_ascii=False, sort_keys=True)
    import hashlib
    result = dict(status="passed", samples=len(audits), model_revision=config["model"]["revision"],
        processor_source=str(processor_path) if processor_path else config["model"]["name_or_path"],
        template_sha256=hashlib.sha256(template.encode()).hexdigest(),
        data_card_sha256=sha256_file(data / "sft_data.json"),
        full_length_audit="Training entry checks all 7200 train and 600 validation records before weights load",
        cases=audits)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}, ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--processor-path", type=Path)
    args = parser.parse_args()
    check(args.data, args.config, args.report, args.processor_path)
