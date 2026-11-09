"""Bind round-five settings, data and validation baselines before GPU use."""

import json
from pathlib import Path

from evaluation.record_baseline import sha256_file
from training.sft_runtime import load_sft_config
from score import load_results, write_json

ROOT = Path.cwd()
BUNDLE = Path(__file__).resolve().parent


def main():
    candidate = load_sft_config(BUNDLE / "lora.yaml")
    expected = json.loads((BUNDLE / "round4_effective_config.json").read_text(encoding="utf-8"))
    for key in ("model", "lora", "training", "prompt", "processor"):
        if candidate[key] != expected[key]:
            raise ValueError(f"Candidate differs from archived round-four settings: {key}")
    for label, folder, card in (
        ("round2", "qwen3vl4b_sft_round2_lora_v001", "stage5_sft_round2_v001"),
        ("round4", "qwen3vl4b_sft_round4_ordered_v001", "stage5_sft_round4_ordered_v001")):
        previous = json.loads((ROOT / "outputs" / folder / "run.json").read_text(encoding="utf-8"))
        if previous["status"] != "completed":
            raise ValueError(f"Incomplete baseline training: {label}")
        for key in ("model", "lora", "training", "prompt", "processor"):
            if candidate[key] != previous["effective_config"][key]:
                raise ValueError(f"Training settings differ from {label}: {key}")
        if previous["binding"]["sft_data_sha256"] != sha256_file(ROOT / "datasets/generated" / card / "sft_data.json"):
            raise ValueError(f"Baseline data binding differs: {label}")
    gold, records, identities = load_results(["round2", "round4"])
    from score import count_detail
    errors = [source for source, record in zip(gold, records["round4"], strict=True)
              if source["task_family"] == "count_by_color_shape" and count_detail(record, source)["exact_evidence_wrong_answer"]]
    if len(errors) != 9 or len({r["counterfactual_group"] for r in errors}) != 5:
        raise ValueError("Round-four baseline differs from handoff's 9 cases / 5 groups")
    output = ROOT / "results/validation_round5_linebreak_v001"
    output.mkdir(parents=True, exist_ok=True)
    path = output / "baseline_binding.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != identities:
        raise ValueError("Previously frozen validation baselines changed")
    write_json(path, identities)
    print("第二、第四轮训练配置、数据绑定、600 条 validation 与 9 条旧错题核验通过。")


if __name__ == "__main__":
    main()
