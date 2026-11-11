"""Verify offline reward functions on CPU using the frozen Qwen tokenizer."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_engine.stage3.program import execute
from evaluation.record_baseline import read_jsonl, sha256_file
from rewards.offline_audit import audit_constructed, replay_validation, require, rollout
from rewards.offline_cases import completion, fresh_triple
from rewards.scoring import WEIGHTS, score_rollouts


REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
TOKENIZER_SHA256 = "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506"
FIRST_FRESH_SEED = 2026111100


def training_checks(path, group_count, tokenizer):
    groups = defaultdict(list)
    for sample in read_jsonl(path, "training manifest"):
        require(sample["split"] == "train", sample["sample_id"])
        groups[sample["counterfactual_group"]].append(sample)
    coverage = defaultdict(int)
    matching_groups = []
    for group, samples in sorted(groups.items()):
        require({s["variant"] for s in samples} == {"original", "relevant", "irrelevant"} and len(samples) == 3, group)
        inputs = []
        for sample in samples:
            answer, ids = execute(sample["scene_graph"])
            require((answer, ids) == (sample["answer"], sample["evidence_object_ids"]), sample["sample_id"])
            inputs.append(rollout(sample, completion(ids, "根据图中对象计算。", answer), tokenizer, 0))
            coverage[sample["task_family"]] += 1
        require(all(abs(s["total_reward"] - 1.55) < 1e-9 for s in score_rollouts(samples, inputs, method="M2")), group)
        if samples[0]["task_family"] == "count_by_color_shape" and samples[0]["difficulty"] == 4:
            matching_groups.append(samples)
    require(len(matching_groups) >= group_count, "too few difficulty-4 training groups")
    seeds = {s["seed"] for samples in groups.values() for s in samples}
    require(seeds.isdisjoint(range(FIRST_FRESH_SEED, FIRST_FRESH_SEED + group_count)), "fresh seed overlap")
    return matching_groups[:group_count], dict(coverage)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True, help="Pinned final_adapter/tokenizer.json")
    parser.add_argument("--train", type=Path, help="Stage 3 splits/train.jsonl")
    parser.add_argument("--groups", type=int, default=64, help="Counting triples per constructed suite")
    parser.add_argument("--validation", type=Path, help="Stage 3 splits/validation.jsonl for stage 5 replay")
    parser.add_argument("--stage5-archive", type=Path, help="round2_probe_round5_cases.tar.gz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/stage6")
    args = parser.parse_args(argv)
    if args.groups <= 0 or bool(args.validation) != bool(args.stage5_archive):
        parser.error("Use positive --groups and supply the validation manifest and archive together")
    import tokenizers
    digest = sha256_file(args.tokenizer)
    require(digest == TOKENIZER_SHA256, "Qwen tokenizer SHA256")
    tokenizer = tokenizers.Tokenizer.from_file(str(args.tokenizer))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    report = {"schema": "stage6-v1", "revision": REVISION, "tokenizer_sha256": digest,
              "tokenizers_version": tokenizers.__version__, "weights": WEIGHTS, "first_fresh_seed": FIRST_FRESH_SEED}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as directory:
        temp = Path(directory)
        with (temp / "records.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            if args.train:
                groups, report["train_oracle_records_by_family"] = training_checks(args.train, args.groups, tokenizer)
                report["train_sha256"] = sha256_file(args.train)
                report["train"] = audit_constructed(groups, tokenizer, stream)
            fresh = (fresh_triple(FIRST_FRESH_SEED + i) for i in range(args.groups))
            report["fresh"] = audit_constructed(fresh, tokenizer, stream)
            if args.validation:
                rows = read_jsonl(args.validation, "stage 5 validation")
                require(all(r["split"] == "validation" for r in rows), "validation split")
                report["validation_sha256"] = sha256_file(args.validation)
                report["stage5_archive_sha256"] = sha256_file(args.stage5_archive)
                report["stage5_replay"] = replay_validation(args.stage5_archive,
                    [r for r in rows if r["task_family"] == "count_by_color_shape"], tokenizer, stream)
                previous = json.loads((ROOT / "reports/stage5_offline_reward_audit.json").read_text(encoding="utf-8"))
                require(report["stage5_archive_sha256"] == previous["archive_sha256"], "frozen stage 5 archive")
                for key, name in (("complete_and_supported", "证据与小计均正确"),
                                  ("selected_supports_gold", "所选图形可复算出答案")):
                    expected = previous["comparisons"][name]["rankings"][1]
                    actual = report["stage5_replay"]["comparisons"][key]["evidence_f1"]
                    require(all(actual[k] == expected.get(v, 0) for k, v in
                                (("preferred", "升"), ("tie", "平"), ("reversed", "降"))), f"stage 5 ranking: {name}")
        report["records_sha256"] = sha256_file(temp / "records.jsonl")
        (temp / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for name in ("records.jsonl", "summary.json"):
            (temp / name).replace(args.output_dir / name)
    print(args.output_dir / "summary.json")


if __name__ == "__main__":
    main()
