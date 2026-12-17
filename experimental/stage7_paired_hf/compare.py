"""Compare paired HF outputs. A complete comparison can still require review."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.evaluate_accuracy import summarize_accuracy
from evaluation.evaluate_counterfactual import counterfactual_records, summarize_counterfactual
from evaluation.evaluate_evidence import summarize_evidence
from protocol import FROZEN, LIMITS, check_frozen, read_json, require, save_json, sha256_file, token_digest


def load_branch(out, kind, panel, smoke):
    folder = out / kind
    meta = read_json(folder / "complete.json")
    require(meta["device"] == ("cpu" if smoke else "cuda") and meta["kind"] == kind
            and meta["protocol"] == sha256_file(FROZEN / "protocol.json"), f"Invalid {kind} provenance")
    rows = list(map(json.loads, (folder / "cases.jsonl").read_text().splitlines()))
    require(len(rows) == meta["cases"] == len(panel), f"Incomplete {kind} branch")
    require(read_json(folder / "loaded_adapter.json") == read_json(FROZEN / "fingerprints.json"), "LoRA mismatch")
    for row, case in zip(rows, panel):
        ref = case["reference_ids"][:2] if smoke else case["reference_ids"]
        require(all(row[k] == v for k, v in case["identity"].items()) and
                row["reference_ids"] == ref and row["reference_sha256"] == token_digest(ref), "Pairing mismatch")
        require(len(row["target_logprobs"]) == len(row["teacher_top1"]) == len(ref)
                and np.isfinite(row["target_logprobs"]).all(), "Bad token trace")
    return rows


def metrics(rows):
    groups = counterfactual_records(rows)
    return dict(accuracy=summarize_accuracy(rows), evidence=summarize_evidence(rows),
                pairs=summarize_counterfactual(groups), groups=groups)


def compare(conv, linear):
    changes, all_errors, flips = [], [], 0
    for a, b in zip(conv, linear):
        err = np.abs(np.subtract(a["target_logprobs"], b["target_logprobs"]))
        all_errors.extend(err.tolist())
        positions = np.flatnonzero(np.not_equal(a["teacher_top1"], b["teacher_top1"])).tolist()
        flips += len(positions)
        worst = int(err.argmax())
        changes.append(dict(sample_id=a["sample_id"], task_family=a["task_family"], visual_tokens=a["visual_tokens"],
                            variant=a["variant"], mae=float(err.mean()), maximum=float(err[worst]),
                            worst_token_index=worst, worst_token_id=a["reference_ids"][worst],
                            absolute_logprob_errors=err.tolist(), top1_change_indices=positions,
                            same_generation=a["generated_ids"] == b["generated_ids"],
                            answers=[r["parsed"]["answer"] for r in (a, b)],
                            exact_match=[r["exact_match"] for r in (a, b)],
                            evidence_f1=[r["evidence_f1"] for r in (a, b)],
                            format_valid=[r["format_valid"] for r in (a, b)],
                            truncated=[r["truncated"] for r in (a, b)]))
    scores = dict(conv=metrics(conv), linear=metrics(linear))
    numeric = dict(tokens=len(all_errors), mae=float(np.mean(all_errors)), p99=float(np.quantile(all_errors, .99)),
                   maximum=max(all_errors), top1_changes=flips, top1_change_rate=flips / len(all_errors))
    gates = {key: numeric[key] <= LIMITS[key] for key in ("mae", "p99", "maximum", "top1_change_rate")}
    for key in ("exact_match", "format_valid"):
        gates[f"no_lost_{key}"] = all(row[key] != [True, False] for row in changes)
    gates["no_new_truncation"] = all(row["truncated"] != [False, True] for row in changes)
    gates["mean_evidence_f1"] = (scores["conv"]["evidence"]["evidence_f1"] - scores["linear"]["evidence"]["evidence_f1"]
                                 <= LIMITS["mean_evidence_f1_loss"])
    pair_keys = ("relevant_sensitivity", "irrelevant_invariance", "relevant_pair_accuracy",
                 "irrelevant_pair_accuracy", "triplet_accuracy")
    for a, b in zip(scores["conv"]["groups"], scores["linear"]["groups"]):
        require(a["counterfactual_group"] == b["counterfactual_group"], "Group pairing mismatch")
    for key in pair_keys:
        gates[f"no_lost_{key}"] = all(not a[key] or b[key] for a, b in zip(scores["conv"]["groups"], scores["linear"]["groups"]))
    return dict(decision="pass" if all(gates.values()) else "review", limits=LIMITS, gates=gates, numeric=numeric,
                task=scores, changed_generations=sum(not r["same_generation"] for r in changes), per_case=changes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--cpu-smoke", action="store_true")
    args = p.parse_args()
    check_frozen()
    panel = read_json(FROZEN / "panel.json")
    if args.cpu_smoke:
        panel = panel[:1]
    conv, linear = (load_branch(args.out, kind, panel, args.cpu_smoke) for kind in ("conv", "linear"))
    if args.cpu_smoke:
        print("CPU paths verified: two independent loads, teacher forcing and greedy generation", flush=True)
        return
    report = compare(conv, linear)
    save_json(args.out / "summary.json", report)
    print(f"PAIRED_HF_{report['decision'].upper()}={args.out}", flush=True)
    if report["decision"] != "pass":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
