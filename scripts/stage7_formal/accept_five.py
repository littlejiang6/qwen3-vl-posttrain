"""Recompute the five-arm acceptance metrics from downloaded formal snapshots."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.bootstrap_ci import bootstrap_ci
from scripts.audit_stage7 import audit_step
from scripts.stage7_formal.group_reward import replay
from training.stage7 import DATASET

REMOTE = PurePosixPath("/root/autodl-tmp/stage7")
ARMS = ("B3", "B3-triple", "B4", "M1", "M2")
PAIRS = tuple(zip(ARMS, ARMS[1:]))


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def validation(records, expected):
    require(Counter(r["sample_id"] for r in records) == Counter(expected), "Validation ID mismatch")
    groups = defaultdict(dict)
    for row in records:
        groups[row["counterfactual_group"]][row["variant"]] = row
    require(all(set(g) == {"original", "relevant", "irrelevant"} for g in groups.values()), "Incomplete triples")
    ordered = [groups[k] for k in sorted(groups)]
    vectors = {
        "original_accuracy": [[g["original"]["acc"]] for g in ordered],
        "accuracy": [[r["acc"] for _, r in sorted(g.items())] for g in ordered],
        "pair_accuracy": [[g["original"]["acc"] * g[v]["acc"] for v in ("irrelevant", "relevant")] for g in ordered],
        "triplet_accuracy": [[int(all(r["acc"] for r in g.values()))] for g in ordered],
    }
    for metric, key in [("evidence_f1", "evidence_f1"), ("format_valid", "format_valid"), ("truncated", "truncated")]:
        vectors[metric] = [[r[key] for _, r in sorted(g.items())] for g in ordered]
    summary = {k: mean(mean(g) for g in values) for k, values in vectors.items()}
    return summary, vectors


def audit(archive, arm):
    inv = read(archive / arm / "inventory.json")
    snap = archive / arm / "snapshot"
    def local(name):
        return snap.joinpath(*PurePosixPath(name).relative_to(REMOTE).parts)
    root = local(inv["root"])
    report = read(root / "finished.json")
    latest = read(root / "latest.json")
    cp = local(latest["path"])
    state = read(cp / "formal.json")
    n = report["steps"]
    width = 4 if arm == "B3" else 3
    target = None if arm == "B3" else 450000
    p = report["protocol"]
    require((report["arm"], state["arm"], state["step"], latest["step"]) == (arm, arm, n, n), root)
    require(cp.parents[2] == root and local(report["last_attempt"]) == cp.parents[1] and
            local(report["final_adapter"]) == cp / "actor/lora_adapter", cp)
    require((p["pilot"],p["prompts_per_step"],p["answers_per_prompt"],p["max_steps"],p["target_response_tokens"])
            == (False,width,4,500,target), p)
    require(report["prompt_groups"] == width*n and report["completions"] == width*n*4, report["arm"])
    expected = read(root.parent / "validation_ids.json")
    require(len(set(expected)) == len(expected) == 600, "Invalid validation manifest")
    data = read(snap/"data/dataset.json")
    split_gold = {}
    for split in ("train","validation"):
        source = DATASET/"splits"/(split+".jsonl")
        require(sha(source) == data["splits"][split]["source_sha256"], source)
        split_gold[split] = {r["sample_id"]:r for r in rows(source)}
    require(set(expected) == set(split_gold["validation"]), "Frozen validation split")
    def check_rows(records, copies, split):
        for row in records:
            gold = json.loads(row["gts"])
            original = split_gold[split][row["sample_id"]]
            for k,v in gold.items():
                require(v == (list(original[k]) if k=="object_regions" else original[k]), (arm,k,row["sample_id"]))
            require(row["acc"] == row["answer_reward"], row["sample_id"])
        if arm=="B3":
            audit_step(records,"B3",copies)
        else:
            replay(records,"B3" if arm=="B3-triple" else arm,copies)
    init = snap / "paired-grpo3-C7Ig6o/expected_init.json"
    require(sha(init) == "aebd5a00c4c31f135ea23ffd4af221166761259790a6135bc08e2afdd6f894a0", init)
    require(sha(snap / "b1/stage7_b1.json") == "9a5e900fc09ca9c09b339381df336419159884795f11e79ad34d3894e2f73532", "B1 binding")
    segments = []
    attempt, end = cp.parents[1], n
    while True:
        start = read(attempt / "start.json")
        require(attempt.parent == root and start["protocol"] == p and attempt not in [s[0] for s in segments], attempt)
        parent = local(start["checkpoint"]) if start["checkpoint"] else None
        if parent:
            require(0 < start["step"] <= end and read(parent/"formal.json")["step"] == start["step"], parent)
        require(read(attempt/"sync_events/initial_actor.json") == read(parent/"fingerprints.json" if parent else init), attempt)
        segments.append((attempt, start["step"]+1 if parent else 0, end))
        if not parent: break
        attempt, end = parent.parents[1], start["step"]
    order, summaries, vectors, zero_outputs = [], {}, {}, {}
    tokens = active = zero = val_tokens = timing_steps = 0
    seconds = 0.0
    val_steps = {s for s in (0, 100, 250, 500, n) if s <= n}
    require(set(map(int, report["validation"])) == val_steps, report["validation"].keys())
    for attempt, first, last in reversed(segments):
        for rec in rows(attempt / "metrics.jsonl"):
            if first <= rec["step"] <= last and "timing_s/step" in rec["data"]:
                seconds += rec["data"]["timing_s/step"]
                timing_steps += 1
        for step in range(first, last+1):
            if step:
                stat = read(attempt / "stats" / f"{step}.json")
                sampled = rows(attempt / "rollouts" / f"{step}.jsonl")
                check_rows(sampled,4,"train")
                by_id = defaultdict(list)
                for row in sampled:
                    by_id[row["sample_id"]].append(row["score"])
                    tokens += row["response_tokens"]
                require(len(by_id) == width and all(len(v) == 4 for v in by_id.values()), step)
                require(sorted(by_id) == stat["sample_ids"], (arm, step))
                varied = sum(len(set(v)) > 1 for v in by_id.values())
                active += varied
                zero += varied == 0
                require(stat["totals"] == dict(tokens=tokens, active_groups=active, zero_steps=zero), (arm, step))
                order.append(stat["sample_ids"])
            if step in val_steps:
                vrows = rows(attempt / "validation" / f"{step}.jsonl")
                check_rows(vrows,1,"validation")
                metrics, vectors[step] = validation(vrows, expected)
                recorded = read(attempt / "val_stats" / f"{step}.json")
                vt = sum(r["response_tokens"] for r in vrows)
                val_tokens += vt
                require(recorded == report["validation"][str(step)] and vt == recorded["budget/validation_response_tokens"], step)
                for name in ("accuracy", "evidence_f1", "pair_accuracy", "format_valid", "truncated"):
                    key = ("overview/" if name == "accuracy" else "quality/")+"validation_"+name
                    if key in recorded:
                        require(abs(metrics[name]-recorded[key]) < 1e-9, (arm,step,key))
                summaries[step] = dict(metrics, responses=len(vrows), training_tokens=tokens, validation_tokens=vt)
                if step == 0: zero_outputs = {r["sample_id"]: r["output"] for r in vrows}
    require(timing_steps == n and len(order) == n and state["totals"] == report["totals"], arm)
    ledger = [read(f)["tokens"] for f in root.glob("attempt_*/generation_budget/*.json")]
    spent = sum(ledger) if ledger else tokens
    require(spent == state["spent_tokens"] == report["measured_training_tokens"], arm)
    require(0 < n <= 500 and (n == 500 or target and spent >= target), arm)
    require(report["target_reached"] == (spent >= target if target else None), arm)
    if target:
        require(len(ledger) >= n and (n == 500 or sum(ledger)-sum(r["response_tokens"] for r in sampled) < target), arm)
    pilot = read(root.parent / "pilot" / arm / "finished.json")
    with tarfile.open(archive/arm/"pack_core.tar.gz",mode="r|gz") as tar:
        clock = {entry.name:entry.mtime for entry in tar if entry.name.endswith(("/start.json","/finished.json"))}
    formal_dir = root.relative_to(snap).as_posix()
    begin = min(clock[f"{formal_dir}/{segment.name}/start.json"] for segment,_,_ in segments)
    finish = clock[f"{formal_dir}/finished.json"]
    return dict(arm=arm, steps=n, prompt_groups=n*width, responses=n*width*4, tokens=spent,
                effective_tokens=tokens, replayed_tokens=spent-tokens, active_groups=active, zero_steps=zero,
                step_gpu_hours=seconds/3600, validation_tokens=val_tokens, pilot_tokens=pilot["measured_training_tokens"],
                formal_wall_hours=(finish-begin)/3600, finished_utc=datetime.fromtimestamp(finish,timezone.utc).isoformat(),
                pilot_validation_tokens=sum(v["budget/validation_response_tokens"] for v in pilot["validation"].values()),
                attempts=len(list(root.glob("attempt_*"))), ledger_entries=len(ledger),
                final_adapter=report["final_adapter"], adapter_sha256=state["hashes"]["actor/lora_adapter/adapter_model.safetensors"],
                validation=summaries), order, vectors, expected, zero_outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs, orders, vectors, ids, baseline = {}, {}, {}, {}, {}
    for arm in args.arms:
        runs[arm],orders[arm],vectors[arm],ids[arm],baseline[arm] = audit(args.archive, arm)
    ref = args.arms[0]
    require(all(set(i) == set(ids[ref]) for i in ids.values()), "Different questions across models")
    grouped = [v for k,v in orders.items() if k != "B3"]
    prefix = min(map(len,grouped)) if grouped else 0
    require(all(v[:prefix] == grouped[0][:prefix] for v in grouped), "Sample order differs")
    deltas = {}
    for left, right in PAIRS:
        if left not in runs or right not in runs: continue
        stages = [(s,s) for s in sorted(vectors[left].keys() & vectors[right].keys())]
        final = (runs[left]["steps"],runs[right]["steps"])
        if final not in stages: stages.append(final)
        for a,b in stages:
            diffs = {}
            for name, current in vectors[right][b].items():
                previous = vectors[left][a][name]
                clusters = [[y-x for x,y in zip(g,h)] for g,h in zip(previous,current)]
                diffs[name] = bootstrap_ci(clusters)
            deltas[f"{right}@{b} minus {left}@{a}"] = diffs
    output = dict(runs=runs, common_grouped_training_steps=prefix, paired_differences=deltas,
                  step0_identical_outputs_vs_first={k:sum(baseline[ref][i] == v[i] for i in v) for k,v in baseline.items()},
                  step0_reference=ref)
    args.output.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

if __name__ == "__main__":
    main()
