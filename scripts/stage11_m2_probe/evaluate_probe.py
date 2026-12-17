"""Run and score the frozen 180-image panel for B1 and the new step-50 adapter."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
BASE = Path("/root/autodl-tmp")
KIT = BASE / "stage10-five-runs-20261122"
PRIOR = BASE / "stage10-pilot360-linear-20261123"
B1 = BASE / "stage7/b1"
OUT = ROOT / "evaluation"
OOD = ("test_difficulty", "test_parameter")


def gates(train, scores):
    overall = scores["subsets"]["all"]["models"]
    model, base = overall["M2"], overall["B1"]
    gates = {
        "kl_last_10": 0.001 <= train["kl_mean_41_50"] <= 0.01 and train["kl_max_41_50"] <= 0.01,
        "mean_delta_w_fro": 0.010 <= train["mean_delta_w_fro"] <= 0.025,
        "format_at_least_98_percent": model["format_valid"] >= 0.98,
        "truncation_at_most_baseline": model["truncated"] <= base["truncated"],
    }
    for split in OOD:
        s = scores["subsets"][split]
        gates[split+"_net_fixes_positive"] = s["wrong_to_correct"] > s["correct_to_wrong"]
    return gates


def context(stage, pilot):
    ref = stage.read(ROOT/"reference.json")
    selection = stage.read(PRIOR/"selection.json")
    ident = stage.sha256_file(PRIOR/"selection.json")
    stage.require(ident == ref["linear_pilot_selection_sha256"] and
                  selection["runner_sha256"] == stage.sha256_file(PRIOR/"pilot360.py") and
                  selection["parent_selection_sha256"] == ref["formal_eval_selection_sha256"] == stage.sha256_file(KIT/"selection.json"),
                  "Frozen pilot or parent changed")
    spec, protocol, full, inputs = stage.frozen(KIT)
    gold = pilot.select_groups(full)
    ids = [r["sample_id"] for r in gold]
    stage.require(selection["sample_ids"] == ids and len(set(ids)) == 180 and
                  selection["protocol_sha256"] == spec["protocol_sha256"], "Wrong evaluation panel")
    by_id = {s.sample_id:s for s in inputs["image"]}
    return ident, spec, protocol, gold, [by_id[sid] for sid in ids]


def prior_b1(stage, pilot, ids, prior_hash):
    binding = pilot.row_binding(prior_hash, "B1")
    result = {}
    for sid in ids:
        path = PRIOR/"predictions/B1/rows"/(sid+".json")
        if path.is_file():
            result[sid] = pilot.cached_prediction(stage, path, sid, binding)
    return result


def evaluate(action):
    sys.path[:0] = [str(PRIOR), str(KIT/"scripts")]
    import stage10 as stage
    import pilot360 as pilot
    prior_hash, spec, protocol, gold, samples = context(stage, pilot)
    ids = [s.sample_id for s in samples]
    baseline = prior_b1(stage, pilot, ids, prior_hash)
    cfg = protocol["inference_config"]
    model_base, processors = stage.resources(KIT, spec, cfg, B1)
    stage.cpu_check({"image":samples}, cfg, gold, protocol["settings"], processors)
    if action == "prepare":
        import pyarrow.parquet as pq
        import torch
        stage.require(not torch.cuda.is_available(), "CPU preflight only")
        train_ids = {r["sample_id"] for r in pq.read_table(BASE/"stage7/data/train.parquet", columns=["extra_info"]).column(0).to_pylist()}
        stage.require(train_ids.isdisjoint(ids), "Probe evaluation overlaps training")
        check = pilot.check_projection(B1)
        stage.write_json_atomic(ROOT/"eval-preflight.json", dict(images=180, groups=60,
                                reusable_linear_B1=len(baseline), selection_sha256=prior_hash, projection=check))
        print(f"M2_EVAL_CPU_PASSED: 180 images, {len(baseline)} certified B1 predictions available",flush=True)
        return
    training = stage.read(ROOT/"training-result.json")
    folder = Path(training["final_adapter"])
    checkpoint = folder.parent.parent
    latest = stage.read(ROOT/"training/M2/latest.json")
    state = stage.read(checkpoint/"formal.json")
    stage.require(checkpoint.resolve() == Path(latest["path"]).resolve() and checkpoint.resolve().parents[2] == (ROOT/"training/M2").resolve()
                  and latest["step"] == state["step"] == training["steps"] == 50 and state["arm"]=="M2",
                  "Stage 10 evaluation requires the new M2 step-50 checkpoint")
    for name in ("adapter_model.safetensors","adapter_config.json"):
        key = "actor/lora_adapter/"+name
        stage.require(stage.sha256_file(folder/name) == state["hashes"][key] == training["adapter_hashes"][key], key)
    lock = dict(pilot_selection_sha256=prior_hash, checkpoint=str(checkpoint), step=50,
                adapter_sha256=stage.sha256_file(folder/"adapter_model.safetensors"),
                adapter_config_sha256=stage.sha256_file(folder/"adapter_config.json"),
                visual_projection=pilot.PROJECTION, probe_code_sha256=stage.sha256_file(ROOT/"code.sha256"))
    lockfile = OUT/"selection.json"
    if lockfile.is_file():
        stage.require(stage.read(lockfile) == lock, "Refusing to mix predictions from different checkpoints")
    else:
        stage.write_json_atomic(lockfile, lock)
    binding = stage.sha256_file(lockfile)
    link = OUT/"adapters/M2"
    link.parent.mkdir(parents=True,exist_ok=True)
    if not link.is_symlink():
        link.symlink_to(folder, target_is_directory=True)
    stage.require(link.resolve(strict=True) == folder.resolve(strict=True), "Incorrect M2 adapter link")
    for sid, row in baseline.items():
        dest = OUT/"predictions/B1/rows"/(sid+".json")
        if not dest.exists():
            stage.write_json_atomic(dest, dict(row, binding=pilot.row_binding(binding,"B1"), source_selection_sha256=prior_hash))
    pilot.predict(stage, OUT, OUT, samples, model_base, B1, cfg, processors[1], binding)
    scores = pilot.score(stage, OUT, gold, protocol["settings"], binding)
    records = [stage.evaluate_rows(gold, stage.read_jsonl(OUT/"predictions"/arm/"predictions.jsonl",arm),
                                   protocol["settings"]) for arm in pilot.ARMS]
    changes = {split:[] for split in OOD}
    for a,b in zip(*records,strict=True):
        stage.require(a["sample_id"]==b["sample_id"], "Prediction order changed")
        split = a["split"]
        if split in changes and a["exact_match"] != b["exact_match"]:
            changes[split].append(dict(sample_id=a["sample_id"], group=a["counterfactual_group"], variant=a["variant"],
                gold=a["gold_answer"], B1=a["parsed"]["answer"], M2=b["parsed"]["answer"],
                B1_correct=a["exact_match"], M2_correct=b["exact_match"]))
    checks = gates(training,scores)
    report = dict(decision="PASS" if all(checks.values()) else "HOLD", gates=checks, training=training,
                  paired_scores=scores, ood_correctness_flips=changes, selection=lock)
    stage.write_json_atomic(ROOT/"gate-report.json", report)
    print("M2_PROBE_COMPLETE", report["decision"], json.dumps(checks), ROOT/"gate-report.json", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] not in (["prepare"],["run"]):
        raise SystemExit("Expected prepare or run")
    evaluate(sys.argv[1])
