"""Repeat only the linear arm of the completed fixed-rollout experiment."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "fixed-grpo1-FIn9Mo"
OUT = HERE / "linear"
sys.path.insert(0, str(SOURCE))
sys.path.insert(1, str(HERE.parent / "paired-grpo3-C7Ig6o/code"))
from fixed_update import PREVIOUS, read, write, weight_difference
from replay_hook import capture_or_replay, digest, require
from training.verl_speed_sync import canonical, tensor_digest


def verify_files(files):
    for name, expected in files.items():
        require(digest(Path(name)) == expected, f"Changed input: {name}")


def command():
    return [sys.executable, "-m", "verl.trainer.main_ppo", "--config-path", str(OUT), "--config-name", "job"]


def runtime(cfg):
    return cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]


def numeric_delta(a, b):
    require(a["common"] == b["common"] and len(a["rows"]) == len(b["rows"]) == 16, "Input mismatch")
    for x,y in zip(a["rows"], b["rows"]):
        require(x["sample_id"] == y["sample_id"] and x["response_ids"] == y["response_ids"], "Unpaired tokens")
    result = {}
    for key in ("old_log_probs","ref_log_prob"):
        d = np.concatenate([np.abs(np.subtract(x[key], y[key])) for x,y in zip(a["rows"], b["rows"])])
        require(d.size == 931 and np.isfinite(d).all(), "Invalid trace")
        result[key] = dict(tokens=int(d.size), changed=int(np.count_nonzero(d)), mae=float(d.mean()),
                           p99=float(np.quantile(d, .99)), maximum=float(d.max()))
    return result


def prepare():
    from unittest.mock import Mock
    from verl import DataProto
    from scripts.stage7_speed import verify_manifest
    import torch
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_available(), "CPU preparation only")
    require((SOURCE / "exit_code").read_text().strip() == "0" and read(SOURCE / "comparison.json")["paired_inputs_verified"],
            "Original fixed pair incomplete")
    verify_files(read(SOURCE / "ready.json"))
    verify_manifest(PREVIOUS)
    OUT.mkdir(exist_ok=True)
    (HERE / "conv").mkdir(exist_ok=True)
    for name in ("rollout.json", "rollout.pkl", "conv/trace.json"):
        link = HERE / name
        if not link.is_symlink():
            link.symlink_to(SOURCE / name)
        require(link.resolve() == SOURCE / name, "Wrong frozen source")
    # Exercise the actual replay hook with the captured batch on CPU.
    book = read(HERE / "rollout.json")
    require(digest(HERE / "rollout.pkl") == book["sha256"], "Rollout digest mismatch")
    keys = ("sample_id","prompt_sha256","image_sha256","pixels_sha256")
    ids = [dict(zip(keys, identity, strict=True)) for identity in book["identities"]]
    prompts = DataProto.from_dict(tensors={"stub":torch.zeros(16)}, non_tensors={
        "extra_info":np.array(ids, dtype=object), "uid":np.array(["fixed-"+x["sample_id"] for x in ids], dtype=object)})
    generate = Mock(side_effect=AssertionError("Unexpected generation"))
    batch = capture_or_replay(Mock(), generate, prompts, HERE, "linear")
    generate.assert_not_called()
    prior = read(SOURCE / "linear/trace.json")
    replayed = sorted((s["sample_id"], r[m.bool()].tolist()) for s,r,m in
                      zip(ids, batch.batch["responses"], batch.batch["response_mask"], strict=True))
    require(replayed == sorted((r["sample_id"], r["response_ids"]) for r in prior["rows"]),
            "Stored sample or response IDs changed")
    require(int(batch.batch["response_mask"].sum()) == 931, "Incorrect response count")
    cfg = yaml.safe_load((SOURCE / "linear/resolved.yaml").read_text())
    # Preserve the original code, environment, optimizer, seeds, adapter and experiment name.
    # Only output destinations and the root used by the replay hook move.
    for key in ("rollout_data_dir","validation_data_dir","default_local_dir"):
        path = Path(cfg["trainer"][key])
        cfg["trainer"][key] = str(OUT / path.relative_to(SOURCE / "linear"))
    env = runtime(cfg)
    env.update(FIXED_UPDATE_DIR=str(HERE), STAGE7_SPEED_RUN=str(OUT), VERL_FILE_LOGGER_PATH=str(OUT/"metrics.jsonl"))
    require(env["FIXED_UPDATE_ARM"] == "linear" and cfg["trainer"]["total_training_steps"] == 1, "Wrong arm/steps")
    (OUT / "job.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    with (OUT / "resolved.yaml").open("w") as f:
        subprocess.run(command() + ["--cfg","job","--resolve"], env=os.environ | env, cwd=OUT, stdout=f, check=True)
    require(yaml.safe_load((OUT / "resolved.yaml").read_text()) == cfg, "Hydra settings changed")
    subprocess.run([sys.executable, "-c", "import replay_hook; replay_hook.setup_worker()"], env=os.environ | env, cwd=OUT, check=True)
    require(numeric_delta(prior, prior)["old_log_probs"]["changed"] == 0, "Invalid reference comparison")
    paths = [HERE/"run.sh", HERE/"repeat_linear.py", OUT/"job.yaml", OUT/"resolved.yaml", HERE/"rollout.pkl",
             HERE/"rollout.json", HERE/"conv/trace.json", SOURCE/"ready.json", SOURCE/"comparison.json",
             SOURCE/"linear/metrics.jsonl", SOURCE/"linear/trace.json", SOURCE/"linear/updated.safetensors",
             SOURCE/"linear/sync_events/actor.json", SOURCE/"linear/sync_events/initial_actor.json", PREVIOUS/"manifest.json"]
    write(HERE/"ready.json", {str(p): digest(p) for p in paths})
    print("CPU_PREFLIGHT_PASSED: original 16 responses and 931 tokens, replay-only hook, identical training settings", flush=True)


def grad(folder):
    m = [json.loads(l) for l in (folder/"metrics.jsonl").read_text().splitlines()]
    value, = [r["data"]["actor/grad_norm"] for r in m if r["step"] == 1 and "actor/grad_norm" in r["data"]]
    require(math.isfinite(value) and value > 0, "Invalid gradient norm")
    return value


def compare(first, second):
    from safetensors.torch import load_file
    from scripts.audit_stage7 import audit_step
    cfg = yaml.safe_load((OUT/"resolved.yaml").read_text())
    expected = read(PREVIOUS/"expected_init.json")
    sds, rewards = [], []
    for folder in (first, second):
        require(read(folder/"sync_events/initial_actor.json") == expected and list(folder.glob("patch_used_*.txt")),
                "Incorrect initialization or backend")
        state = load_file(folder/"updated.safetensors")
        recorded = read(folder/"sync_events/actor.json")
        require(recorded["generation"] == 1 and {k:tensor_digest(v) for k,v in state.items()} == recorded["tensors"],
                "Updated weight integrity failure")
        sds.append(state)
        rows = [json.loads(l) for l in (folder/"rollouts/1.jsonl").read_text().splitlines()]
        require(len(rows) == 16, "Incomplete reward records")
        rewards.append(audit_step(rows, "B3", 4))
    require(rewards[0] == rewards[1], "Rewards differ")
    trace = numeric_delta(read(first/"trace.json"), read(second/"trace.json"))
    init_file = Path(cfg["actor_rollout_ref"]["model"]["lora_adapter_path"])/"adapter_model.safetensors"
    initial = {canonical(k):v for k,v in load_file(init_file).items()}
    weights = weight_difference(initial, *sds)
    weights["first_delta_l2"] = weights.pop("conv_delta_l2")
    weights["repeat_delta_l2"] = weights.pop("linear_delta_l2")
    weights["identical_tensors"] = sum(tensor_digest(v) == tensor_digest(sds[1][k]) for k,v in sds[0].items())
    g1, g2 = grad(first), grad(second)
    return dict(paired_inputs_verified=True, logprob_differences=trace, first_grad_norm=g1, repeat_grad_norm=g2,
                relative_grad_norm_difference=abs(g2-g1)/g1, linear_repeat_update=weights,
                previous_conv_vs_linear_update=read(SOURCE/"comparison.json")["weight_update"])


def run():
    from scripts.stage7_speed import verify_manifest
    verify_files(read(HERE/"ready.json"))
    verify_files(read(SOURCE/"ready.json"))
    verify_manifest(PREVIOUS)
    cfg = yaml.safe_load((OUT/"resolved.yaml").read_text())
    print("Starting one fresh linear update on the frozen 931 response tokens.", flush=True)
    subprocess.run(command(), cwd=OUT, env=os.environ | runtime(cfg), check=True)
    write(HERE/"comparison.json", compare(SOURCE/"linear", OUT))
    print("LINEAR_REPEAT_COMPLETED", HERE/"comparison.json", flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "run": run}[sys.argv[1]]()
