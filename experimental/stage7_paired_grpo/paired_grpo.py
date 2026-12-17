"""CPU prepare and compare two three-update B3 runs on the frozen Stage 7 adapter."""
import copy
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import yaml

HERE = Path(__file__).resolve().parent
WORK = Path("/root/autodl-tmp/stage7")
SPEED = WORK / "speed_trials/20261120_grpo_mb"
HF = WORK / "paired-hf-iLuZMv"
HF_RESULT = HF / "gpu-YZfPR0"
FROZEN = HF / "frozen"
CODE = HERE / "code"
STEPS = 3
ARMS = ("baseline", "linear")
sys.path.insert(0, str(CODE))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def snapshot():
    for part in ("scripts", "training", "evaluation", "rewards", "configs", "data_engine", "tests"):
        source = SPEED / "code" / part
        if source.exists():
            shutil.copytree(source, CODE / part, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name, target in (("stage7_speed.py", "scripts"), ("verl_speed_sync.py", "training")):
        shutil.copyfile(HERE / name, CODE / target / name)
    shutil.copyfile(HF / "linear_trial_hook.py", CODE / "linear_trial_hook.py")


def make_config(arm, seed_cfg):
    from scripts.stage7_speed import trial_config
    cfg = trial_config(seed_cfg, CODE, HERE / arm, "baseline", STEPS)
    cfg["actor_rollout_ref"]["model"]["lora_adapter_path"] = str(FROZEN / "adapter")
    runtime = cfg["ray_kwargs"]["ray_init"]["runtime_env"]
    runtime["env_vars"]["STAGE7_EXPECTED_INIT"] = str(HERE / "expected_init.json")
    if arm == "linear":
        runtime["worker_process_setup_hook"] = "linear_trial_hook.setup_worker"
    cfg["trainer"]["experiment_name"] = f"paired_grpo3_{arm}"
    return cfg


def check_configs(configs):
    normalized = []
    for arm, cfg in zip(ARMS, configs):
        c = copy.deepcopy(cfg)
        ar, tr = c["actor_rollout_ref"], c["trainer"]
        require(ar["model"]["lora_adapter_path"] == str(FROZEN / "adapter") and
                ar["model"]["path"] == str(WORK / "b1"), "Wrong actor initialization")
        require([ar["rollout"]["log_prob_micro_batch_size_per_gpu"], ar["ref"]["log_prob_micro_batch_size_per_gpu"],
                 ar["actor"]["ppo_micro_batch_size_per_gpu"]] == [1, 1, 1], "Wrong micro batches")
        require((tr["total_training_steps"], tr["test_freq"], tr["save_freq"], tr["val_before_train"],
                 tr["resume_mode"], c["data"]["seed"], ar["rollout"]["n"], c["data"]["train_batch_size"])
                == (3, 3, -1, True, "disable", 42, 4, 4), "Unexpected training/validation schedule")
        runtime = c["ray_kwargs"]["ray_init"]["runtime_env"]
        hook = runtime.pop("worker_process_setup_hook")
        require(hook == ("training.verl_speed_sync.setup_worker" if arm == "baseline" else
                         "linear_trial_hook.setup_worker"), "Wrong projection hook")
        require(runtime["env_vars"]["STAGE7_EXPECTED_INIT"] == str(HERE / "expected_init.json"), "Missing init guard")
        require(tr.pop("experiment_name") == f"paired_grpo3_{arm}", "Wrong experiment name")
        normalized.append(json.dumps(c, sort_keys=True).replace(str(HERE / arm) + "/", "{arm}/")
                          .replace('"' + str(HERE / arm) + '"', '"{arm}"'))
    require(normalized[0] == normalized[1], "Resolved configs differ beyond the backend and output names")


def prepare():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Prepare with hidden CUDA devices")
    snapshot()
    from scripts.stage7_speed import command_for, digest, trial_env, verify_manifest, write
    from training.verl_speed_sync import canonical, check_initial, fingerprint
    from training.stage7 import verify_b1
    from peft import PeftModel
    from safetensors.torch import load_file
    import torch
    from transformers import Qwen3VLForConditionalGeneration
    import pyarrow.parquet as pq
    require(not torch.cuda.is_available(), "CPU preflight requires hidden CUDA devices")
    old = verify_manifest(SPEED)
    verify_b1(WORK / "b1")
    protocol = read(FROZEN / "protocol.json")
    hf_result = read(HF_RESULT / "summary.json")
    require(hf_result["decision"] == "pass" and all(hf_result["gates"].values()) and
            (HF_RESULT / "exit_code").read_text().strip() == "0", "HF screen incomplete")
    for arm in ("conv", "linear"):
        done = read(HF_RESULT / arm / "complete.json")
        require(done["device"] == "cuda" and done["protocol"] == digest(FROZEN / "protocol.json") and
                done["cases"] == 24, "HF screen belongs to another protocol")
    require(digest(WORK / "b1/stage7_b1.json") == protocol["b1_manifest"] and
            digest(CODE / "linear_trial_hook.py") == protocol["code"]["linear_trial_hook.py"], "B1 or hook drift")
    for name, sha in protocol["files"].items():
        require(digest(FROZEN / name) == sha, f"Frozen input changed: {name}")
    weights = FROZEN / "adapter/adapter_model.safetensors"
    expected = {canonical(k): v for k, v in read(FROZEN / "fingerprints.json").items()}
    require(len(expected) == 288 and fingerprint(load_file(weights).items()) == expected, "Frozen RL LoRA mismatch")
    write(HERE / "expected_init.json", expected)
    os.environ["STAGE7_EXPECTED_INIT"] = str(HERE / "expected_init.json")
    model = Qwen3VLForConditionalGeneration.from_pretrained(WORK / "b1", local_files_only=True,
                                                          dtype=torch.bfloat16, attn_implementation="sdpa")
    actor = PeftModel.from_pretrained(model, FROZEN / "adapter", is_trainable=True)
    trainable = [(k, v) for k, v in actor.named_parameters() if v.requires_grad]
    require(len(trainable) == 288 and all(".lora_" in k for k, _ in trainable), "Unexpected trainable parameters")
    check_initial(fingerprint(trainable))
    try:
        check_initial(dict(list(expected.items())[1:]))
    except ValueError:
        pass
    else:
        raise RuntimeError("Initial weight guard accepted missing weights")
    del actor, model, trainable
    original = yaml.safe_load((SPEED / "configs/baseline.yaml").read_text())
    dataset = read(WORK / "data/dataset.json")
    for split, key in (("train", "train_files"), ("validation", "val_files")):
        p = Path(original["data"][key])
        ids = [r["sample_id"] for r in pq.read_table(p, columns=["extra_info"]).column(0).to_pylist()]
        require(ids == old["sample_ids"][split] and digest(p) == dataset["files"][p.name], "Smoke data changed")
    (HERE / "configs").mkdir()
    configs = []
    for arm in ARMS:
        out = HERE / arm
        out.mkdir()
        cfg = make_config(arm, original)
        path = HERE / "configs" / f"{arm}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        cmd = command_for(HERE, arm)
        write(out / "command.json", cmd)
        with (out / "resolved.yaml").open("x") as f:
            subprocess.run(cmd + ["--cfg", "job", "--resolve"], cwd=CODE, env=trial_env(HERE, arm), stdout=f, check=True)
        configs.append(yaml.safe_load((out / "resolved.yaml").read_text()))
    check_configs(configs)
    keep = [WORK / "b1" / name for name in read(WORK / "b1/stage7_b1.json")["files"]]
    keep += [WORK / "b1/stage7_b1.json", WORK / "data/dataset.json", WORK / "data/smoke_train.parquet",
             WORK / "data/smoke_validation.parquet", FROZEN / "protocol.json", HF_RESULT / "summary.json",
             HERE / "expected_init.json", HERE / "paired_grpo.py", HERE / "run.sh"]
    keep += [FROZEN / name for name in protocol["files"]]
    keep += [p for p in CODE.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    keep += list((HERE / "configs").glob("*.yaml")) + [HERE / arm / "resolved.yaml" for arm in ARMS]
    write(HERE / "manifest.json", dict(steps=STEPS, versions=old["versions"], sample_ids=old["sample_ids"],
          adapter_sha256=digest(weights), sha256={str(p): digest(p) for p in keep}))
    print("CPU_PREFLIGHT_PASSED", HERE, len(expected), "trainable tensors; both Hydra configs resolved", flush=True)


def validation_records(folder, step):
    return {row["sample_id"]: row for row in lines(folder / "validation" / f"{step}.jsonl")}


def compare():
    from scripts.stage7_speed import write
    summaries = [read(HERE / a / "summary.json") for a in ARMS]
    require(summaries[0]["training_sample_ids"] == summaries[1]["training_sample_ids"], "Unpaired training prompts")
    expected = read(HERE / "expected_init.json")
    for arm in ARMS:
        require(read(HERE / arm / "sync_events/initial_actor.json") == expected, "Incorrect initial actor")
        require(bool(list((HERE / arm).glob("patch_used_*.txt"))) == (arm == "linear"), "Backend marker mismatch")
    vals = {}
    for step in (0, STEPS):
        a, b = [validation_records(HERE / arm, step) for arm in ARMS]
        require(a.keys() == b.keys() and len(a) == 24, "Unpaired validation")
        vals[step] = {sid: dict(conv=a[sid]["answer_reward"], linear=b[sid]["answer_reward"],
                                same_tokens=json.loads(a[sid]["generated_ids_json"]) == json.loads(b[sid]["generated_ids_json"]))
                      for sid in sorted(a)}
    trajectory = []
    for step in range(1, STEPS + 1):
        samples = [sorted((r["sample_id"], r["output"], r["response_tokens"])
                          for r in lines(HERE / arm / "rollouts" / f"{step}.jsonl")) for arm in ARMS]
        trajectory.append(dict(step=step, same_texts_and_lengths=samples[0] == samples[1]))
    result = {}
    metric_keys = ("actor/grad_norm", "actor/kl_loss", "training/rollout_probs_diff_mean",
                   "perf/max_memory_allocated_gb", "perf/max_memory_reserved_gb", "timing_s/step")
    for name, s in zip(ARMS, summaries):
        steps = [{key: row["data"][key] for key in metric_keys} for row in s["metrics"]]
        require(all(math.isfinite(v) for m in steps for v in m.values()), "Missing/nonfinite metrics")
        result[name] = dict(steps=steps, training_tokens=s["training_tokens"], sync=s["sync"],
                  steady_seconds=s["steady_step_seconds"], phases=s["phase_means_excluding_first_step"],
                  validation=s["validation"], wall_seconds=read(HERE / name / "exit.json")["wall_seconds"])
    paired_start = trajectory[0]["same_texts_and_lengths"] and all(r["same_tokens"] for r in vals[0].values())
    report = dict(arms=result, steady_speedup=result["baseline"]["steady_seconds"] / result["linear"]["steady_seconds"],
                  validation_by_id=vals, training_rollouts=trajectory, initial_rollouts_matched=paired_start,
                  note="Review token counts, numerical drift, speed and paired validation before promoting the backend.")
    write(HERE / "comparison.json", report)
    print("PAIRED_GRPO3_COMPLETED", HERE / "comparison.json", flush=True)


if __name__ == "__main__":
    mode, = sys.argv[1:]
    if mode == "prepare":
        prepare()
    elif mode == "run":
        from scripts.stage7_speed import run_trial
        for arm in ARMS:
            run_trial(SimpleNamespace(suite=HERE, variant=arm))
            require(bool(list((HERE / arm).glob("patch_used_*.txt"))) == (arm == "linear"), "Backend marker mismatch")
        compare()
    else:
        raise SystemExit("Expected prepare or run")
