"""Prepare isolated GRPO speed trials on CPU; run a single trial only on request."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
VARIANTS = {"baseline": (1, 1), "old_mb2": (2, 1), "ref_mb2": (1, 2)}


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def trial_config(original, code, output, variant, steps):
    """Only micro batches differ between arms; all use identical initial state."""
    if variant not in VARIANTS or steps not in (2, 3):
        raise ValueError("Expected a known variant and 2 or 3 steps")
    cfg = copy.deepcopy(original)
    ar = cfg["actor_rollout_ref"]
    if (cfg["algorithm"]["adv_estimator"] != "grpo" or ar["rollout"]["n"] != 4
            or ar["actor"]["ppo_micro_batch_size_per_gpu"] != 1
            or cfg["trainer"]["n_gpus_per_node"] != 1 or cfg["trainer"]["nnodes"] != 1
            or cfg["reward_model"]["reward_kwargs"]["method"] != "B3"
            or cfg["data"]["train_batch_size"] != 4
            or ar["rollout"]["log_prob_use_dynamic_bsz"]
            or ar["ref"].get("log_prob_use_dynamic_bsz", False)):
        raise ValueError("Expected the completed single-GPU smoke4 GRPO protocol")
    old, ref = VARIANTS[variant]
    ar["rollout"]["log_prob_micro_batch_size_per_gpu"] = old
    ar["ref"]["log_prob_micro_batch_size_per_gpu"] = ref
    cfg["data"]["custom_cls"]["path"] = str(code / "training/verl_dataset.py")
    cfg["reward_manager"]["module"]["path"] = str(code / "training/verl_reward.py")
    ar["rollout"]["agent"]["agent_loop_config_path"] = str(code / "configs/verl/agent.yaml")
    cfg["trainer"].update(experiment_name=f"speed_{variant}", total_training_steps=steps,
        resume_mode="disable", resume_from_path=None, val_only=False, val_before_train=True,
        test_freq=steps, save_freq=-1, default_local_dir=str(output / "checkpoints"),
        rollout_data_dir=str(output / "rollouts"), validation_data_dir=str(output / "validation"))
    runtime = cfg["ray_kwargs"]["ray_init"].setdefault("runtime_env", {})
    runtime["worker_process_setup_hook"] = "training.verl_speed_sync.setup_worker"
    runtime.setdefault("env_vars", {}).update(STAGE7_SPEED_RUN=str(output), STAGE7_REPO=str(code),
        PYTHONPATH=str(code), VERL_FILE_LOGGER_PATH=str(output / "metrics.jsonl"))
    return cfg


def command_for(suite, variant):
    return [sys.executable, "-m", "verl.trainer.main_ppo", "--config-path", str(suite / "configs"),
            "--config-name", variant]


def trial_env(suite, variant):
    return dict(os.environ, STAGE7_REPO=str(suite / "code"), STAGE7_SPEED_RUN=str(suite / variant),
                PYTHONPATH=str(suite / "code"), VERL_FILE_LOGGER_PATH=str(suite / variant / "metrics.jsonl"))


def verify_manifest(suite):
    manifest = read(suite / "manifest.json")
    for name, expected in manifest["sha256"].items():
        if digest(name) != expected:
            raise ValueError(f"Prepared input changed: {name}")
    for package, expected in manifest["versions"].items():
        if version(package) != expected:
            raise ValueError(f"Environment changed: {package}")
    return manifest


def prepare(args):
    import yaml
    from training.stage7 import verify_b1
    work, source, suite = args.work.resolve(), args.source_code.resolve(), args.output.resolve()
    run = work / "runs/smoke4"
    attempts = [p for p in sorted(run.glob("attempt_*")) if (p / "finished.json").is_file()
                and read(p / "finished.json")["steps"] == 100]
    if not attempts:
        raise ValueError("No completed 100-step smoke4 attempt")
    resolved = attempts[-1] / "resolved.yaml"
    original = yaml.safe_load(resolved.read_text())
    binding = read(run / "binding.json")
    for name, expected in binding["code"].items():
        if digest(source / name) != expected:
            raise ValueError(f"Historical bound source changed: {name}")
    if digest(work / "b1/stage7_b1.json") != binding["b1"] or digest(work / "data/dataset.json") != binding["dataset"]:
        raise ValueError("Historical B1/data binding changed")
    verify_b1(work / "b1")
    dataset = read(work / "data/dataset.json")
    for name, expected in dataset["files"].items():
        if digest(work / "data" / name) != expected:
            raise ValueError(f"Dataset changed: {name}")
    # No model loading or Ray initialization occurs during prepare.
    import pyarrow.parquet as pq
    sample_ids = {}
    for split, count in (("train", 120), ("validation", 24)):
        path = work / f"data/smoke_{split}.parquet"
        if original["data"]["train_files" if split == "train" else "val_files"] != str(path):
            raise ValueError("Unexpected smoke dataset path")
        rows = pq.read_table(path, columns=["extra_info"]).column("extra_info").to_pylist()
        ids = [row["sample_id"] for row in rows]
        if len(ids) != count or len(set(ids)) != count:
            raise ValueError(f"Unexpected {split} sample identities")
        sample_ids[split] = ids
    if original["actor_rollout_ref"]["model"]["path"] != str(work / "b1"):
        raise ValueError("Expected fresh B1 initialization")
    suite.mkdir(parents=True, exist_ok=False)
    code = suite / "code"
    for package in ("training", "configs", "scripts", "evaluation", "rewards", "data_engine"):
        if package == "data_engine" and not (source / package).exists():
            continue
        shutil.copytree(source / package, code / package, symlinks=False,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("scripts/stage7_speed.py", "training/verl_speed_sync.py"):
        shutil.copy2(ROOT / name, code / name)
    (suite / "configs").mkdir()
    versions = {name: version(name) for name in ("torch", "verl", "vllm", "peft", "transformers")}
    if versions["verl"] != "0.7.0" or versions["vllm"] != "0.12.0":
        raise ValueError("Expected the pinned stage-seven environment")
    for variant in VARIANTS:
        output = suite / variant
        output.mkdir()
        cfg = trial_config(original, code, output, variant, args.steps)
        (suite / "configs" / f"{variant}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        command = command_for(suite, variant)
        write(output / "command.json", command)
        with (output / "resolved.yaml").open("w", encoding="utf-8") as f:
            subprocess.run(command + ["--cfg", "job", "--resolve"], cwd=code,
                           env=trial_env(suite, variant), stdout=f, check=True)
    paths = [resolved, run / "binding.json", work / "data/dataset.json", work / "b1/stage7_b1.json",
             *[work / "data" / name for name in dataset["files"]],
             *sorted((work / "b1").glob("*.safetensors")),
             *sorted((work / "b1").glob("*.json")),
             *[p for p in code.rglob("*") if p.is_file()],
             *sorted((suite / "configs").glob("*.yaml"))]
    write(suite / "manifest.json", dict(prepared_only=True, steps=args.steps, variants=VARIANTS,
        versions=versions, sample_ids=sample_ids, source_attempt=str(attempts[-1]),
        sha256={str(p): digest(p) for p in paths},
        note="3 independent fresh-B1 arms. No resume or checkpoint saves. GPU execution is manual."))
    with (suite / "environment.txt").open("w") as f:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)
    print(f"SPEED_SUITE_PREPARED={suite}")


def audit_trial(suite, variant):
    from training.verl_speed_sync import audit_events
    manifest = verify_manifest(suite)
    output = suite / variant
    steps = manifest["steps"]
    if read(output / "exit.json")["returncode"] != 0:
        raise ValueError("Trainer did not exit successfully")
    events = [json.loads(line) for p in (output / "sync_events").glob("events_*.jsonl")
              for line in p.read_text().splitlines() if line.strip()]
    sync = audit_events(events, steps)
    from scripts.audit_stage7 import audit_step
    identities, tokens, metrics, reward_checks, validation = [], 0, [], {}, {}
    for step in range(1, steps + 1):
        rows = [json.loads(line) for line in (output / "rollouts" / f"{step}.jsonl").read_text().splitlines() if line.strip()]
        checked = audit_step(rows, "B3", 4)
        if len(rows) != 16 or checked["groups"] != 4:
            raise ValueError("Incomplete training batch")
        identities.append(sorted(json.loads(r["gts"])["sample_id"] for r in rows))
        reward_checks[step] = checked
        tokens += checked["response_tokens"]
    for step in (0, steps):
        rows = [json.loads(line) for line in (output / "validation" / f"{step}.jsonl").read_text().splitlines() if line.strip()]
        ids = [json.loads(row["gts"])["sample_id"] for row in rows]
        if sorted(ids) != sorted(manifest["sample_ids"]["validation"]):
            raise ValueError("Validation sample identities differ")
        validation[step] = audit_step(rows, "B3", 1)
    for line in (output / "metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        if "timing_s/step" in row["data"]:
            metrics.append(row)
    if [r["step"] for r in metrics] != list(range(1, steps + 1)):
        raise ValueError("Incomplete timing metrics")
    for row in metrics:
        for key in ("actor/grad_norm", "actor/kl_loss", "actor/entropy", "training/rollout_probs_diff_mean",
                    "timing_s/step", "timing_s/gen", "timing_s/old_log_prob", "timing_s/ref", "timing_s/update_actor"):
            if key not in row["data"] or not math.isfinite(row["data"][key]):
                raise ValueError(f"Missing/nonfinite metric at step {row['step']}: {key}")
    phase_means = {key: mean(r["data"][key] for r in metrics[1:]) for key in
                   ("timing_s/gen", "timing_s/old_log_prob", "timing_s/ref", "timing_s/update_actor")}
    # In pinned verl 0.7, end-of-step validation is timed outside timing_s/step.
    steady_seconds = mean(r["data"]["timing_s/step"] for r in metrics[1:])
    # Preserve full numeric records: comparisons must include lengths, KL and gradients.
    result = dict(passed=True, sync=sync, training_sample_ids=identities, training_tokens=tokens,
                  metrics=metrics, reward_checks=reward_checks, validation=validation, audit_events=events,
                  phase_means_excluding_first_step=phase_means, steady_step_seconds=steady_seconds,
                  acceptance="integrity_checks_only_performance_and_numerics_need_review",
                  note="Step timings include instrumentation. Validation time is reported separately.")
    if variant != "baseline":
        baseline = read(suite / "baseline/summary.json")
        if identities != baseline["training_sample_ids"]:
            raise ValueError("Candidate sampled different prompts from baseline")
        if read(output / "sync_events/initial_actor.json") != read(suite / "baseline/sync_events/initial_actor.json"):
            raise ValueError("Candidate initialized different LoRA weights from baseline")
        result["baseline_over_candidate_time_ratio"] = baseline["steady_step_seconds"] / steady_seconds
    write(output / "summary.json", result)
    return result


def run_trial(args):
    import fcntl
    suite = args.suite.resolve()
    verify_manifest(suite)
    variant = args.variant
    output = suite / variant
    with (suite / "gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if variant != "baseline" and not (suite / "baseline/summary.json").is_file():
            raise ValueError("Run and audit baseline first")
        # A failed or completed arm must never be silently restarted or overwritten.
        with (output / "started.json").open("x") as f:
            json.dump(dict(utc=datetime.now(timezone.utc).isoformat()), f)
        started = time.monotonic()
        with (output / "console.log").open("x", encoding="utf-8", buffering=1) as log:
            with subprocess.Popen(command_for(suite, variant), cwd=suite / "code", env=trial_env(suite, variant),
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace") as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                status = process.wait()
        write(output / "exit.json", dict(returncode=status, wall_seconds=time.monotonic() - started))
        if status:
            raise RuntimeError(f"Trial failed; inspect {output / 'console.log'}")
        audit_trial(suite, variant)
        print(f"SPEED_TRIAL_COMPLETED={output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--source-code", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, choices=(2, 3), default=3)
    for action in ("run", "audit"):
        p = sub.add_parser(action)
        p.add_argument("--suite", type=Path, required=True)
        p.add_argument("--variant", choices=VARIANTS, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args)
    elif args.action == "run":
        run_trial(args)
    else:
        audit_trial(args.suite.resolve(), args.variant)


if __name__ == "__main__":
    main()
