"""Launch one independent stage-seven experiment with the pinned verl trainer."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from evaluation.record_baseline import sha256_file
from training.stage7 import ROOT, read_json, save_json, verify_b1

PROFILES = {"smoke2": (2, 20), "smoke4": (4, 100), "B3": (4, 500), "B4": (4, 500)}


def launch_args(profile, work, steps, resume):
    run = work / "runs" / profile
    prefix = "smoke_" if profile.startswith("smoke") else ""
    method = "B4" if profile == "B4" else "B3"
    overrides = {
        "actor_rollout_ref.model.path": str(work / "b1"),
        "data.train_files": str(work / "data" / f"{prefix}train.parquet"),
        "data.val_files": str(work / "data" / f"{prefix}validation.parquet"),
        "actor_rollout_ref.rollout.n": PROFILES[profile][0],
        "reward_model.reward_kwargs.method": method,
        "trainer.experiment_name": profile,
        "trainer.default_local_dir": str(run / "checkpoints"),
        "trainer.rollout_data_dir": str(run / "rollouts"),
        "trainer.validation_data_dir": str(run / "validation"),
        "trainer.total_training_steps": steps,
        "trainer.resume_mode": "disable",
    }
    if resume is not None:
        overrides.update({"trainer.resume_mode": "resume_path", "trainer.resume_from_path": str(resume)})
    args = [sys.executable, "-m", "verl.trainer.main_ppo", "--config-dir", str(ROOT / "configs/verl"),
            "--config-name", "stage7"]
    return args + [f"{key}={json.dumps(value)}" for key, value in overrides.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--work", type=Path, default=Path("/root/autodl-tmp/stage7"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--print-command", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    steps = args.steps if args.steps is not None else PROFILES[args.profile][1]
    if steps < 1:
        parser.error("--steps must be positive")
    run = work / "runs" / args.profile
    checkpoint = None
    if args.resume:
        latest = int((run / "checkpoints/latest_checkpointed_iteration.txt").read_text().strip())
        if steps <= latest:
            parser.error("--steps must exceed the last completed checkpoint step")
        checkpoint = run / "checkpoints" / f"global_step_{latest}"
        for relative in ("data.pt", "actor/model_world_size_1_rank_0.pt", "actor/optim_world_size_1_rank_0.pt",
                         "actor/extra_state_world_size_1_rank_0.pt"):
            if not (checkpoint / relative).is_file():
                raise FileNotFoundError(checkpoint / relative)
    command = launch_args(args.profile, work, steps, checkpoint)
    if args.print_command:
        print(shlex.join(command))
        return
    import torch
    if not torch.cuda.is_available() or version("verl") != "0.7.0" or version("vllm") != "0.12.0":
        raise RuntimeError("Use the stage-seven Linux CUDA environment (requirements-stage7.txt)")
    verify_b1(work / "b1")
    eos = read_json(work / "b1/generation_config.json")["eos_token_id"]
    if set(eos if isinstance(eos, list) else [eos]) != {151645, 151643}:
        raise ValueError("B1 EOS identities differ from the stage-seven reward configuration")
    dataset = read_json(work / "data/dataset.json")
    binding_sha = sha256_file(work / "b1/stage7_b1.json")
    if dataset["b1_binding_sha256"] != binding_sha:
        raise ValueError("Dataset was prepared with a different B1")
    for name, digest in dataset["files"].items():
        if sha256_file(work / "data" / name) != digest:
            raise ValueError(f"Parquet checksum mismatch: {name}")
    binding = dict(profile=args.profile, b1=binding_sha, dataset=sha256_file(work / "data/dataset.json"),
                   code={str(p.relative_to(ROOT)): sha256_file(p) for p in [
                       *sorted((ROOT / "configs/verl").glob("*.yaml")), *sorted((ROOT / "training").glob("verl_*.py")),
                       Path(__file__).resolve(), *sorted((ROOT / "rewards").glob("*.py")),
                       ROOT / "training/stage7.py", ROOT / "evaluation/parse_output.py",
                       ROOT / "evaluation/evaluate_accuracy.py", ROOT / "evaluation/evaluate_evidence.py"]})
    if args.resume and read_json(run / "binding.json") != binding:
        raise ValueError("Resume binding differs from the original run")
    if not args.resume:
        run.mkdir(parents=True, exist_ok=False)
        save_json(run / "binding.json", binding)
    import fcntl
    lock = (run / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.resume and latest != int((run / "checkpoints/latest_checkpointed_iteration.txt").read_text()):
        raise RuntimeError("Latest checkpoint changed while acquiring the run lock")
    attempt = run / datetime.now(timezone.utc).strftime("attempt_%Y%m%dT%H%M%S%fZ")
    attempt.mkdir()
    env = dict(os.environ, STAGE7_REPO=str(ROOT), VERL_FILE_LOGGER_PATH=str(attempt / "metrics.jsonl"),
               PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
    save_json(attempt / "command.json", command)
    with (attempt / "environment.txt").open("w") as f:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)
    with (attempt / "resolved.yaml").open("w") as f:
        subprocess.run(command + ["--cfg", "job", "--resolve"], stdout=f, env=env, cwd=ROOT, check=True)
    with (attempt / "console.log").open("w", encoding="utf-8", buffering=1) as log:
        with subprocess.Popen(command, env=env, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace") as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            if process.wait():
                raise RuntimeError(f"verl failed; see {log.name}")
    save_json(attempt / "finished.json", dict(steps=steps, resumed_from=str(checkpoint) if checkpoint else None))
    lock.close()


if __name__ == "__main__":
    main()
