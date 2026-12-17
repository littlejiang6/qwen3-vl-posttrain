"""Bounded DAPO engineering pilots. GPU runs are started manually."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from evaluation.record_baseline import sha256_file
from training.pilot_state import atomic_json
from training.stage7 import ROOT, verify_b1

PROFILES = ("D3-pilot", "D4-pilot")


def command(profile, work, resume=None):
    if profile not in PROFILES:
        raise ValueError("Use D3-pilot/D4-pilot; the former GRPO/DS comparison is retired")
    run = work / "runs" / profile
    overrides = {
        "pilot.run_dir": str(run),
        "actor_rollout_ref.model.path": str(work / "b1"),
        "data.train_files": str(work / "data/smoke_train.parquet"),
        "data.val_files": str(work / "data/smoke_validation.parquet"),
        "reward_model.reward_kwargs.method": profile.split("-")[0],
        "trainer.experiment_name": profile,
        "trainer.default_local_dir": str(run / "checkpoints"),
        "trainer.rollout_data_dir": str(run / "rollouts"),
        "trainer.validation_data_dir": str(run / "validation"),
        "trainer.resume_mode": "resume_path" if resume else "disable",
        "trainer.resume_from_path": str(resume) if resume else None,
    }
    return [sys.executable, "-m", "training.verl_pilot_main", "--config-dir", str(ROOT / "configs/verl"),
            "--config-name", "stage7_dapo"] + [f"{k}={json.dumps(v)}" for k, v in overrides.items()]


def binding(work):
    verify_b1(work / "b1")
    dataset = json.loads((work / "data/dataset.json").read_text())
    b1 = sha256_file(work / "b1/stage7_b1.json")
    if dataset["b1_binding_sha256"] != b1:
        raise ValueError("Dataset and B1 binding differ")
    for name, digest in dataset["files"].items():
        if sha256_file(work / "data" / name) != digest:
            raise ValueError(f"Dataset checksum differs: {name}")
    paths = [ROOT / "scripts/audit_stage7_pilot.py", ROOT / "scripts/audit_stage7.py",
             *ROOT.glob("training/*.py"), *ROOT.glob("configs/verl/*.yaml"),
             *ROOT.glob("rewards/*.py"), *ROOT.glob("evaluation/*.py")]
    return dict(b1=b1, dataset=sha256_file(work / "data/dataset.json"),
                code={str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(paths)},
                versions={k: version(k) for k in ("verl", "vllm", "torch", "transformers", "peft")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--work", type=Path, default=Path("/root/autodl-tmp/stage7"))
    parser.add_argument("--prepare-only", action="store_true", help="CPU config/binding checks; no GPU run")
    parser.add_argument("--print-command", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    run = work / "runs" / args.profile
    checkpoint = None
    if args.resume:
        if (run / "finished.json").exists():
            raise ValueError("This bounded pilot already finished; do not extend its frozen budget")
        commit = json.loads((run / "committed.json").read_text())
        checkpoint = Path(commit["checkpoint"])
        if json.loads((run / "budget.json").read_text()) != commit["budget"]:
            raise ValueError("Uncommitted costs after checkpoint; audit recovery before resuming")
        for name in ("data.pt", "pilot_pending.pt", "pilot_state.json", "actor/model_world_size_1_rank_0.pt",
                     "actor/optim_world_size_1_rank_0.pt", "actor/extra_state_world_size_1_rank_0.pt"):
            if not (checkpoint / name).is_file():
                raise FileNotFoundError(checkpoint / name)
    cmd = command(args.profile, work, checkpoint)
    if args.print_command:
        print(shlex.join(cmd))
        return
    if version("verl") != "0.7.0" or version("vllm") != "0.12.0":
        raise RuntimeError("Pilot requires the pinned verl 0.7.0 / vLLM 0.12.0 environment")
    current = binding(work)
    env = dict(os.environ, STAGE7_REPO=str(ROOT), STAGE7_PILOT_RUN=str(run),
               STAGE7_PILOT_STARTED=str(time.monotonic()),
               PYTHONPATH=os.pathsep.join((str(ROOT), os.environ.get("PYTHONPATH", ""))))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if args.prepare_only:
        target = work / "pilot_preflight" / f"{args.profile}_{stamp}"
        target.mkdir(parents=True, exist_ok=False)
        with (target / "resolved.yaml").open("w") as f:
            subprocess.run(cmd + ["--cfg", "job", "--resolve"], env=env, cwd=ROOT, stdout=f, check=True)
        from omegaconf import OmegaConf
        from training.dapo_protocol import validate_protocol
        validate_protocol(OmegaConf.load(target / "resolved.yaml"))
        atomic_json(target / "binding.json", current)
        atomic_json(target / "command.json", cmd)
        print(f"PILOT_PREPARED={target}")
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA; use --prepare-only for CPU preflight")
    if args.resume:
        if json.loads((run / "binding.json").read_text()) != current:
            raise ValueError("Resume model/data/code/environment binding differs")
    else:
        run.mkdir(parents=True, exist_ok=False)
        atomic_json(run / "binding.json", current)
    import fcntl
    with (run / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempt = run / f"attempt_{stamp}"
        attempt.mkdir()
        env["VERL_FILE_LOGGER_PATH"] = str(attempt / "metrics.jsonl")
        atomic_json(attempt / "command.json", cmd)
        with (attempt / "resolved.yaml").open("w") as f:
            subprocess.run(cmd + ["--cfg", "job", "--resolve"], env=env, cwd=ROOT, stdout=f, check=True)
        from omegaconf import OmegaConf
        from training.dapo_protocol import validate_protocol
        validate_protocol(OmegaConf.load(attempt / "resolved.yaml"))
        with (attempt / "console.log").open("w", encoding="utf-8", buffering=1) as log:
            with subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace") as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                code = process.wait()
        atomic_json(attempt / "exit.json", dict(returncode=code))
        if code or not (run / "finished.json").exists():
            raise RuntimeError(f"Pilot incomplete; inspect {attempt}. Do not discard incurred costs.")
        print(f"PILOT_OUTPUT={run}")


if __name__ == "__main__":
    main()
