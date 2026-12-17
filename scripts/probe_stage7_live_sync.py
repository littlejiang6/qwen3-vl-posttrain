"""Manually restore a checkpoint and observe verl sync during validation only.

All new output is isolated. The original checkpoint, binding, validation and
sync report are preserved. --prepare-only writes and validates the probe config
without launching Ray, a model, or GPU inference.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.diagnose_stage7_sync import read_records, sha256, write_json


def probe_config(config, output, checkpoint, root, step=20, profile="smoke2"):
    import copy
    config = copy.deepcopy(config)
    trainer = config["trainer"]
    trainer.update(val_only=True, val_before_train=True, resume_mode="resume_path",
        resume_from_path=str(checkpoint), total_training_steps=step,
        default_local_dir=str(output / "checkpoints"), rollout_data_dir=str(output / "rollouts"),
        validation_data_dir=str(output / "validation"), del_local_ckpt_after_load=False,
        save_freq=-1, experiment_name=f"{profile}_live_sync_probe")
    runtime = config["ray_kwargs"]["ray_init"].setdefault("runtime_env", {})
    runtime["worker_process_setup_hook"] = "scripts.stage7_sync_probe_hook.setup_worker"
    runtime.setdefault("env_vars", {}).update(
        STAGE7_SYNC_PROBE_DIR=str(output), STAGE7_SYNC_PROBE_ADAPTER=str(checkpoint / "actor/lora_adapter"),
        PYTHONPATH=str(root) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--profile", choices=("smoke2", "smoke4", "B3", "B4"), default="smoke2")
    parser.add_argument("--step", type=int, default=20, help="Expected latest checkpoint step")
    parser.add_argument("--code-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--limit", type=int, help="Use the first N validation sample IDs in sorted order")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.step <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("--step and --limit must be positive")
    root = args.code_root.resolve()
    sys.path.insert(0, str(root))
    import fcntl
    import yaml
    from training.stage7 import verify_b1

    work = args.work.resolve()
    run = work / "runs" / args.profile
    # Reuse the run's existing lock without changing the original experiment.
    with (run / "run.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        step = int((run / "checkpoints/latest_checkpointed_iteration.txt").read_text())
        if step != args.step:
            raise ValueError(f"Expected checkpoint step {args.step}, found {step}")
        checkpoint = run / f"checkpoints/global_step_{step}"
        binding = json.loads((run / "binding.json").read_text())
        for name, digest in binding["code"].items():
            if sha256(root / name) != digest:
                raise ValueError(f"Original bound code changed: {name}")
        if sha256(work / "b1/stage7_b1.json") != binding["b1"] or sha256(work / "data/dataset.json") != binding["dataset"]:
            raise ValueError("Original model/data binding changed")
        verify_b1(work / "b1")
        dataset = json.loads((work / "data/dataset.json").read_text())
        for name, digest in dataset["files"].items():
            if sha256(work / "data" / name) != digest:
                raise ValueError(f"Original dataset changed: {name}")
        finished = [p for p in sorted(run.glob("attempt_*")) if (p / "finished.json").is_file()
                    and json.loads((p / "finished.json").read_text())["steps"] == step]
        if not finished:
            raise ValueError(f"Missing successful step {step} attempt")
        original = yaml.safe_load((finished[-1] / "resolved.yaml").read_text())
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = run / "live_sync_probes" / stamp
        output.mkdir(parents=True, exist_ok=False)
        config = probe_config(original, output, checkpoint, root, step, args.profile)
        expected = read_records(run / f"validation/{step}.jsonl")
        subset_paths = []
        if args.limit is not None:
            import pyarrow.parquet as pq
            selected = sorted(expected)[:args.limit]
            expected = {sid: expected[sid] for sid in selected}
            val_files = original["data"]["val_files"]
            if isinstance(val_files, list) and len(val_files) == 1:
                val_files = val_files[0]
            if not isinstance(val_files, str):
                raise ValueError("A single original validation parquet is required")
            table = pq.read_table(val_files)
            ids = [row["sample_id"] for row in table.column("extra_info").to_pylist()]
            if len(set(ids)) != len(ids):
                raise ValueError("Duplicate validation parquet sample IDs")
            indices = {sid: index for index, sid in enumerate(ids)}
            subset = output / "validation_subset.parquet"
            pq.write_table(table.take([indices[sid] for sid in selected]), subset)
            config["data"].update(val_files=str(subset), val_max_samples=-1, validation_shuffle=False)
            subset_paths = [Path(val_files), subset]
        if config["actor_rollout_ref"]["rollout"]["name"] != "vllm" or config["trainer"]["n_gpus_per_node"] != 1:
            raise ValueError("Expected the original single-GPU vLLM configuration")
        config_path = output / "probe.yaml"
        config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
        command = [sys.executable, "-m", "verl.trainer.main_ppo", "--config-path", str(output), "--config-name", "probe"]
        paths = [run / "binding.json", run / "sync_check.json", run / "validation/0.jsonl",
                 run / f"validation/{step}.jsonl", run / "checkpoints/latest_checkpointed_iteration.txt",
                 checkpoint / "data.pt", checkpoint / "actor/model_world_size_1_rank_0.pt",
                 checkpoint / "actor/optim_world_size_1_rank_0.pt", checkpoint / "actor/extra_state_world_size_1_rank_0.pt",
                 checkpoint / "actor/lora_adapter/adapter_model.safetensors",
                 checkpoint / "actor/lora_adapter/adapter_config.json", Path(__file__),
                 root / "scripts/stage7_sync_probe_hook.py", config_path,
                 finished[-1] / "resolved.yaml", *subset_paths]
        fingerprints = {str(path): sha256(path) for path in paths}
        write_json(output / "provenance.json", dict(diagnostic_only=True, command=command,
                   restored_step=step, profile=args.profile, sample_ids=sorted(expected),
                   code_root=str(root), optimizer_updates_allowed=False, sha256=fingerprints))
        env = dict(os.environ, STAGE7_SYNC_PROBE_DIR=str(output),
                   STAGE7_SYNC_PROBE_ADAPTER=str(checkpoint / "actor/lora_adapter"),
                   VERL_FILE_LOGGER_PATH=str(output / "metrics.jsonl"),
                   PYTHONPATH=str(root) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        if args.prepare_only:
            subprocess.run(command + ["--cfg", "job", "--resolve"], env=env, cwd=root,
                           stdout=subprocess.DEVNULL, check=True)
            print(f"PROBE_PREPARED={output}", flush=True)
            return
        with (output / "console.log").open("x", encoding="utf-8", buffering=1) as log:
            with subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, errors="replace") as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                returncode = process.wait()
        events = [json.loads(line) for path in output.glob("events_*.jsonl")
                  for line in path.read_text().splitlines() if line.strip()]
        loads = [e for e in events if e["event"] == "tensor_load"]
        updates = [e for e in events if e["event"] == "update_complete"]
        requests = [e for e in events if e["event"] == "generation_request"]
        errors = [e for e in events if e["event"] in ("probe_error", "forbidden_update")]
        validation_path = output / f"validation/{step}.jsonl"
        validation = read_records(validation_path) if validation_path.is_file() else {}
        unchanged = all(sha256(path) == digest for path, digest in fingerprints.items())
        ordered = (bool(loads) and bool(updates) and bool(requests)
                   and min(e["monotonic_ns"] for e in loads) <= min(e["monotonic_ns"] for e in updates)
                   and min(e["monotonic_ns"] for e in updates) <= min(e["monotonic_ns"] for e in requests))
        completed = (returncode == 0 and bool(loads) and bool(updates)
                     and len(requests) == len(expected) and len({r["request_id"] for r in requests}) == len(expected)
                     and validation.keys() == expected.keys() and not errors and unchanged and ordered)
        summary = dict(diagnostic_only=True, completed=completed, returncode=returncode,
            restored_step=step, tensor_loads=loads, update_events=updates, generation_requests=len(requests),
            validation_samples=len(validation), probe_errors=errors, source_files_unchanged=unchanged,
            load_update_request_order_valid=ordered,
            note="Live checkpoint replay observation only; original sync acceptance/report is unchanged.")
        write_json(output / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        print(f"LIVE_SYNC_PROBE_OUTPUT={output}", flush=True)
        if not completed:
            raise SystemExit("Live sync probe incomplete; inspect its isolated console and event logs")


if __name__ == "__main__":
    main()
