"""Five-step paired M2 benchmark on the isolated clone."""
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

import yaml

HERE = Path(__file__).resolve().parent
SUITE = HERE.parent / "parallel-m2-pageable-v1"
sys.path.insert(0, str(SUITE))
from formal import PAIRED, ZERO, bound_inputs, config
from formal_hook import read, require, rows, sha, write
from parallel import protocol

STEPS = 5
TIMERS = ("step", "gen", "old_log_prob", "ref", "update_actor")


def attempt(size):
    return HERE / f"mb{size}" / "M2" / "attempt"


def trainer(path):
    return [sys.executable, "-m", "verl.trainer.main_ppo", "--config-path", str(path), "--config-name", "job"]


def prepare():
    from omegaconf import OmegaConf
    from verl.utils.config import validate_config
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU preflight requires hidden CUDA")
    bound_inputs()
    p = protocol("M2", False, None)
    p["max_steps"] = STEPS
    frozen = [HERE / "microbatch_bench.py", HERE / "microbatch_bench.sh", SUITE / "manifest.json",
              SUITE / "retry-m2.sh", SUITE / "formal.py", SUITE / "formal_hook.py", PAIRED / "expected_init.json"]
    normalized = []
    for size in (1, 2):
        path = attempt(size)
        path.mkdir(parents=True, exist_ok=True)
        c = config("M2", path, protocol=p)
        arr = c["actor_rollout_ref"]
        require(c["data"]["train_batch_size"] == 3 and c["data"]["shuffle"] is False
                and arr["actor"]["ppo_mini_batch_size"] == 3 and arr["rollout"]["n"] == 4
                and arr["rollout"]["max_num_seqs"] == 4, "Unexpected grouped sampling or minibatch")
        for name, key, dynamic in (("actor","ppo_micro_batch_size_per_gpu","use_dynamic_bsz"),
                                   ("ref","log_prob_micro_batch_size_per_gpu","log_prob_use_dynamic_bsz"),
                                   ("rollout","log_prob_micro_batch_size_per_gpu","log_prob_use_dynamic_bsz")):
            require(arr[name][key] == 1 and not arr[name][dynamic], f"Unexpected baseline for {name}")
            arr[name][key] = size
        c["trainer"].update(val_before_train=False, test_freq=-1, save_freq=-1)
        env = c["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
        require(env["STAGE8_PAGEABLE_BACKUP"] == "1", "Missing M2 allocator fix")
        validate_config(OmegaConf.create(c), use_reference_policy=True, use_critic=False)
        job = path / "job.yaml"
        job.write_text(yaml.safe_dump(c, sort_keys=False))
        write(path / "start.json", dict(step=0, totals=ZERO, checkpoint=None, protocol=p, budget_base_tokens=0))
        resolved = subprocess.check_output(trainer(path) + ["--cfg","job","--resolve"], cwd=path, env=os.environ | env)
        require(yaml.safe_load(resolved) == c, "Hydra changed job configuration")
        frozen.extend([job, path / "start.json"])
        for name, key in (("actor","ppo_micro_batch_size_per_gpu"), ("ref","log_prob_micro_batch_size_per_gpu"),
                          ("rollout","log_prob_micro_batch_size_per_gpu")):
            arr[name][key] = 1
        normalized.append(json.dumps(c, sort_keys=True).replace(str(path), "ATTEMPT"))
    require(normalized[0] == normalized[1], "Additional differences between configurations")
    write(HERE / "ready.json", {str(f): sha(f) for f in frozen})
    print("M2_MICROBATCH_CPU_OK", flush=True)


def gpu_probe():
    import torch
    from formal_hook import install_pageable_backup
    from vllm.device_allocator.cumem import CuMemAllocator
    install_pageable_backup()
    torch.cuda.set_device(0)
    expected = torch.arange(262144, dtype=torch.int32)
    allocator = CuMemAllocator.get_instance()
    with allocator.use_memory_pool(tag="weights"):
        value = expected.cuda()
    torch.cuda.synchronize()
    allocator.sleep(("weights",))
    backups = [d.cpu_backup_tensor for d in allocator.pointer_to_data.values() if d.tag == "weights"]
    require(backups and all(t is not None and not t.is_pinned() for t in backups), "Backup allocation failed")
    allocator.wake_up(["weights"])
    torch.cuda.synchronize()
    require(torch.equal(value.cpu(), expected), "Backup roundtrip mismatch")
    # Release the pool while its native allocator and Python callbacks are still alive.
    del value, backups
    pool, backend = allocator.allocator_and_pools.pop("weights")
    del pool
    torch.cuda.synchronize()
    require(not allocator.pointer_to_data, "Probe still holds a CUDA allocation after releasing its pool")
    del backend


def measurement(path):
    require(read(path / "sync_events/initial_actor.json") == read(PAIRED / "expected_init.json"), "Initial LoRA differs")
    events = [e for f in (path / "sync_events").glob("events_*.jsonl") for e in rows(f)]
    updates = {e["generation"] for e in events if e["event"] == "actor_update"}
    require(updates == set(range(1, STEPS + 1)) and not any(e["event"] == "sync_error" for e in events)
            and any(path.glob("patch_used_*.txt")), "Actor updates or linear patch evidence missing")
    steps = []
    previous = 0
    for row in rows(path / "metrics.jsonl"):
        data = row["data"]
        if "timing_s/step" not in data:
            continue
        n = row["step"]
        require(n == len(steps) + 1, "Missing or repeated training step")
        stats = read(path / "stats" / f"{n}.json")
        times = {k: data[f"timing_s/{k}"] for k in TIMERS}
        require(all(math.isfinite(v) and v > 0 for v in times.values()), "Invalid phase times")
        total = stats["totals"]["tokens"]
        require(total > previous, "Empty generation")
        steps.append(dict(n=n, times=times, tokens=total-previous, ids=stats["sample_ids"]))
        previous = total
    require(len(steps) == STEPS, "Incomplete arm")
    measured = steps[1:]
    samples = [int(x.strip()) for x in (path / "memory_mib.log").read_text().splitlines() if x.strip().isdigit()]
    require(samples, "No GPU memory samples")
    return dict(steps=steps, mean_s={k:statistics.mean(s["times"][k] for s in measured) for k in TIMERS},
                median_step_s=statistics.median(s["times"]["step"] for s in measured), peak_mib=max(samples),
                tokens=sum(s["tokens"] for s in measured),
                response_tokens_per_second=sum(s["tokens"] for s in measured)/sum(s["times"]["step"] for s in measured))


def run_arm(size):
    path = attempt(size)
    env = yaml.safe_load((path / "job.yaml").read_text())["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
    print(f"Starting M2 micro batch {size}, 5 steps", flush=True)
    with (path / "memory_mib.log").open("x") as mem, (path / "console.log").open("x") as log:
        sampler = subprocess.Popen(["nvidia-smi","-i","0","--query-gpu=memory.used","--format=csv,noheader,nounits",
                                    "-lms","500"], stdout=mem)
        try:
            with subprocess.Popen(trainer(path), cwd=path, env=os.environ | env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, errors="replace") as child:
                for line in child.stdout:
                    log.write(line)
                    print(line, end="", flush=True)
                status = child.wait()
        finally:
            sampler.terminate()
            sampler.wait()
    if status:
        output = (path / "console.log").read_text().lower()
        reason = "CUDA OOM" if "cuda out of memory" in output or "cuda error: out of memory" in output else "trainer failed"
        raise RuntimeError(f"micro batch {size}: {reason}, exit {status}. Log: {path}/console.log")
    return measurement(path)


def run():
    bound_inputs()
    require(all(sha(p) == digest for p,digest in read(HERE / "ready.json").items()), "Frozen inputs changed")
    # Single-use output prevents counting metrics left by a previous failure.
    (HERE / "started").touch(exist_ok=False)
    summary = {"status":"running", "arms":{}}
    try:
        subprocess.run([sys.executable, __file__, "probe"], check=True)
        print("M2_GPU_BACKUP_ROUNDTRIP_OK", flush=True)
        for size in (1, 2):
            result = run_arm(size)
            summary["arms"][str(size)] = result
            write(HERE / "summary.json", summary)
            print(f"MB{size} mean seconds {result['mean_s']}, sampled peak {result['peak_mib']} MiB", flush=True)
        a,b = summary["arms"].values()
        require([s["ids"] for s in a["steps"]] == [s["ids"] for s in b["steps"]], "Mismatched prompt sequence")
        speedup = a["mean_s"]["step"] / b["mean_s"]["step"]
        reduction = 1 - 1/speedup
        wins = sum(y["times"]["step"] < x["times"]["step"] for x,y in zip(a["steps"][1:],b["steps"][1:]))
        token_change = b["tokens"]/a["tokens"] - 1
        summary.update(status="complete", speedup=speedup, step_reduction_pct=100*reduction, faster_steps=wins,
                       token_change_pct=100*token_change, clear_speedup=reduction>=0.10 and wins>=3 and abs(token_change)<=0.10)
        print(f"M2_BENCH_COMPLETE  speedup={speedup:.3f}x  step time reduction={reduction:.1%}  "
              f"faster steps={wins}/4  output tokens change={token_change:+.1%}  clear_speedup={summary['clear_speedup']}")
    except Exception as exc:
        summary.update(status="failed", error=str(exc))
        raise
    finally:
        write(HERE / "summary.json", summary)


if __name__ == "__main__":
    {"prepare":prepare, "run":run, "probe":gpu_probe}[sys.argv[1]]()
