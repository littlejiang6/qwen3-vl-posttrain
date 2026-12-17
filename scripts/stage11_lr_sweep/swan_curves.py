"""Use the existing SwanLab interpreter to mirror committed scalar measurements."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from formal_hook import MILESTONES, read, require, write

SUITE = Path(__file__).resolve().parent
WORK = SUITE.parent
TRACKED = {"actor/grad_norm","actor/entropy","actor/kl_loss","actor/ppo_kl","critic/rewards/mean",
           "training/rollout_probs_diff_mean","timing_s/step","timing_s/gen","timing_s/old_log_prob",
           "timing_s/ref","timing_s/update_actor","timing_s/testing","perf/max_memory_allocated_gb",
           "response_length/mean"}


def scalar_metrics(data):
    return {k:v for k,v in data.items() if (k in TRACKED or k.startswith(("overview/","budget/","signal/","quality/")))
            and isinstance(v,(int,float)) and math.isfinite(v)}


def lineage(attempt, end):
    """Yield the authoritative step range for each training attempt in order."""
    start = read(attempt/"start.json")
    if start["checkpoint"]:
        require(0 < start["step"] <= end, "Invalid resume step")
        yield from lineage(Path(start["checkpoint"]).parents[1], start["step"])
    first = start["step"]+1 if start["checkpoint"] else 0
    yield attempt, first, end


def history(attempt, end):
    for segment, first, last in lineage(attempt, end):
        yield from segment_history(segment, first, last)


def segment_history(attempt, first, end):
    logged = {}
    points = read(attempt/"start.json").get("protocol", {}).get("val_steps", MILESTONES)
    if (attempt/"metrics.jsonl").exists():
        for line in (attempt/"metrics.jsonl").read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            logged.setdefault(row["step"], {}).update(scalar_metrics(row["data"]))
    for step in range(first, end+1):
        values = logged.get(step, {})
        # Checkpoint commit precedes the native logger by a few instructions.
        if step:
            values.update(read(attempt/"stats"/f"{step}.json")["metrics"])
        if step in points or (attempt/"val_stats"/f"{step}.json").exists():
            values.update(read(attempt/"val_stats"/f"{step}.json"))
        yield step, values


def open_dashboard(attempt, mode):
    import swanlab
    method = attempt.parent.name
    protocol = read(attempt/"start.json").get("protocol",{})
    label = "pilot" if protocol.get("pilot") else "train"
    tag = f"-lr{protocol['lr']:g}" if "lr" in protocol else ""
    run = swanlab.init(project="qwen3vl_stage7", name=f"{method}{tag}-{label}-{attempt.name}", group=method+tag,
                       mode=mode, public=False, log_dir=str(attempt/"swanlog"),
                       settings=swanlab.Settings(interactive=False, terminal={"proxy_type":"none"}, probe={"monitor":False}),
                       config={"algorithm":"GRPO","method":method,"steps":protocol.get("max_steps",500),"train_rows":7200,
                               "validation_rows":6 if protocol.get("pilot") else 600, "target_response_tokens":protocol.get("target_response_tokens"),
                               "training_patch_projection":"linear","prompts_per_step":protocol.get("prompts_per_step",4),"answers_per_prompt":4,
                               "validation_steps":list(protocol.get("val_steps", MILESTONES)), "lr":protocol.get("lr", 1e-6)})
    info = dict(id=run.id, url=str(run.url) if mode == "online" else None, mode=mode)
    write(attempt/"swanlab.json", info)
    print("SWANLAB", info["url"] or str(attempt/"swanlog"), flush=True)
    return swanlab


def track(attempt, replay_only=False):
    import yaml
    mode = os.environ.get("SWANLAB_MODE", "online")
    try:
        sdk = open_dashboard(attempt, mode)
    except Exception as exc:
        if mode != "online" or replay_only:
            raise
        write(attempt/"tracking_error.json", dict(stage="init", type=type(exc).__name__))
        print("SwanLab cloud unavailable. Training metrics will be saved locally.", flush=True)
        sdk = None
    child = None
    state = read(attempt/"start.json")
    try:
        if replay_only:
            for step, values in history(attempt, read(attempt.parent/"finished.json")["steps"]):
                sdk.log(values, step=step)
            return
        if state["checkpoint"] and sdk:
            for step, values in history(Path(state["checkpoint"]).parents[1], state["step"]):
                sdk.log(values, step=step)
        cfg = yaml.safe_load((attempt/"job.yaml").read_text())
        env = cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
        cmd = [str(WORK/"venv/bin/python"), "-m","verl.trainer.main_ppo","--config-path",str(attempt),"--config-name","job"]
        child = subprocess.Popen(cmd, cwd=attempt, env=os.environ | env)
        pos = 0
        path = attempt/"metrics.jsonl"
        tracking_ok = sdk is not None
        while True:
            done = child.poll()
            if path.exists() and tracking_ok:
                with path.open("rb") as f:
                    f.seek(pos)
                    while line := f.readline():
                        if not line.endswith(b"\n"):
                            break
                        row = json.loads(line)
                        vals = scalar_metrics(row["data"])
                        try:
                            if vals:
                                sdk.log(vals, step=row["step"])
                        except Exception as exc:
                            write(attempt/"tracking_error.json", dict(step=row["step"], type=type(exc).__name__))
                            print("SwanLab sync interrupted; local metrics continue.", flush=True)
                            tracking_ok = False
                            break
                        pos = f.tell()
            if done is not None:
                require(done == 0, f"Trainer exit {done}")
                break
            time.sleep(2)
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()
        if sdk:
            sdk.finish()


if __name__ == "__main__":
    track(Path(sys.argv[1]).resolve(), replay_only=sys.argv[2:] == ["sync"])
