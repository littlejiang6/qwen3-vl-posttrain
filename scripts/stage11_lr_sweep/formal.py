"""Prepare both formal 500-step profiles and launch them from a manual GPU command."""
from datetime import datetime, timezone
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

import yaml

from formal_hook import (MILESTONES, SHARDS, ZERO, commit_checkpoint, read, require, rows, sha,
                         training_stats, validation_batches, validation_stats, verify_checkpoint, write)
from swan_curves import history, lineage

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
PAIRED = WORK/"paired-grpo3-C7Ig6o"
CODE = PAIRED/"code"
sys.path.insert(0, str(CODE))
SWAN_PY = Path("/root/miniconda3/bin/python")
ARMS = ("B3", "B4")


def ident():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def config(method, attempt, checkpoint=None, protocol=None):
    require(method in (("B3","B3-triple","B4","M1","M2") if protocol else ARMS), "Unknown method")
    c = yaml.safe_load((PAIRED/"linear/resolved.yaml").read_text())
    c["data"].update(train_files=str(WORK/"data/train.parquet"), val_files=str(WORK/"data/validation.parquet"))
    c["reward_model"]["reward_kwargs"]["method"] = "B3" if method == "B3-triple" else method
    c["trainer"].update(total_training_steps=500, experiment_name=method, project_name="qwen3vl_stage7",
                        val_before_train=checkpoint is None, test_freq=50, save_freq=25, max_actor_ckpt_to_keep=None,
                        resume_mode="resume_path" if checkpoint else "disable", resume_from_path=str(checkpoint) if checkpoint else None,
                        default_local_dir=str(attempt/"checkpoints"), rollout_data_dir=str(attempt/"rollouts"),
                        validation_data_dir=str(attempt/"validation"), logger=["console","file"])
    runtime = c["ray_kwargs"]["ray_init"]["runtime_env"]
    runtime["worker_process_setup_hook"] = "formal_hook.setup_worker"
    runtime["env_vars"].update(STAGE7_SPEED_RUN=str(attempt), VERL_FILE_LOGGER_PATH=str(attempt/"metrics.jsonl"),
                               PYTHONPATH=f"{HERE}:{CODE}", STAGE7_EXPECTED_INIT=str(
                                   checkpoint/"fingerprints.json" if checkpoint else PAIRED/"expected_init.json"))
    if protocol:
        if method == "B3-triple" or (method == "M2" and os.environ.get("STAGE8_PAGEABLE_BACKUP") == "1"):
            runtime["env_vars"]["STAGE8_PAGEABLE_BACKUP"] = "1"
        c["trainer"]["total_training_steps"] = protocol["max_steps"]
        if "lr" in protocol:
            c["actor_rollout_ref"]["actor"]["optim"]["lr"] = protocol["lr"]
        if "val_steps" in protocol:
            c["trainer"]["val_before_train"] = checkpoint is None and 0 in protocol["val_steps"]
        if protocol.get("pilot"):
            c["data"]["val_files"] = str(HERE/"pilot/validation.parquet")
        if protocol["prompts_per_step"] == 3:
            c["data"].update(train_batch_size=3, val_batch_size=3, shuffle=False)
            c["actor_rollout_ref"]["actor"]["ppo_mini_batch_size"] = 3
            c["actor_rollout_ref"]["rollout"]["agent"].update(default_agent_loop="stage8_single_turn",
                agent_loop_manager_class="group_agent.GroupAgentManager", agent_loop_config_path=str(HERE/"group_agent.yaml"))
            c["reward_manager"]["name"] = "GroupRewardManager"
            c["reward_manager"]["module"]["path"] = str(HERE/"group_reward.py")
    return c


def resolve(method, attempt, checkpoint=None, protocol=None):
    c = config(method, attempt, checkpoint, protocol)
    (attempt/"job.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    cmd = [sys.executable,"-m","verl.trainer.main_ppo","--config-path",str(attempt),"--config-name","job","--cfg","job","--resolve"]
    env = c["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
    with (attempt/"resolved.yaml").open("w") as output:
        subprocess.run(cmd, cwd=attempt, env=os.environ | env | {"CUDA_VISIBLE_DEVICES":""}, stdout=output, check=True)
    require(yaml.safe_load((attempt/"resolved.yaml").read_text()) == c, "Config differs after Hydra resolution")
    return c


def bound_inputs():
    from scripts.stage7_speed import verify_manifest
    verify_manifest(PAIRED)
    verify_manifest_inputs = read(HERE/"manifest.json")
    for f, expected in verify_manifest_inputs.items():
        require(sha(f) == expected, f"Formal input changed: {f}")


def check_recovery(tmp, source, frozen_config, live):
    """Exercise publication, rotation, adapter export and metric replay with small CPU shard fixtures."""
    root = tmp/"B3"
    previous = None
    for step in (25, 50):
        start = step - 25
        attempt = root/f"attempt_{start}"
        cp = attempt/"checkpoints"/f"global_step_{step}"
        adapter = cp/"actor/lora_adapter"
        adapter.mkdir(parents=True)
        (adapter/"adapter_model.safetensors").symlink_to(source/"adapter_model.safetensors")
        meta = read(source/"adapter_config.json")
        meta["target_modules"] = list(frozen_config["target_modules"])
        write(adapter/"adapter_config.json", meta)
        for shard in SHARDS:
            (cp/shard).write_bytes(f"{step} {shard}".encode())
        baseline = verify_checkpoint(previous)["totals"] if previous else ZERO
        write(attempt/"start.json", dict(step=start, totals=baseline, checkpoint=str(previous) if previous else None))
        if previous:
            resume = config("B3", attempt, previous)
            require(resume["trainer"]["resume_from_path"] == str(previous) and not resume["trainer"]["val_before_train"],
                    "Resume config mismatch")
        else:
            write(attempt/"val_stats/0.json", {"overview/validation_accuracy":0.5})
        for n in range(start+1, step+1):
            write(attempt/"stats"/f"{n}.json", dict(totals=dict(active_groups=n, zero_steps=0, tokens=n*16),
                                                    metrics={"overview/active_groups_total":n}))
        write(attempt/"sync_events/actor.json", dict(generation=step-start, tensors=live))
        commit_checkpoint(attempt, "B3", step, start, frozen_config)
        require(verify_checkpoint(cp)["step"] == step and read(root/"latest.json")["path"] == str(cp),
                "Committed checkpoint mismatch")
        if previous:
            require(all(not (previous/s).exists() for s in SHARDS) and (previous/"actor/lora_adapter/adapter_model.safetensors").is_file(),
                    "Checkpoint rotation failed")
        else:
            # Simulate an old attempt getting further than its last certified checkpoint.
            write(attempt/"stats/26.json", dict(metrics={"overview/active_groups_total":999}))
        previous = cp
    points = list(history(attempt, 50))
    require([n for n, _ in points] == list(range(51)) and all(d["overview/active_groups_total"] == n for n,d in points[1:]),
            "Resume replay duplicated, skipped or included abandoned steps")
    (cp/SHARDS[0]).write_bytes(b"damaged")
    try:
        verify_checkpoint(cp)
    except ValueError:
        return
    raise ValueError("Corrupted checkpoint was accepted")


def prepare():
    import pyarrow.parquet as pq
    import torch
    from scripts.stage7_speed import verify_manifest
    from training.verl_speed_sync import fingerprint
    from safetensors.torch import load_file
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_available(), "CPU preflight only")
    verify_manifest(PAIRED)
    exp = read(PAIRED/"expected_init.json")
    template = yaml.safe_load((PAIRED/"linear/resolved.yaml").read_text())
    adapter = Path(template["actor_rollout_ref"]["model"]["lora_adapter_path"])
    require(len(exp) == 288 and fingerprint(load_file(adapter/"adapter_model.safetensors").items()) == exp, "Initial LoRA drift")
    audit = read(WORK/"data/dataset.json")
    require(audit["b1_binding_sha256"] == sha(WORK/"b1/stage7_b1.json"), "B1/data mismatch")
    ids = {}
    for split, size in (("train",7200),("validation",600)):
        p = WORK/"data"/f"{split}.parquet"
        require(sha(p) == audit["files"][p.name], "Parquet digest mismatch")
        rec = pq.read_table(p,columns=["extra_info"]).column(0).to_pylist()
        require(all(r["split"] == split for r in rec), "Split mismatch")
        ids[split] = [r["sample_id"] for r in rec]
        require(len(ids[split]) == len(set(ids[split])) == size, split)
    require(set(ids["validation"]).isdisjoint(ids["train"]), "Validation overlap")
    write(HERE/"validation_ids.json", ids["validation"])
    paths = [HERE/x for x in ("formal.py","formal_hook.py","swan_curves.py","run.sh","validation_ids.json")]
    paths += [WORK/"data"/x for x in ("train.parquet","validation.parquet","dataset.json")]
    paths += [PAIRED/"manifest.json",PAIRED/"linear/resolved.yaml",PAIRED/"expected_init.json"]
    for method in ARMS:
        sample = HERE/"preview"/method
        sample.mkdir(parents=True, exist_ok=True)
        write(sample/"start.json", dict(step=0, totals=ZERO, checkpoint=None))
        c = resolve(method, sample)
        ar, tr = c["actor_rollout_ref"],c["trainer"]
        require(c["algorithm"]["adv_estimator"]=="grpo" and ar["rollout"]["n"]==4 and c["data"]["train_batch_size"]==4
                and tr["total_training_steps"]==500 and c["reward_model"]["reward_kwargs"]["method"]==method
                and tr["save_freq"]==25 and not tr["del_local_ckpt_after_load"] and ar["actor"]["checkpoint"]["async_save"] is False,
                "Unexpected protocol")
        env = c["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
        subprocess.run([sys.executable,"-c","import formal_hook; formal_hook.setup_worker(); formal_hook.setup_worker()"],
                       env=os.environ|env|{"CUDA_VISIBLE_DEVICES":""}, cwd=sample, check=True)
        paths.append(sample/"resolved.yaml")
    # Replay real smoke data through both rewards, including a zero-signal step.
    for method in ARMS:
        totals=ZERO
        for n in range(1,101):
            records=rows(WORK/"runs/smoke4/rollouts"/f"{n}.jsonl")
            if method=="B4":
                for r in records:
                    r["score"]=r["answer_reward"]+.05*r["format_reward"]-.10*r["overlong_penalty"]
            totals=training_stats(records,method,totals)["totals"]
        require(totals == dict(active_groups=92,zero_steps=36,tokens=121252), "Smoke metrics regression")
    smoke = rows(WORK/"runs/smoke4/validation/0.jsonl")
    require(abs(validation_stats(smoke,"B3",[r["sample_id"] for r in smoke])["overview/validation_accuracy"]-17/24)<1e-12,
            "Validation reduction mismatch")
    with TemporaryDirectory(dir=HERE) as td:
        tmp=Path(td)
        cp=WORK/"runs/smoke4/checkpoints/global_step_100"
        source=cp/"actor/lora_adapter"
        check_recovery(tmp, source, read(adapter/"adapter_config.json"), fingerprint(load_file(source/"adapter_model.safetensors").items()))
        batches = [{"extra_info":ids["validation"][i:i+4]} for i in range(0,600,4)]
        require(list(validation_batches(batches, "CPU", 0, 600)) == batches, "Validation progress changed the input")
        # Test cloud-independent SDK writing with the interpreter actually used by the monitor.
        subprocess.run([str(SWAN_PY),"-c",
                        "from pathlib import Path; from swan_curves import open_dashboard,history; "
                        "a=Path('B3/attempt_25').resolve(); s=open_dashboard(a,'offline'); "
                        "[s.log(values,step=n) for n,values in history(a,50)]; s.finish()"],
                       cwd=tmp,env=os.environ|{"CUDA_VISIBLE_DEVICES":"","PYTHONPATH":str(HERE)},check=True)
    write(HERE/"manifest.json",{str(p):sha(p) for p in paths})
    print("CPU_PREFLIGHT_PASSED: B3/B4 configs, 7200/600, 288 initial tensors, historical 100-step metrics, checkpoint rotation and recovery, offline SwanLab replay",flush=True)


def verify_run(method, attempt):
    root = attempt.parent
    cp = Path(read(root/"latest.json")["path"])
    state = verify_checkpoint(cp)
    protocol = read(attempt/"start.json").get("protocol", {})
    step, limit = state["step"], protocol.get("max_steps", 500)
    target = protocol.get("target_response_tokens")
    spent = state.get("spent_tokens",state["totals"]["tokens"])
    require(state["arm"] == method and (step == limit or (target and spent >= target)),
            "Final checkpoint mismatch")
    milestones = sorted({s for s in protocol.get("val_steps", MILESTONES) if s <= step} | {step})
    records = list(history(attempt,step))
    require([n for n,_ in records] == list(range(step+1)), "Incomplete logged steps")
    require([n for n,r in records if "overview/validation_accuracy" in r] == milestones, "Incomplete validation milestones")
    final = records[-1][1]
    require(state["totals"]["active_groups"] == final["overview/active_groups_total"], "Cumulative groups mismatch")
    require(len(list(attempt.glob("patch_used_*.txt"))) > 0, "Missing linear patch evidence")
    prompts = step * protocol.get("prompts_per_step",4)
    report = dict(arm=method, steps=step, prompt_groups=prompts, completions=prompts*4, totals=state["totals"], protocol=protocol,
                  measured_training_tokens=spent, target_reached=spent >= target if target else None,
                  validation={n:{k:v for k,v in r.items() if "validation_" in k} for n,r in records if n in milestones},
                  final_adapter=str(cp/"actor/lora_adapter"),last_attempt=str(attempt))
    write(root/"finished.json",report)
    return report


def start_arm(method, *, suite=HERE, protocol=None):
    root=suite/method
    root.mkdir(exist_ok=True)
    if (root/"finished.json").exists():
        done = read(root/"finished.json")
        require(done.get("protocol", {}) == (protocol or {}), "Completed run has a different protocol")
        return done
    latest=read(root/"latest.json") if (root/"latest.json").exists() else None
    cp=Path(latest["path"]) if latest else None
    if cp:
        require(cp.resolve().parents[2]==root.resolve(), "Resume checkpoint outside run")
        record=verify_checkpoint(cp)
        require(record["arm"]==method and record["step"]==latest["step"], "Wrong checkpoint")
        require(read(cp.parents[1]/"start.json").get("protocol",{}) == (protocol or {}), "Resume protocol mismatch")
        limit = (protocol or {}).get("max_steps",500)
        target = (protocol or {}).get("target_response_tokens")
        if record["step"] == limit or (target and record["spent_tokens"] >= target):
            return verify_run(method,cp.parents[1])
    start=dict(step=latest["step"] if cp else 0,totals=record["totals"] if cp else ZERO,checkpoint=str(cp) if cp else None)
    attempt=root/("attempt_"+ident())
    attempt.mkdir()
    if protocol:
        start["protocol"] = protocol
        dispatched = [read(p)["tokens"] for p in root.glob("attempt_*/generation_budget/*.json")]
        target = protocol.get("target_response_tokens")
        require(not target or None not in dispatched, "Interrupted dispatch has unknown cost; cannot certify an equal-token continuation")
        start["budget_base_tokens"] = sum(n for n in dispatched if n is not None)
        require(not target or start["budget_base_tokens"] < target, "Token budget exhausted in an uncommitted attempt")
    write(attempt/"start.json", start)
    resolve(method,attempt,cp,protocol)
    print(f"START {method} from step {start['step']}  {attempt}",flush=True)
    subprocess.run([str(SWAN_PY),str(HERE/"swan_curves.py"),str(attempt)],cwd=attempt,
                   env=os.environ|{"PYTHONPATH":""},check=True)
    return verify_run(method,attempt)


def run():
    bound_inputs()
    result={a:start_arm(a) for a in ARMS}
    prompts = {}
    for arm, report in result.items():
        prompts[arm] = [read(segment/"stats"/f"{n}.json")["sample_ids"]
                        for segment, first, end in lineage(Path(report["last_attempt"]), 500)
                        for n in range(max(1, first), end+1)]
    mismatches = [n for n,(b3,b4) in enumerate(zip(prompts["B3"], prompts["B4"], strict=True), 1) if b3 != b4]
    # Normalise JSON keys, also when an arm was completed on a prior invocation.
    val = {a:{int(n):d["overview/validation_accuracy"] for n,d in result[a]["validation"].items()} for a in ARMS}
    result["paired"] = dict(matched_training_prompt_steps=500-len(mismatches), different_prompt_steps=mismatches,
                            validation_accuracy_B4_minus_B3={n:val["B4"][n]-val["B3"][n] for n in MILESTONES})
    write(HERE/"comparison.json",result)
    print("FORMAL_B3_B4_COMPLETED",HERE/"comparison.json",flush=True)


if __name__=="__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["run"]:
        run()
    elif len(sys.argv)==3 and sys.argv[1]=="sync" and sys.argv[2] in ARMS:
        attempt=read(HERE/sys.argv[2]/"finished.json")["last_attempt"]
        subprocess.run([str(SWAN_PY),str(HERE/"swan_curves.py"),attempt,"sync"],check=True,env=os.environ|{"PYTHONPATH":""})
    else:
        raise SystemExit("Expected prepare, run or sync B3/B4")
