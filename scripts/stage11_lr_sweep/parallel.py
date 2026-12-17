"""Single-arm launcher and CPU checks for a private clone of the stage-7 workspace."""
import argparse
from pathlib import Path
import os
import subprocess
import sys

from formal import HERE, SWAN_PY, WORK, ZERO, bound_inputs, prepare, resolve, start_arm
from formal_hook import read, require, sha, write

ARMS = ("B3", "B3-triple", "B4", "M1", "M2")


def protocol(arm, pilot, target):
    return dict(pilot=pilot, max_steps=2 if pilot else 500, prompts_per_step=4 if arm=="B3" else 3,
                target_response_tokens=target, sampling="stage7_seed42" if arm=="B3" else "sha256_group_order",
                answers_per_prompt=4)


def preflight():
    import pyarrow.parquet as pq
    from parallel_check import check_manifest, check_manager, check_dispatch, parquet_golds
    prepare()
    check_dispatch()
    ids, groups = {}, {}
    pilot = HERE/"pilot"
    pilot.mkdir(exist_ok=True)
    for split in ("train","validation"):
        file = WORK/"data"/f"{split}.parquet"
        golds = parquet_golds(pq.read_table(file, columns=["reward_model"]))
        ids[split],groups[split] = check_manifest(golds,split)
        if split == "train":
            check_manager(golds[:3])
        else:
            # The producer stores each full triple in a separate row group.
            table = pq.ParquetFile(file).read_row_groups([0,1])
            small = parquet_golds(table)
            require(len(small)==6, "Expected two validation triples")
            check_manifest(small,split)
            pq.write_table(table, pilot/"validation.parquet")
            write(pilot/"validation_ids.json",[r["sample_id"] for r in small])
    require(not (ids["train"] & ids["validation"] or groups["train"] & groups["validation"]), "Cross-split overlap")
    paths = [HERE/name for name in ("parallel.py","parallel.sh","parallel_check.py","group_reward.py","group_agent.py",
                                    "group_agent.yaml","group_budget.py","pilot/validation.parquet","pilot/validation_ids.json")]
    for arm in ARMS:
        attempt = HERE/"preview_group"/arm
        attempt.mkdir(parents=True,exist_ok=True)
        p = protocol(arm,False,None if arm=="B3" else 450000)
        write(attempt/"start.json",dict(step=0,totals=ZERO,checkpoint=None,protocol=p,budget_base_tokens=0))
        c = resolve(arm,attempt,protocol=p)
        rm, roll = c["reward_model"],c["actor_rollout_ref"]["rollout"]
        require(not rm["use_reward_loop"] and not rm["launch_reward_fn_async"] and not rm["enable"]
                and roll["agent"]["num_workers"] == 1 and c["trainer"]["n_gpus_per_node"] == 1
                and c["data"]["train_batch_size"] == p["prompts_per_step"], "Bad reward/worker configuration")
        check = ("import formal_hook; formal_hook.setup_worker(); "
                 "from verl import DataProto; from group_agent import GroupAgentManager,GroupSingleTurn; "
                 "from group_reward import GroupRewardManager")
        env = c["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
        subprocess.run([sys.executable,"-c",check],cwd=attempt,env=os.environ|env|{"CUDA_VISIBLE_DEVICES":""},check=True)
        paths.append(attempt/"resolved.yaml")
    # Bind the extension after the original release inputs and SDK have passed their checks.
    manifest = read(HERE/"manifest.json")
    manifest.update({str(p):sha(p) for p in paths})
    write(HERE/"manifest.json",manifest)
    try:
        auth = subprocess.run([str(SWAN_PY),"-c","import swanlab; assert swanlab.Api().user() is not None"],timeout=30,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              env=os.environ|{"PYTHONPATH":"","CUDA_VISIBLE_DEVICES":""})
        verified = auth.returncode == 0
    except subprocess.TimeoutExpired:
        verified = False
    write(HERE/"swanlab_auth.json",{"verified":verified})
    print("SWANLAB_ACCOUNT_VERIFIED" if verified else "SwanLab account unavailable; local metrics enabled",flush=True)
    print(f"PARALLEL_CPU_PASSED: 2400/200 triples, actual DataProto reward placement, {len(ARMS)} resolved configs",flush=True)


def certify_pilot(arm, report):
    from swan_curves import lineage
    from formal_hook import rows
    require(report["steps"]==2 and set(map(int,report["validation"]))=={0,2}, "Incomplete two-step pilot")
    output = Path(report["last_attempt"])
    for segment, first, end in lineage(output,2):
        initial = segment/"sync_events/initial_actor.json"
        s = read(segment/"start.json")
        expected = Path(s["checkpoint"])/"fingerprints.json" if s["checkpoint"] else WORK/"paired-grpo3-C7Ig6o/expected_init.json"
        require(read(initial)==read(expected), "Pilot initial actor mismatch")
        events = [r for f in (segment/"sync_events").glob("events_*.jsonl") for r in rows(f)]
        require(not any(r["event"]=="sync_error" for r in events),"Pilot sync failure")
        for n in range(max(1,first),end+1):
            rel = n-s["step"]
            require(any(r["event"]=="actor_update" and r["generation"]==rel for r in events), "Missing actor update")
        if end==2:
            rel = 2-s["step"]
            require(sum(r["event"]=="generation_request" and r["generation"]==rel for r in events)==6,
                    "Missing post-update validation requests")
    print(f"PILOT_PASSED {arm}: 2 real updates, final adapter and six post-update requests",flush=True)


def run(arm, target, phase):
    require(target is None or (target>0 and arm!="B3"), "Token option requires a positive budget on a grouped arm")
    bound_inputs()
    # All local launchers for this suite use the same machine lock.
    if phase == "full":
        report = read(HERE/"pilot"/arm/"finished.json")
    else:
        report = start_arm(arm,suite=HERE/"pilot",protocol=protocol(arm,True,None))
    certify_pilot(arm,report)
    if phase != "pilot":
        p = protocol(arm,False,target)
        result = start_arm(arm,protocol=p)
        print("ARM_COMPLETED",arm,result["steps"],result["measured_training_tokens"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["prepare","run","pilot","full"])
    parser.add_argument("arm",choices=ARMS,nargs="?")
    parser.add_argument("--tokens",type=int)
    args = parser.parse_args()
    if args.action=="prepare":
        preflight()
    elif args.arm:
        run(args.arm,args.tokens,args.action)
    else:
        parser.error("Select a single experiment")
