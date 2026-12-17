"""Train one 50-step M2 arm with the frozen Stage 7 initialization and sample order."""
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
WORK = Path("/root/autodl-tmp/stage7")
FORMAL = WORK / "parallel-four-v1"
TRAIN = ROOT / "training"
sys.path.insert(0, str(FORMAL))
import formal
from formal_hook import read, require, rows, sha, verify_checkpoint, write
from swan_curves import lineage

STEPS = 50
REFERENCE = read(ROOT / "reference.json")
PARAMS = dict(lr=1e-5, lr_warmup_steps_ratio=0.05, lr_warmup_steps=-1,
              lr_scheduler_type="cosine", min_lr_ratio=0.1, num_cycles=0.5)
PROTOCOL = dict(pilot=True, max_steps=STEPS, prompts_per_step=3, answers_per_prompt=4,
                target_response_tokens=None, sampling="sha256_group_order", temperature=1.0,
                actor_optim=PARAMS, code_sha256=sha(ROOT / "code.sha256"))
BASE_CONFIG = formal.config


def pageable_memory():
    return False


def setup_worker():
    # The retained B3 host has the pre-fix worker. Apply the M2 run's vLLM 0.12 sleep setting.
    from importlib.metadata import version
    from vllm.device_allocator import cumem
    from formal_hook import setup_worker as install_formal
    install_formal()
    require(version("vllm") == "0.12.0" and "is_pin_memory_available" in cumem.CuMemAllocator.sleep.__code__.co_names,
            "Unexpected vLLM sleep allocator")
    cumem.is_pin_memory_available = pageable_memory


def config(method, attempt, checkpoint=None, protocol=None):
    require(method == "M2" and protocol == PROTOCOL, "Unexpected probe configuration")
    cfg = BASE_CONFIG(method, attempt, checkpoint, protocol)
    ar = cfg["actor_rollout_ref"]
    ar["actor"]["optim"].update(PARAMS)
    ar["rollout"]["temperature"] = PROTOCOL["temperature"]
    runtime = cfg["ray_kwargs"]["ray_init"]["runtime_env"]
    runtime["worker_process_setup_hook"] = "train_probe.setup_worker"
    env = runtime["env_vars"]
    env.update(STAGE8_PAGEABLE_BACKUP="1", PYTHONPATH=f"{ROOT}:{env['PYTHONPATH']}")
    return cfg


def order_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def weight_norm(weights, init=None):
    from safetensors.torch import load_file
    cfg = read(weights.parent / "adapter_config.json")
    require((cfg["r"], cfg["lora_alpha"]) == (16, 32) and not cfg.get("use_rslora"), "Unexpected LoRA scale")
    tensors = load_file(str(weights), device="cpu")
    values = []
    for key, a in tensors.items():
        if ".lora_A." not in key:
            continue
        b = tensors[key.replace(".lora_A.", ".lora_B.")].double()
        a = a.double()
        # ||BA||_F^2 = sum((B.T @ B) * (A @ A.T)); both products are only 16 x 16.
        values.append(2 * max(0., ((b.T @ b) * (a @ a.T)).sum().item())**0.5)
    require(len(values) == 144 and all(map(math.isfinite, values)), "Incomplete or nonfinite LoRA")
    if init:
        require(all(v.count_nonzero().item() == 0 for k,v in tensors.items() if ".lora_B." in k),
                "Expected B=0 on the frozen initial adapter")
    return mean(values)


def prepare():
    import pyarrow.parquet as pq
    import torch
    from safetensors.torch import load_file
    from training.verl_speed_sync import fingerprint
    from verl.utils.torch_functional import get_cosine_schedule_with_warmup
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_available(), "CPU preparation only")
    formal.bound_inputs()
    TRAIN.mkdir(exist_ok=True)
    val_ids = read(FORMAL / "pilot/validation_ids.json")
    write(TRAIN / "validation_ids.json", val_ids)
    preview = ROOT / "preview/M2"
    preview.mkdir(parents=True, exist_ok=True)
    write(preview/"start.json", dict(step=0, totals=formal.ZERO, checkpoint=None, protocol=PROTOCOL, budget_base_tokens=0))
    cfg = formal.resolve("M2", preview, protocol=PROTOCOL)
    ar, tr = cfg["actor_rollout_ref"], cfg["trainer"]
    env = cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
    subprocess.run([sys.executable,"-c","from train_probe import setup_worker; setup_worker(); "
                    "from vllm.device_allocator import cumem; assert not cumem.is_pin_memory_available()"],
                   cwd=preview, env=os.environ|env|{"CUDA_VISIBLE_DEVICES":""}, check=True)
    require(ar["rollout"]["n"] == 4 and ar["rollout"]["temperature"] == 1 and tr["total_training_steps"] == STEPS
            and env.get("STAGE8_PAGEABLE_BACKUP") == "1" and cfg["reward_model"]["reward_kwargs"]["method"] == "M2"
            and cfg["data"]["shuffle"] is False and cfg["data"]["train_batch_size"] == 3 and ar["actor"]["kl_loss_coef"] == 0.001
            and all(ar["actor"]["optim"][k] == v for k,v in PARAMS.items()), "Resolved M2 differs from protocol")
    init = Path(ar["model"]["lora_adapter_path"]) / "adapter_model.safetensors"
    expected = formal.PAIRED / "expected_init.json"
    require(sha(expected) == REFERENCE["frozen_init_sha256"] and
            fingerprint(load_file(str(init), device="cpu").items()) == read(expected) and weight_norm(init, init=True)==0,
            "Initial actor mismatch")
    def ids(path):
        return [r["sample_id"] for r in pq.read_table(path, columns=["extra_info"]).column(0).to_pylist()]
    train_ids = ids(cfg["data"]["train_files"])
    require(len(train_ids) == 7200 and order_hash([sorted(train_ids[i:i+3]) for i in range(0,150,3)])
            == REFERENCE["prompts_sha256"], "First 50 training triples differ from original M2")
    require(len(val_ids)==6 and ids(cfg["data"]["val_files"]) == val_ids, "Native validation panel differs")
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=PARAMS["lr"])
    scheduler = get_cosine_schedule_with_warmup(opt, int(STEPS*PARAMS["lr_warmup_steps_ratio"]), STEPS,
                                                min_lr_ratio=PARAMS["min_lr_ratio"], num_cycles=0.5)
    schedule = []
    for _ in range(STEPS):
        schedule.append(opt.param_groups[0]["lr"])
        opt.step()
        scheduler.step()
    require(schedule[0]==0 and math.isclose(max(schedule), 1e-5) and math.isclose(opt.param_groups[0]["lr"],1e-6),
            "Incorrect learning-rate schedule")
    receipt = dict(protocol=PROTOCOL, train_order_sha256=REFERENCE["prompts_sha256"], preview_sha256=sha(preview/"resolved.yaml"),
                   expected_lr_per_update=schedule, native_validation_samples=6, base_formal_manifest_sha256=sha(FORMAL/"manifest.json"))
    write(ROOT/"training-preflight.json", receipt)
    print("M2_TRAIN_CPU_PASSED: 50 matched triples, frozen initial actor, M2 reward, 2 warmup steps, cosine schedule",flush=True)


def summarize(done, preflight):
    require(done["protocol"] == PROTOCOL and done["steps"] == STEPS, "Wrong completed run")
    latest = read(TRAIN/"M2/latest.json")
    cp = Path(latest["path"])
    state = verify_checkpoint(cp)
    require(cp.resolve().parents[2] == (TRAIN/"M2").resolve() and latest["step"] == state["step"] == STEPS and
            state["arm"] == "M2" and Path(done["final_adapter"]) == cp/"actor/lora_adapter", "Wrong final checkpoint")
    curve, ids = [], []
    for seg, first, end in lineage(Path(done["last_attempt"]), STEPS):
        start = read(seg/"start.json")
        init = Path(start["checkpoint"])/"fingerprints.json" if start["checkpoint"] else formal.PAIRED/"expected_init.json"
        require(read(seg/"sync_events/initial_actor.json")==read(init), "Runtime actor initialization mismatch")
        logged = {r["step"]:r["data"] for r in rows(seg/"metrics.jsonl") if "actor/kl_loss" in r["data"]}
        for n in range(max(1,first),end+1):
            stats = read(seg/"stats"/f"{n}.json")
            ids.append(stats["sample_ids"])
            m = logged[n]
            require(math.isclose(m["actor/lr"], preflight["expected_lr_per_update"][n-1], rel_tol=1e-5, abs_tol=1e-12),
                    f"Actual learning rate differs at step {n}")
            curve.append(dict(step=n, kl=m["actor/kl_loss"], lr=m["actor/lr"], grad_norm=m["actor/grad_norm"],
                              active_groups=stats["metrics"]["overview/active_groups"]))
    require(len(curve)==50 and order_hash(ids)==REFERENCE["prompts_sha256"], "Training order or coverage drift")
    norm = weight_norm(Path(done["final_adapter"])/"adapter_model.safetensors")
    kl = [r["kl"] for r in curve]
    require(all(math.isfinite(x) for x in kl+[r["grad_norm"] for r in curve]), "Nonfinite training metrics")
    report = dict(steps=STEPS, mean_delta_w_fro=norm, modules=144, kl_mean_1_50=mean(kl),
                  kl_mean_41_50=mean(kl[-10:]), kl_min_41_50=min(kl[-10:]), kl_max_41_50=max(kl[-10:]),
                  kl_max=max(kl), training_tokens=done["measured_training_tokens"], totals=done["totals"],
                  curve=curve, final_adapter=done["final_adapter"], adapter_hashes=state["hashes"],
                  validation=done["validation"], reference=REFERENCE)
    write(ROOT/"training-result.json", report)
    print(f"STEP50: last-10 KL={mean(kl[-10:]):.6f}, mean LoRA Frobenius norm={norm:.6f}",flush=True)


if __name__ == "__main__":
    os.environ["STAGE8_PAGEABLE_BACKUP"] = "1"
    formal.config = config
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["train"]:
        prepared = read(ROOT/"training-preflight.json")
        require(prepared["protocol"] == PROTOCOL and prepared["base_formal_manifest_sha256"] == sha(FORMAL/"manifest.json")
                and read(TRAIN/"validation_ids.json")==read(FORMAL/"pilot/validation_ids.json"), "Prepared run changed")
        formal.bound_inputs()
        summarize(formal.start_arm("M2", suite=TRAIN, protocol=PROTOCOL), prepared)
    else:
        raise SystemExit("Expected prepare or train")
