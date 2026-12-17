"""Full 450k-token budget M2-exp-gate run: cross-rollout expected CF (lam=0.08) + partner gate (alpha=0.35).

Maintains strict single-variable comparability with B3-triple / M1 / M2:
  batch=12 (4 triplets/step), G=4, lr=2e-5 cosine (6 warmup, min_lr_ratio=0.1),
  kl_coef=0.005, T=1.0, norm_adv_by_std_in_grpo=True, 450,000 response token budget.
"""

from collections import Counter, defaultdict
from functools import wraps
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
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(FORMAL))
import formal
import formal_hook
from formal_hook import read, require, rows, sha, verify_checkpoint, write
import m2_exp_reward
from swan_curves import lineage

MAX_STEPS = 135
TARGET_TOKENS = 450000
PROMPTS_PER_STEP = 12
ANSWERS_PER_PROMPT = 4
KL_COEF = 0.005
TEMPERATURE = 1.0
SAVE_FREQ = 25
CF_WEIGHT = m2_exp_reward.CF_WEIGHT       # 0.08
GATE_ALPHA = m2_exp_reward.GATE_ALPHA     # 0.35
VARIANT_NAME = "M2-exp-gate"

REFERENCE = read(ROOT / "reference.json")
PARAMS = dict(
    lr=2e-5,
    lr_warmup_steps=6,
    lr_warmup_steps_ratio=0.0,
    lr_scheduler_type="cosine",
    min_lr_ratio=0.1,
    num_cycles=0.5,
)
PROTOCOL = dict(
    pilot=True,
    variant=VARIANT_NAME,
    cf_weight=CF_WEIGHT,
    gate_alpha=GATE_ALPHA,
    max_steps=MAX_STEPS,
    prompts_per_step=PROMPTS_PER_STEP,
    answers_per_prompt=ANSWERS_PER_PROMPT,
    target_response_tokens=TARGET_TOKENS,
    sampling="sha256_group_order",
    temperature=TEMPERATURE,
    kl_loss_coef=KL_COEF,
    save_freq=SAVE_FREQ,
    actor_optim=PARAMS,
    code_sha256=sha(ROOT / "code.sha256"),
)
BASE_CONFIG = formal.config


def pageable_memory():
    return False


def training_stats_m2exp(records, method, previous, expected_prompts=PROMPTS_PER_STEP):
    replay = m2_exp_reward.replay(
        records, method, ANSWERS_PER_PROMPT, cf_weight=CF_WEIGHT, gate_alpha=GATE_ALPHA
    )
    count = expected_prompts
    require(
        len(records) == ANSWERS_PER_PROMPT * count
        and replay["groups"] == count
        and len({r["sample_id"] for r in records}) == count,
        f"Incorrect prompt or completion count: rows={len(records)}, groups={replay['groups']}, expected={count}",
    )
    groups = defaultdict(list)
    m1_groups = defaultdict(list)
    gate_by_uid = {}
    for row in records:
        uid = row["group_uid"]
        groups[uid].append(row["score"])
        m1_val = (
            row["answer_reward"]
            + 0.05 * row["format_reward"]
            - 0.10 * row["overlong_penalty"]
            + 0.30 * row["evidence_reward"]
        )
        m1_groups[uid].append(m1_val)
        g = float(row["cf_partner_gate"])
        if uid in gate_by_uid:
            require(
                math.isclose(gate_by_uid[uid], g, abs_tol=1e-6),
                f"Non-constant partner gate within prompt uid={uid}",
            )
        else:
            gate_by_uid[uid] = g

    active = sum(max(v) != min(v) for v in groups.values())
    pure_noise = sum(
        (max(m1_groups[u]) - min(m1_groups[u]) <= 1e-9) and (max(groups[u]) - min(groups[u]) > 1e-9)
        for u in groups
    )
    require(pure_noise == 0, f"M2-exp-gate must have zero pure-noise groups, got {pure_noise}")
    damped = sum(g < 1.0 - 1e-6 for g in gate_by_uid.values())

    total = dict(
        active_groups=previous["active_groups"] + active,
        zero_steps=previous["zero_steps"] + int(active == 0),
        tokens=previous["tokens"] + replay["response_tokens"],
    )
    dashboard = {
        "overview/active_groups": active,
        "overview/active_groups_total": total["active_groups"],
        "signal/active_group_fraction": active / count,
        "signal/all_zero_steps_total": total["zero_steps"],
        "budget/train_response_tokens_total": total["tokens"],
        "quality/train_answer_accuracy": replay["accuracy"],
        "budget/train_text_prompt_tokens": replay["text_prompt_tokens"],
        "budget/train_visual_tokens": replay["visual_tokens"],
        "quality/train_format_valid": replay["format_rate"],
        "quality/train_evidence_f1": replay["evidence_f1"],
        **formal_hook.group_metrics(replay, "train"),
        "quality/train_cf_partner_pass_rate": replay["cf_partner_pass_rate"],
        "quality/train_cf_partner_gate": replay["cf_partner_gate"],
        "signal/m2exp_damped_groups": damped,
        "signal/m2exp_pure_noise_groups": pure_noise,
        "signal/variable_cf_groups": sum(
            len({round(r["counterfactual_reward"], 6) for r in records if r["group_uid"] == uid}) > 1
            for uid in groups
        ),
    }
    return dict(totals=total, metrics=dashboard, sample_ids=sorted({r["sample_id"] for r in records}))


def validation_stats_m2exp(records, method, expected):
    require(
        len(set(expected)) == len(expected)
        and Counter(r["sample_id"] for r in records) == Counter(expected),
        "Validation sample coverage differs",
    )
    result = m2_exp_reward.replay(records, method, 1, cf_weight=CF_WEIGHT, gate_alpha=GATE_ALPHA)
    extra = {
        **formal_hook.group_metrics(result, "validation"),
        "quality/validation_cf_partner_pass_rate": result["cf_partner_pass_rate"],
        "quality/validation_cf_partner_gate": result["cf_partner_gate"],
    }
    return {
        **extra,
        "overview/validation_accuracy": result["accuracy"],
        "quality/validation_format_valid": result["format_rate"],
        "quality/validation_evidence_f1": result["evidence_f1"],
        "quality/validation_truncated": result["truncation_rate"],
        "budget/validation_response_tokens": result["response_tokens"],
    }


def install_partner_gate(attempt, alpha=GATE_ALPHA):
    """Wrap verl.trainer.ppo.ray_trainer.compute_advantage to apply prompt-constant cf_partner_gate."""
    import numpy as np
    import torch
    import verl.trainer.ppo.ray_trainer as rt

    if getattr(rt.compute_advantage, "_m2_exp_partner_gate", False):
        return

    orig_compute_advantage = rt.compute_advantage
    gate_log = Path(attempt) / "cf_gate_events.jsonl"
    call_counter = {"n": 0}
    min_gate = 1.0 - alpha

    @wraps(orig_compute_advantage)
    def gated_compute_advantage(data, *args, **kwargs):
        out = orig_compute_advantage(data, *args, **kwargs)
        ntb = out.non_tensor_batch
        require("cf_partner_gate" in ntb and "uid" in ntb, "Missing cf_partner_gate or uid in DataProto")
        gates_np = np.asarray(ntb["cf_partner_gate"], dtype=np.float32)
        uids = list(ntb["uid"])
        require(len(gates_np) == len(uids) == out.batch["advantages"].shape[0], "Partner gate batch size mismatch")
        require(np.all(np.isfinite(gates_np)), "Non-finite cf_partner_gate")
        require(
            float(gates_np.min()) >= min_gate - 1e-5 and float(gates_np.max()) <= 1.0 + 1e-5,
            f"cf_partner_gate out of [{min_gate}, 1.0]: min={gates_np.min()}, max={gates_np.max()}",
        )
        # Assert zero within-prompt gate variance
        by_uid = {}
        for uid, g in zip(uids, gates_np.tolist()):
            if uid in by_uid:
                require(abs(by_uid[uid] - g) <= 1e-5, f"Non-constant gate within prompt uid={uid}")
            else:
                by_uid[uid] = g

        adv_before = out.batch["advantages"]
        mask = out.batch["response_mask"].bool() if "response_mask" in out.batch.keys() else None
        l1_before = (
            float(adv_before[mask].abs().mean().item())
            if (mask is not None and mask.any())
            else float(adv_before.abs().mean().item())
        )
        gate_t = torch.as_tensor(gates_np, dtype=adv_before.dtype, device=adv_before.device).unsqueeze(-1)
        out.batch["advantages"] = adv_before * gate_t
        out.batch["returns"] = out.batch["returns"] * gate_t
        adv_after = out.batch["advantages"]
        l1_after = (
            float(adv_after[mask].abs().mean().item())
            if (mask is not None and mask.any())
            else float(adv_after.abs().mean().item())
        )

        call_counter["n"] += 1
        event = dict(
            call_index=call_counter["n"],
            rows=int(len(gates_np)),
            unique_prompts=int(len(by_uid)),
            gate_mean=float(gates_np.mean()),
            gate_min=float(gates_np.min()),
            gate_max=float(gates_np.max()),
            damped_prompts=int(sum(g < 1.0 - 1e-5 for g in by_uid.values())),
            adv_l1_before=l1_before,
            adv_l1_after=l1_after,
        )
        gate_log.parent.mkdir(parents=True, exist_ok=True)
        with gate_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, allow_nan=False) + "\n")
        return out

    gated_compute_advantage._m2_exp_partner_gate = True
    gated_compute_advantage._alpha = alpha
    rt.compute_advantage = gated_compute_advantage


def setup_worker():
    from importlib.metadata import version
    from vllm.device_allocator import cumem

    attempt = Path(os.environ["STAGE7_SPEED_RUN"])
    start = read(attempt / "start.json")

    def _stats_adapter(records, method, previous):
        data = training_stats_m2exp(records, method, previous, expected_prompts=PROMPTS_PER_STEP)
        ids = {r["sampling_batch"] for r in records}
        require(len(ids) == 1, "A train step must have one dispatch")
        dispatched = read(attempt / "generation_budget" / f"{ids.pop()}.json")
        require(
            dispatched["tokens"] == data["totals"]["tokens"] - previous["tokens"],
            "Generated token ledger differs",
        )
        data["spent_tokens"] = start["budget_base_tokens"] + data["totals"]["tokens"] - start["totals"]["tokens"]
        data["metrics"]["budget/all_measured_train_tokens"] = data["spent_tokens"]
        return data

    formal_hook.training_stats = _stats_adapter
    formal_hook.validation_stats = validation_stats_m2exp
    formal_hook.setup_worker()
    install_partner_gate(attempt, alpha=GATE_ALPHA)

    require(
        version("vllm") == "0.12.0"
        and "is_pin_memory_available" in cumem.CuMemAllocator.sleep.__code__.co_names,
        "Unexpected vLLM sleep allocator",
    )
    cumem.is_pin_memory_available = pageable_memory


def config(method, attempt, checkpoint=None, protocol=None):
    require(method == "M2" and protocol == PROTOCOL, "Unexpected probe configuration")
    cfg = BASE_CONFIG(method, attempt, checkpoint, protocol)
    cfg["data"].update(train_batch_size=PROMPTS_PER_STEP, val_batch_size=3, shuffle=False)
    ar = cfg["actor_rollout_ref"]
    ar["actor"]["ppo_mini_batch_size"] = PROMPTS_PER_STEP
    ar["actor"]["ppo_micro_batch_size_per_gpu"] = 1
    ar["actor"]["kl_loss_coef"] = KL_COEF
    ar["actor"]["optim"].update(PARAMS)
    ar["rollout"]["temperature"] = TEMPERATURE
    ar["rollout"]["agent"].update(
        default_agent_loop="stage8_single_turn",
        agent_loop_manager_class="group_agent.GroupAgentManager",
        agent_loop_config_path=str(FORMAL / "group_agent.yaml"),
    )
    cfg["reward_manager"]["name"] = "M2ExpGroupRewardManager"
    cfg["reward_manager"]["module"]["path"] = str(ROOT / "m2_exp_reward.py")
    cfg["reward_model"]["reward_kwargs"]["cf_weight"] = CF_WEIGHT
    cfg["reward_model"]["reward_kwargs"]["gate_alpha"] = GATE_ALPHA
    cfg["trainer"]["save_freq"] = SAVE_FREQ
    cfg["trainer"]["total_training_steps"] = MAX_STEPS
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
        values.append(2 * max(0.0, ((b.T @ b) * (a @ a.T)).sum().item()) ** 0.5)
    require(len(values) == 144 and all(map(math.isfinite, values)), "Incomplete or nonfinite LoRA")
    if init:
        require(
            all(v.count_nonzero().item() == 0 for k, v in tensors.items() if ".lora_B." in k),
            "Expected B=0 on the frozen initial adapter",
        )
    return mean(values)


def prepare():
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from safetensors.torch import load_file
    from tensordict import TensorDict
    from training.verl_speed_sync import fingerprint
    from verl import DataProto
    import verl.trainer.ppo.ray_trainer as rt
    from verl.utils.torch_functional import get_cosine_schedule_with_warmup

    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_available(), "CPU preparation only")
    formal.bound_inputs()
    TRAIN.mkdir(exist_ok=True)
    val_ids = read(FORMAL / "pilot/validation_ids.json")
    write(TRAIN / "validation_ids.json", val_ids)
    preview = ROOT / "preview/M2"
    preview.mkdir(parents=True, exist_ok=True)
    write(
        preview / "start.json",
        dict(step=0, totals=formal.ZERO, checkpoint=None, protocol=PROTOCOL, budget_base_tokens=0),
    )
    cfg = formal.resolve("M2", preview, protocol=PROTOCOL)
    ar, tr = cfg["actor_rollout_ref"], cfg["trainer"]
    env = cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]

    # 1. Verify worker setup hook, token-budget stopper, and partner-gate compute_advantage hook in clean subprocess
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from train_probe import setup_worker; setup_worker(); setup_worker(); "
            "from vllm.device_allocator import cumem; assert not cumem.is_pin_memory_available(); "
            "import verl.trainer.ppo.ray_trainer as rt; "
            "assert getattr(rt.RayPPOTrainer.fit, '_group_budget', False); "
            "assert getattr(rt.compute_advantage, '_m2_exp_partner_gate', False); "
            "assert rt.RayPPOTrainer.fit.__globals__['compute_advantage'] is rt.compute_advantage",
        ],
        cwd=preview,
        env=os.environ | env | {"CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )

    # 2. Verify every resolved config parameter
    require(
        ar["rollout"]["n"] == ANSWERS_PER_PROMPT
        and ar["rollout"]["temperature"] == TEMPERATURE
        and tr["total_training_steps"] == MAX_STEPS
        and tr["save_freq"] == SAVE_FREQ
        and env.get("STAGE8_PAGEABLE_BACKUP") == "1"
        and cfg["reward_model"]["reward_kwargs"]["method"] == "M2"
        and cfg["reward_model"]["reward_kwargs"]["cf_weight"] == CF_WEIGHT
        and cfg["reward_model"]["reward_kwargs"]["gate_alpha"] == GATE_ALPHA
        and cfg["reward_manager"]["name"] == "M2ExpGroupRewardManager"
        and cfg["algorithm"]["norm_adv_by_std_in_grpo"] is True
        and cfg["data"]["shuffle"] is False
        and cfg["data"]["train_batch_size"] == PROMPTS_PER_STEP
        and ar["actor"]["ppo_mini_batch_size"] == PROMPTS_PER_STEP
        and ar["actor"]["ppo_micro_batch_size_per_gpu"] == 1
        and ar["actor"]["kl_loss_coef"] == KL_COEF
        and all(ar["actor"]["optim"][k] == v for k, v in PARAMS.items()),
        "Resolved M2-exp-gate config differs from protocol",
    )

    # 3. Verify frozen initial LoRA
    init = Path(ar["model"]["lora_adapter_path"]) / "adapter_model.safetensors"
    expected = formal.PAIRED / "expected_init.json"
    require(
        sha(expected) == REFERENCE["frozen_init_sha256"]
        and fingerprint(load_file(str(init), device="cpu").items()) == read(expected)
        and weight_norm(init, init=True) == 0.0,
        "Frozen initial LoRA drifted",
    )

    # 4. Verify 135-step batch-12 triplet alignment matches original M2 preflight 100%
    train_extra = pq.read_table(cfg["data"]["train_files"], columns=["extra_info"]).column(0).to_pylist()
    batch_id_lists = []
    for step_idx in range(MAX_STEPS):
        chunk = train_extra[step_idx * PROMPTS_PER_STEP : (step_idx + 1) * PROMPTS_PER_STEP]
        require(len(chunk) == PROMPTS_PER_STEP, f"Short train batch at step {step_idx + 1}")
        by_group = defaultdict(set)
        for rec in chunk:
            by_group[rec["counterfactual_group"]].add(rec["variant"])
        require(
            len(by_group) == 4 and all(v == {"original", "relevant", "irrelevant"} for v in by_group.values()),
            f"Step {step_idx + 1} does not contain 4 complete triplets",
        )
        batch_id_lists.append(sorted(rec["sample_id"] for rec in chunk))
    batch_hashes = [order_hash([b]) for b in batch_id_lists]
    orig_preflight = read(WORK / "m2-b12-lr2e5-20261123/training-preflight.json")
    require(
        batch_hashes == orig_preflight["batch_id_hashes"],
        "Training batch order differs from original B3-triple / M1 / M2 runs!",
    )

    val_extra = pq.read_table(cfg["data"]["val_files"], columns=["extra_info"]).column(0).to_pylist()
    require(len(val_ids) == 6 and [r["sample_id"] for r in val_extra] == val_ids, "Native validation panel differs")

    # 5. Dry-run M2-exp-gate scorer, _stats_adapter, validation_stats, and compute_advantage partner gate on REAL rollouts
    orig_m2_attempt = sorted((WORK / "m2-b12-lr2e5-20261123/training/M2").glob("attempt_*"))[-1]
    raw_train = rows(orig_m2_attempt / "rollouts/1.jsonl")
    rescored_train = m2_exp_reward.offline_batch(
        raw_train, "M2", ANSWERS_PER_PROMPT, cf_weight=CF_WEIGHT, gate_alpha=GATE_ALPHA
    )
    sample_batch = [{**r, **s} for r, s in zip(raw_train, rescored_train, strict=True)]

    raw_val = rows(orig_m2_attempt / "validation/0.jsonl")
    rescored_val = m2_exp_reward.offline_batch(
        raw_val, "M2", 1, cf_weight=CF_WEIGHT, gate_alpha=GATE_ALPHA
    )
    sample_val = [{**r, **s} for r, s in zip(raw_val, rescored_val, strict=True)]

    dry_base = training_stats_m2exp(sample_batch, "M2", formal.ZERO, expected_prompts=PROMPTS_PER_STEP)
    bid = sample_batch[0]["sampling_batch"]
    write(preview / "generation_budget" / f"{bid}.json", dict(requests=48, tokens=dry_base["totals"]["tokens"]))
    gate_log = preview / "cf_gate_events.jsonl"
    gate_log.unlink(missing_ok=True)
    os.environ["STAGE7_SPEED_RUN"] = str(preview)
    setup_worker()
    dry_full = formal_hook.training_stats(sample_batch, "M2", formal.ZERO)
    require(
        dry_full["spent_tokens"] == dry_base["totals"]["tokens"] > 0
        and dry_full["metrics"]["budget/all_measured_train_tokens"] == dry_full["spent_tokens"]
        and dry_full["metrics"]["signal/m2exp_pure_noise_groups"] == 0,
        "Dry-run spent_tokens or pure-noise check failed",
    )
    dry_val = formal_hook.validation_stats(sample_val, "M2", val_ids)
    require("overview/validation_accuracy" in dry_val and "quality/validation_cf_partner_gate" in dry_val,
            "Dry-run validation_stats failed")

    # Test real verl DataProto through wrapped compute_advantage
    bsz, seq_len = len(sample_batch), 4
    tlr = torch.zeros((bsz, seq_len), dtype=torch.float32)
    mask = torch.ones((bsz, seq_len), dtype=torch.float32)
    for idx, row in enumerate(sample_batch):
        tlr[idx, -1] = float(row["score"])
    uids = np.array([row["group_uid"] for row in sample_batch], dtype=object)
    gates = np.array([row["cf_partner_gate"] for row in sample_batch], dtype=np.float32)
    dp = DataProto(
        batch=TensorDict({"token_level_rewards": tlr, "response_mask": mask}, batch_size=[bsz]),
        non_tensor_batch={"uid": uids, "cf_partner_gate": gates},
    )
    # Reference un-gated GRPO advantage
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
    ref_adv, _ = compute_grpo_outcome_advantage(tlr, mask, uids, norm_adv_by_std_in_grpo=True)
    out_dp = rt.compute_advantage(dp, adv_estimator=rt.AdvantageEstimator.GRPO, norm_adv_by_std_in_grpo=True)
    expected_adv = ref_adv * torch.as_tensor(gates).unsqueeze(-1)
    max_err = float((out_dp.batch["advantages"] - expected_adv).abs().max().item())
    require(max_err < 1e-6, f"Wrapped compute_advantage mismatch: max_err={max_err}")
    gate_events = rows(gate_log)
    require(len(gate_events) == 1 and gate_events[0]["rows"] == 48 and gate_events[0]["unique_prompts"] == 12,
            "Gate audit log dry-run failed")
    gate_log.unlink(missing_ok=True)
    (preview / "generation_budget" / f"{bid}.json").unlink()

    # 6. Verify cosine + 6-step warmup LR schedule over MAX_STEPS
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=PARAMS["lr"])
    scheduler = get_cosine_schedule_with_warmup(
        opt, PARAMS["lr_warmup_steps"], MAX_STEPS,
        min_lr_ratio=PARAMS["min_lr_ratio"], num_cycles=PARAMS["num_cycles"],
    )
    schedule = []
    for _ in range(MAX_STEPS):
        schedule.append(opt.param_groups[0]["lr"])
        opt.step()
        scheduler.step()
    require(
        schedule[0] == 0.0
        and math.isclose(max(schedule), 2e-5)
        and math.isclose(opt.param_groups[0]["lr"], 2e-6, rel_tol=1e-4),
        f"Unexpected LR schedule: start={schedule[:8]}, end={schedule[-3:]}",
    )

    receipt = dict(
        protocol=PROTOCOL,
        batch_id_hashes=batch_hashes,
        preview_sha256=sha(preview / "resolved.yaml"),
        expected_lr_per_update=schedule,
        dryrun_batch12_active_groups=dry_full["metrics"]["overview/active_groups"],
        dryrun_batch12_tokens=dry_full["spent_tokens"],
        dryrun_batch12_gate_mean=dry_full["metrics"]["quality/train_cf_partner_gate"],
        dryrun_batch12_damped_groups=dry_full["metrics"]["signal/m2exp_damped_groups"],
        dryrun_gate_max_err=max_err,
        native_validation_samples=6,
        base_formal_manifest_sha256=sha(FORMAL / "manifest.json"),
    )
    write(ROOT / "training-preflight.json", receipt)
    print(
        f"M2_EXP_GATE_CPU_PASSED: variant={VARIANT_NAME}, cf_weight={CF_WEIGHT}, gate_alpha={GATE_ALPHA}, "
        f"target={TARGET_TOKENS} tok (max {MAX_STEPS} steps) x {PROMPTS_PER_STEP} prompts, "
        f"dryrun active={dry_full['metrics']['overview/active_groups']}/12, "
        f"gate_mean={dry_full['metrics']['quality/train_cf_partner_gate']:.4f}, "
        f"damped={dry_full['metrics']['signal/m2exp_damped_groups']}/12, max_err={max_err:.2e}",
        flush=True,
    )


def summarize(done, preflight):
    require(done["protocol"] == PROTOCOL, "Wrong completed run protocol")
    steps = done["steps"]
    require(
        0 < steps <= MAX_STEPS
        and (steps == MAX_STEPS or done["measured_training_tokens"] >= TARGET_TOKENS),
        f"Unexpected stopping state: steps={steps}, tokens={done['measured_training_tokens']}",
    )
    latest = read(TRAIN / "M2/latest.json")
    cp = Path(latest["path"])
    state = verify_checkpoint(cp)
    require(
        cp.resolve().parents[2] == (TRAIN / "M2").resolve()
        and latest["step"] == state["step"] == steps
        and state["arm"] == "M2"
        and Path(done["final_adapter"]) == cp / "actor/lora_adapter",
        "Wrong final checkpoint",
    )
    curve = []
    gate_events_all = []
    for seg, first, end in lineage(Path(done["last_attempt"]), steps):
        start = read(seg / "start.json")
        init = (
            Path(start["checkpoint"]) / "fingerprints.json"
            if start["checkpoint"]
            else formal.PAIRED / "expected_init.json"
        )
        require(read(seg / "sync_events/initial_actor.json") == read(init), "Runtime actor initialization mismatch")
        seg_gates = rows(seg / "cf_gate_events.jsonl")
        require(len(seg_gates) >= end - max(1, first) + 1, f"Missing cf_gate events in {seg}")
        gate_events_all.extend(seg_gates[: end - max(1, first) + 1])
        logged = {r["step"]: r["data"] for r in rows(seg / "metrics.jsonl") if "actor/kl_loss" in r["data"]}
        for n in range(max(1, first), end + 1):
            stats = read(seg / "stats" / f"{n}.json")
            require(
                order_hash([stats["sample_ids"]]) == preflight["batch_id_hashes"][n - 1],
                f"Training batch order drift at step {n}",
            )
            m = logged[n]
            require(
                math.isclose(m["actor/lr"], preflight["expected_lr_per_update"][n - 1], rel_tol=1e-5, abs_tol=1e-12),
                f"Actual learning rate differs at step {n}",
            )
            curve.append(dict(
                step=n,
                kl=m["actor/kl_loss"],
                lr=m["actor/lr"],
                grad_norm=m["actor/grad_norm"],
                active_groups=stats["metrics"]["overview/active_groups"],
                cf_partner_gate=stats["metrics"]["quality/train_cf_partner_gate"],
                damped_groups=stats["metrics"]["signal/m2exp_damped_groups"],
                entropy=m.get("actor/entropy"),
                spent_tokens=stats.get("spent_tokens"),
            ))
    require(len(curve) == steps and len(gate_events_all) == steps, "Incomplete curve or cf_gate trace")
    norm = weight_norm(Path(done["final_adapter"]) / "adapter_model.safetensors")
    cp_norms = {}
    for cp_dir in sorted(
        (Path(done["last_attempt"]) / "checkpoints").glob("global_step_*"),
        key=lambda p: int(p.name.split("_")[-1]),
    ):
        w = cp_dir / "actor/lora_adapter/adapter_model.safetensors"
        if w.is_file():
            cp_norms[cp_dir.name] = weight_norm(w)
    kl = [r["kl"] for r in curve]
    require(all(math.isfinite(x) for x in kl + [r["grad_norm"] for r in curve]), "Nonfinite training metrics")
    report = dict(
        variant=VARIANT_NAME,
        cf_weight=CF_WEIGHT,
        gate_alpha=GATE_ALPHA,
        steps=steps,
        max_steps=MAX_STEPS,
        target_response_tokens=TARGET_TOKENS,
        prompts_per_step=PROMPTS_PER_STEP,
        kl_loss_coef=KL_COEF,
        mean_delta_w_fro=norm,
        checkpoint_norms=cp_norms,
        modules=144,
        kl_mean_all=mean(kl),
        kl_mean_last_10=mean(kl[-10:]),
        kl_min_last_10=min(kl[-10:]),
        kl_max_last_10=max(kl[-10:]),
        kl_max=max(kl),
        cf_gate_summary=dict(
            applied_steps=len(gate_events_all),
            gate_mean=mean(e["gate_mean"] for e in gate_events_all),
            gate_min=min(e["gate_min"] for e in gate_events_all),
            gate_max=max(e["gate_max"] for e in gate_events_all),
            damped_prompts_total=sum(e["damped_prompts"] for e in gate_events_all),
            adv_l1_ratio_mean=mean(
                (e["adv_l1_after"] / e["adv_l1_before"])
                for e in gate_events_all
                if e["adv_l1_before"] > 1e-9
            ),
        ),
        training_tokens=done["measured_training_tokens"],
        totals=done["totals"],
        curve=curve,
        final_adapter=done["final_adapter"],
        adapter_hashes=state["hashes"],
        validation=done["validation"],
        reference=REFERENCE,
    )
    write(ROOT / "training-result.json", report)
    print(
        f"M2_EXP_GATE_STEP{steps}: tokens={done['measured_training_tokens']}, "
        f"last-10 KL={mean(kl[-10:]):.6f}, max KL={max(kl):.6f}, mean LoRA Fro={norm:.6f}, "
        f"zero_steps={done['totals']['zero_steps']}/{steps}, "
        f"gate_mean={report['cf_gate_summary']['gate_mean']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    os.environ["STAGE8_PAGEABLE_BACKUP"] = "1"
    formal.config = config
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["train"]:
        prepared = read(ROOT / "training-preflight.json")
        require(
            prepared["protocol"] == PROTOCOL
            and prepared["base_formal_manifest_sha256"] == sha(FORMAL / "manifest.json")
            and read(TRAIN / "validation_ids.json") == read(FORMAL / "pilot/validation_ids.json"),
            "Prepared run changed",
        )
        formal.bound_inputs()
        summarize(formal.start_arm("M2", suite=TRAIN, protocol=PROTOCOL), prepared)
    else:
        raise SystemExit("Expected prepare or train")
