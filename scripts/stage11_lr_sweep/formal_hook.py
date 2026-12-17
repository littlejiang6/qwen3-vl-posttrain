"""Instrumentation and checkpoint commits for the 500-step, single-GPU B3/B4 runs."""
from collections import Counter, defaultdict
from functools import wraps
import hashlib
import json
import os
from pathlib import Path

MILESTONES = (0, 100, 250, 500)
SHARDS = ("actor/model_world_size_1_rank_0.pt", "actor/optim_world_size_1_rank_0.pt",
          "actor/extra_state_world_size_1_rank_0.pt", "data.pt")
ZERO = dict(active_groups=0, zero_steps=0, tokens=0)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(p):
    return json.loads(Path(p).read_text())


def write(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, p)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(p):
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def training_stats(records, method, previous):
    from scripts.audit_stage7 import audit_step
    paired = "sampling_batch" in records[0]
    if paired:
        from group_reward import replay as group_replay
        replay = group_replay(records, method, 4)
    else:
        replay = audit_step(records, method, 4)
    count = 3 if paired else 4
    require(len(records) == 4*count and replay["groups"] == count and len({r["sample_id"] for r in records}) == count,
            "Incorrect prompt or completion count")
    groups = defaultdict(list)
    for row in records:
        groups[row["group_uid"]].append(row["score"])
    active = sum(max(v) != min(v) for v in groups.values())
    total = dict(active_groups=previous["active_groups"] + active, zero_steps=previous["zero_steps"] + int(active == 0),
                 tokens=previous["tokens"] + replay["response_tokens"])
    dashboard = {"overview/active_groups":active, "overview/active_groups_total":total["active_groups"],
                 "signal/active_group_fraction":active/count, "signal/all_zero_steps_total":total["zero_steps"],
                 "budget/train_response_tokens_total":total["tokens"], "quality/train_answer_accuracy":replay["accuracy"],
                 "budget/train_text_prompt_tokens":replay["text_prompt_tokens"], "budget/train_visual_tokens":replay["visual_tokens"],
                 "quality/train_format_valid":replay["format_rate"], "quality/train_evidence_f1":replay["evidence_f1"]}
    if paired:
        dashboard.update(group_metrics(replay, "train"))
        dashboard["signal/variable_cf_groups"] = sum(len({r["counterfactual_reward"] for r in records if r["group_uid"] == uid}) > 1
                                                    for uid in groups)
    return dict(totals=total, metrics=dashboard, sample_ids=sorted({r["sample_id"] for r in records}))


def group_metrics(result, split):
    from group_reward import EVIDENCE
    return {f"quality/{split}_{name}":result[name] for name in (*EVIDENCE,"pair_accuracy","counterfactual_reward")}


def validation_stats(records, method, expected):
    from scripts.audit_stage7 import audit_step
    require(len(set(expected)) == len(expected) and Counter(r["sample_id"] for r in records) == Counter(expected),
            "Validation sample coverage differs")
    extra = {}
    if "sampling_batch" in records[0]:
        from group_reward import replay
        result = replay(records, method, 1)
        extra = group_metrics(result, "validation")
    else:
        result = audit_step(records, method, 1)
    return {**extra, "overview/validation_accuracy":result["accuracy"], "quality/validation_format_valid":result["format_rate"],
            "quality/validation_evidence_f1":result["evidence_f1"], "quality/validation_truncated":result["truncation_rate"],
            "budget/validation_response_tokens":result["response_tokens"]}


def certify_adapter(folder, live, init):
    from safetensors.torch import load_file
    from training.verl_speed_sync import fingerprint
    cfgpath = folder / "adapter_config.json"
    cfg = read(cfgpath)
    require(cfg["r"] == init["r"] and cfg["lora_alpha"] == init["lora_alpha"], "Adapter rank or scale changed")
    target = init["target_modules"]
    if isinstance(target, str) and cfg["target_modules"] == list(target):
        cfg["target_modules"] = target
        write(cfgpath, cfg)
    require(cfg["target_modules"] == target, "Unexpected adapter target modules")
    require(fingerprint(load_file(folder/"adapter_model.safetensors").items()) == live, "Export differs from live actor")


def verify_checkpoint(p):
    record = read(p/"formal.json")
    require(p.name == f"global_step_{record['step']}", "Checkpoint step mismatch")
    for name,h in record["hashes"].items():
        require(sha(p/name) == h, f"Checkpoint changed: {name}")
    return record


def validation_batches(loader, method, step, size):
    done = 0
    next_progress = 100
    print(f"{method} validation step {step}: 0/{size}", flush=True)
    for batch in loader:
        yield batch
        done += len(batch["extra_info"])
        if done >= next_progress or done == size:
            print(f"{method} validation step {step}: {done}/{size}", flush=True)
            next_progress = (done//100+1)*100
    require(done == size, "Incomplete validation dataloader")


def commit_checkpoint(attempt, method, step, start, init_config):
    p = attempt/"checkpoints"/f"global_step_{step}"
    actor = read(attempt/"sync_events/actor.json")
    require(actor["generation"] == step-start, "Unexpected actor version at checkpoint")
    certify_adapter(p/"actor/lora_adapter", actor["tensors"], init_config)
    write(p/"fingerprints.json", actor["tensors"])
    files = (*SHARDS, "fingerprints.json","actor/lora_adapter/adapter_model.safetensors","actor/lora_adapter/adapter_config.json")
    require(all((p/n).stat().st_size > 0 for n in files), "Incomplete checkpoint")
    stats = read(attempt/"stats"/f"{step}.json")
    write(p/"formal.json", dict(step=step, arm=method, totals=stats["totals"], spent_tokens=stats.get("spent_tokens", stats["totals"]["tokens"]),
                                hashes={n:sha(p/n) for n in files}))
    root = attempt.parent
    latest = root/"latest.json"
    previous = Path(read(latest)["path"]) if latest.exists() else None
    write(latest, dict(step=step, path=str(p)))
    # Retire only our own previously committed full shards, after the new commit.
    # All per-checkpoint PEFT adapters, metadata and traces remain available.
    if previous is not None:
        require(previous.resolve().parents[2] == root.resolve() and previous != p
                and read(previous/"formal.json")["arm"] == method, "Previous checkpoint outside arm")
        for name in SHARDS:
            (previous/name).unlink(missing_ok=True)


def setup_worker():
    from linear_trial_hook import setup_worker as install_linear_sync
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from verl.utils.tracking import Tracking
    install_linear_sync()
    if getattr(RayPPOTrainer._validate, "_stage7_formal", False):
        return
    attempt = Path(os.environ["STAGE7_SPEED_RUN"])
    suite = attempt.parent.parent
    method = attempt.parent.name
    reward_method = "B3" if method == "B3-triple" else method
    if method in ("B3-triple","M2") and os.environ.get("STAGE8_PAGEABLE_BACKUP") == "1":
        install_pageable_backup()
    start = read(attempt/"start.json")
    val = RayPPOTrainer._validate
    dump = RayPPOTrainer._log_rollout_data
    save = RayPPOTrainer._save_checkpoint
    log = Tracking.log
    settings = start.get("protocol", {})
    width = settings.get("prompts_per_step", 4)
    limit = settings.get("max_steps", 500)
    target = settings.get("target_response_tokens")
    if target:
        from group_budget import install_token_stop
        install_token_stop(RayPPOTrainer)

    @wraps(val)
    def validate(self):
        step = self.global_steps
        if step not in settings.get("val_steps", MILESTONES) and step != limit and not getattr(self,"_group_budget_reached",False):
            return {}
        expected = read(suite/"validation_ids.json")
        loader = self.val_dataloader
        self.val_dataloader = validation_batches(loader, method, step, len(expected))
        try:
            result = val(self)
        finally:
            self.val_dataloader = loader
        data = validation_stats(rows(attempt/"validation"/f"{step}.jsonl"), reward_method, expected)
        write(attempt/"val_stats"/f"{step}.json", data)
        return {**result, **data}

    @wraps(dump)
    def dump_training(self, *args, **kwargs):
        result = dump(self, *args, **kwargs)
        step = self.global_steps
        previous = (start["totals"] if step == start["step"]+1 else read(attempt/"stats"/f"{step-1}.json")["totals"])
        records = rows(attempt/"rollouts"/f"{step}.jsonl")
        data = training_stats(records, reward_method, previous)
        if settings.get("prompts_per_step") == 3:
            ids = {r["sampling_batch"] for r in records}
            require(len(ids) == 1, "A train step must have one dispatch")
            dispatched = read(attempt/"generation_budget"/f"{ids.pop()}.json")
            require(dispatched["tokens"] == data["totals"]["tokens"] - previous["tokens"], "Generated token ledger differs")
            data["spent_tokens"] = start["budget_base_tokens"] + data["totals"]["tokens"] - start["totals"]["tokens"]
            data["metrics"]["budget/all_measured_train_tokens"] = data["spent_tokens"]
        write(attempt/"stats"/f"{step}.json", data)
        if target and data["spent_tokens"] >= target:
            self._group_budget_reached = True
        return result

    @wraps(log)
    def log_metrics(self, data, step, *args, **kwargs):
        if "timing_s/step" in data:
            data = {**data, **read(attempt/"stats"/f"{step}.json")["metrics"]}
            print(f"{method} step {step}/{limit} | active groups {data['overview/active_groups']}/{width} | "
                  f"active total {data['overview/active_groups_total']} | {data['timing_s/step']:.1f}s", flush=True)
        return log(self, data, step, *args, **kwargs)

    @wraps(save)
    def save_checkpoint(self):
        result = save(self)
        step = self.global_steps
        commit_checkpoint(attempt, method, step, start["step"],
                          read(Path(self.config.actor_rollout_ref.model.lora_adapter_path)/"adapter_config.json"))
        return result

    validate._stage7_formal = True
    RayPPOTrainer._validate = validate
    RayPPOTrainer._log_rollout_data = dump_training
    RayPPOTrainer._save_checkpoint = save_checkpoint
    Tracking.log = log_metrics


def install_pageable_backup():
    """Use pageable CPU storage only for the pinned vLLM 0.12 sleep allocator."""
    from importlib.metadata import version
    from vllm.device_allocator import cumem
    require(version("vllm") == "0.12.0" and "is_pin_memory_available" in cumem.CuMemAllocator.sleep.__code__.co_names,
            "Unexpected vLLM sleep implementation")
    cumem.is_pin_memory_available = _pageable_backup


def _pageable_backup():
    return False
