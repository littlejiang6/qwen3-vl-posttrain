"""Freeze the first vLLM output before rewards/logprobs and instrument a real verl actor update."""
from collections import Counter
from functools import wraps
import hashlib
import json
import os
from pathlib import Path

from training.verl_speed_sync import atomic_json, canonical, tensor_digest


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identities(batch):
    return [[r[k] for k in ("sample_id", "prompt_sha256", "image_sha256", "pixels_sha256")]
            for r in batch.non_tensor_batch["extra_info"]]


def capture_or_replay(manager, original, prompts, folder, arm):
    from verl import DataProto
    keys = identities(prompts)
    require(len(keys) == 16 and sorted(Counter(k[0] for k in keys).values()) == [4]*4, "Expected 4 groups of 4")
    book = folder / "rollout.json"
    datafile = folder / "rollout.pkl"
    if arm == "conv":
        require(not book.exists() and not datafile.exists(), "Rollout already captured")
        output = original(manager, prompts)
        output.save_to_disk(str(datafile))
        atomic_json(book, dict(identities=keys, sha256=digest(datafile)))
    else:
        require(arm == "linear", "Unknown backend")
        # Keep the pinned hybrid engine's parameter sync, offload and sleep transitions.
        manager.wake_up()
        manager.sleep()
    manifest = json.loads(book.read_text())
    require(manifest["identities"] == keys and digest(datafile) == manifest["sha256"], "Wrong frozen rollout")
    result = DataProto.load_from_disk(str(datafile))
    require(len(result) == 16 and "rollout_log_probs" in result.batch, "Missing actual vLLM logprobs")
    require(list(result.non_tensor_batch["generated_uid"]) == list(prompts.non_tensor_batch["uid"]),
            "Captured response/group mismatch")
    return result


def describe_update(batch):
    import torch
    values = batch.batch
    mask = values["response_mask"].bool()
    require(len(batch) == 16 and mask.any(dim=1).all().item(), "Empty response")
    keys = ("input_ids", "prompts", "responses", "position_ids", "attention_mask", "response_mask",
            "rollout_log_probs", "token_level_scores", "token_level_rewards", "advantages")
    common = {name: tensor_digest(values[name]) for name in keys}
    common["images"] = [{key: tensor_digest(t) for key, t in sorted(fields.items()) if torch.is_tensor(t)}
                        for fields in batch.non_tensor_batch["multi_modal_inputs"]]
    common["samples"] = identities(batch)
    common["uids"] = batch.non_tensor_batch["uid"].tolist()
    require(values["advantages"][mask].abs().sum().item() > 0, "No GRPO learning signal in frozen batch")
    rows = []
    for i, key in enumerate(common["samples"]):
        row = dict(sample_id=key[0], response_ids=values["responses"][i][mask[i]].tolist())
        for name in ("old_log_probs", "ref_log_prob"):
            lp = values[name][i][mask[i]].detach().float().cpu()
            require(torch.isfinite(lp).all().item(), f"Nonfinite {name}")
            row[name] = lp.tolist()
        rows.append(row)
    return dict(common=common, rows=rows)


def setup_worker():
    from training.verl_speed_sync import setup_worker as install_sync
    from verl.experimental.agent_loop import AgentLoopManager
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from verl.workers.actor.dp_actor import DataParallelPPOActor
    from safetensors.torch import save_file
    import numpy as np

    install_sync()
    if getattr(RayPPOTrainer._get_gen_batch, "_fixed_update", False):
        return
    folder = Path(os.environ["FIXED_UPDATE_DIR"])
    arm = os.environ["FIXED_UPDATE_ARM"]
    if arm == "linear":
        from linear_trial_hook import install
        install()
    get_batch = RayPPOTrainer._get_gen_batch
    generate = AgentLoopManager.generate_sequences
    update = RayPPOTrainer._update_actor
    policy = DataParallelPPOActor.update_policy

    @wraps(get_batch)
    def stable_groups(self, batch):
        ids = [row[0] for row in identities(batch)]
        require(len(ids) == len(set(ids)) == 4, "Expected four unique training prompts")
        batch.non_tensor_batch["uid"] = np.asarray(["fixed-" + x for x in ids], dtype=object)
        return get_batch(self, batch)

    @wraps(generate)
    def fixed_generate(self, prompts):
        print(f"FIXED_ROLLOUT {arm}", flush=True)
        return capture_or_replay(self, generate, prompts, folder, arm)

    @wraps(update)
    def checked_update(self, batch):
        trace = describe_update(batch)
        if arm == "linear":
            reference = json.loads((folder / "conv/trace.json").read_text())
            require(trace["common"] == reference["common"], "The two optimizer inputs are not paired")
        atomic_json(folder / arm / "trace.json", trace)
        print(f"FIXED_ACTOR_UPDATE {arm}", flush=True)
        return update(self, batch)

    @wraps(policy)
    def saved_policy(self, *args, **kwargs):
        target = folder / arm / "updated.safetensors"
        require(not target.exists(), "Expected exactly one update")
        result = policy(self, *args, **kwargs)
        tensors = {}
        for name, value in self.actor_module.named_parameters():
            if ".lora_" in name:
                value = value.to_local() if hasattr(value, "to_local") else value
                tensors[canonical(name)] = value.detach().cpu().contiguous()
        require(len(tensors) == 288, "Missing updated weights")
        save_file(tensors, str(target))
        return result

    stable_groups._fixed_update = True
    RayPPOTrainer._get_gen_batch = stable_groups
    RayPPOTrainer._update_actor = checked_update
    DataParallelPPOActor.update_policy = saved_policy
    AgentLoopManager.generate_sequences = fixed_generate
