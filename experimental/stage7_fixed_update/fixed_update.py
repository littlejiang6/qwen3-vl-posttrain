"""Prepare and run an isolated paired single-update GRPO diagnostic on instance 50680."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import yaml

from replay_hook import capture_or_replay, describe_update, digest, require

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "paired-grpo3-C7Ig6o"
ARMS = ("conv", "linear")


def read(p):
    return json.loads(p.read_text())


def write(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def command(arm):
    return [sys.executable, "-m", "verl.trainer.main_ppo", "--config-path", str(HERE / arm), "--config-name", "job"]


def cpu_replay_test():
    import torch
    import numpy as np
    from verl import DataProto
    from unittest.mock import Mock
    samples = [dict(sample_id=str(i//4), prompt_sha256="p", image_sha256="i", pixels_sha256="x") for i in range(16)]
    uid = np.asarray(["fixed-" + s["sample_id"] for s in samples], dtype=object)
    scores = torch.arange(64, dtype=torch.float32).reshape(16, 4)
    ones = torch.ones((16, 4), dtype=torch.long)
    tensors = {k: ones.clone() for k in ("input_ids", "position_ids", "attention_mask", "response_mask", "prompts", "responses")}
    tensors.update({k: scores.clone() for k in ("old_log_probs", "ref_log_prob", "advantages", "token_level_scores",
                                                "token_level_rewards", "rollout_log_probs")})
    batch = DataProto.from_dict(tensors, non_tensors=dict(uid=uid, generated_uid=uid.copy(),
        extra_info=np.asarray(samples, dtype=object),
        multi_modal_inputs=np.asarray([dict(pixel_values=torch.ones(2, 2)) for _ in samples], dtype=object)))
    with TemporaryDirectory(dir=HERE) as tmp:
        manager, generator = Mock(), Mock(return_value=batch)
        folder = Path(tmp)
        first = capture_or_replay(manager, generator, batch, folder, "conv")
        second = capture_or_replay(manager, generator, batch, folder, "linear")
        require(describe_update(first) == describe_update(second), "Round-trip fixture mismatch")
        generator.assert_called_once()
        manager.wake_up.assert_called_once()
        manager.sleep.assert_called_once()
        batch.non_tensor_batch["extra_info"][0] = dict(samples[0], pixels_sha256="changed")
        try:
            capture_or_replay(manager, generator, batch, folder, "linear")
        except ValueError as exc:
            require("Wrong frozen rollout" in str(exc), "Expected identity failure")
        else:
            raise ValueError("Replay accepted a different image")


def prepare():
    import torch
    from scripts.stage7_speed import verify_manifest
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_available(), "CPU only")
    require((PREVIOUS / "exit_code").read_text().strip() == "0", "Previous GRPO pair incomplete")
    verify_manifest(PREVIOUS)
    cpu_replay_test()
    files = [HERE / x for x in ("run.sh", "fixed_update.py", "replay_hook.py")]
    for arm in ARMS:
        out = HERE / arm
        out.mkdir(exist_ok=True)
        cfg = yaml.safe_load((PREVIOUS / "baseline/resolved.yaml").read_text())
        tr = cfg["trainer"]
        tr.update(total_training_steps=1, test_freq=-1, val_before_train=False, save_freq=-1,
                  experiment_name="fixed_grpo1_" + arm, rollout_data_dir=str(out / "rollouts"),
                  validation_data_dir=str(out / "validation"), default_local_dir=str(out / "checkpoints"))
        runtime = cfg["ray_kwargs"]["ray_init"]["runtime_env"]
        runtime["worker_process_setup_hook"] = "replay_hook.setup_worker"
        env = runtime["env_vars"]
        env.update(FIXED_UPDATE_DIR=str(HERE), FIXED_UPDATE_ARM=arm, STAGE7_SPEED_RUN=str(out),
                   PYTHONPATH=str(HERE) + ":" + str(PREVIOUS / "code"), VERL_FILE_LOGGER_PATH=str(out / "metrics.jsonl"))
        require(cfg["actor_rollout_ref"]["model"]["lora_adapter_path"] and
                env["STAGE7_EXPECTED_INIT"] == str(PREVIOUS / "expected_init.json"), "Unbound adapter")
        require(cfg["algorithm"]["adv_estimator"] == "grpo" and cfg["actor_rollout_ref"]["rollout"]["n"] == 4 and
                cfg["trainer"]["use_legacy_worker_impl"] == "enable", "Unsupported trainer")
        (out / "job.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        with (out / "resolved.yaml").open("w") as f:
            subprocess.run(command(arm) + ["--cfg", "job", "--resolve"], env=os.environ | env,
                           cwd=out, stdout=f, check=True)
        actual = yaml.safe_load((out / "resolved.yaml").read_text())
        require(actual["trainer"]["total_training_steps"] == 1 and actual["ray_kwargs"]["ray_init"]["runtime_env"] == runtime,
                "Resolved configuration drift")
        subprocess.run([sys.executable, "-c", "import replay_hook; replay_hook.setup_worker(); replay_hook.setup_worker()"],
                       env=os.environ | env, cwd=out, check=True)
        files.extend([out / "job.yaml", out / "resolved.yaml"])
    files.append(PREVIOUS / "manifest.json")
    write(HERE / "ready.json", {str(p): digest(p) for p in files})
    print("CPU_PREFLIGHT_PASSED: real DataProto replay, mismatch rejection, two worker hooks, both Hydra configs", flush=True)


def weight_difference(initial, first, second):
    import torch
    require(initial.keys() == first.keys() == second.keys() and len(initial) == 288, "Adapter keys differ")
    a2 = b2 = diff2 = dot = maximum = 0.0
    changed = [0, 0]
    for name in initial:
        base = initial[name].double()
        require(first[name].shape == second[name].shape == base.shape, name)
        a = (first[name].double() - base).flatten()
        b = (second[name].double() - base).flatten()
        changed[0] += int(bool(a.any()))
        changed[1] += int(bool(b.any()))
        a2 += torch.dot(a, a).item()
        b2 += torch.dot(b, b).item()
        dot += torch.dot(a, b).item()
        diff2 += torch.dot(a-b, a-b).item()
        maximum = max(maximum, (a-b).abs().max().item())
    require(a2 > 0 and b2 > 0, "No optimizer update")
    return dict(conv_delta_l2=math.sqrt(a2), linear_delta_l2=math.sqrt(b2), changed_tensors=changed,
                update_cosine=dot/math.sqrt(a2*b2), relative_update_l2=math.sqrt(diff2/a2), max_abs=maximum)


def compare():
    import numpy as np
    from safetensors.torch import load_file
    from training.verl_speed_sync import canonical, tensor_digest
    from scripts.audit_stage7 import audit_step
    traces, weights, grads, train_rewards = [], [], [], []
    expected = read(PREVIOUS / "expected_init.json")
    for arm in ARMS:
        out = HERE / arm
        trace = read(out / "trace.json")
        traces.append(trace)
        require(read(out / "sync_events/initial_actor.json") == expected, f"Initial {arm} differs")
        sd = load_file(out / "updated.safetensors")
        saved = read(out / "sync_events/actor.json")
        require(saved["generation"] == 1 and saved["tensors"] == {k:tensor_digest(t) for k,t in sd.items()}, "Updated actor mismatch")
        require(bool(list(out.glob("patch_used_*.txt"))) == (arm == "linear"), "Projection marker mismatch")
        weights.append(sd)
        m = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines()]
        grad, = [r["data"]["actor/grad_norm"] for r in m if r["step"] == 1 and "actor/grad_norm" in r["data"]]
        require(math.isfinite(grad) and grad > 0, "Invalid grad norm")
        grads.append(grad)
        rows = list(map(json.loads,(out / "rollouts/1.jsonl").read_text().splitlines()))
        require(len(rows) == 16, "Incomplete training batch")
        train_rewards.append(audit_step(rows, "B3", 4))
    a,b = traces
    require(a["common"] == b["common"] and train_rewards[0] == train_rewards[1], "Training input or reward drift")
    require(len(a["rows"]) == len(b["rows"]) == 16, "Incorrect trace size")
    for x,y in zip(a["rows"], b["rows"]):
        require(x["sample_id"] == y["sample_id"] and x["response_ids"] == y["response_ids"], "Response drift")
    numeric = {}
    for key in ("old_log_probs","ref_log_prob"):
        d = np.concatenate([np.abs(np.subtract(x[key], y[key])) for x,y in zip(a["rows"], b["rows"])])
        numeric[key] = dict(tokens=int(d.size), mae=float(d.mean()), p99=float(np.quantile(d,.99)), max=float(d.max()))
    cfg = yaml.safe_load((HERE / "conv/resolved.yaml").read_text())
    path = Path(cfg["actor_rollout_ref"]["model"]["lora_adapter_path"])
    init = {canonical(k): v for k,v in load_file(path / "adapter_model.safetensors").items()}
    report = dict(paired_inputs_verified=True, groups=4, completions=16, logprobs=numeric, conv_grad_norm=grads[0],
                  linear_grad_norm=grads[1], relative_grad_norm_difference=abs(grads[1]-grads[0])/grads[0],
                  weight_update=weight_difference(init, *weights), reward=train_rewards[0])
    write(HERE / "comparison.json", report)
    print("FIXED_UPDATE_COMPLETED", HERE / "comparison.json", flush=True)


def run():
    from scripts.stage7_speed import verify_manifest
    for p, h in read(HERE / "ready.json").items():
        require(digest(Path(p)) == h, f"Prepared file changed: {p}")
    verify_manifest(PREVIOUS)
    for arm in ARMS:
        out = HERE / arm
        env = yaml.safe_load((out / "resolved.yaml").read_text())["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
        print("STARTING", arm, flush=True)
        subprocess.run(command(arm), cwd=out, env=os.environ | env, check=True)
    compare()


if __name__ == "__main__":
    mode, = sys.argv[1:]
    {"prepare": prepare, "run": run}[mode]()
