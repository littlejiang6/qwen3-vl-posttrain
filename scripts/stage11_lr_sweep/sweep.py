"""Learning-rate sweep on the formal B3-triple protocol.

Everything except the actor learning rate, the step limit and the validation schedule is the formal
B3-triple run: same B1 + frozen initial LoRA, same 7200/600 parquet, same deterministic triple order,
same B3 reward, G=4, temperature 0.8, KL 0.001.  The formal run (lr 1e-6) already has a step-100
validation on the same 600 IDs, so it serves as the reference arm (reference_lr1e-6.json).
"""
import argparse
import os
from pathlib import Path
import random
import subprocess
import sys

import yaml

from formal import HERE, WORK, ZERO, bound_inputs, resolve, start_arm
from formal_hook import read, require, rows, sha, write
import parallel

ARM = "B3-triple"
LRS = {"3e-5": 3e-5, "1e-4": 1e-4, "1e-5": 1e-5}   # default launch order
STEPS = 100
PILOT_LR = "1e-4"
# Keys allowed to differ from the formal B3-triple configuration resolved by parallel.preflight().
ALLOWED_DIFF = {"actor_rollout_ref.actor.optim.lr", "trainer.total_training_steps", "trainer.val_before_train"}


def protocol(tag, pilot=False):
    p = parallel.protocol(ARM, pilot, None)
    p["lr"] = LRS[tag]
    if not pilot:
        p.update(max_steps=STEPS, val_steps=[STEPS])
    return p


def suite(tag):
    return HERE/f"lr{tag}"


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key+"."))
        else:
            out[key] = v
    return out


def prepare():
    parallel.preflight()      # original CPU checks: data, initial LoRA, rewards, recovery, 5 resolved configs
    formal_cfg = flat(yaml.safe_load((HERE/"preview_group"/ARM/"resolved.yaml").read_text()))
    paths = [HERE/"sweep.py", HERE/"sweep.sh", HERE/"reference_lr1e-6.json"]
    for tag, lr in LRS.items():
        s = suite(tag)
        s.mkdir(exist_ok=True)
        write(s/"validation_ids.json", read(HERE/"validation_ids.json"))
        paths.append(s/"validation_ids.json")
        attempt = HERE/"preview_lr"/tag/ARM
        attempt.mkdir(parents=True, exist_ok=True)
        p = protocol(tag)
        write(attempt/"start.json", dict(step=0, totals=ZERO, checkpoint=None, protocol=p, budget_base_tokens=0))
        c = resolve(ARM, attempt, protocol=p)
        got = flat(c)
        diff = {k for k in formal_cfg.keys() | got.keys() if formal_cfg.get(k) != got.get(k)}
        # Attempt-specific paths and env vars legitimately differ.
        diff = {k for k in diff if not (k.startswith("trainer.") and k.endswith(("_dir", "experiment_name")))
                and not k.startswith("ray_kwargs.ray_init.runtime_env.env_vars.")}
        require(diff <= ALLOWED_DIFF, f"Unexpected config difference for lr {tag}: {sorted(diff - ALLOWED_DIFF)}")
        ar = c["actor_rollout_ref"]
        require(ar["actor"]["optim"]["lr"] == lr and c["trainer"]["total_training_steps"] == STEPS
                and c["trainer"]["val_before_train"] is False and c["data"]["train_batch_size"] == 3
                and c["data"]["shuffle"] is False and ar["rollout"]["n"] == 4 and ar["rollout"]["temperature"] == 0.8
                and ar["actor"]["kl_loss_coef"] == 0.001 and c["reward_model"]["reward_kwargs"]["method"] == "B3",
                f"Bad sweep config for lr {tag}")
        env = c["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
        require(env.get("STAGE8_PAGEABLE_BACKUP") == "1", "B3-triple pageable backup not set")
        subprocess.run([sys.executable, "-c", "import formal_hook; formal_hook.setup_worker()"],
                       cwd=attempt, env=os.environ | env | {"CUDA_VISIBLE_DEVICES": ""}, check=True)
        paths.append(attempt/"resolved.yaml")
    ref = read(HERE/"reference_lr1e-6.json")
    require(sorted(ref["validation"]) == sorted(read(HERE/"validation_ids.json")), "Reference validation IDs differ")
    manifest = read(HERE/"manifest.json")
    manifest.update({str(p): sha(p) for p in paths})
    write(HERE/"manifest.json", manifest)
    print(f"SWEEP_CPU_PASSED: lr {', '.join(LRS)} x {STEPS} steps; configs differ from formal B3-triple only in "
          f"{sorted(ALLOWED_DIFF)}", flush=True)


def run(tags):
    bound_inputs()
    pilot = start_arm(ARM, suite=HERE/"pilot", protocol=protocol(PILOT_LR, pilot=True))
    parallel.certify_pilot(ARM, pilot)
    for tag in tags:
        result = start_arm(ARM, suite=suite(tag), protocol=protocol(tag))
        print("LR_COMPLETED", tag, result["steps"], result["validation"][str(STEPS)]["overview/validation_accuracy"]
              if str(STEPS) in result["validation"] else result["validation"][STEPS]["overview/validation_accuracy"], flush=True)
    report()


def delta_w(adapter, init):
    """Per-module ||scale * B @ A - init||_F; the frozen initial LoRA has B = 0."""
    import torch
    from safetensors.torch import load_file
    cfg = read(adapter/"adapter_config.json")
    scale = cfg["lora_alpha"]/cfg["r"]
    t = load_file(adapter/"adapter_model.safetensors")
    t0 = load_file(init/"adapter_model.safetensors")
    out = []
    for k, a in t.items():
        if "lora_A" not in k:
            continue
        b = t[k.replace("lora_A", "lora_B")].double()
        d = scale*(b @ a.double())
        k0 = k if k in t0 else k.replace(".default", "")
        d0 = scale*(t0[k0.replace("lora_A", "lora_B")].double() @ t0[k0].double())
        diff = d - d0
        out.append((diff.norm().item(), diff.pow(2).mean().sqrt().item()))
    return dict(mean_fro=sum(x for x, _ in out)/len(out), max_fro=max(x for x, _ in out),
                mean_rms=sum(y for _, y in out)/len(out), modules=len(out))


def summarise(attempt, records):
    def mean(key, lo, hi):
        v = [r[key] for n, r in records if lo <= n <= hi and key in r]
        return sum(v)/len(v) if v else None
    out = {}
    for key in ("actor/kl_loss", "actor/entropy", "actor/grad_norm", "actor/pg_clipfrac", "critic/rewards/mean",
                "quality/train_answer_accuracy", "response_length/mean"):
        out[key] = {"1-20": mean(key, 1, 20), "41-60": mean(key, 41, 60), "81-100": mean(key, 81, STEPS)}
    return out


def report():
    from swan_curves import history, lineage
    ref = read(HERE/"reference_lr1e-6.json")
    template = yaml.safe_load((WORK/"paired-grpo3-C7Ig6o/linear/resolved.yaml").read_text())
    init = Path(template["actor_rollout_ref"]["model"]["lora_adapter_path"])
    result = {"reference_lr1e-6": {k: ref[k] for k in ("validation_summary", "train_summary", "delta_w")}}
    for tag in LRS:
        fin = suite(tag)/ARM/"finished.json"
        if not fin.exists():
            result[tag] = None
            continue
        done = read(fin)
        attempt = Path(done["last_attempt"])
        records = list(history(attempt, done["steps"]))
        ids = [read(seg/"stats"/f"{n}.json")["sample_ids"] for seg, first, end in lineage(attempt, done["steps"])
               for n in range(max(1, first), end+1)]
        val = {r["sample_id"]: r for r in rows(attempt/"validation"/f"{STEPS}.jsonl")}
        acc = {sid: float(r["acc"]) for sid, r in val.items()}
        # Paired with the lr 1e-6 reference at step 100, resampled by counterfactual triple.
        groups = {}
        for sid, r in val.items():
            groups.setdefault(r["counterfactual_group"], []).append(sid)
        diffs = [sum(acc[s] - ref["validation"][s]["acc"] for s in g) for g in groups.values()]
        rng = random.Random(42)
        boot = sorted(sum(rng.choice(diffs) for _ in diffs)/len(acc) for _ in range(2000))
        orig = [s for s, r in val.items() if r["variant"] == "original"]
        result[tag] = dict(
            lr=LRS[tag], steps=done["steps"],
            same_train_prompts_as_reference=ids == ref["train_sample_ids"][:len(ids)],
            validation=done["validation"][str(STEPS)] if str(STEPS) in done["validation"] else done["validation"][STEPS],
            all_correct=sum(acc.values()), original_correct=sum(acc[s] for s in orig),
            delta_vs_ref_pp=100*(sum(acc.values()) - sum(ref["validation"][s]["acc"] for s in acc))/len(acc),
            delta_vs_ref_ci95_pp=[100*boot[49], 100*boot[1949]],
            flips_fixed=sum(acc[s] > ref["validation"][s]["acc"] for s in acc),
            flips_broken=sum(acc[s] < ref["validation"][s]["acc"] for s in acc),
            identical_text_vs_ref=sum(val[s]["output"] == ref["validation"][s]["output"] for s in acc),
            train_summary=summarise(attempt, records),
            delta_w=delta_w(Path(done["final_adapter"]), init))
    write(HERE/"sweep_report.json", result)
    print(yaml.safe_dump({k: (v if v is None or k.startswith("reference") else
                              {x: v[x] for x in ("all_correct", "original_correct", "delta_vs_ref_pp", "delta_vs_ref_ci95_pp",
                                                 "flips_fixed", "flips_broken", "same_train_prompts_as_reference")}
                              | {"kl_loss_81-100": v["train_summary"]["actor/kl_loss"]["81-100"],
                                 "dW_rms": v["delta_w"]["mean_rms"]})
                          for k, v in result.items()}, sort_keys=False, allow_unicode=True), flush=True)
    print("SWEEP_REPORT", HERE/"sweep_report.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run", "report"])
    parser.add_argument("--only", nargs="+", choices=list(LRS), help="subset of learning rates, in this order")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "run":
        run(args.only or list(LRS))
    else:
        report()
