"""Single-GPU Qwen3-VL language-only LoRA SFT with auditable supervision."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from evaluation.inference_engine import PROJECT_ROOT, environment_snapshot
from evaluation.stage4_protocol import write_json
from training.sft_data import SFTCollator, SFTEncoder, audit_lengths, load_sft, select_groups
from training.sft_runtime import (gradient_audit, load_processor, load_sft_config, lora_targets,
                                  parameter_scope, require_revision, run_binding, trainable_digest)
from training.sft_logging import SFTMetricsLogger


def train(data_root, output_dir, config, *, dry_run=False, preflight_only=False, resume=None):
    info, data = load_sft(data_root)
    t = config["training"]
    data = {split: select_groups(rows, t[f"{split}_max_groups"]) for split, rows in data.items()}
    if dry_run:
        return {"status": "data_check_only", "model_loaded": False, "processor_loaded": False,
                "token_lengths_checked": False, "counts": {k: len(v) for k, v in data.items()},
                "config": config, "acceptance": info["acceptance"]}
    require_revision(config)
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Stage 5 initial training supports one CUDA GPU; launch with python, without torchrun")
    root = Path(output_dir).resolve()
    resume_path = Path(resume).resolve() if resume else None
    resume_step = 0
    if resume_path:
        if resume_path.parent != root or not (resume_path / "trainer_state.json").is_file():
            raise ValueError("Resume must name a complete Trainer checkpoint within this output directory")
        for filename in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "model_provenance.json"):
            if not (resume_path / filename).is_file():
                raise ValueError(f"Resume checkpoint is incomplete: {filename}")
        state = json.loads((resume_path / "trainer_state.json").read_text(encoding="utf-8"))
        resume_step = state["global_step"]
        if t["max_steps"] > 0 and state["global_step"] >= t["max_steps"]:
            raise ValueError("Checkpoint already reached max_steps; use an earlier checkpoint for the resume check")
    elif root.exists():
        raise FileExistsError(f"Output already exists; use a new directory or --resume-from-checkpoint: {root}")
    root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    metrics = SFTMetricsLogger(root, started, initial_step=resume_step)
    trainer = None
    run = {"schema": "stage5-training-v1", "status": "starting", "started_at": datetime.now(timezone.utc).isoformat(),
           "effective_config": config, "resume_from_checkpoint": str(resume_path) if resume_path else None,
           "acceptance": info["acceptance"], "model_effectiveness_verified": False}
    previous = root / "run.json"
    record_attempt = not resume_path
    if resume_path:
        prior = json.loads(previous.read_text(encoding="utf-8"))
        run["attempt_history"] = prior.get("attempt_history", []) + [{k: v for k, v in prior.items() if k != "attempt_history"}]
    try:
        processor = load_processor(config)
        binding = run_binding(config, data_root, processor)
        if resume_path:
            if json.loads((root / "training_binding.json").read_text(encoding="utf-8")) != binding:
                raise ValueError("Resume configuration, data, code or processor template changed")
            if json.loads((resume_path / "model_provenance.json").read_text(encoding="utf-8"))["training_binding"] != binding:
                raise ValueError("Resume checkpoint belongs to another training binding")
        else:
            write_json(root / "training_binding.json", binding)
        record_attempt = True
        write_json(root / "config.json", config)
        run["binding"] = binding
        encoder = SFTEncoder(processor, config)
        data = audit_lengths(data, encoder, root)
        run["counts_after_length_check"] = {k: len(v) for k, v in data.items()}
        if preflight_only:
            run["status"] = "processor_preflight_passed"
            return run

        import torch
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
        from transformers import Qwen3VLForConditionalGeneration, set_seed
        from training.sft_trainer import make_trainer

        if not torch.cuda.is_available():
            raise ValueError("Real SFT requires a cloud CUDA GPU; use --dry-run locally or --preflight-only for processor checks")
        if torch.cuda.device_count() != 1:
            raise ValueError("Expose exactly one GPU for initial SFT, e.g. CUDA_VISIBLE_DEVICES=0 python scripts/stage5.py train ...")
        if config["model"]["dtype"] == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise ValueError("This GPU does not support BF16; choose a BF16-capable cloud GPU or explicitly use float32")
        set_seed(t["seed"])
        run["environment"] = environment_snapshot()
        run["environment"]["packages"]["peft"] = importlib.metadata.version("peft")
        metrics.start(config, resumed=bool(resume_path))
        run["swanlab"] = metrics.metadata
        if metrics.run is not None:
            run["environment"]["packages"]["swanlab"] = importlib.metadata.version("swanlab")
        run["git_status"] = subprocess.run(["git", "status", "--short"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False).stdout
        (root / "requirements-lock.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout, encoding="utf-8")
        m = config["model"]
        model = Qwen3VLForConditionalGeneration.from_pretrained(m["name_or_path"], revision=m["revision"],
            dtype=getattr(torch, m["dtype"]), attn_implementation=m["attn_implementation"],
            cache_dir=m.get("cache_dir"), local_files_only=m.get("local_files_only", False), trust_remote_code=False)
        if getattr(model.config, "_commit_hash", None) != m["revision"]:
            raise ValueError("Resolved base model commit differs from requested revision")
        targets = lora_targets(model, config["lora"]["target_modules"])
        model.requires_grad_(False)
        if resume_path:
            model = PeftModel.from_pretrained(model, str(resume_path), is_trainable=True)
        else:
            lora = config["lora"]
            model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, target_modules=targets,
                r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"], bias="none", revision=m["revision"]))
        scope = parameter_scope(model)
        write_json(root / "parameter_scope.json", {"target_modules": targets, **scope})
        model.config.use_cache = False
        model.config.text_config.use_cache = False
        model.to("cuda")
        if t["gradient_checkpointing"]:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        collator = SFTCollator(encoder)
        probe = {k: v.to("cuda") for k, v in collator(data["train"][:t["micro_batch_size"]]).items()}
        model.train()
        loss = model(**probe).loss
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite single-batch SFT loss")
        loss.backward()
        write_json(root / "gradient_audit.json", {"loss": float(loss.detach()), **gradient_audit(model)})
        model.zero_grad(set_to_none=True)
        del loss
        initial_digest = trainable_digest(model)
        provenance = {"schema": "stage5-adapter-v1", "model": {k: m[k] for k in ("name_or_path", "revision")},
                      "processor": config["processor"], "prompt": config["prompt"], "training_binding": binding}

        def save_provenance(destination):
            write_json(Path(destination) / "model_provenance.json", provenance)

        trainer = make_trainer(model, processor, data, collator, config, root, save_provenance=save_provenance,
                               started=started, metrics_logger=metrics)
        trainer.state.global_step = resume_step
        run["status"] = "training"
        write_json(root / "run.json", run)
        run["initial_validation"] = trainer.evaluate()
        torch.cuda.reset_peak_memory_stats()
        result = trainer.train(resume_from_checkpoint=str(resume_path) if resume_path else None)
        run["train_metrics"], run["final_validation"] = result.metrics, trainer.evaluate()
        run["global_step"] = trainer.state.global_step
        run["parameters_updated"] = trainable_digest(model) != initial_digest
        if not run["parameters_updated"]:
            raise ValueError("Training did not update LoRA parameters")
        # Transformers 5.3 saves the final step even if it is off save_steps.
        if not (root / f"checkpoint-{trainer.state.global_step}" / "optimizer.pt").is_file():
            raise ValueError("Trainer did not save a resumable final checkpoint")
        final = root / "final_adapter"
        model.save_pretrained(final, safe_serialization=True)
        processor.save_pretrained(final)
        save_provenance(final)
        trainer.save_state()
        model.eval()
        inference_probe = {k: v for k, v in probe.items() if k != "labels"}
        with torch.no_grad():
            expected = model(**inference_probe).logits[:, -1].float().cpu()
        # Unload without merging to avoid holding two copies of the base model.
        base = model.unload()
        if hasattr(base, "peft_config"):
            del base.peft_config
        reloaded = PeftModel.from_pretrained(base, str(final), is_trainable=False).eval()
        with torch.no_grad():
            actual = reloaded(**inference_probe).logits[:, -1].float().cpu()
        passed = torch.allclose(expected, actual, rtol=1e-3, atol=1e-3)
        run["reload_check"] = {"passed": passed, "max_abs_logit_error": float((expected - actual).abs().max())}
        write_json(root / "reload_check.json", run["reload_check"])
        if not passed:
            raise ValueError("Adapter save/reload logits differ")
        run["status"] = "completed"
        return run
    except BaseException as exc:
        run["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        run["failure"] = {"type": type(exc).__name__, "message": str(exc), "oom": "out of memory" in str(exc).lower()}
        raise
    finally:
        if record_attempt and not preflight_only:
            if trainer is not None:
                metrics.step = trainer.state.global_step
            metrics.finish(run["status"], run.get("failure"))
            run["swanlab"] = metrics.metadata
        run["ended_at"] = datetime.now(timezone.utc).isoformat()
        run["wall_seconds"] = time.perf_counter() - started
        run["allocated_gpu_hours"] = run["wall_seconds"] / 3600 if "environment" in run else None
        if record_attempt:
            write_json(root / "run.json", run)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/sft/lora.yaml")
    parser.add_argument("--revision")
    parser.add_argument("--model")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="CPU data/config checks; no model or processor downloads")
    mode.add_argument("--preflight-only", action="store_true", help="Load processor and audit real lengths/masks without weights")
    parser.add_argument("--resume-from-checkpoint", type=Path)
    args = parser.parse_args(argv)
    try:
        result = train(args.data, args.output_dir, load_sft_config(args.config, args.revision, args.model),
                       dry_run=args.dry_run, preflight_only=args.preflight_only, resume=args.resume_from_checkpoint)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
