"""The same Trainer construction is used by cloud runs and tiny CPU interface tests."""

import json
import math
import time
from pathlib import Path


def make_trainer(model, processor, data, collator, config, output_dir, *, save_provenance, started, use_cpu=False):
    import torch
    from transformers import Trainer, TrainerCallback, TrainingArguments

    root, t = Path(output_dir), config["training"]

    class MetricsCallback(TrainerCallback):
        step_started, step_seconds = None, None

        def on_step_begin(self, args, state, control, **kwargs):
            self.step_started = time.perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            if torch.cuda.is_available() and not use_cpu:
                torch.cuda.synchronize()
            self.step_seconds = time.perf_counter() - self.step_started

        def on_log(self, args, state, control, logs=None, **kwargs):
            record = {"step": state.global_step, "wall_seconds": time.perf_counter() - started, **(logs or {}),
                      "optimizer_step_seconds": self.step_seconds,
                      "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if not use_cpu else None,
                      "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if not use_cpu else None}
            if any(isinstance(v, (int, float)) and not math.isfinite(v) for v in record.values()):
                raise ValueError("Nonfinite training metric")
            with (root / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, allow_nan=False) + "\n")

        def on_save(self, args, state, control, **kwargs):
            save_provenance(root / f"checkpoint-{state.global_step}")

    class FiniteTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            outputs = model(**inputs, use_cache=False)
            if not torch.isfinite(outputs.loss):
                raise ValueError("Nonfinite train/validation loss")
            return (outputs.loss, outputs) if return_outputs else outputs.loss

    args = TrainingArguments(output_dir=str(root), num_train_epochs=t["epochs"], max_steps=t["max_steps"],
        per_device_train_batch_size=t["micro_batch_size"], per_device_eval_batch_size=t["micro_batch_size"],
        gradient_accumulation_steps=t["effective_batch_size"] // t["micro_batch_size"], learning_rate=t["learning_rate"],
        lr_scheduler_type="cosine", warmup_steps=t["warmup_ratio"], weight_decay=t["weight_decay"], max_grad_norm=t["max_grad_norm"],
        bf16=config["model"]["dtype"] == "bfloat16", tf32=False, gradient_checkpointing=t["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=t["logging_steps"], logging_nan_inf_filter=False,
        eval_strategy="steps", eval_steps=t["eval_steps"], save_strategy="steps", save_steps=t["save_steps"],
        save_total_limit=t["save_total_limit"], report_to="none", remove_unused_columns=False, label_names=["labels"],
        prediction_loss_only=True, dataloader_num_workers=0, seed=t["seed"], data_seed=t["seed"],
        optim="adamw_torch", save_only_model=False, use_cpu=use_cpu,
        dataloader_pin_memory=not use_cpu)
    trainer = FiniteTrainer(model=model, args=args, train_dataset=data["train"], eval_dataset=data["validation"],
                            data_collator=collator, processing_class=processor, callbacks=[MetricsCallback()])
    trainer.model_accepts_loss_kwargs = False
    return trainer
