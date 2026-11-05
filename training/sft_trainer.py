"""The same Trainer construction is used by cloud runs and tiny CPU interface tests."""

import time
from pathlib import Path

from training.sft_logging import SFTMetricsLogger


def make_trainer(model, processor, data, collator, config, output_dir, *, save_provenance, started, use_cpu=False, metrics_logger=None):
    import torch
    from transformers import Trainer, TrainerCallback, TrainingArguments

    root, t = Path(output_dir), config["training"]
    metrics_logger = metrics_logger or SFTMetricsLogger(root, started)

    class MetricsCallback(TrainerCallback):
        step_started = None
        run_peak_allocated = run_peak_reserved = 0

        def __init__(self):
            self.lengths = []

        def memory(self):
            if use_cpu:
                return {}
            self.run_peak_allocated = max(self.run_peak_allocated, torch.cuda.max_memory_allocated())
            self.run_peak_reserved = max(self.run_peak_reserved, torch.cuda.max_memory_reserved())
            return {"gpu_allocated_mib": torch.cuda.memory_allocated() / 2**20,
                    "gpu_reserved_mib": torch.cuda.memory_reserved() / 2**20,
                    "gpu_peak_allocated_mib": self.run_peak_allocated / 2**20,
                    "gpu_peak_reserved_mib": self.run_peak_reserved / 2**20}

        def observe_lengths(self, inputs):
            mask, labels, ids = inputs["attention_mask"], inputs["labels"], inputs["input_ids"]
            values = torch.stack((mask.sum(-1), (labels != -100).sum(-1),
                                  ((ids == processor.image_token_id) & mask.bool()).sum(-1)), dim=-1)
            self.lengths.extend(values.detach().cpu().tolist())

        def on_step_begin(self, args, state, control, **kwargs):
            self.lengths = []
            if not use_cpu:
                torch.cuda.synchronize()
                self.memory()
                torch.cuda.reset_peak_memory_stats()
            self.step_started = time.perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            if not use_cpu:
                torch.cuda.synchronize()
            record = {"optimizer_step_seconds": time.perf_counter() - self.step_started, **self.memory(),
                      "step_samples": len(self.lengths)}
            if not use_cpu:
                record.update(gpu_step_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                              gpu_step_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
            for i, name in enumerate(("total_tokens", "supervised_tokens", "visual_tokens")):
                if self.lengths:
                    values = [row[i] for row in self.lengths]
                    record[name + "_mean"] = sum(values) / len(values)
                    record[name + "_max"] = max(values)
            metrics_logger.log(record, state.global_step, event="optimizer_step")

        def on_log(self, args, state, control, logs=None, **kwargs):
            # Step timing is emitted only for optimizer steps; eval has its own eval_runtime.
            metrics_logger.log({**self.memory(), **(logs or {})}, state.global_step)

        def on_save(self, args, state, control, **kwargs):
            save_provenance(root / f"checkpoint-{state.global_step}")

    class FiniteTrainer(Trainer):
        #return_outputs	是否在返回 loss 的同时，返回完整的模型输出
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if model.training:      #只在训练时记录长度指标
                metrics_callback.observe_lengths(inputs)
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
    metrics_callback = MetricsCallback()
    trainer = FiniteTrainer(model=model, args=args, train_dataset=data["train"], eval_dataset=data["validation"],
                            data_collator=collator, processing_class=processor, callbacks=[metrics_callback])
    trainer.model_accepts_loss_kwargs = False
    return trainer
