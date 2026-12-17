"""Budget, journal, validation and checkpoint hooks around the upstream DAPO loop."""
import json
import os
from pathlib import Path
import time

from training.pilot_state import Budget, atomic_json, select_groups
from training.verl_runtime import json_values


class PilotLifecycle:
    def _pilot_init(self):
        cfg = self.config.pilot
        if (self.config.algorithm.adv_estimator != "grpo" or self.config.algorithm.use_kl_in_reward
                or self.use_critic or self.use_rm or self.config.trainer.n_gpus_per_node != 1):
            raise ValueError("DAPO pilot requires single-GPU group-relative advantages and rule rewards")
        from training.dapo_protocol import validate_protocol
        validate_protocol(self.config)
        if self.config.actor_rollout_ref.rollout.n != 4 or self.config.data.train_batch_size != 4:
            raise ValueError("Pilot requires four prompts and four completions per group")
        self.pilot_run = Path(cfg.run_dir)
        self.budget = Budget(max_tokens=cfg.max_tokens, max_updates=cfg.max_updates,
                             max_seconds=cfg.max_seconds, max_batches=cfg.max_batches)
        self.pilot_start = float(os.environ["STAGE7_PILOT_STARTED"])
        self.prior_seconds = 0.0
        self.pending = None
        self.pending_batches = 0
        self.extra_keys = []
        self.last_validation = None
        self.validated_midpoint = False

    def _pilot_restore(self):
        if self.config.trainer.resume_mode == "disable":
            return
        import torch
        folder = Path(self.config.trainer.resume_from_path)
        state = json.loads((folder / "pilot_state.json").read_text())
        ledger = json.loads((self.pilot_run / "budget.json").read_text())
        if ledger != state["budget"]:
            raise ValueError("Uncommitted generation/update costs exist; resume requires recovery audit")
        self.budget = Budget(**state["budget"])
        if self.global_steps != self.budget.updates:
            raise ValueError("Pilot and model checkpoint steps differ")
        self.prior_seconds = self.budget.elapsed_seconds
        self.pending_batches = state["pending_batches"]
        self.extra_keys = state["extra_keys"]
        self.validated_midpoint = state["validated_midpoint"]
        saved = torch.load(folder / "pilot_pending.pt", map_location="cpu", weights_only=False)
        self.pending = saved["pending"]
        import random
        import numpy as np
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])

    def _pilot_tick(self):
        self.budget.elapsed_seconds = self.prior_seconds + time.monotonic() - self.pilot_start

    def _pilot_journal(self, event, **values):
        self._pilot_tick()
        with (self.pilot_run / "journal.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(json_values(dict(event=event, budget=self.budget.to_dict(), **values)),
                               ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
        atomic_json(self.pilot_run / "budget.json", self.budget.to_dict())

    def _pilot_should_stop(self, pending_batches=0):
        self._pilot_tick()
        return self.budget.stop_reason(pending_batches)

    def _pilot_candidates(self, batch, extra, timing):
        scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
        keep, decisions = select_groups(batch.non_tensor_batch["uid"].tolist(),
                                       extra["sample_id"], extra["completion_uid"], scores,
                                       enabled=self.config.pilot.dynamic_sampling)
        count = sum(int(x) for x in extra["response_tokens"])
        self.budget.account(count, decisions)
        self.extra_keys = sorted(extra)
        # Each candidate batch has its own directory, including discarded answers.
        target = self.pilot_run / "candidates" / f"batch_{self.budget.candidate_batches:05d}"
        self._log_rollout_data(batch, extra, timing, str(target))
        atomic_json(target / "selection.json", dict(decisions=decisions, keep_indices=keep,
                                                   generated_tokens=count, update=self.global_steps))
        self._pilot_journal("candidate", batch=self.budget.candidate_batches,
                            generated_tokens=count, decisions=decisions)
        return keep

    def _pilot_extras(self, batch):
        return {key: batch.non_tensor_batch[key].tolist() for key in self.extra_keys}

    def _pilot_cap_batch(self, batch):
        size = self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n
        if len(batch) > size:
            self._pilot_journal("qualified_excess", reason="upstream_batch_cap",
                                completion_ids=batch.non_tensor_batch["completion_uid"][size:].tolist())
        return batch[:size]

    def _pilot_updated(self, batch):
        self.pending = None
        self.pending_batches = 0
        self.budget.updates = self.global_steps
        groups = len(set(batch.non_tensor_batch["uid"].tolist()))
        self.budget.used_groups += groups
        self._pilot_journal("update", used_uids=batch.non_tensor_batch["uid"].tolist(),
                            used_completion_ids=batch.non_tensor_batch["completion_uid"].tolist())

    def _pilot_validation_due(self, last):
        return bool(last or self.budget.updates == 1 or (not self.validated_midpoint and
                            self.budget.generated_tokens >= self.config.pilot.validation_tokens))

    def _validate(self):
        # Multiple token checkpoints can share an optimizer step.
        old = self.config.trainer.validation_data_dir
        folder = self.pilot_run / "validation" / f"tokens_{self.budget.generated_tokens:06d}_step_{self.global_steps:03d}"
        if folder.exists():
            folder = folder.with_name(folder.name + f"_resume_{time.time_ns()}")
        self.config.trainer.validation_data_dir = str(folder)
        try:
            result = super()._validate()
        finally:
            self.config.trainer.validation_data_dir = old
        files = list(folder.glob("*.jsonl"))
        if len(files) != 1:
            raise ValueError("Missing or ambiguous validation output")
        rows = [json.loads(x) for x in files[0].read_text().splitlines()]
        self.budget.validation_tokens += sum(int(x["response_tokens"]) for x in rows)
        from training.verl_pilot_sync import audit_events
        events = [json.loads(line) for path in (self.pilot_run / "sync_events").glob("events_*.jsonl")
                  for line in path.read_text().splitlines() if line.strip()]
        audit = audit_events(events, self.budget.updates)
        atomic_json(folder / "online_sync.json", audit)
        self.last_validation = (self.global_steps, self.budget.generated_tokens)
        if self.budget.generated_tokens >= self.config.pilot.validation_tokens:
            self.validated_midpoint = True
        self._pilot_journal("validation", path=str(folder), samples=len(rows))
        return result

    def _save_checkpoint(self):
        import random
        import numpy as np
        import torch
        super()._save_checkpoint()
        folder = Path(self.config.trainer.default_local_dir) / f"global_step_{self.global_steps}"
        # Fix the known export metadata defect; preserve the original and weights.
        adapter = folder / "actor/lora_adapter/adapter_config.json"
        if adapter.exists():
            data = json.loads(adapter.read_text())
            target = self.config.actor_rollout_ref.model.target_modules
            if isinstance(data.get("target_modules"), list):
                if data["target_modules"] != list(target):
                    raise ValueError("Unexpected adapter target_modules; refuse automatic repair")
                backup = adapter.with_name("adapter_config.json.original")
                if not backup.exists():
                    backup.write_bytes(adapter.read_bytes())
                data["target_modules"] = target
                atomic_json(adapter, data)
        torch.save(dict(pending=self.pending, python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                        torch_rng=torch.get_rng_state()), folder / "pilot_pending.pt")
        self._pilot_journal("checkpoint", step=self.global_steps, pending_batches=self.pending_batches)
        state = dict(budget=self.budget.to_dict(), pending_batches=self.pending_batches,
                     extra_keys=self.extra_keys, validated_midpoint=self.validated_midpoint)
        atomic_json(folder / "pilot_state.json", state)
        atomic_json(self.pilot_run / "committed.json", dict(checkpoint=str(folder), budget=state["budget"]))

    def _pilot_finish(self, batch=None, pending_batches=0, reason=None):
        self.pending = batch
        self.pending_batches = pending_batches
        self.global_steps = self.budget.updates
        reason = reason or self._pilot_should_stop(pending_batches) or "data_exhausted"
        # Do not launch new validation work after the time cap. Otherwise verify
        # the final updated weights even when the token cap caused the stop.
        if (self.last_validation != (self.global_steps, self.budget.generated_tokens)
                and self._pilot_should_stop() != "time_budget"
                and self.budget.elapsed_seconds < self.budget.max_seconds):
            self._validate()
        self._save_checkpoint()
        atomic_json(self.pilot_run / "finished.json", dict(reason=reason, budget=self.budget.to_dict(),
                    pending_groups=0 if batch is None else len(set(batch.non_tensor_batch["uid"].tolist())),
                    scope="bounded DAPO engineering pilot; not a formal reward effectiveness result"))

    def _pilot_end(self):
        # Normal final update has already validated and saved its checkpoint.
        reason = self._pilot_should_stop() or "update_budget"
        atomic_json(self.pilot_run / "finished.json", dict(reason=reason, budget=self.budget.to_dict(),
                    pending_groups=0, scope="bounded DAPO engineering pilot; not a formal reward effectiveness result"))
