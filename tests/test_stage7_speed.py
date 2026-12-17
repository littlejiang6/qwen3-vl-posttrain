"""CPU checks for isolated speed controls and rejection of stale sync evidence."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.stage7_speed import ROOT, trial_config
from training.verl_speed_sync import audit_events, atomic_json, canonical, fingerprint, tensor_digest

try:
    import torch
except ImportError:
    torch = None


def events():
    rows = []
    def add(event, generation, **kwargs):
        rows.append(dict(event=event, generation=generation, monotonic_ns=len(rows), **kwargs))
    for gen, count in ((0, 40), (1, 16), (2, 24)):
        if gen:
            add("actor_update", gen, changed_tensors=144)
        add("transfer", gen, tensors=288)
        add("tensor_load", gen, tensors=288, modules=144, exact_match=True, adapter_id=123)
        add("update_complete", gen, adapter_id=123)
        for n in range(count):
            add("generation_request", gen, adapter_id=123, request_id=f"{gen}-{n}")
    return rows


class SpeedTests(unittest.TestCase):
    def test_config_changes_one_computation_knob(self):
        import yaml
        original = yaml.safe_load((ROOT / "configs/verl/stage7.yaml").read_text(encoding="utf-8"))
        original["actor_rollout_ref"]["rollout"]["log_prob_use_dynamic_bsz"] = False
        saved = copy.deepcopy(original)
        configs = {v: trial_config(original, Path("/code"), Path("/out"), v, 3)
                   for v in ("baseline", "old_mb2", "ref_mb2")}
        self.assertEqual(original, saved)
        base = configs["baseline"]
        self.assertEqual(base["trainer"]["resume_mode"], "disable")
        self.assertEqual(base["trainer"]["save_freq"], -1)
        self.assertEqual(base["trainer"]["test_freq"], 3)
        for name, field in (("old_mb2", "rollout"), ("ref_mb2", "ref")):
            actual = configs[name]
            actual["trainer"]["experiment_name"] = base["trainer"]["experiment_name"]
            self.assertEqual(actual["actor_rollout_ref"][field]["log_prob_micro_batch_size_per_gpu"], 2)
            actual["actor_rollout_ref"][field]["log_prob_micro_batch_size_per_gpu"] = 1
            self.assertEqual(actual, base)
        original["actor_rollout_ref"]["rollout"]["log_prob_use_dynamic_bsz"] = True
        with self.assertRaises(ValueError):
            trial_config(original, Path("/code"), Path("/out"), "baseline", 3)

    def test_complete_sync_sequence(self):
        self.assertTrue(audit_events(events(), 2)["passed"])

    def test_rejects_stale_generation_after_update(self):
        rows = events()
        update = next(i for i, r in enumerate(rows) if r["event"] == "actor_update")
        rows[update + 1]["generation"] = 0
        with self.assertRaisesRegex(ValueError, "stale"):
            audit_events(rows, 2)

    def test_rejects_missing_load_wrong_adapter_duplicate_or_missing_request(self):
        valid = events()
        for mode in ("load", "adapter", "duplicate", "missing", "no_change"):
            rows = copy.deepcopy(valid)
            if mode == "load":
                rows = [r for r in rows if not (r["event"] == "tensor_load" and r["generation"] == 1)]
            elif mode == "adapter":
                rows[-1]["adapter_id"] = 456
            elif mode == "duplicate":
                rows[-1]["request_id"] = rows[-2]["request_id"]
            elif mode == "missing":
                rows.pop()
            else:
                for r in rows:
                    if r["event"] == "actor_update":
                        r["changed_tensors"] = 0
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                audit_events(rows, 2)

    def test_canonical_and_atomic_state(self):
        self.assertEqual(canonical("base_model.model.model.language_model.layers.2.self_attn.q_proj.lora_A.default.weight"), "2.q_proj.A")
        with self.assertRaises(ValueError):
            canonical("visual.blocks.2.attn.lora_A.weight")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested/actor.json"
            atomic_json(path, {"generation": 1})
            atomic_json(path, {"generation": 2})
            self.assertEqual(json.loads(path.read_text()), {"generation": 2})
            self.assertEqual(list(path.parent.glob("*.tmp")), [])

    @unittest.skipUnless(torch is not None, "torch required for tensor fingerprints")
    def test_fingerprints_detect_updates_dtype_shape_and_duplicate_names(self):
        named = [(f"model.language_model.layers.{layer}.self_attn.{proj}_proj.lora_{letter}.weight", torch.zeros(2, 3))
                 for layer in range(36) for proj in "qkvo" for letter in "AB"]
        before = fingerprint(named)
        named[1][1][0, 0] = 0.0001
        self.assertNotEqual(before, fingerprint(named))
        self.assertNotEqual(tensor_digest(torch.zeros(2, 3)), tensor_digest(torch.zeros(3, 2)))
        self.assertNotEqual(tensor_digest(torch.zeros(2, 3)), tensor_digest(torch.zeros(2, 3, dtype=torch.bfloat16)))
        with self.assertRaises(ValueError):
            fingerprint(named + [named[0]])
        with self.assertRaises(ValueError):
            fingerprint(named[:-1])

    @unittest.skipUnless(torch is not None, "torch and pinned verl/vLLM required")
    def test_real_pinned_tensor_loader_on_cpu(self):
        try:
            from verl.workers.rollout.vllm_rollout.vllm_rollout import vLLMAsyncRollout
        except ImportError:
            self.skipTest("pinned verl/vLLM required")
        from verl.utils.vllm.utils import TensorLoRARequest
        from vllm.config import LoRAConfig
        from vllm.lora.models import LoRAModel
        from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager
        from training.verl_speed_sync import setup_worker
        tensors = {f"base_model.model.model.language_model.layers.{layer}.self_attn.{proj}_proj.lora_{letter}.weight":
                   torch.arange(128, dtype=torch.float32).reshape(16, 8) / 1000
                   for layer in range(36) for proj in "qkvo" for letter in "AB"}
        request = TensorLoRARequest(lora_name="cpu_check", lora_int_id=123, lora_path="unused",
            peft_config={"r": 16, "lora_alpha": 32, "target_modules": [f"{p}_proj" for p in "qkvo"]},
            lora_tensors=tensors)
        manager = SimpleNamespace(_adapter_manager=SimpleNamespace(
            supported_lora_modules=["qkv_proj", "o_proj"],
            packed_modules_mapping={"qkv_proj": ["q_proj", "k_proj", "v_proj"]}, model=SimpleNamespace()),
            _lora_model_cls=LoRAModel, max_position_embeddings=4096, vocab_size=151936,
            lora_config=LoRAConfig(max_lora_rank=16, max_loras=1, lora_dtype=torch.bfloat16))
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {"STAGE7_SPEED_RUN": directory}), \
                patch("vllm.lora.models.is_pin_memory_available", return_value=False):
            state = Path(directory) / "sync_events/transfer.json"
            atomic_json(state, dict(generation=1, tensors=fingerprint(tensors.items())))
            setup_worker()
            hooked = vLLMAsyncRollout.update_weights
            setup_worker()
            self.assertIs(hooked, vLLMAsyncRollout.update_weights)
            loaded = LRUCacheWorkerLoRAManager._load_adapter(manager, request)
            self.assertEqual(len(loaded.loras), 144)
            for layer in loaded.loras.values():
                self.assertEqual(layer.lora_a.device.type, "cpu")
                self.assertEqual(layer.lora_b.dtype, torch.bfloat16)
                self.assertEqual(layer.scaling, 2)
            next(iter(tensors.values()))[0, 0] = 1
            with self.assertRaisesRegex(ValueError, "differs from audited transfer"):
                LRUCacheWorkerLoRAManager._load_adapter(manager, request)


if __name__ == "__main__":
    unittest.main()
