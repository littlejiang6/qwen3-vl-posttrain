"""Check LoRA merge rounding with real PEFT layers and mixed model dtypes."""
import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.stage7 import (BASE, B1_PROTOCOL, FP32_MERGE_ATOL, REVISION, ROUND2_SHA,
                             merge_for_export, verify_b1)

try:
    import torch
    from peft import LoraConfig, get_peft_model
    from peft.tuners.lora.layer import LoraLayer
except ImportError:
    torch = None


class Stage7BindingTests(unittest.TestCase):
    def report(self, directory):
        config = directory / "config.json"
        config.write_text("{}")
        checks = [dict(task_family=f"task{i}", passed=True, prompt_identical=True, pixels_identical=True,
                       fp32_merge_max_logit_error=0.000206, fp32_top1_agreement=1.0, fp32_positions=2,
                       bf16_reload_max_logit_error=0.0, bf16_reload_exact=True,
                       legacy_bf16_max_logit_error=0.75, legacy_bf16_passed=False,
                       before=[1, 2], merged=[1, 2], after=[1, 2]) for i in range(4)]
        return dict(base=BASE, revision=REVISION, adapter_sha256=ROUND2_SHA,
                    verification_protocol=B1_PROTOCOL,
                    verification_tolerances=dict(fp32_merge=FP32_MERGE_ATOL, bf16_reload=0.0),
                    model_state_sha256=dict(fp32_rounded="a"*64, bf16_before_save="a"*64,
                                            bf16_after_reload="a"*64), rounded_weights_identical=True,
                    checks=checks, files={config.name: hashlib.sha256(config.read_bytes()).hexdigest()})

    def verify(self, directory, report):
        (directory / "stage7_b1.json").write_text(json.dumps(report))
        return verify_b1(directory)

    def test_legacy_bf16_drift_is_reported_without_overriding_layered_checks(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            report = self.report(directory)
            self.assertEqual(self.verify(directory, report), report)

    def test_passed_flag_cannot_override_failed_layered_evidence(self):
        failures = [dict(fp32_merge_max_logit_error=0.002), dict(bf16_reload_max_logit_error=0.001),
                    dict(fp32_top1_agreement=0.5), dict(after=[1, 3]), dict(pixels_identical=False)]
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            good = self.report(directory)
            for changed in failures:
                with self.subTest(changed=changed):
                    report = copy.deepcopy(good)
                    report["checks"][0].update(changed)
                    with self.assertRaises(ValueError):
                        self.verify(directory, report)
            report = copy.deepcopy(good)
            report["model_state_sha256"]["bf16_after_reload"] = "b"*64
            with self.assertRaises(ValueError):
                self.verify(directory, report)

    def test_unverified_protocol_is_rejected(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            report = self.report(directory)
            report.pop("verification_protocol")
            with self.assertRaises(ValueError):
                self.verify(directory, report)


@unittest.skipUnless(torch is not None, "torch and PEFT required")
class Stage7MergeTests(unittest.TestCase):
    def model(self, delta=0.00391):
        base = torch.nn.Sequential(
            torch.nn.Linear(1, 1, bias=False, dtype=torch.bfloat16),
            torch.nn.Linear(1, 1, bias=False, dtype=torch.float32),
        )
        base.register_buffer("precision_sentinel", torch.tensor([1.00391], dtype=torch.float32))
        base[0].weight.data.fill_(1.0)
        model = get_peft_model(base, LoraConfig(r=1, lora_alpha=1, target_modules=["0"], bias="none"))
        layer = next(module for module in model.modules() if isinstance(module, LoraLayer))
        layer.lora_A["default"].weight.data = layer.lora_A["default"].weight.data.float().fill_(1.0)
        layer.lora_B["default"].weight.data = layer.lora_B["default"].weight.data.float().fill_(delta)
        return model, base, layer

    def test_single_rounding_preserves_small_adapter_delta(self):
        model, _, _ = self.model()
        double_rounded = model.merge_and_unload(safe_merge=True)[0].weight.item()
        model, base, _ = self.model()
        sentinel = base.precision_sentinel.clone()
        other_weight = base[1].weight.detach().clone()
        expected = (torch.tensor(1.0) + torch.tensor(0.00391)).bfloat16().item()

        merged = merge_for_export(model)

        self.assertEqual(merged[0].weight.item(), expected)
        self.assertNotEqual(double_rounded, expected)
        self.assertEqual(merged[0].weight.dtype, torch.bfloat16)
        self.assertEqual(merged[1].weight.dtype, torch.float32)
        self.assertTrue(torch.equal(merged[1].weight, other_weight))
        self.assertEqual(merged.precision_sentinel.dtype, torch.float32)
        self.assertTrue(torch.equal(merged.precision_sentinel, sentinel))

    def test_failed_safe_merge_restores_original_dtype(self):
        model, base, layer = self.model(delta=float("inf"))
        with self.assertRaisesRegex(ValueError, "NaNs"):
            merge_for_export(model)
        self.assertEqual(layer.get_base_layer().weight.dtype, torch.bfloat16)
        self.assertEqual(base.precision_sentinel.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
