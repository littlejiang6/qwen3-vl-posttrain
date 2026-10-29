"""Qwen3-VL migration regressions without model downloads or GPU dependencies."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from evaluation.inference_engine import (
    ConfigurationError,
    QwenVLInferenceEngine,
    configure_image_processor,
    load_config,
    processor_pixel_bounds,
    visual_input_metrics,
)
from evaluation.run_inference import dry_run_summary, validate_resume_records
from evaluation.inference_engine import config_digest


CONFIG = Path(__file__).resolve().parents[1] / "configs/inference/base.yaml"


class Array:
    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]))

    def tolist(self):
        return self.rows


def processor():
    return SimpleNamespace(
        image_token_id=99,
        image_processor=SimpleNamespace(
            patch_size=16, merge_size=2,
            size={"shortest_edge": 65536, "longest_edge": 16777216},
        ),
        tokenizer=SimpleNamespace(),
        chat_template="test-template",
    )


class Qwen3InputTests(unittest.TestCase):
    def test_area_bounds_override_large_checkpoint_defaults(self):
        config = load_config(CONFIG)
        proc = processor()
        configure_image_processor(proc, processor_pixel_bounds(config))
        self.assertEqual(proc.image_processor.size,
                         {"shortest_edge": 262144, "longest_edge": 1048576})
        self.assertEqual(proc.image_processor.patch_size, 16)

    def test_dry_run_rejects_bad_pixel_limits_without_loading_weights(self):
        for bounds in ({"min_pixels": 0}, {"min_pixels": True},
                       {"max_pixels": 1.5}, {"min_pixels": 2048, "max_pixels": 1024}):
            with self.subTest(bounds=bounds):
                config = load_config(CONFIG)
                config["processor"] = bounds
                with self.assertRaises(ConfigurationError):
                    dry_run_summary([], config)

    def test_grid_records_resize_and_checks_placeholder_alignment(self):
        proc = processor()
        inputs = {
            "input_ids": Array([[1] + [99] * 256 + [2]]),
            "image_grid_thw": Array([[1, 32, 32]]),
            "pixel_values": Array([[0]] * 1024),
        }
        metrics = visual_input_metrics(inputs, proc, expect_image=True)
        self.assertEqual(metrics["visual_tokens"], 256)
        self.assertEqual(metrics["processed_image_sizes"], [{"height": 512, "width": 512}])
        for broken in (
            dict(inputs, input_ids=Array([[1, 99, 2]])),
            dict(inputs, pixel_values=Array([[0]] * 100)),
            dict(inputs, image_grid_thw=Array([[1, 31, 32]])),
            {"input_ids": inputs["input_ids"]},
        ):
            with self.subTest(fields=list(broken)):
                with self.assertRaises(ConfigurationError):
                    visual_input_metrics(broken, proc, expect_image=True)

    def test_text_only_has_zero_visual_tokens_and_rejects_image_data(self):
        inputs = {"input_ids": Array([[1, 2]])}
        self.assertEqual(visual_input_metrics(inputs, processor(), expect_image=False)["visual_tokens"], 0)
        with self.assertRaises(ConfigurationError):
            visual_input_metrics(dict(inputs, input_ids=Array([[99]])), processor(), expect_image=False)

    def test_model_and_processor_share_resolved_revision(self):
        model = Mock()
        model.config = SimpleNamespace(_commit_hash="resolved-commit")
        model.parameters.return_value = iter([SimpleNamespace(device=SimpleNamespace(type="cpu"))])
        proc = processor()
        model_loader = Mock(return_value=model)
        processor_loader = Mock(return_value=proc)
        torch = SimpleNamespace(
            float16="fp16", bfloat16="bf16", float32="fp32", manual_seed=Mock(),
            cuda=SimpleNamespace(is_available=lambda: False),
        )
        transformers = SimpleNamespace(
            AutoModelForMultimodalLM=SimpleNamespace(from_pretrained=model_loader),
            AutoProcessor=SimpleNamespace(from_pretrained=processor_loader),
        )
        with patch.dict("sys.modules", {"torch": torch, "transformers": transformers}):
            engine = QwenVLInferenceEngine(load_config(CONFIG))
            engine.load()
            engine.load()
        model_loader.assert_called_once()
        self.assertEqual(model_loader.call_args.args[0], "Qwen/Qwen3-VL-4B-Instruct")
        processor_loader.assert_called_once()
        self.assertEqual(processor_loader.call_args.kwargs["revision"], "resolved-commit")
        snapshot = engine.model_snapshot()
        self.assertEqual(snapshot["processor"]["size"]["longest_edge"], 1048576)
        self.assertEqual(len(snapshot["processor"]["chat_template_sha256"]), 64)

    def test_resume_rejects_old_model_or_pixel_budget(self):
        config = load_config(CONFIG)
        for model, bounds in (
            ("Qwen/Qwen2.5-VL-3B-Instruct", {"min_pixels": 200704, "max_pixels": 802816}),
            ("Qwen/Qwen3-VL-4B-Instruct", {"min_pixels": 200704, "max_pixels": 802816}),
        ):
            previous = copy.deepcopy(config)
            previous["model"]["name_or_path"] = model
            previous["processor"] = bounds
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "previous.jsonl"
                path.write_text(json.dumps({"sample_id": "a", "status": "ok",
                                            "config_digest": config_digest(previous)}) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ConfigurationError, "configuration"):
                    validate_resume_records(path, config)


if __name__ == "__main__":
    unittest.main()
