"""Tests for cloud inference configuration and JSONL orchestration."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evaluation.inference_engine import (
    ConfigurationError,
    apply_overrides,
    build_messages,
    build_prompt,
    config_digest,
    generation_kwargs,
)
from evaluation.run_inference import load_manifest, prepare_output


class PromptTests(unittest.TestCase):
    def test_build_prompt_inserts_stripped_question(self) -> None:
        self.assertEqual(
            build_prompt("  有几个圆？  ", "问题：{question}"),
            "问题：有几个圆？",
        )

    def test_build_prompt_requires_placeholder(self) -> None:
        with self.assertRaises(ConfigurationError):
            build_prompt("有几个圆？", "固定提示词")

    def test_build_messages_contains_local_image(self) -> None:
        image_path = Path("images/example.png")
        messages = build_messages(image_path, "问题", "系统")
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["content"][0]["type"], "image")
        self.assertEqual(messages[1]["content"][0]["path"], str(image_path))


class ConfigurationTests(unittest.TestCase):
    def test_deterministic_generation_omits_sampling_arguments(self) -> None:
        kwargs = generation_kwargs(
            {
                "generation": {
                    "max_new_tokens": 32,
                    "do_sample": False,
                    "num_beams": 1,
                    "repetition_penalty": 1.0,
                    "use_cache": True,
                    "temperature": 0.0,
                }
            }
        )
        self.assertNotIn("temperature", kwargs)
        self.assertNotIn("top_p", kwargs)
        self.assertEqual(kwargs["max_new_tokens"], 32)

    def test_sampling_requires_positive_temperature(self) -> None:
        with self.assertRaises(ConfigurationError):
            generation_kwargs(
                {
                    "generation": {
                        "max_new_tokens": 32,
                        "do_sample": True,
                        "temperature": 0.0,
                    }
                }
            )

    def test_cli_overrides_do_not_mutate_source(self) -> None:
        config = {
            "model": {"name_or_path": "base", "dtype": "auto"},
            "generation": {"max_new_tokens": 32},
        }
        updated = apply_overrides(
            config,
            model="override",
            dtype="bfloat16",
            max_new_tokens=64,
        )
        self.assertEqual(updated["model"]["name_or_path"], "override")
        self.assertEqual(updated["model"]["dtype"], "bfloat16")
        self.assertEqual(updated["generation"]["max_new_tokens"], 64)
        self.assertEqual(config["model"]["name_or_path"], "base")

    def test_config_digest_is_order_independent(self) -> None:
        self.assertEqual(config_digest({"a": 1, "b": 2}), config_digest({"b": 2, "a": 1}))


class ManifestTests(unittest.TestCase):
    def test_manifest_resolves_images_relative_to_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifests" / "samples.jsonl"
            manifest.parent.mkdir()
            manifest.write_text(
                json.dumps(
                    {
                        "sample_id": "sample_1",
                        "image_path": "../images/sample.png",
                        "question": "问题",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            sample = load_manifest(manifest)[0]
            self.assertEqual(sample.image_path, (root / "images" / "sample.png").resolve())

    def test_manifest_rejects_duplicate_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "samples.jsonl"
            row = {"sample_id": "duplicate", "image_path": "a.png", "question": "问题"}
            manifest.write_text(
                json.dumps(row) + "\n" + json.dumps(row) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ConfigurationError):
                load_manifest(manifest)


class ResumeTests(unittest.TestCase):
    def test_resume_skips_only_successful_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.jsonl"
            records = [
                {"sample_id": "ok", "status": "ok"},
                {"sample_id": "retry", "status": "error"},
            ]
            output.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            resolved, completed = prepare_output(output, resume=True, overwrite=False)
            self.assertEqual(resolved, output.resolve())
            self.assertEqual(completed, {"ok"})

    def test_existing_output_requires_explicit_mode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.jsonl"
            output.write_text("", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                prepare_output(output, resume=False, overwrite=False)


if __name__ == "__main__":
    unittest.main()
