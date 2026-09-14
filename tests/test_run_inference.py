"""Tests for the stage 1.1 inference request construction."""

from __future__ import annotations

import argparse
import unittest
from pathlib import Path

from evaluation.run_inference import (
    ConfigurationError,
    _generation_kwargs,
    apply_overrides,
    build_messages,
    build_prompt,
)


class PromptTests(unittest.TestCase):
    def test_build_prompt_inserts_stripped_question(self) -> None:
        prompt = build_prompt("  有几个圆？  ", "问题：{question}")
        self.assertEqual(prompt, "问题：有几个圆？")

    def test_build_prompt_requires_placeholder(self) -> None:
        with self.assertRaises(ConfigurationError):
            build_prompt("有几个圆？", "固定提示词")

    def test_build_messages_contains_local_image_and_system_prompt(self) -> None:
        image_path = Path("images/example.png")
        messages = build_messages(image_path, "问题", "系统")
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["content"][0]["type"], "image")
        self.assertEqual(messages[1]["content"][0]["path"], str(image_path))


class ConfigurationTests(unittest.TestCase):
    def test_deterministic_generation_omits_sampling_arguments(self) -> None:
        kwargs = _generation_kwargs(
            {
                "generation": {
                    "max_new_tokens": 32,
                    "do_sample": False,
                    "temperature": 0.0,
                    "top_p": 1.0,
                }
            }
        )
        self.assertEqual(kwargs, {"max_new_tokens": 32, "do_sample": False})

    def test_sampling_requires_positive_temperature(self) -> None:
        with self.assertRaises(ConfigurationError):
            _generation_kwargs(
                {
                    "generation": {
                        "max_new_tokens": 32,
                        "do_sample": True,
                        "temperature": 0.0,
                    }
                }
            )

    def test_cli_overrides_do_not_mutate_loaded_config(self) -> None:
        config = {
            "model": {"name_or_path": "base"},
            "generation": {"max_new_tokens": 32},
        }
        args = argparse.Namespace(model="override", max_new_tokens=64)
        updated = apply_overrides(config, args)

        self.assertEqual(updated["model"]["name_or_path"], "override")
        self.assertEqual(updated["generation"]["max_new_tokens"], 64)
        self.assertEqual(config["model"]["name_or_path"], "base")


if __name__ == "__main__":
    unittest.main()
