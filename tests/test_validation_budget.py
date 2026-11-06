"""Validation-only budget diagnostics, using synthetic predictions without GPUs."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from data_engine.stage3.config import Stage3Config
from data_engine.stage3.dataset import generate_dataset
from evaluation.inference_engine import build_prompt, config_digest
from evaluation.record_baseline import read_jsonl, sha256_file
from evaluation.stage4_protocol import prepare_protocol, write_json, write_rows
from scripts.validate_generation_budget import prepare, read, run_budgets, score
from training.sft_data import prepare_sft


class ValidationBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.dataset, cls.data = cls.root / "data", cls.root / "sft"
        generate_dataset(Stage3Config(num_base_samples=80), cls.dataset)
        prepare_sft(cls.dataset, cls.data)
        cls.protocol = cls.root / "protocol/protocol.json"
        prepare_protocol(cls.dataset, cls.protocol.parent, revision="a" * 40)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.case = tempfile.TemporaryDirectory(dir=self.root)
        self.addCleanup(self.case.cleanup)
        self.training = Path(self.case.name) / "train"
        self.training.mkdir()
        adapter = self.training / "final_adapter"
        adapter.mkdir()
        config = read(self.protocol)["inference_config"]
        binding = {"sft_data_sha256": sha256_file(self.data / "sft_data.json")}
        write_json(self.training / "run.json", {"status": "completed", "parameters_updated": True,
                   "reload_check": {"passed": True}, "binding": binding})
        write_json(adapter / "model_provenance.json", {"schema": "stage5-adapter-v1", "model": config["model"],
                   "processor": config["processor"], "prompt": config["prompt"], "training_binding": binding})
        write_json(adapter / "adapter_config.json", {"base_model_name_or_path": config["model"]["name_or_path"], "revision": "a" * 40})
        (adapter / "adapter_model.safetensors").write_bytes(b"SYNTHETIC TEST FIXTURE ONLY")
        self.output = Path(self.case.name) / "diagnostic"

    def prepare(self):
        return prepare(self.data, self.training, self.protocol, self.output)

    def predictions(self):
        gold = read_jsonl(self.output / "gold.jsonl", "gold")
        for budget in (256, 512):
            config = read(self.output / f"config_{budget}.json")
            rows = []
            for i, g in enumerate(gold):
                truncated = i in ((0, 1) if budget == 256 else (1, 2))
                answer = ("<evidence>" if truncated else
                          f"<evidence>{', '.join(g['evidence_object_ids'])}</evidence><analysis>fixture</analysis><answer>{g['answer']}</answer>")
                rows.append({"sample_id": g["sample_id"], "question": g["question"], "image_path": g["image_path"],
                    "status": "ok", "input_mode": "image", "config_digest": config_digest(config),
                    "prompt": build_prompt(g["question"], config["prompt"]["template"]), "response": answer,
                    "model": {"name_or_path": config["model"]["name_or_path"], "resolved_revision": "a" * 40,
                              "processor": {"chat_template_sha256": "fixture"}, "adapter": config["model"]["adapter"],
                              "generation_defaults": {"eos_token_id": [1, 2]}},
                    "metrics": {"truncated": truncated, "output_tokens": budget if truncated else 80}})
            write_rows(self.output / f"predictions_{budget}.jsonl", rows)
            write_json(self.output / f"predictions_{budget}.run.json", {"effective_config": config,
                "config_digest": config_digest(config), "input": {"sha256": sha256_file(self.output / "inputs.jsonl")}})

    def test_inputs_are_validation_only_and_have_no_answers(self):
        self.prepare()
        gold = read_jsonl(self.output / "gold.jsonl", "gold")
        self.assertTrue(all(g["split"] == "validation" for g in gold))
        rows = read_jsonl(self.output / "inputs.jsonl", "inputs")
        self.assertTrue(all(set(r) == {"sample_id", "question", "image_path"} for r in rows))
        a, b = [read(self.output / f"config_{n}.json") for n in (256, 512)]
        self.assertEqual(a["generation"].pop("max_new_tokens"), 256)
        self.assertEqual(b["generation"].pop("max_new_tokens"), 512)
        self.assertEqual(a, b)

    def test_scores_exact_transitions_and_preserves_outputs(self):
        self.prepare()
        self.predictions()
        path = self.output / "predictions_256.jsonl"
        digest = sha256_file(path)
        result = score(self.output)
        self.assertEqual(result["transitions"], {"truncated_at_256": 2, "still_truncated_at_512": 1,
            "finished_at_512": 1, "finished_correct_and_valid_at_512": 1})
        self.assertEqual(result["budgets"]["512"]["truncated_count"], 2)
        self.assertEqual(sha256_file(path), digest)
        self.assertEqual(len(read_jsonl(self.output / "report/cases.jsonl", "cases")), 3)

    def test_prepared_config_works_with_real_inference_cli_dry_run(self):
        self.prepare()
        cli = Path(__file__).resolve().parents[1] / "scripts/run_inference.py"
        result = subprocess.run([sys.executable, str(cli), "--config", str(self.output / "config_512.json"),
            "--input-jsonl", str(self.output / "inputs.jsonl"), "--dry-run"], capture_output=True, text=True,
            encoding="utf-8", errors="replace")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('"sample_count"', result.stdout)

    def test_retry_success_is_counted_once_and_incomplete_is_rejected(self):
        self.prepare()
        self.predictions()
        path = self.output / "predictions_256.jsonl"
        rows = read_jsonl(path, "rows")
        write_rows(path, rows[:-1])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            score(self.output)
        error = copy.deepcopy(rows[0])
        error["status"] = "error"
        write_rows(path, [error, *rows])
        result = score(self.output)
        self.assertEqual(result["budgets"]["256"]["truncated_count"], 2)

    def test_tampered_inputs_and_adapter_are_rejected(self):
        self.prepare()
        path = self.output / "inputs.jsonl"
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "file changed"):
            run_budgets(self.output)
        path.write_bytes(original)
        (self.training / "final_adapter/adapter_model.safetensors").write_bytes(b"CHANGED")
        with self.assertRaisesRegex(ValueError, "Adapter files changed"):
            run_budgets(self.output)

    def test_failed_training_rejected_and_run_stops_after_failure(self):
        path = self.training / "run.json"
        run = read(path)
        run["status"] = "failed"
        write_json(path, run)
        with self.assertRaisesRegex(ValueError, "completed"):
            self.prepare()
        run["status"] = "completed"
        write_json(path, run)
        self.prepare()
        with patch("scripts.validate_generation_budget.subprocess.run", return_value=Mock(returncode=7)) as process:
            self.assertEqual(run_budgets(self.output), 7)
            self.assertEqual(process.call_count, 1)


if __name__ == "__main__":
    unittest.main()
