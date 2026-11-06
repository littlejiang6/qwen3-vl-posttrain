"""Checkpoint validation reuses final predictions and never changes prior bindings."""

import copy
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from evaluation.inference_engine import config_digest
from evaluation.record_baseline import read_jsonl, sha256_file
from evaluation.stage4_protocol import write_json, write_rows
from scripts.validate_checkpoint import prepare, read, run_checkpoint, score
from tests import test_validation_budget as budget_tests


class CheckpointValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        budget_tests.ValidationBudgetTests.setUpClass()

    @classmethod
    def tearDownClass(cls):
        budget_tests.ValidationBudgetTests.tearDownClass()

    def setUp(self):
        self.fixture = budget_tests.ValidationBudgetTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.training, self.source = self.fixture.training, self.fixture.output
        run = read(self.training / "run.json")
        run["global_step"] = 113
        write_json(self.training / "run.json", run)
        self.fixture.prepare()
        self.fixture.predictions()
        checkpoint = self.training / "checkpoint-100"
        shutil.copytree(self.training / "final_adapter", checkpoint)
        (checkpoint / "adapter_model.safetensors").write_bytes(b"SYNTHETIC CHECKPOINT ONLY")
        write_json(checkpoint / "trainer_state.json", {"global_step": 100})
        self.output = self.training.parent / "comparison"

    def prepare(self):
        return prepare(self.source, self.training, self.output)

    def predictions(self, repair=False):
        config = read(self.output / "config_checkpoint100.json")
        rows = read_jsonl(self.output / "predictions_final.jsonl", "fixture")
        gold = read_jsonl(self.output / "gold.jsonl", "fixture")
        for row in rows:
            row["config_digest"] = config_digest(config)
            row["model"]["adapter"] = config["model"]["adapter"]
        if repair:
            g = gold[0]
            rows[0]["response"] = f"<evidence>{', '.join(g['evidence_object_ids'])}</evidence><analysis>fixture</analysis><answer>{g['answer']}</answer>"
            rows[0]["metrics"] = {"output_tokens": 80, "truncated": False}
        write_rows(self.output / "predictions_checkpoint100.jsonl", rows)
        write_json(self.output / "predictions_checkpoint100.run.json", {"effective_config": config,
            "config_digest": config_digest(config), "input": {"sha256": sha256_file(self.output / "inputs.jsonl")}})

    def test_final_reuse_is_byte_identical_and_only_adapter_changes(self):
        source_hashes = {p.name: sha256_file(p) for p in self.source.iterdir() if p.is_file()}
        result = self.prepare()
        for suffix in (".jsonl", ".run.json"):
            self.assertEqual(sha256_file(self.source / f"predictions_256{suffix}"),
                             sha256_file(self.output / f"predictions_final{suffix}"))
        a, b = [read(self.output / f"config_{n}.json") for n in ("final", "checkpoint100")]
        self.assertNotEqual(a["model"].pop("adapter"), b["model"].pop("adapter"))
        self.assertEqual(a, b)
        self.assertEqual(result["max_new_tokens"], 256)
        self.assertEqual(source_hashes, {p.name: sha256_file(p) for p in self.source.iterdir() if p.is_file()})

    def test_paired_scoring_tracks_repairs_without_modifying_weights(self):
        self.prepare()
        self.predictions(repair=True)
        adapter = self.training / "checkpoint-100/adapter_model.safetensors"
        digest = sha256_file(adapter)
        result = score(self.output)
        self.assertEqual(result["changes"]["final_truncations_resolved_by_checkpoint100"], 1)
        self.assertEqual(result["changes"]["new_truncations_at_checkpoint100"], 0)
        self.assertEqual(result["models"]["checkpoint100"]["truncated_count"], 1)
        self.assertEqual(result["models"]["final"]["truncated_count"], 2)
        self.assertEqual(sha256_file(adapter), digest)

    def test_bad_checkpoint_step_and_binding_are_rejected_before_creating_output(self):
        state = self.training / "checkpoint-100/trainer_state.json"
        write_json(state, {"global_step": 99})
        with self.assertRaisesRegex(ValueError, "not step 100"):
            self.prepare()
        write_json(state, {"global_step": 100})
        provenance = self.training / "checkpoint-100/model_provenance.json"
        obj = read(provenance)
        obj["training_binding"] = {"different": True}
        write_json(provenance, obj)
        with self.assertRaisesRegex(ValueError, "different training"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_incomplete_and_changed_reused_predictions_are_rejected(self):
        self.prepare()
        self.predictions()
        path = self.output / "predictions_checkpoint100.jsonl"
        rows = read_jsonl(path, "fixture")
        write_rows(path, rows[:-1])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            score(self.output)
        write_rows(path, rows)
        final = self.output / "predictions_final.jsonl"
        final.write_bytes(final.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "file changed"):
            score(self.output)

    def test_failure_retry_counted_once_and_base_identity_mismatch_rejected(self):
        self.prepare()
        self.predictions()
        path = self.output / "predictions_checkpoint100.jsonl"
        rows = read_jsonl(path, "fixture")
        wrong = copy.deepcopy(rows)
        for row in wrong:
            row["model"]["generation_defaults"] = {"eos_token_id": 999}
        write_rows(path, wrong)
        with self.assertRaisesRegex(ValueError, "stop defaults differ"):
            score(self.output)
        error = copy.deepcopy(rows[0])
        error["status"] = "error"
        write_rows(path, [error, *rows])
        result = score(self.output)
        self.assertEqual(result["models"]["checkpoint100"]["truncated_count"], 2)

    def test_real_cli_dry_run_and_run_launches_only_one_candidate(self):
        self.prepare()
        cli = Path(__file__).resolve().parents[1] / "scripts/run_inference.py"
        result = subprocess.run([sys.executable, str(cli), "--config", str(self.output / "config_checkpoint100.json"),
            "--input-jsonl", str(self.output / "inputs.jsonl"), "--dry-run"], capture_output=True, text=True,
            encoding="utf-8", errors="replace")
        self.assertEqual(result.returncode, 0, result.stderr)
        with patch("scripts.validate_checkpoint.subprocess.run", return_value=Mock(returncode=7)) as launch:
            self.assertEqual(run_checkpoint(self.output), 7)
            self.assertEqual(launch.call_count, 1)
            self.assertIn(str(self.output / "config_checkpoint100.json"), launch.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
