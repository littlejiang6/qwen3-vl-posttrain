"""SFT trajectories, frozen data boundaries and adapter evaluation identity."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data_engine.stage3.config import Stage3Config
from data_engine.stage3.dataset import generate_dataset, read_rows
from evaluation.adapters import adapter_identity, verify_adapter
from evaluation.inference_engine import config_digest, load_config
from evaluation.parse_output import parse_output
from evaluation.record_baseline import sha256_file
from evaluation.stage4_protocol import CONDITIONS, load_protocol, prepare_protocol, run_protocol, write_json, write_rows
from evaluation.stage4_report import write_report
from evaluation.stage5_compare import compare_sft
from training.sft_data import load_sft, prepare_sft, select_groups, trajectory
from training.sft_runtime import load_sft_config, require_revision
from training.train_sft import train
from test_stage4 import REVISION, fixture_dataset, fixture_predictions


ROOT = Path(__file__).resolve().parents[1]


def fake_adapter(path, config, binding=None):
    path.mkdir()
    write_json(path / "model_provenance.json", {"schema": "stage5-adapter-v1", "model": config["model"],
        "prompt": config["prompt"], "processor": config["processor"], "training_binding": binding or {}})
    write_json(path / "adapter_config.json", {"base_model_name_or_path": config["model"]["name_or_path"], "revision": config["model"]["revision"]})
    (path / "adapter_model.safetensors").write_bytes(b"TEST FIXTURE; not real model weights")


class SFTDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.dataset, cls.sft = cls.root / "stage3", cls.root / "sft"
        generate_dataset(Stage3Config(num_base_samples=80), cls.dataset)
        cls.card = prepare_sft(cls.dataset, cls.sft)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_only_train_validation_with_verified_three_part_targets(self):
        card, data = load_sft(self.sft)
        self.assertEqual(set(data), {"train", "validation"})
        self.assertEqual(len(data["train"]), 144)
        for split, rows in data.items():
            for row in rows:
                self.assertEqual(row["split"], split)
                self.assertTrue(parse_output(row["target"])["parse_success"])
                self.assertNotIn("scene_graph", row)
                self.assertNotIn("reasoning_program", row)
                self.assertEqual(row["target_source"], "verified_program_v1")
        self.assertFalse(card["teacher_model_used"])
        for field in ("sample_id", "counterfactual_group", "image_sha256"):
            self.assertFalse({r[field] for r in data["train"]} & {r[field] for r in data["validation"]})

    def test_every_family_level_and_counterfactual_has_parseable_verified_trace(self):
        for row in read_rows(self.dataset / "samples.jsonl"):
            result = trajectory(row, self.dataset / "samples.jsonl", self.sft)
            parsed = parse_output(result["target"])
            self.assertEqual(parsed["answer"], row["answer"])
            self.assertEqual(set(parsed["evidence"]), set(row["evidence_object_ids"]))
            self.assertNotIn("position", parsed["analysis"])

    def test_rejects_corrupt_truth_and_existing_output(self):
        row = read_rows(self.dataset / "samples.jsonl")[0]
        row["answer"] = "99999"
        with self.assertRaisesRegex(ValueError, "Unverified"):
            trajectory(row, self.dataset / "samples.jsonl", self.sft)
        with self.assertRaises(FileExistsError):
            prepare_sft(self.dataset, self.sft)

    def test_manifest_tampering_is_rejected(self):
        path = self.sft / "train.jsonl"
        before = path.read_bytes()
        try:
            path.write_bytes(before + b"\n")
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                load_sft(self.sft)
        finally:
            path.write_bytes(before)

    def test_smoke_selection_preserves_groups_and_covers_all_tasks(self):
        _, data = load_sft(self.sft)
        rows = select_groups(data["train"], 8)
        self.assertEqual(len(rows), 24)
        self.assertEqual(len({r["task_family"] for r in rows}), 4)
        self.assertEqual(len({r["counterfactual_group"] for r in rows}), 8)

    def test_cpu_dry_run_loads_neither_processor_nor_model(self):
        config = load_sft_config(ROOT / "configs/sft/lora_smoke.yaml")
        with patch("training.train_sft.load_processor", side_effect=AssertionError("must not load")):
            result = train(self.sft, self.root / "unused", config, dry_run=True)
        self.assertEqual(result["counts"], {"train": 24, "validation": 12})
        self.assertFalse(result["token_lengths_checked"])
        self.assertFalse((self.root / "unused").exists())

    def test_loading_requires_revision_and_valid_batch_config(self):
        config = load_sft_config(ROOT / "configs/sft/lora.yaml")
        self.assertNotIn("device_map", config["model"])
        with self.assertRaisesRegex(ValueError, "40-character"):
            require_revision(config)
        config["model"]["revision"] = REVISION
        require_revision(config)


class AdapterEvaluationTests(unittest.TestCase):
    def test_identity_rejects_changed_weights_revision_prompt_and_pixels(self):
        config = load_config(ROOT / "configs/inference/base.yaml")
        config["model"]["revision"] = REVISION
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter"
            fake_adapter(path, config)
            identity = adapter_identity(path, config)
            config["model"]["adapter"] = identity
            self.assertEqual(verify_adapter(config), identity)
            for section, key, value in (("model", "revision", "b" * 40), ("prompt", "system", "different"),
                                        ("processor", "max_pixels", 2000000)):
                changed = copy.deepcopy(config)
                changed[section][key] = value
                with self.assertRaises(ValueError):
                    verify_adapter(changed)
            (path / "adapter_model.safetensors").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_adapter(config)

    def test_bound_b1_report_and_paired_comparison_with_pending_gates(self):
        # All predictions here are explicit synthetic fixtures, never model results.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture_dataset(root / "dataset")
            prepare_protocol(root / "dataset", root / "protocol", revision=REVISION)
            protocol_path = root / "protocol/protocol.json"
            protocol, _ = load_protocol(protocol_path)
            write_json(root / "sft_data.json", {"synthetic_fixture": True})
            binding = {"sft_data_sha256": sha256_file(root / "sft_data.json"), "chat_template_sha256": "test-template-only"}
            train_root = root / "train"
            train_root.mkdir()
            fake_adapter(train_root / "final_adapter", protocol["inference_config"], binding)
            identity = adapter_identity(train_root / "final_adapter", protocol["inference_config"])
            fixture_predictions(protocol_path, root / "b0")
            fixture_predictions(protocol_path, root / "b1")
            write_json(root / "b1/evaluation_binding.json", {"schema": "stage4-v1", "protocol_sha256": sha256_file(protocol_path), "adapter": identity})
            for condition in CONDITIONS:
                folder = root / "b1" / condition
                sidecar = folder / "predictions.run.json"
                run = json.loads(sidecar.read_text(encoding="utf-8"))
                run["effective_config"]["model"]["adapter"] = identity
                run["config_digest"] = config_digest(run["effective_config"])
                write_json(sidecar, run)
                rows = read_rows(folder / "predictions.jsonl")
                for row in rows:
                    row["config_digest"] = run["config_digest"]
                    row["model"]["adapter"] = identity
                write_rows(folder / "predictions.jsonl", rows)
            write_report(protocol_path, root / "b0", root / "b0_report")
            b1 = write_report(protocol_path, root / "b1", root / "b1_report")
            self.assertEqual(b1["model_identity"]["adapter"], identity)
            config = protocol["inference_config"]
            write_json(train_root / "run.json", {"binding": binding, "status": "completed", "parameters_updated": True,
                "reload_check": {"passed": True}, "initial_validation": {"eval_loss": 2}, "final_validation": {"eval_loss": 1}, "effective_config": config})
            card = {"acceptance": {"min_format_rate": .95, "min_evidence_f1": .9, "max_accuracy_drop": .01, "min_image_drop": .05, "max_truncation_rate": .01}}
            card["source_manifests"] = protocol["source_manifests"]
            with patch("evaluation.stage5_compare.load_sft", return_value=(card, {})):
                result = compare_sft(protocol_path, root / "b0_report", root / "b1_report", train_root, root, root / "comparison")
            self.assertFalse(result["stage5_complete"])
            self.assertTrue(result["gates"]["accuracy_noninferiority"])
            self.assertFalse(result["gates"]["visual_dependence"])
            self.assertFalse(result["gates"]["resume_smoke_passed"])
            self.assertEqual(result["b1_minus_b0_original_accuracy_ci95"]["all"]["estimate"], 0)
            # A B0 directory cannot silently accept B1 predictions on resume.
            with self.assertRaisesRegex(ValueError, "different frozen protocol"):
                run_protocol(protocol_path, root / "b0", adapter_path=train_root / "final_adapter")


if __name__ == "__main__":
    unittest.main()
