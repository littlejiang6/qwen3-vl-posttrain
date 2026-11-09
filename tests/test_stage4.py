"""Hand-calculated metric cases and isolated cloud pipeline fixtures; no weights."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from evaluation.bootstrap_ci import bootstrap_ci, paired_bootstrap_ci
from evaluation.evaluate_accuracy import compare_answer, score_answer, summarize_accuracy
from evaluation.evaluate_counterfactual import counterfactual_records, summarize_counterfactual
from evaluation.evaluate_evidence import score_evidence
from evaluation.inference_engine import build_prompt, completion_stop_metrics, config_digest
from evaluation.parse_output import parse_output
from evaluation.record_baseline import sha256_file
from evaluation.stage4_protocol import CONDITIONS, TEST_SPLITS, load_protocol, prepare_protocol, run_protocol, write_json, write_rows
from evaluation.stage4_report import evaluate_rows, read_reviews, summarize, write_csv, write_report
from scripts.stage4 import main


REVISION = "a" * 40  # Test fixture identity only; never a real B0 run.
SETTINGS = {"numeric_atol": 0, "numeric_rtol": 0, "bootstrap_samples": 50, "seed": 42, "review_count": 100}


def response(answer="3", evidence="a"):
    return f"<evidence>{evidence}</evidence><analysis>calculation</analysis><answer>{answer}</answer>"


def triple(group="g", split="test_iid"):
    return [{"sample_id": group + "_" + variant, "question": "Count red circles", "answer": answer,
             "evidence_object_ids": ["a"], "object_regions": {"a": {}, "b": {}}, "task_family": "count",
             "difficulty": 1, "split": split, "variant": variant, "counterfactual_group": group, "image_path": "unused.png"}
            for variant, answer in (("original", "3"), ("relevant", "4"), ("irrelevant", "3"))]


def predictions(manifest, answers=None):
    return [{"sample_id": row["sample_id"], "status": "ok", "response": response(answers[index] if answers else row["answer"])}
            for index, row in enumerate(manifest)]


def fixture_dataset(root, groups_per_split=2):
    """Independent synthetic manifest fixture, not generated model results."""
    (root / "splits").mkdir(parents=True)
    (root / "images").mkdir()
    counter = 0
    for split in ("train", "validation", *TEST_SPLITS):
        rows = []
        for index in range(groups_per_split):
            for row in triple(f"{split}_{index}", split):
                counter += 1
                image = root / "images" / (row["sample_id"] + ".png")
                Image.new("RGB", (32, 32), (counter % 256, counter // 256, 17)).save(image)
                row.update(image_path="../images/" + image.name, image_sha256=sha256_file(image))
                rows.append(row)
        write_rows(root / "splits" / f"{split}.jsonl", rows)


def fixture_predictions(protocol_path, output):
    protocol, _ = load_protocol(protocol_path)
    output.mkdir()
    write_json(output / "evaluation_binding.json", {"protocol_sha256": sha256_file(protocol_path), "schema": "stage4-v1"})
    for condition in CONDITIONS:
        root = protocol_path.parent
        config = json.loads((root / f"{condition}.config.json").read_text(encoding="utf-8"))
        inputs = [json.loads(line) for line in (root / f"{condition}.jsonl").read_text(encoding="utf-8").splitlines()]
        golds = {row["sample_id"]: row for row in load_protocol(protocol_path)[1]}
        rows = []
        for source in inputs:
            rows.append({"sample_id": source["sample_id"], "question": source["question"], "status": "ok",
                         "image_path": str((root / source["image_path"]).resolve()) if "image_path" in source else None,
                         "input_mode": config["runtime"]["input_mode"], "config_digest": config_digest(config),
                         "prompt": build_prompt(source["question"], config["prompt"]["template"]),
                         "response": response(golds[source["sample_id"]]["answer"]),
                         "model": {"name_or_path": config["model"]["name_or_path"], "resolved_revision": REVISION,
                                   "processor": {"chat_template_sha256": "test-template-only"}},
                         "metrics": {"latency_seconds": 2, "output_tokens": 10, "visual_tokens": 0 if condition == "text_only" else 256,
                                     "truncated": False, "cuda_memory": [{"index": 0, "peak_allocated_mib": 100}]}})
        folder = output / condition
        folder.mkdir()
        write_rows(folder / "predictions.jsonl", rows)
        write_json(folder / "predictions.run.json", {"effective_config": config, "config_digest": config_digest(config),
            "input": {"sha256": sha256_file(root / f"{condition}.jsonl")}, "wall_seconds": 10,
            "environment": {"cuda": {"device_count": 1}}, "attempt_history": [{"wall_seconds": 5, "environment": {"cuda": {"device_count": 1}}}]})


class MetricTests(unittest.TestCase):
    def test_eos_at_budget_is_not_truncation(self):
        self.assertEqual(completion_stop_metrics(256, 2, [2, 3], 256), {"truncated": False, "finish_reason": "eos"})
        self.assertEqual(completion_stop_metrics(256, 5, [2, 3], 256), {"truncated": True, "finish_reason": "length"})
        self.assertEqual(completion_stop_metrics(12, 2, 2, 256)["finish_reason"], "eos")
        self.assertEqual(completion_stop_metrics(0, None, None, 256)["finish_reason"], "other")

    def test_exact_numeric_tolerance_units_and_fractions(self):
        self.assertTrue(compare_answer("0.5", "1/2"))
        self.assertTrue(compare_answer("65", "65°", "度"))
        self.assertFalse(compare_answer("65", "65°", "cm"))
        self.assertFalse(compare_answer("65", "65°"))
        self.assertFalse(compare_answer("3.01", "3"))
        self.assertTrue(compare_answer("3.01", "3", atol=.01))
        self.assertTrue(compare_answer("101", "100", rtol=.01))
        self.assertFalse(compare_answer("3.011", "3", atol=.01))
        self.assertFalse(compare_answer("nan", "3"))
        self.assertTrue(compare_answer("LEFT", "left"))

    def test_answer_and_format_have_separate_denominators(self):
        parsed = parse_output(response(evidence=""))
        result = score_answer(parsed, "3")
        self.assertTrue(result["exact_match"])
        self.assertFalse(result["strict_exact_match"])
        self.assertFalse(score_answer(parse_output(response() + "<answer>3</answer>"), "3")["exact_match"])
        rows = [result, score_answer(None, "4"), score_answer(parse_output(response("left")), "left")]
        summary = summarize_accuracy(rows)
        self.assertAlmostEqual(summary["exact_match"], 2 / 3)
        self.assertEqual(summary["numeric_count"], 2)
        self.assertEqual(summary["numeric_tolerance_accuracy"], .5)

    def test_evidence_overprediction_unknown_and_empty(self):
        result = score_evidence(["a", "b", "fake", "fake"], ["a"], ["a", "b"])
        self.assertAlmostEqual(result["evidence_precision"], 1 / 3)
        self.assertEqual(result["evidence_recall"], 1)
        self.assertEqual(result["evidence_f1"], .5)
        self.assertTrue(result["all_objects_listed"])
        self.assertEqual(result["unknown_evidence_ids"], ["fake"])
        self.assertEqual(score_evidence([], ["a"], ["a"])["evidence_f1"], 0)
        self.assertEqual(score_evidence([], [], ["a"])["evidence_f1"], 1)
        self.assertEqual(score_evidence(["a"], [], ["a"])["evidence_f1"], 0)

    def test_counterfactual_wrong_agreement_cannot_earn_pair_accuracy(self):
        manifest = triple()
        records = evaluate_rows(manifest, predictions(manifest, ["9", "8", "9"]), SETTINGS)
        result = summarize_counterfactual(counterfactual_records(records))
        self.assertEqual(result["relevant_sensitivity"], 1)
        self.assertEqual(result["irrelevant_invariance"], 1)
        self.assertEqual(result["relevant_pair_accuracy"], 0)
        self.assertEqual(result["irrelevant_pair_accuracy"], 0)

    def test_missing_prediction_keeps_denominator_and_pair(self):
        manifest = triple()
        rows = evaluate_rows(manifest, predictions(manifest)[:1], SETTINGS)
        report = summarize(rows, SETTINGS)
        self.assertEqual(report["originals"]["accuracy"]["exact_match"], 1)
        self.assertAlmostEqual(report["all_variants"]["accuracy"]["exact_match"], 1 / 3)
        self.assertEqual(report["counterfactual"]["relevant_pair_accuracy"], 0)
        self.assertFalse(report["complete"])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            counterfactual_records(rows[:1])

    def test_invalid_response_never_crashes_and_error_retry_is_counted_once(self):
        manifest = triple()
        rows = predictions(manifest)
        rows[0]["response"] = "refusal without tags"
        rows.insert(0, {"sample_id": manifest[0]["sample_id"], "status": "error"})
        result = evaluate_rows(manifest, rows, SETTINGS)
        self.assertEqual(len(result), 3)
        self.assertFalse(result[0]["answer_valid"])
        self.assertEqual(result[0]["evidence_f1"], 0)
        rows.append(copy.deepcopy(rows[-1]))
        with self.assertRaisesRegex(ValueError, "successful"):
            evaluate_rows(manifest, rows, SETTINGS)

    def test_bootstrap_seed_cluster_and_paired_alignment(self):
        first = [[1, 1, 1], [0, 0, 0]]
        result = bootstrap_ci(first, samples=100, seed=42)
        self.assertEqual(result, bootstrap_ci(first, samples=100, seed=42))
        self.assertEqual(result["independent_groups"], 2)
        self.assertEqual(result["estimate"], .5)
        self.assertEqual(paired_bootstrap_ci(first, first, samples=100)["high"], 0)
        with self.assertRaises(ValueError):
            paired_bootstrap_ci(first, [[1]])


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.dataset = self.root / "dataset"
        fixture_dataset(self.dataset)
        self.bundle = self.root / "protocol"
        self.protocol = self.bundle / "protocol.json"
        prepare_protocol(self.dataset, self.bundle, revision=REVISION)

    def test_frozen_control_inputs_have_no_gold_and_random_group_is_different(self):
        protocol, rows = load_protocol(self.protocol)
        lookup = {row["sample_id"]: row for row in rows}
        self.assertEqual(protocol["group_count"], 10)
        for sid, donor in protocol["random_image_donors"].items():
            self.assertNotEqual(lookup[sid]["counterfactual_group"], lookup[donor]["counterfactual_group"])
            self.assertEqual(lookup[sid]["split"], lookup[donor]["split"])
        for condition in CONDITIONS:
            rows = [json.loads(line) for line in (self.bundle / f"{condition}.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertTrue(all(set(row) <= {"sample_id", "question", "image_path"} for row in rows))

    def test_reject_main_and_overwrite(self):
        with self.assertRaisesRegex(ValueError, "40-character"):
            prepare_protocol(self.dataset, self.root / "bad", revision="main")
        with self.assertRaises(FileExistsError):
            prepare_protocol(self.dataset, self.bundle, revision=REVISION)

    def test_changed_image_or_source_or_frozen_file_is_rejected(self):
        for target in (self.bundle / "image.jsonl", self.dataset / "splits/train.jsonl", next((self.dataset / "images").glob("test_iid*.png"))):
            with self.subTest(target=target):
                original = target.read_bytes()
                target.write_bytes(original + b" ")
                with self.assertRaisesRegex(ValueError, "changed"):
                    load_protocol(self.protocol)
                target.write_bytes(original)

    def test_cross_split_leakage_rejected(self):
        path = self.dataset / "splits/train.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        rows[0]["counterfactual_group"] = "test_iid_0"
        write_rows(path, rows)
        with self.assertRaisesRegex(ValueError, "leakage"):
            prepare_protocol(self.dataset, self.root / "leak", revision=REVISION)

    def test_real_cli_dry_run_uses_no_engine(self):
        with patch("evaluation.run_inference.QwenVLInferenceEngine", side_effect=AssertionError("Must not load weights")), patch("builtins.print"):
            self.assertEqual(main(["run", "--protocol", str(self.protocol), "--output-dir", str(self.root / "unused"), "--dry-run"]), 0)
        self.assertFalse((self.root / "unused").exists())

    def test_keyboard_interrupt_does_not_start_another_condition(self):
        with patch("evaluation.run_inference.main", return_value=130) as inference:
            self.assertEqual(run_protocol(self.protocol, self.root / "interrupted", dry_run=True), 130)
        inference.assert_called_once()

    def test_end_to_end_reports_are_marked_pending_human_review(self):
        predictions_root = self.root / "predictions"
        fixture_predictions(self.protocol, predictions_root)
        report_dir = self.root / "report"
        report = write_report(self.protocol, predictions_root, report_dir)
        self.assertTrue(report["acceptance"]["inference_complete"])
        self.assertFalse(report["acceptance"]["stage4_complete"])
        self.assertEqual(report["conditions"]["image"]["counterfactual"]["triplet_accuracy"], 1)
        self.assertEqual(report["conditions"]["image"]["efficiency"]["allocated_gpu_hours"], 15 / 3600)
        self.assertEqual(report["conditions"]["image"]["efficiency"]["output_tokens_per_second"], 5)
        self.assertTrue((report_dir / "examples/index.html").is_file())
        self.assertTrue((report_dir / "b1_review_filled.csv").is_file())
        with self.assertRaises(FileExistsError):
            write_report(self.protocol, predictions_root, report_dir)

    def test_configuration_drift_is_rejected(self):
        output = self.root / "predictions"
        fixture_predictions(self.protocol, output)
        path = output / "text_only/predictions.run.json"
        run = json.loads(path.read_text(encoding="utf-8"))
        run["effective_config"]["generation"]["max_new_tokens"] += 1
        write_json(path, run)
        with self.assertRaisesRegex(ValueError, "configuration"):
            write_report(self.protocol, output, self.root / "bad_report")

    def test_processor_drift_between_conditions_is_rejected(self):
        output = self.root / "predictions"
        fixture_predictions(self.protocol, output)
        path = output / "text_only/predictions.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            row["model"]["processor"]["chat_template_sha256"] = "changed-template"
        write_rows(path, rows)
        with self.assertRaisesRegex(ValueError, "between controls"):
            write_report(self.protocol, output, self.root / "bad_report")

    def test_invalid_manual_review_is_rejected(self):
        path = self.root / "b1_review_filled.csv"
        write_csv(path, [{"sample_id": "g_original", "reviewed": "true", "reviewer": "", "error_types": "visual_reading"}],
                  ("sample_id", "reviewed", "reviewer", "error_types"))
        with self.assertRaisesRegex(ValueError, "reviewer"):
            read_reviews(path, {"g_original": {"status": "ok"}})

    def test_missing_control_explicitly_pending_and_missing_samples_count_wrong(self):
        output = self.root / "predictions"
        fixture_predictions(self.protocol, output)
        path = output / "image/predictions.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        write_rows(path, rows[1:])
        report = write_report(self.protocol, output, self.root / "partial")
        self.assertFalse(report["acceptance"]["inference_complete"])
        self.assertEqual(report["conditions"]["image"]["status_counts"]["missing"], 1)
        for path in (output / "random_image").iterdir():
            path.unlink()
        report = write_report(self.protocol, output, self.root / "missing_control", allow_incomplete=True)
        self.assertIsNone(report["conditions"]["random_image"])
        self.assertFalse(report["acceptance"]["inference_complete"])

    def test_completed_review_closes_acceptance_only_after_100_real_reviews(self):
        dataset, bundle, output = self.root / "larger_dataset", self.root / "larger_protocol", self.root / "larger_predictions"
        fixture_dataset(dataset, groups_per_split=7)  # 105 held-out predictions, all explicitly synthetic.
        prepare_protocol(dataset, bundle, revision=REVISION)
        protocol = bundle / "protocol.json"
        fixture_predictions(protocol, output)
        first_report = self.root / "before_review"
        write_report(protocol, output, first_report)
        import csv
        with (first_report / "b1_review_filled.csv").open(encoding="utf-8-sig", newline="") as handle:
            reviews = list(csv.DictReader(handle))
        self.assertEqual(len(reviews), 100)
        for review in reviews:
            review.update(reviewed="true", reviewer="fixture-reviewer", notes="Test fixture only")
        review_path = self.root / "completed.csv"
        write_csv(review_path, reviews, tuple(reviews[0]))
        report = write_report(protocol, output, self.root / "after_review", reviews_path=review_path)
        self.assertTrue(report["acceptance"]["stage4_complete"])
        self.assertEqual(report["manual_review"]["reviewed"], 100)

    def test_inference_resume_keeps_attempt_cost_and_rejects_changed_input(self):
        from evaluation.run_inference import parse_args, run
        inputs = self.bundle / "image.jsonl"
        output = self.root / "resume/predictions.jsonl"
        config_path = self.bundle / "image.config.json"
        engine = Mock()
        engine.model_snapshot.return_value = {"name_or_path": "fixture", "resolved_revision": REVISION}
        failed = set()

        def infer(sample):
            if not failed:
                failed.add(sample.sample_id)
                raise RuntimeError("Fixture OOM")
            return {"sample_id": sample.sample_id, "status": "ok", "response": response()}

        engine.infer.side_effect = infer
        arguments = ["--config", str(config_path), "--input-jsonl", str(inputs), "--output-jsonl", str(output)]
        with patch("evaluation.run_inference.QwenVLInferenceEngine", return_value=engine), patch("evaluation.run_inference.configure_logging"), patch("evaluation.run_inference.LOGGER"), patch("evaluation.run_inference.environment_snapshot", return_value={"cuda": {"device_count": 1}}):
            self.assertEqual(run(parse_args(arguments)), 1)
            calls = engine.infer.call_count
            self.assertEqual(run(parse_args(arguments + ["--resume"])), 0)
            self.assertEqual(engine.infer.call_count, calls + 1)
            sidecar = json.loads(output.with_name("predictions.run.json").read_text(encoding="utf-8"))
            self.assertEqual(len(sidecar["attempt_history"]), 1)
            self.assertGreaterEqual(sidecar["wall_seconds"], 0)
            self.assertGreaterEqual(sidecar["attempt_history"][0]["wall_seconds"], 0)
            self.assertEqual(sidecar["input"]["sha256"], sha256_file(inputs))
            inputs.write_text(inputs.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed input"):
                run(parse_args(arguments + ["--resume"]))


if __name__ == "__main__":
    unittest.main()
