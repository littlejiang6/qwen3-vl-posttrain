"""Stage 1.4 recording and scoring tests; no model or GPU required."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from evaluation.record_baseline import answers_match, build_records, write_report


def response(answer: str) -> str:
    return f"<evidence>obj_1</evidence><analysis>计数。</analysis><answer>{answer}</answer>"


class BaselineRecordingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = [
            {"sample_id": "one", "image_path": "one.png", "question": "几个？", "answer": "3"},
            {"sample_id": "two", "image_path": "two.png", "question": "几个？",
             "metadata": {"answer": "4"}},
            {"sample_id": "three", "image_path": "three.png", "question": "几个？", "answer": "5"},
            {"sample_id": "four", "image_path": "four.png", "question": "几个？", "answer": "6"},
        ]

    def test_outcomes_and_denominators(self) -> None:
        inference = [
            {"sample_id": "one", "status": "ok", "response": response("03 个")},
            {"sample_id": "two", "status": "ok", "response": response("5")},
            {"sample_id": "three", "status": "ok", "response": "<answer>5</answer>"},
        ]
        records, summary = build_records(self.manifest, inference)
        self.assertEqual([row["outcome"] for row in records],
                         ["correct", "wrong_answer", "format_error", "missing"])
        self.assertEqual([row["answer_correct"] for row in records], [True, False, None, None])
        self.assertEqual(summary["strict_accuracy"], 0.25)
        self.assertEqual(summary["valid_answer_accuracy"], 0.5)
        self.assertEqual(summary["format_valid_count"], 2)
        self.assertEqual(records[0]["visual_use_observation"], "not_assessed")
        self.assertEqual(records[0]["image_dependence_assessment"], "not_determined")
        self.assertIn("missing_evidence_tag", summary["parse_error_counts"])

    def test_error_then_success_resume(self) -> None:
        records, summary = build_records(
            self.manifest[:1], [
                {"sample_id": "one", "status": "error", "error": {"message": "OOM"}},
                {"sample_id": "one", "status": "ok", "response": response("3")},
            ])
        self.assertEqual(records[0]["outcome"], "correct")
        self.assertEqual(summary["outcomes"]["inference_error"], 0)

    def test_units_in_ground_truth(self) -> None:
        self.assertTrue(answers_match("65", "65°", "度"))
        self.assertFalse(answers_match("65", "65°", "米"))
        self.assertFalse(answers_match("65", "65°"))
        self.assertTrue(answers_match("3", "03 个", "个"))

    def test_reject_ambiguous_or_mismatched_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate sample_id"):
            build_records(self.manifest[:1] * 2, [])
        with self.assertRaisesRegex(ValueError, "unexpected sample_id"):
            build_records(self.manifest[:1], [
                {"sample_id": "other", "status": "ok", "response": response("3")},
            ])
        with self.assertRaisesRegex(ValueError, "differs from response"):
            build_records(self.manifest[:1], [
                {"sample_id": "one", "status": "ok", "response": response("3"),
                 "parsed": {"answer": "4"}},
            ])
        with self.assertRaisesRegex(ValueError, "record follows successful"):
            build_records(self.manifest[:1], [
                {"sample_id": "one", "status": "ok", "response": response("3")},
                {"sample_id": "one", "status": "ok", "response": response("3")},
            ])

    def test_annotations_are_observations_not_proof(self) -> None:
        records, _ = build_records(self.manifest[:1], [], [
            {"sample_id": "one", "visual_use_observation": "apparent_reference",
             "notes": "提到了图中蓝色圆形"},
        ])
        self.assertEqual(records[0]["visual_use_observation"], "apparent_reference")
        self.assertEqual(records[0]["image_dependence_assessment"], "not_determined")

    def test_write_report_is_readable_and_non_overwriting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.jsonl"
            inference = root / "inference.jsonl"
            manifest.write_text("\n".join(json.dumps(row) for row in self.manifest[:1]) + "\n",
                                encoding="utf-8")
            inference.write_text(json.dumps({"sample_id": "one", "status": "ok",
                                             "response": response("3")}) + "\n", encoding="utf-8")
            output = root / "report"
            summary = write_report(manifest, inference, output)
            self.assertEqual(summary["outcomes"]["correct"], 1)
            self.assertEqual(len(summary["manifest"]["sha256"]), 64)
            with (output / "table.csv").open(encoding="utf-8-sig", newline="") as handle:
                self.assertEqual(list(csv.DictReader(handle))[0]["sample_id"], "one")
            self.assertEqual(json.loads((output / "records.jsonl").read_text(encoding="utf-8"))
                             ["inference_record"]["response"], response("3"))
            with self.assertRaises(FileExistsError):
                write_report(manifest, inference, output)


if __name__ == "__main__":
    unittest.main()
