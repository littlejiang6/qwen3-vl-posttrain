"""Malformed generations must be visible to downstream evaluation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evaluation.parse_output import parse_output
from scripts.parse_outputs import parse_jsonl


def completion(evidence: str, analysis: str, answer: str) -> str:
    return (
        f"<evidence>\n{evidence}\n</evidence>\n"
        f"<analysis>\n{analysis}\n</analysis>\n"
        f"<answer>\n{answer}\n</answer>"
    )


class ParserTests(unittest.TestCase):
    def test_unicode_minus_is_normalized_for_stage3_differences(self) -> None:
        parsed = parse_output(completion("o1, o2", "前者减去后者", "−3"))
        self.assertTrue(parsed["parse_success"])
        self.assertEqual(parsed["answer"], "-3")

    def test_valid_output_extracts_all_sections(self) -> None:
        parsed = parse_output(completion("object_1, object_3", "相加得到 65", "65"))
        self.assertTrue(parsed["parse_success"])
        self.assertEqual(parsed["evidence"], ["object_1", "object_3"])
        self.assertEqual(parsed["analysis"], "相加得到 65")
        self.assertEqual(parsed["answer"], "65")

    def test_units_whitespace_and_chinese_punctuation(self) -> None:
        parsed = parse_output(completion("obj_1，obj_2；obj_3", " 推理 ", " 答案： 65 度。 "))
        self.assertTrue(parsed["parse_success"])
        self.assertEqual(parsed["evidence"], ["obj_1", "obj_2", "obj_3"])
        self.assertEqual(parsed["answer"], "65")
        self.assertEqual(parsed["answer_unit"], "度")

    def test_english_answer_prefix_and_unit(self) -> None:
        parsed = parse_output(completion("object_1", "Reason", "Answer: 3 cm."))
        self.assertTrue(parsed["parse_success"])
        self.assertEqual(parsed["answer"], "3")
        self.assertEqual(parsed["answer_unit"], "cm")

    def test_missing_tag_is_failure(self) -> None:
        parsed = parse_output("<evidence>obj_1</evidence><answer>3</answer>")
        self.assertFalse(parsed["parse_success"])
        self.assertIn("missing_analysis_tag", parsed["errors"])

    def test_duplicate_answer_tag_is_failure(self) -> None:
        parsed = parse_output(completion("obj_1", "Reason", "3") + "<answer>4</answer>")
        self.assertFalse(parsed["parse_success"])
        self.assertIn("duplicate_answer_tag", parsed["errors"])

    def test_wrong_order_is_failure(self) -> None:
        parsed = parse_output("<answer>3</answer><evidence>obj_1</evidence><analysis>Reason</analysis>")
        self.assertFalse(parsed["parse_success"])
        self.assertIn("invalid_tag_order", parsed["errors"])

    def test_multiple_answers_are_failure(self) -> None:
        for answer in ("3 或 4", "3, 4", "3 and 4", "left/right"):
            with self.subTest(answer=answer):
                parsed = parse_output(completion("obj_1", "Reason", answer))
                self.assertFalse(parsed["parse_success"])
                self.assertIn("multiple_answers", parsed["errors"])

    def test_fraction_is_single_answer(self) -> None:
        parsed = parse_output(completion("obj_1", "Reason", "1/2"))
        self.assertTrue(parsed["parse_success"])
        self.assertEqual(parsed["answer"], "1/2")

    def test_empty_or_unparseable_output_is_failure(self) -> None:
        for response in ("", "I cannot tell from the image.", completion("", "", "")):
            with self.subTest(response=response):
                self.assertFalse(parse_output(response)["parse_success"])

    def test_empty_evidence_after_splitting_is_failure(self) -> None:
        for evidence in ("", " \t\n ", ",", "，", ";", "；", "、", ",，;；、", " , \t，\n;；、 "):
            with self.subTest(evidence=evidence):
                parsed = parse_output(completion(evidence, "Reason", "3"))
                self.assertEqual(parsed["evidence"], [])
                self.assertFalse(parsed["parse_success"])
                self.assertEqual(parsed["errors"], ["empty_evidence"])

    def test_extra_evidence_separators_preserve_nonempty_ids(self) -> None:
        parsed = parse_output(completion(",， obj_1 ;；\n obj_2 、, ", "Reason", "3"))
        self.assertTrue(parsed["parse_success"])
        self.assertEqual(parsed["evidence"], ["obj_1", "obj_2"])

    def test_outside_text_and_duplicate_evidence_are_failure(self) -> None:
        parsed = parse_output("Here is my answer: " + completion("obj_1, obj_1", "Reason", "3"))
        self.assertIn("unexpected_text_outside_tags", parsed["errors"])
        self.assertIn("duplicate_evidence", parsed["errors"])

    def test_parse_existing_jsonl_preserves_record_and_flags_missing_response(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "raw.jsonl"
            target = Path(directory) / "parsed.jsonl"
            rows = [
                {"sample_id": "good", "response": completion("obj_1", "Reason", "3")},
                {"sample_id": "failed", "status": "error"},
            ]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            self.assertEqual(parse_jsonl(source, target), (2, 1))
            result = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(result[0]["sample_id"], "good")
            self.assertEqual(result[0]["parsed"]["answer"], "3")
            self.assertEqual(result[1]["parsed"]["errors"], ["missing_response"])

    def test_malformed_json_does_not_replace_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "raw.jsonl"
            target = Path(directory) / "parsed.jsonl"
            source.write_text('{"response":"ok"}\nnot json\n', encoding="utf-8")
            target.write_text("existing result\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 2"):
                parse_jsonl(source, target, overwrite=True)
            self.assertEqual(target.read_text(encoding="utf-8"), "existing result\n")


if __name__ == "__main__":
    unittest.main()
