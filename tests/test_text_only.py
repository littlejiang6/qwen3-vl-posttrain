"""No-image messages and paired scoring must not leak gold or mix modes."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation.inference_engine import build_messages, config_digest, load_config, InferenceSample
from evaluation.run_inference import dry_run_summary, validate_resume_records
from evaluation.text_leakage import compare_predictions


class TextOnlyTests(unittest.TestCase):
    def test_resume_accepts_legacy_image_but_rejects_mode_or_config_change(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs/inference/base.yaml")
        old_digest = config_digest(config)
        config["runtime"]["input_mode"] = "image"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.jsonl"
            path.write_text(json.dumps({"sample_id": "a", "status": "ok", "config_digest": old_digest}) + "\n\n", encoding="utf-8")
            validate_resume_records(path, config)
            changed = copy.deepcopy(config)
            changed["runtime"]["input_mode"] = "text_only"
            with self.assertRaisesRegex(ValueError, "mode"):
                validate_resume_records(path, changed)
            changed = copy.deepcopy(config)
            changed["generation"]["max_new_tokens"] += 1
            with self.assertRaisesRegex(ValueError, "configuration"):
                validate_resume_records(path, changed)

    def test_no_image_messages_and_no_file_access(self):
        messages = build_messages(None, "问题", "系统")
        self.assertEqual(messages[1]["content"], [{"type": "text", "text": "问题"}])
        config = load_config(Path(__file__).resolve().parents[1] / "configs/inference/base.yaml")
        config["runtime"]["input_mode"] = "text_only"
        with patch("evaluation.run_inference.validate_image", side_effect=AssertionError("Must not read image")):
            result = dry_run_summary([InferenceSample("a", None, "问题", {"answer": "SECRET"})], config)
        self.assertNotIn("SECRET", str(result))
        self.assertNotIn("'type': 'image'", str(result))

    def test_answer_scoring_does_not_penalize_empty_evidence_in_text_control(self):
        manifest = [{"sample_id": "a", "question": "问题", "answer": "3", "split": "test_iid"}]
        prediction = {"sample_id": "a", "status": "ok", "question": "问题", "model": {"name": "model"},
                      "prompt": "fixed prompt", "response": "<evidence></evidence><analysis>猜测</analysis><answer>3</answer>"}
        image = dict(prediction, input_mode="image")
        text = dict(prediction, input_mode="text_only")
        report = compare_predictions(manifest, [image], [text])
        self.assertEqual(report["originals"]["text_only"]["answer_correct"], 1)
        self.assertEqual(report["originals"]["text_only"]["strict_correct"], 0)
        text["response"] += "<answer>4</answer>"
        self.assertEqual(compare_predictions(manifest, [image], [text])["originals"]["text_only"]["answer_correct"], 0)
        with self.assertRaisesRegex(ValueError, "Expected text_only"):
            compare_predictions(manifest, [image], [image])
        text["model"] = {"name": "different"}
        with self.assertRaisesRegex(ValueError, "same model"):
            compare_predictions(manifest, [image], [text])
        missing = compare_predictions(manifest, [image], [])
        self.assertFalse(missing["all_variants"]["both_complete"])


if __name__ == "__main__":
    unittest.main()
