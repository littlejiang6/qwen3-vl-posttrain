"""Historical predictions must be verified, never relabelled without checks."""

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.reuse_stage4_b0 import reuse
from evaluation.stage4_protocol import CONDITIONS, prepare_protocol, write_json, write_rows
from evaluation.record_baseline import read_jsonl, sha256_file
from tests.test_stage4 import REVISION, fixture_dataset, fixture_predictions


class ReuseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        fixture_dataset(self.root / "old_data")
        shutil.copytree(self.root / "old_data", self.root / "new_data")
        self.old, self.new = [self.root / name / "protocol.json" for name in ("old", "new")]
        prepare_protocol(self.root / "old_data", self.old.parent, revision=REVISION)
        prepare_protocol(self.root / "new_data", self.new.parent, revision=REVISION)
        self.source, self.output = self.root / "b0", self.root / "reused"
        fixture_predictions(self.old, self.source)
        for condition in CONDITIONS:
            path = self.source / condition / "predictions.jsonl"
            rows = read_jsonl(path, "fixture")
            for row in rows:
                row["model"]["generation_defaults"] = {"eos_token_id": [1, 2]}
                row["model"]["processor"]["revision"] = REVISION
            write_rows(path, rows)
            run_path = path.with_suffix(".run.json")
            run = json.loads(run_path.read_text())
            run["input"]["path"] = str(self.old.parent / f"{condition}.jsonl")
            write_json(run_path, run)

    def run_reuse(self, **kwargs):
        return reuse(self.old, self.new, self.source, self.output, **kwargs)

    def test_reuse_preserves_source_response_and_identity_and_scores(self):
        original = self.source / "image/predictions.jsonl"
        digest = sha256_file(original)
        result = self.run_reuse()
        self.assertFalse(result["new_inference_performed"])
        self.assertEqual(digest, sha256_file(original))
        self.assertEqual(digest, sha256_file(self.output / "source/image/predictions.jsonl"))
        old = read_jsonl(original, "original")
        new = read_jsonl(self.output / "image/predictions.jsonl", "new")
        for a, b in zip(old, new):
            self.assertNotEqual(a["image_path"], b["image_path"])
            a.pop("image_path")
            b.pop("image_path")
            self.assertEqual(a, b)
        report = json.loads((self.output / "report/metrics.json").read_text())
        self.assertTrue(report["acceptance"]["inference_complete"])
        self.assertTrue(report["model_identity"])
        self.assertFalse(report["acceptance"]["manual_review_complete"])
        html = (self.output / "report/examples/index.html").read_text()
        import re
        for image in re.findall(r'<img src="([^"]+)"', html):
            self.assertTrue((self.output / "report/examples" / image).exists())

    def test_check_only_leaves_no_output(self):
        self.run_reuse(check_only=True)
        self.assertFalse(self.output.exists())

    def test_completed_reviews_are_preserved(self):
        import csv
        review = self.root / "b1_review_filled.csv"
        sample = read_jsonl(self.source / "image/predictions.jsonl", "source")[0]["sample_id"]
        with review.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["sample_id", "reviewed", "reviewer", "error_types", "notes"])
            writer.writeheader()
            writer.writerow(dict(sample_id=sample, reviewed="true", reviewer="fixture", error_types="", notes="checked"))
        self.run_reuse(reviews=str(review))
        report = json.loads((self.output / "report/metrics.json").read_text())
        self.assertEqual(report["manual_review"]["reviewed"], 1)
        self.assertEqual(sha256_file(review), sha256_file(self.output / "source/reviews.csv"))

    def test_wrong_image_missing_snapshot_or_response_tampering_rejected(self):
        path = self.source / "image/predictions.jsonl"
        rows = read_jsonl(path, "source")
        for mutation in (lambda r: r.update(image_path="/wrong.png"),
                         lambda r: r["model"].pop("generation_defaults"),
                         lambda r: r.update(prompt="different prompt")):
            with self.subTest(mutation=mutation):
                changed = copy.deepcopy(rows)
                mutation(changed[0])
                write_rows(path, changed)
                with self.assertRaises(ValueError):
                    self.run_reuse()
                self.assertFalse(self.output.exists())

    def test_changed_configuration_or_donors_rejected(self):
        original = json.loads(self.new.read_text())
        for field in ("inference_config", "random_image_donors"):
            changed = copy.deepcopy(original)
            if field == "inference_config":
                changed[field]["generation"]["max_new_tokens"] += 1
            else:
                changed[field] = {}
            write_json(self.new, changed)
            with self.assertRaises(ValueError):
                self.run_reuse()
        write_json(self.new, original)

    def test_changed_frozen_file_or_missing_prediction_rejected(self):
        path = self.source / "text_only/predictions.jsonl"
        rows = read_jsonl(path, "source")
        write_rows(path, rows[:-1])
        with self.assertRaises(ValueError):
            self.run_reuse()
        write_rows(path, rows)
        with (self.old.parent / "heldout.jsonl").open("a") as stream:
            stream.write("\n")
        with self.assertRaises(ValueError):
            self.run_reuse()


if __name__ == "__main__":
    unittest.main()
