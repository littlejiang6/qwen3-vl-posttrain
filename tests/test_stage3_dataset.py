"""发布配额、四种保留域、反事实作用范围、磁盘损坏及重建回归。"""

import copy
import json
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from data_engine.stage3.audit import audit_rows, text_priors
from data_engine.stage3.config import FAMILIES, Stage3Config, generation_plan
from data_engine.stage3.dataset import generate_dataset, read_rows, rebuild_dataset, validate_dataset, write_rows
from evaluation.run_inference import load_manifest


class Stage3PlanTests(unittest.TestCase):
    def test_exact_2000_quota_and_heldout_domains(self):
        state = random.getstate()
        plan = generation_plan(Stage3Config())
        self.assertEqual(plan, generation_plan(Stage3Config()))
        self.assertEqual(random.getstate(), state)
        self.assertEqual(Counter(row["task_family"] for row in plan), dict.fromkeys(FAMILIES, 500))
        self.assertEqual(Counter(row["difficulty"] for row in plan), {1: 300, 2: 500, 3: 700, 4: 400, 5: 100})
        self.assertTrue(all(row["difficulty"] < 5 for row in plan if row["split"] != "test_difficulty"))
        self.assertEqual(len({row["group_id"] for row in plan}), 2000)
        by_id = {row["group_id"]: row for row in plan}
        for row in generation_plan(Stage3Config(num_base_samples=80)):
            if row["group_id"] in by_id:
                self.assertEqual(row, by_id[row["group_id"]])
        for count in (0, True, 100, 2001, 50080):
            with self.assertRaises(ValueError):
                Stage3Config(num_base_samples=count)


class Stage3DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name) / "data"
        cls.report = generate_dataset(Stage3Config(num_base_samples=80), cls.root)
        cls.rows = read_rows(cls.root / "samples.jsonl")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_complete_splits_and_inference_compatibility(self):
        self.assertEqual(self.report["group_count"], 80)
        self.assertEqual(self.report["sample_count"], 240)
        self.assertIsNone(self.report["model_text_only_accuracy"])
        samples = load_manifest(self.root / "splits/train.jsonl")
        self.assertEqual(len(samples), 144)
        self.assertTrue(all(sample.image_path.is_file() for sample in samples))
        text = read_rows(self.root / "text_only/train.jsonl")
        self.assertTrue(all(set(row) == {"sample_id", "question"} for row in text))
        self.assertTrue(all(sample.image_path is None for sample in load_manifest(self.root / "text_only/train.jsonl", text_only=True)))

    def test_related_and_unrelated_interventions(self):
        for i in range(0, len(self.rows), 3):
            original, relevant, irrelevant = self.rows[i:i + 3]
            self.assertNotEqual(original["answer"], relevant["answer"])
            self.assertEqual(original["answer"], irrelevant["answer"])
            self.assertEqual(original["evidence_object_ids"], irrelevant["evidence_object_ids"])
            restored = copy.deepcopy(irrelevant["scene_graph"])
            restored["style"]["background"] = original["scene_graph"]["style"]["background"]
            self.assertEqual(restored, original["scene_graph"])

    def test_reject_corrupt_record_and_image(self):
        path = self.root / "samples.jsonl"
        original = path.read_bytes()
        try:
            rows = copy.deepcopy(self.rows)
            rows[0]["metadata"]["answer"] = "wrong"
            write_rows(path, rows)
            with self.assertRaisesRegex(ValueError, "differs"):
                validate_dataset(self.root)
        finally:
            path.write_bytes(original)
        image = self.root / self.rows[0]["image_path"]
        pixels = image.read_bytes()
        try:
            image.write_bytes(b"broken png")
            with self.assertRaisesRegex(ValueError, "checksum"):
                validate_dataset(self.root)
        finally:
            image.write_bytes(pixels)

    def test_reject_missing_group_and_changed_plan(self):
        path = self.root / "samples.jsonl"
        saved = path.read_bytes()
        try:
            write_rows(path, self.rows[:-3])
            with self.assertRaisesRegex(ValueError, "incomplete"):
                validate_dataset(self.root)
        finally:
            path.write_bytes(saved)
        path = self.root / "generation_plan.jsonl"
        saved = path.read_bytes()
        try:
            entries = read_rows(path)
            entries[0]["split"] = "test_style"
            write_rows(path, entries)
            with self.assertRaisesRegex(ValueError, "plan"):
                validate_dataset(self.root)
        finally:
            path.write_bytes(saved)

    def test_reject_split_and_text_gold_contamination(self):
        for relative in ("splits/train.jsonl", "text_only/train.jsonl"):
            path = self.root / relative
            saved = path.read_bytes()
            try:
                entries = read_rows(path)
                entries[0]["answer"] = "leaked"
                write_rows(path, entries)
                with self.assertRaisesRegex(ValueError, "view changed"):
                    validate_dataset(self.root)
            finally:
                path.write_bytes(saved)
        rows = copy.deepcopy(self.rows)
        rows[0]["split"] = "test_iid"
        with self.assertRaisesRegex(ValueError, "group leaks"):
            audit_rows(rows)

    def test_rebuild_without_source_images_and_no_overwrite(self):
        source = Path(self.temp.name) / "manifest_only"
        source.mkdir()
        for filename in ("run.json", "samples.jsonl", "generation_plan.jsonl"):
            (source / filename).write_bytes((self.root / filename).read_bytes())
        target = Path(self.temp.name) / "rebuilt"
        rebuild_dataset(source, target)
        self.assertEqual((target / "samples.jsonl").read_bytes(), (self.root / "samples.jsonl").read_bytes())
        for row in self.rows:
            self.assertEqual((target / row["image_path"]).read_bytes(), (self.root / row["image_path"]).read_bytes())
        with self.assertRaises(FileExistsError):
            generate_dataset(Stage3Config(num_base_samples=80), self.root)

    def test_cpu_priors_do_not_fit_heldout_answers(self):
        # 所有测试答案改成训练未见的值，两个训练先验的测试准确率必须变成 0。
        rows = copy.deepcopy(self.rows)
        for row in rows:
            if row["split"] != "train":
                row["answer"] = "unseen-answer"
        report = text_priors(rows)
        for split in report["splits"].values():
            for metric in split.values():
                self.assertEqual(metric["train_majority_accuracy"], 0)
                self.assertEqual(metric["question_lookup_accuracy"], 0)


if __name__ == "__main__":
    unittest.main()
