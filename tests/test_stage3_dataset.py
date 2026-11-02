"""发布配额、四种保留域、反事实作用范围、磁盘损坏及重建回归。"""

import copy
import hashlib
import io
import json
import random
import tempfile
import unittest
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

from data_engine.stage3.audit import audit_rows, text_priors
from data_engine.stage3.config import FAMILIES, Stage3Config, generation_plan
from data_engine.stage3.dataset import generate_dataset, read_rows, rebuild_dataset, validate_dataset, write_rows
from evaluation.run_inference import load_manifest


class Stage3PlanTests(unittest.TestCase):
    def test_training_extension_keeps_base_plan_and_training_distribution(self):
        base = generation_plan(Stage3Config())
        extended = generation_plan(Stage3Config(extra_train_groups=1200))
        self.assertEqual(extended[:len(base)], base)
        added = extended[len(base):]
        self.assertEqual(len(added), 1200)
        self.assertTrue(all(row["split"] == "train" for row in added))
        self.assertEqual(Counter((row["task_family"], row["difficulty"]) for row in added),
                         Counter((row["task_family"], row["difficulty"]) for row in base if row["split"] == "train"))
        self.assertEqual(len({row["seed"] for row in extended}), len(extended))
        self.assertEqual(len({row["group_id"] for row in extended}), len(extended))
        self.assertTrue(all(row["difficulty"] < 5 and row["parameter_regime"] == "id"
                            and row["style_id"] != "heldout_serif"
                            and row["template_id"] not in ("heldout_a", "heldout_b") for row in added))
        for extra in (-4, True, 1, 50000):
            with self.assertRaises(ValueError):
                Stage3Config(extra_train_groups=extra)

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

    def test_training_extension_preserves_all_heldout_bytes_and_rebuilds(self):
        target = Path(self.temp.name) / "extended"
        report = generate_dataset(Stage3Config(num_base_samples=80, extra_train_groups=48), target)
        self.assertEqual(report["splits"]["train"]["sample_count"], 288)
        self.assertEqual(report["cross_split_group_scene_image_leaks"], 0)
        self.assertEqual(read_rows(target / "samples.jsonl")[:len(self.rows)], self.rows)
        for folder in ("splits", "text_only"):
            for path in (self.root / folder).glob("*.jsonl"):
                if path.stem != "train":
                    self.assertEqual(path.read_bytes(), (target / folder / path.name).read_bytes())
        for row in self.rows:
            self.assertEqual((self.root / row["image_path"]).read_bytes(), (target / row["image_path"]).read_bytes())
        rebuilt = Path(self.temp.name) / "extended_rebuilt"
        rebuild_dataset(target, rebuilt)
        self.assertEqual((target / "samples.jsonl").read_bytes(), (rebuilt / "samples.jsonl").read_bytes())

    def test_related_and_unrelated_interventions(self):
        for i in range(0, len(self.rows), 3):
            original, relevant, irrelevant = self.rows[i:i + 3]
            self.assertNotEqual(original["answer"], relevant["answer"])
            self.assertEqual(original["answer"], irrelevant["answer"])
            self.assertEqual(original["evidence_object_ids"], irrelevant["evidence_object_ids"])
            restored = copy.deepcopy(irrelevant["scene_graph"])
            restored["style"]["background"] = original["scene_graph"]["style"]["background"]
            self.assertEqual(restored, original["scene_graph"])

    @contextmanager
    def reencoded_first_image(self, *, change_pixel=False, sync_hash=True):
        row = self.rows[0]
        image_path = self.root / row["image_path"]
        manifest_paths = [self.root / "samples.jsonl", self.root / "splits" / f"{row['split']}.jsonl"]
        originals = {path: path.read_bytes() for path in [image_path, *manifest_paths]}
        try:
            with Image.open(io.BytesIO(originals[image_path])) as image:
                if change_pixel:
                    image.putpixel((0, 0), (0, 0, 0))
                image.save(image_path, format="PNG", compress_level=0)
            self.assertNotEqual(image_path.read_bytes(), originals[image_path])
            if sync_hash:
                digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                for path in manifest_paths:
                    rows = read_rows(path)
                    for item in rows:
                        if item["sample_id"] == row["sample_id"]:
                            item["image_sha256"] = digest
                    write_rows(path, rows)
            yield
        finally:
            for path, data in originals.items():
                path.write_bytes(data)

    def test_pixel_validation_accepts_only_encoding_changes_and_keeps_manifests(self):
        with self.reencoded_first_image():
            manifest = (self.root / "samples.jsonl").read_bytes()
            with self.assertRaisesRegex(ValueError, "Record/group differs"):
                validate_dataset(self.root)
            report = validate_dataset(self.root, image_comparison="pixels")
            self.assertEqual(report["sample_count"], 240)
            self.assertEqual(report["image_validation"]["comparison"], "pixels")
            self.assertTrue(report["image_validation"]["saved_sha256_checked"])
            self.assertEqual((self.root / "samples.jsonl").read_bytes(), manifest)

    def test_pixel_validation_rejects_changed_pixels_even_with_updated_hash(self):
        with self.reencoded_first_image(change_pixel=True):
            with self.assertRaisesRegex(ValueError, "Image pixels differ"):
                validate_dataset(self.root, image_comparison="pixels")

    def test_pixel_validation_still_requires_original_file_checksum(self):
        with self.reencoded_first_image(sync_hash=False):
            with self.assertRaisesRegex(ValueError, "Image checksum differs from saved manifest"):
                validate_dataset(self.root, image_comparison="pixels")

    def test_pixel_validation_rejects_changed_object_regions(self):
        path = self.root / "samples.jsonl"
        original = path.read_bytes()
        try:
            rows = copy.deepcopy(self.rows)
            region = next(iter(rows[0]["object_regions"].values()))
            region["label_bbox"][0] += 1
            write_rows(path, rows)
            with self.assertRaisesRegex(ValueError, "Record/group differs"):
                validate_dataset(self.root, image_comparison="pixels")
        finally:
            path.write_bytes(original)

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
