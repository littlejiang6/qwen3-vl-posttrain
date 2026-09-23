"""完整磁盘往返、推理兼容性、复现及损坏检测。"""

import json
import tempfile
import unittest
from pathlib import Path

from data_engine.config import GeneratorConfig, load_config
from data_engine.dataset import generate_dataset, validate_dataset
from evaluation.run_inference import load_manifest


class SerializationTests(unittest.TestCase):
    def test_reproducible_dataset_and_inference_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / 'first', Path(directory) / 'second'
            config = GeneratorConfig(num_base_samples=10)
            report = generate_dataset(config, first)
            generate_dataset(config, second)
            self.assertEqual(report['sample_count'], 30)
            self.assertEqual(report['group_count'], 10)
            self.assertEqual((first / 'samples.jsonl').read_bytes(), (second / 'samples.jsonl').read_bytes())
            for image in (first / 'images').glob('*.png'):
                self.assertEqual(image.read_bytes(), (second / 'images' / image.name).read_bytes())
            samples = load_manifest(first / 'samples.jsonl')
            self.assertEqual(len(samples), 30)
            for sample in samples:
                self.assertTrue(sample.image_path.is_file())
                self.assertIn('answer', sample.metadata)
                self.assertIn('evidence_object_ids', sample.metadata)
            self.assertEqual(json.loads((first / 'run.json').read_text())['status'], 'completed')
            with self.assertRaises(FileExistsError):
                generate_dataset(config, first)

    def test_corrupted_records_images_and_orphan_images_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'dataset'
            generate_dataset(GeneratorConfig(num_base_samples=1), root)
            manifest = root / 'samples.jsonl'
            original = manifest.read_text(encoding='utf-8')
            rows = [json.loads(line) for line in original.splitlines()]
            rows[0]['metadata']['answer'] = 'wrong'
            manifest.write_text('\n'.join(json.dumps(row) for row in rows) + '\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'metadata'):
                validate_dataset(root)
            manifest.write_text(original, encoding='utf-8')
            orphan = root / 'images' / 'orphan.png'
            orphan.write_bytes(b'orphan')
            with self.assertRaisesRegex(ValueError, 'one-to-one'):
                validate_dataset(root)
            orphan.unlink()
            image = root / rows[0]['image_path']
            image.write_bytes(b'broken png')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                validate_dataset(root)

    def test_config_rejects_unknown_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.yaml'
            path.write_text('num_samples: 100\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Unknown'):
                load_config(path)

    def test_missing_whole_group_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'dataset'
            generate_dataset(GeneratorConfig(num_base_samples=2), root)
            path = root / 'samples.jsonl'
            rows = path.read_text(encoding='utf-8').splitlines()
            path.write_text('\n'.join(rows[:3]) + '\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                validate_dataset(root)
