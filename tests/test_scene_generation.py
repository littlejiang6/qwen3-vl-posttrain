"""场景可复现性、几何约束及配置边界。"""

import random
import unittest
from dataclasses import replace

from data_engine.config import GeneratorConfig, TASK_FAMILIES
from data_engine.generators.scenes import generate_scene
from data_engine.scene_graph.schema import validate_scene


class SceneGenerationTests(unittest.TestCase):
    def test_many_seeds_and_difficulties_are_valid(self):
        config = GeneratorConfig()
        for family in TASK_FAMILIES:
            for seed in range(100):
                for difficulty in (1, 2):
                    scene = generate_scene(family, seed, difficulty, config)
                    validate_scene(scene)
                    self.assertEqual(len({obj['id'] for obj in scene['objects']}), len(scene['objects']))

    def test_reproducible_without_changing_global_rng(self):
        state = random.getstate()
        config = GeneratorConfig()
        a = generate_scene(TASK_FAMILIES[0], 42, 2, config)
        self.assertEqual(a, generate_scene(TASK_FAMILIES[0], 42, 2, config))
        self.assertNotEqual(a, generate_scene(TASK_FAMILIES[0], 43, 2, config))
        self.assertEqual(state, random.getstate())

    def test_invalid_config_is_rejected(self):
        for change in ({"seed": True}, {"num_base_samples": 0}, {"num_base_samples": 2001},
                       {"task_families": ()}, {"task_families": ("unknown",)},
                       {"difficulties": (3,)}, {"width": 100}, {"font_size": 80},
                       {"noise_points": -1}, {"font_path": "missing-font.ttf"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(GeneratorConfig(), **change)

    def test_reject_duplicate_ids_and_overlap(self):
        scene = generate_scene(TASK_FAMILIES[1], 1, 1, GeneratorConfig())
        scene['objects'][1]['position'] = scene['objects'][0]['position'][:]
        with self.assertRaises(ValueError):
            validate_scene(scene)
        scene['objects'][1]['id'] = scene['objects'][0]['id']
        with self.assertRaises(ValueError):
            validate_scene(scene)
