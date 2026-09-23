"""三类任务反事实的答案关系、证据及干预范围。"""

import copy
import unittest

from data_engine.config import GeneratorConfig
from data_engine.dataset import generate_group
from data_engine.validators.samples import validate_counterfactual_group, validate_sample


class CounterfactualTests(unittest.TestCase):
    def test_relevant_changes_and_irrelevant_preserves_answer_across_seeds(self):
        for index in range(30):
            with self.subTest(index=index):
                group = generate_group(GeneratorConfig(), index)
                original, relevant, irrelevant = [item[0] for item in group]
                self.assertNotEqual(original['answer'], relevant['answer'])
                self.assertEqual(original['answer'], irrelevant['answer'])
                self.assertEqual(original['evidence_object_ids'], irrelevant['evidence_object_ids'])
                self.assertEqual(original['question'], relevant['question'])
                self.assertNotEqual(group[0][1].tobytes(), group[1][1].tobytes())
                validate_counterfactual_group([original, relevant, irrelevant])

    def test_rejects_incomplete_groups_and_wrong_parent(self):
        samples = [row for row, _ in generate_group(GeneratorConfig(), 0)]
        with self.assertRaises(ValueError):
            validate_counterfactual_group(samples[:2])
        samples[1]['parent_sample_id'] = 'unknown'
        with self.assertRaises(ValueError):
            validate_counterfactual_group(samples)

    def test_rejects_answer_preserving_extra_change(self):
        samples = [row for row, _ in generate_group(GeneratorConfig(), 0)]
        samples[1]['scene_graph']['style']['noise_seed'] += 1
        with self.assertRaises(ValueError):
            validate_counterfactual_group(samples)

    def test_rejects_wrong_answer_missing_or_excess_evidence(self):
        sample = generate_group(GeneratorConfig(), 1)[0][0]
        for field, value in (("answer", "incorrect"), ("evidence_object_ids", []),
                             ("evidence_object_ids", ["missing_id"]), ("question", "wrong question")):
            changed = copy.deepcopy(sample)
            changed[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_sample(changed)
