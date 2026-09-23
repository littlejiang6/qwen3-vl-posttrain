"""用手写真值测试执行器，避免只比较生成器和执行器自身的结果。"""

import unittest

from data_engine.config import GeneratorConfig
from data_engine.generators.executor import execute_answer
from data_engine.generators.questions import generate_question
from data_engine.generators.scenes import generate_scene


class AnswerExecutorTests(unittest.TestCase):
    def test_count_filters_both_color_and_shape_including_zero(self):
        scene = {"objects": [
            {"id": "obj_8", "kind": "shape", "color": "red", "shape": "circle"},
            {"id": "obj_1", "kind": "shape", "color": "red", "shape": "square"},
            {"id": "obj_2", "kind": "shape", "color": "blue", "shape": "circle"},
            {"id": "obj_4", "kind": "shape", "color": "red", "shape": "circle"},
        ]}
        program = [{"op": "filter", "color": "red", "shape": "circle"}, {"op": "count"}]
        self.assertEqual(execute_answer(scene, program), "2")
        program[0]['color'] = 'green'
        self.assertEqual(execute_answer(scene, program), "0")

    def test_all_four_directions_and_ambiguous_positions(self):
        program = [{"op": "relative_position", "subject_id": "obj_8", "reference_id": "obj_2"}]
        for position, answer in (([0, 100], "left"), ([200, 100], "right"),
                                 ([100, 0], "above"), ([100, 200], "below")):
            scene = {"objects": [{"id": "obj_8", "position": position},
                                 {"id": "obj_2", "position": [100, 100]}]}
            self.assertEqual(execute_answer(scene, program), answer)
        for position in ([100, 100], [110, 120]):
            scene['objects'][0]['position'] = position
            with self.assertRaises(ValueError):
                execute_answer(scene, program)

    def test_supplementary_angle_115_is_65_and_bounds(self):
        scene = generate_scene("supplementary_angle", 42, 2, GeneratorConfig())
        question, program, _ = generate_question(scene)
        known = next(obj for obj in scene['objects'] if obj['kind'] == 'angle')
        for value, answer in ((115, "65"), (30, "150"), (150, "30"), (90, "90")):
            known['degrees'] = value
            self.assertEqual(execute_answer(scene, program), answer)
            self.assertNotIn(str(value), question)

    def test_unrecognized_program_is_rejected(self):
        with self.assertRaises(ValueError):
            execute_answer({"objects": [{"id": "obj_1"}]}, [{"op": "eval", "code": "1+1"}])
