"""证据应是所需对象集合，不应把干扰对象一并列出。"""

import unittest

from data_engine.generators.evidence import extract_evidence


class EvidenceExtractorTests(unittest.TestCase):
    def test_count_excludes_similar_distractors(self):
        scene = {"objects": [
            {"id": "obj_9", "kind": "shape", "shape": "circle", "color": "red"},
            {"id": "obj_1", "kind": "shape", "shape": "triangle", "color": "red"},
            {"id": "obj_7", "kind": "shape", "shape": "circle", "color": "blue"},
            {"id": "obj_4", "kind": "shape", "shape": "circle", "color": "red"}]}
        self.assertEqual(extract_evidence(scene, [{"op": "filter", "shape": "circle", "color": "red"},
                                                 {"op": "count"}]), ["obj_4", "obj_9"])

    def test_spatial_needs_both_objects_only(self):
        scene = {"objects": [{"id": "obj_9", "position": [10, 10]},
                             {"id": "obj_1", "position": [20, 10]},
                             {"id": "obj_3", "position": [20, 20]}]}
        program = [{"op": "relative_position", "subject_id": "obj_9", "reference_id": "obj_1"}]
        self.assertEqual(extract_evidence(scene, program), ["obj_1", "obj_9"])

    def test_angle_needs_known_measurement_and_straight_line(self):
        scene = {"objects": [{"id": "angle_8", "kind": "angle", "degrees": 115},
                             {"id": "angle_3", "kind": "target_angle"},
                             {"id": "line_4", "kind": "straight_line"}],
                 "relations": {"type": "supplementary", "known_id": "angle_8",
                               "line_id": "line_4", "target_id": "angle_3"}}
        program = [{"op": "read_angle", "object_id": "angle_8"},
                   {"op": "supplement", "line_id": "line_4", "target_id": "angle_3"}]
        self.assertEqual(extract_evidence(scene, program), ["angle_8", "line_4"])
