"""Regressions for the single-separator derivation and free-generation diagnostics."""

import copy
import unittest

from data_engine.stage3.program import execute
from evaluation.parse_output import parse_output
from scripts.prepare_round2_sft import count_analysis
from scripts.prepare_round4_ordered_sft import ordered_ids
from scripts.prepare_round5_linebreak_sft import rewritten_target
from scripts.round5_linebreak.score import count_detail


class Round5LinebreakTests(unittest.TestCase):
    def setUp(self):
        self.scene = {"objects": [{"id": "o0", "kind": "region", "name": "left", "bbox": [0, 0, 100, 100]}],
            "program": {"op": "sub", "left": {"op": "count", "region": "o0", "color": "red", "shape": "triangle"},
                        "right": {"op": "count", "region": "o0", "color": "blue", "shape": "circle"}}}
        for oid, color, shape in (("o10", "red", "triangle"), ("o2", "red", "triangle"),
                                  ("o3", "blue", "circle"), ("o4", "blue", "circle"), ("o5", "blue", "circle")):
            self.scene["objects"].append(dict(id=oid, kind="shape", color=color, shape=shape, position=[50, 50]))
        answer, evidence = execute(self.scene)
        self.source = dict(scene_graph=self.scene, answer=answer, evidence_object_ids=evidence)
        self.row = dict(sample_id="fixture", difficulty=4, task_family="count_by_color_shape",
            target="<evidence>\n" + ", ".join(ordered_ids(self.scene)) + "\n</evidence>\n<analysis>\n"
                   + count_analysis(self.scene) + "\n</analysis>\n<answer>\n" + answer + "\n</answer>")

    def record(self, target):
        parsed = parse_output(target)
        return dict(parsed=parsed, exact_match=parsed["answer"] == self.source["answer"],
            evidence_exact_match=set(parsed["evidence"]) == set(self.source["evidence_object_ids"]),
            format_valid=parsed["parse_success"], evidence_f1=1.0,
            inference_record={"response": target, "metrics": {"truncated": False}})

    def test_changes_only_category_separator_and_preserves_frame_comma(self):
        before = copy.deepcopy(self.row)
        target, audit = rewritten_target(self.row, self.source)
        self.assertEqual(self.row, before)
        self.assertEqual(target, self.row["target"].replace("o2, o3", "o2\no3"))
        self.assertTrue(target.startswith("<evidence>\no0, o10, o2\no3, o4, o5\n"))
        self.assertEqual(audit["subtotals"], [2, 3])
        self.assertEqual(parse_output(target)["evidence"], ordered_ids(self.scene))

    def test_detects_actual_class_boundary_and_retains_subtotal_denominator(self):
        target, _ = rewritten_target(self.row, self.source)
        detail = count_detail(self.record(target), self.source)
        self.assertTrue(detail["correctly_split"])
        self.assertTrue(detail["subtotals_correct"])
        self.assertTrue(detail["subtotals_readable"])
        wrong_boundary = target.replace("o2\no3", "o2, o3").replace("o3, o4", "o3\no4")
        self.assertFalse(count_detail(self.record(wrong_boundary), self.source)["correctly_split"])
        no_subtotals = target.replace(count_analysis(self.scene), "依据图像作答。")
        self.assertIsNone(count_detail(self.record(no_subtotals), self.source)["subtotals_correct"])

    def test_selected_shapes_and_answer_are_scored_independently(self):
        target, _ = rewritten_target(self.row, self.source)
        target = target.replace("o10, ", "")
        detail = count_detail(self.record(target), self.source)
        self.assertTrue(detail["answer_correct"])
        self.assertFalse(detail["evidence_exact"])
        self.assertTrue(detail["correct_answer_unsupported_by_selected_shapes"])
        self.assertEqual(detail["selected_shapes_answer"], "-2")

    def test_rejects_parent_evidence_that_is_already_reordered(self):
        self.row["target"] = self.row["target"].replace("o10, o2", "o2, o10")
        with self.assertRaisesRegex(ValueError, "round-four count order"):
            rewritten_target(self.row, self.source)

    def test_empty_predicted_evidence_in_global_count_remains_scorable(self):
        self.scene["objects"] = self.scene["objects"][1:]
        for node in (self.scene["program"]["left"], self.scene["program"]["right"]):
            node.pop("region")
        self.source["answer"], self.source["evidence_object_ids"] = execute(self.scene)
        target = "<evidence>\n\n</evidence>\n<analysis>\n无法确定\n</analysis>\n<answer>\n-1\n</answer>"
        detail = count_detail(self.record(target), self.source)
        self.assertEqual(detail["selected_shapes_answer"], "0")
        self.assertFalse(detail["format_valid"])
        self.assertFalse(detail["selected_shapes_support_gold"])


if __name__ == "__main__":
    unittest.main()
