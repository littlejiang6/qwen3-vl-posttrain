"""Independent component tests and hand-calculated rollout rankings."""

import unittest

from evaluation.count_evidence import count_terms, subtotal_diagnostics
from evaluation.parse_output import parse_output
from rewards.offline_cases import completion, constructed_cases, fresh_triple
from rewards.answer_reward import answer_reward
from rewards.counterfactual_reward import counterfactual_reward
from rewards.evidence_reward import evidence_reward
from rewards.format_reward import format_reward
from rewards.length_reward import overlong_penalty
from rewards.scoring import score_completion, score_rollouts


def manifest():
    rows = []
    for kind, gold in (("original", "3"), ("relevant", "4"), ("irrelevant", "3")):
        rows.append({"sample_id": kind, "parent_sample_id": None if kind == "original" else "original",
                     "counterfactual_group": "g", "variant": kind, "question": "How many?", "split": "train",
                     "task_family": "count_by_color_shape", "answer": gold, "evidence_object_ids": ["a", "b", "c"],
                     "object_regions": list("abcdefghijklmnopqrst")})
    return rows


def item(row, answer, *, index=0, evidence=("a", "b", "c")):
    return {"sample_id": row["sample_id"], "rollout_index": index, "response": completion(evidence, "Count.", answer),
            "token_length": 40, "truncated": False}


class ComponentTests(unittest.TestCase):
    def test_answer_exact_tolerance_boundary_fractions_and_labels(self):
        def value(pred, gold, **kwargs):
            parsed = parse_output(completion(["a"], "reason", pred))
            return answer_reward(parsed, gold, ordered=True, truncated=False, **kwargs)
        for pred, gold in (("3.001", "3"), ("2.999", "3"), ("1/2", "0.5"), ("LEFT", "left")):
            self.assertEqual(value(pred, gold), 1)
        for pred in ("3.00101", "2.99899", "1/0", "3 or 4", "NaN", ""):
            self.assertEqual(value(pred, "3"), 0)
        self.assertEqual(value("3个", "3", task_family="count_by_color_shape"), 1)
        self.assertEqual(value("3kg", "3", task_family="count_by_color_shape"), 0)
        self.assertEqual(value("3°", "3", task_family="supplementary_angle"), 1)
        self.assertEqual(value("3cm", "3毫米"), 0)

    def test_evidence_prf_unknown_missing_and_overcomplete(self):
        source = manifest()[0]
        def score(ids, visible=source["object_regions"]):
            return evidence_reward(parse_output(completion(ids, "reason", "3")), ["a", "b", "c"], visible, ordered=True)
        partial = score(["a", "missing"])
        self.assertEqual(partial["unknown_evidence_ids"], ["missing"])
        self.assertEqual(partial["evidence_precision"], 0.5)
        self.assertAlmostEqual(partial["evidence_recall"], 1/3)
        self.assertAlmostEqual(partial["evidence_reward"], 0.4)
        all_ids = score(source["object_regions"])
        self.assertAlmostEqual(all_ids["evidence_f1"], 6/23)
        self.assertEqual(all_ids["evidence_reward"], 0)
        near_all = score(source["object_regions"][:-1])
        self.assertAlmostEqual(near_all["evidence_reward"], 1/17)
        self.assertLess(near_all["evidence_reward"], near_all["evidence_f1"])
        self.assertEqual(score(["a", "b", "c"], ["a", "b", "c"])["evidence_reward"], 1)
        repeated = score(["a", "b", "c", "a"])
        self.assertEqual(repeated["evidence_f1"], 1)
        self.assertEqual(repeated["evidence_reward"], 0)
        self.assertEqual(score([])["evidence_reward"], 0)

    def test_counterfactual_truth_table_and_numeric_agreement(self):
        base, rel, irr = manifest()
        def scored(source, answer):
            return score_completion(source, completion(["a"], "reason", answer), token_length=30, truncated=False)
        for a, b, expected in (("3", "4", 1), ("3", "8", .25), ("9", "4", .25), ("9", "9", 0)):
            self.assertEqual(counterfactual_reward(scored(base, a), scored(rel, b)), expected)
        for a, b, expected in (("3", "3.0", 1), ("3", "4", 0), ("4", "4", 0), ("2.999", "3.001", 0)):
            self.assertEqual(counterfactual_reward(scored(base, a), scored(irr, b)), expected)
        for changed in ({"rollout_index": 1}, {"counterfactual_group": "elsewhere"}, {"parent_sample_id": "elsewhere"},
                        {"gold_answer": "3"}, {"split": "test"}, {"question": "different"}):
            with self.assertRaises(ValueError):
                counterfactual_reward(scored(base, "3"), {**scored(rel, "4"), **changed})

    def test_format_full_partial_and_empty(self):
        for text, ordered, expected in ((completion(["x"], "wrong", "wrong"), True, 1),
                ("<answer>3</answer>", True, .25), ("<evidence>a</evidence><answer>3</answer>", True, .5),
                (completion([], "", ""), True, 0), ("no tags", False, 0)):
            self.assertEqual(format_reward(parse_output(text), ordered=ordered), expected)

    def test_length_uses_only_excess_tokens_and_saturates(self):
        for length, expected in ((0, 0), (256, 0), (512, 0), (513, 1/256), (640, .5), (768, 1), (10000, 1)):
            self.assertEqual(overlong_penalty(length), expected)
        for invalid in (-1, True, None, 2.8):
            with self.assertRaises(ValueError):
                overlong_penalty(invalid)
        with self.assertRaises(ValueError):
            overlong_penalty(600, ramp=0)


class ProtocolTests(unittest.TestCase):
    def test_separator_only_evidence_receives_partial_format_reward(self):
        row = manifest()[0]
        text = "<evidence>,，;；、</evidence><analysis>Count.</analysis><answer>3</answer>"
        for truncated, expected_answer in ((False, 1), (True, 0)):
            with self.subTest(truncated=truncated):
                score = score_completion(row, text, token_length=32, truncated=truncated)
                self.assertFalse(score["format_valid"])
                self.assertEqual(score["errors"], ["empty_evidence"])
                self.assertEqual(score["format_reward"], 0.5)
                self.assertEqual(score["evidence_reward"], 0)
                self.assertEqual(score["answer_reward"], expected_answer)

    def test_answer_scope_missing_duplicate_nested_outside_and_truncation(self):
        row = manifest()[0]
        def score(text, truncated=False):
            return score_completion(row, text, token_length=32, truncated=truncated)
        self.assertEqual(score("<answer>3</answer>")["answer_reward"], 1)
        for bad in (None, "", "<evidence>", "<analysis>3</analysis>", "<analysis><answer>3</answer></analysis>",
                    "<answer>3</answer> or 4", "<answer>3</answer><answer>4</answer>",
                    "<analysis>3</analysis><answer>4</answer>", "<answer>3"):
            self.assertEqual(score(bad)["answer_reward"], 0)
        partial = score("<answer>3</answer>", truncated=True)
        self.assertTrue(partial["truncated"])
        self.assertEqual(partial["answer_reward"], 0)
        self.assertLess(partial["format_reward"], 1)

    def test_experiment_weights_and_original_pair_assignment(self):
        rows = manifest()
        inputs = [item(row, "3") for row in rows] + [item(row, "9", index=1) for row in rows]
        inputs.reverse()
        for method, expected in (("B3", 1), ("B4", 1.05), ("M1", 1.35), ("M2", 1.475)):
            scores = score_rollouts(rows, inputs, method=method)
            self.assertEqual([(s["sample_id"], s["rollout_index"]) for s in scores],
                             [(c["sample_id"], c["rollout_index"]) for c in inputs])
            self.assertAlmostEqual(scores[-1]["total_reward"], expected)
            if method == "M2":
                self.assertEqual(scores[-1]["pair_rewards"], {"relevant": .25, "irrelevant": 1})
                self.assertEqual([s["counterfactual_reward"] for s in scores], [0, 0, 0, 1, .25, .625])
        long = {**inputs[-1], "token_length": 900}
        self.assertEqual(score_rollouts(rows, [long], method="B3")[0]["total_reward"], 1)
        self.assertAlmostEqual(score_rollouts(rows, [long], method="B4")[0]["total_reward"], .95)

    def test_incomplete_or_duplicate_inputs_cannot_silently_pair(self):
        rows = manifest()
        a, b, c = [item(row, row["answer"]) for row in rows]
        self.assertEqual(score_rollouts(rows[:2], [b, a], method="M2")[0]["counterfactual_reward"], 1)
        for inputs in ([a, b], [a, b, b, c], [a, {**b, "rollout_index": 1}, c], [{**a, "sample_id": "missing"}]):
            with self.assertRaises(ValueError):
                score_rollouts(rows, inputs, method="M2")
        with self.assertRaises(ValueError):
            score_rollouts([*rows, rows[0]], [a], method="B3")

    def test_balanced_omissions_and_subtotal_diagnostics(self):
        sample = fresh_triple(2026111121)[0]
        terms = count_terms(sample["scene_graph"])
        cases = constructed_cases(sample)
        for case, expected in (("correct", (True, True)), ("wrong_subtotals", (False, False)),
                ("balanced_omission", (False, False)), ("honest_undercount", (True, False)),
                ("both_wrong", (None, False))):
            parsed = parse_output(cases[case])
            d = subtotal_diagnostics(sample, parsed, terms)
            self.assertEqual((d["selected_supports_reported"], d["complete_and_supported"]), expected)
            if case in ("honest_undercount", "balanced_omission"):
                a, b = d["selected_subtotals"]
                self.assertEqual(str(a - b), sample["answer"])
