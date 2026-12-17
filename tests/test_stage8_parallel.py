"""Regression checks for the stage-eight paired rollout adapter."""
import json
from pathlib import Path
import unittest
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts/stage7_formal"))
from group_reward import offline_batch
from parallel_check import check_scores, check_manifest
from formal_hook import training_stats, ZERO
from group_budget import budget_source
from rewards.offline_cases import fresh_triple
from training.verl_reward import score_response


class PairedRolloutTests(unittest.TestCase):
    def setUp(self):
        self.triple = [dict(r,split="train") for r in fresh_triple(2026111121)]

    def test_grouped_methods_and_reordered_audit(self):
        records = check_scores(self.triple)
        for method in ("B3","B4","M1","M2"):
            data = []
            for r, score in zip(records, offline_batch(records, method, 4), strict=True):
                gold = json.loads(r["gts"])
                base = score_response(gold,r["output"],r["body_tokens"],False,"B4")
                data.append(dict(r, **(base | score), variant=gold["variant"],counterfactual_group=gold["counterfactual_group"],
                                 response_tokens=10,visual_tokens=3,text_prompt_tokens=4))
            result = training_stats(data, method, ZERO)
            self.assertEqual(result["totals"]["tokens"],120)
            self.assertEqual(result["metrics"]["signal/variable_cf_groups"],3)
            self.assertEqual(result["metrics"]["overview/active_groups"],3)
            data[0]["score"] += 0.25
            with self.assertRaises(ValueError):
                training_stats(data, method, ZERO)

    def test_integrity(self):
        check_manifest(self.triple,"train")
        with self.assertRaises(ValueError):
            check_manifest(self.triple[:-1],"train")
        with self.assertRaises(ValueError):
            check_manifest([dict(r,parent_sample_id="other") for r in self.triple],"train")

    def test_budget_branch(self):
        src = ("    def fit(self):\n        for a in [1]:\n            if a:\n"
               "                is_last_step = False\n                self._log_rollout_data()\n"
               "                # validate\n                if is_last_step:\n                    self._save_checkpoint()\n"
               "                if is_last_step:\n                    return True\n")
        namespace = {}
        exec(budget_source(src),namespace)
        class Runner:
            def _log_rollout_data(self):
                self._group_budget_reached = self.at_limit
            def _save_checkpoint(self):
                self.saved = True
        for at_limit in (False,True):
            r = Runner()
            r.at_limit = at_limit
            self.assertEqual(bool(namespace["fit"](r)),at_limit)
            self.assertEqual(getattr(r,"saved",False),at_limit)


if __name__ == "__main__":
    unittest.main()
