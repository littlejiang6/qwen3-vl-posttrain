import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from collections import Counter

from scripts import stage10, stage10_pilot360 as pilot


def fixture():
    rows = []
    for split in pilot.GROUP_QUOTAS:
        for family in ("count", "spatial", "angle", "arithmetic"):
            for i in range(8):
                group = f"{split}-{family}-{i}"
                for variant, answer in (("original", "2"), ("irrelevant", "2"), ("relevant", "3")):
                    rows.append(dict(sample_id=f"{group}-{variant}", counterfactual_group=group,
                                     split=split, task_family=family, variant=variant, answer=answer,
                                     question="Count", image_path="test.png", difficulty=1,
                                     evidence_object_ids=["a"], object_regions={"a": {}}))
    return rows


class Pilot360Tests(unittest.TestCase):
    def test_sample_is_deterministic_and_stratified(self):
        gold = fixture()
        selected = pilot.select_groups(gold)
        self.assertEqual({r["sample_id"] for r in selected},
                         {r["sample_id"] for r in pilot.select_groups(list(reversed(gold)))})
        originals = [r for r in selected if r["variant"] == "original"]
        self.assertEqual(len(selected), 180)
        self.assertEqual(Counter(r["split"] for r in originals), pilot.GROUP_QUOTAS)
        self.assertEqual(set(Counter(r["task_family"] for r in originals).values()), {15})

    def test_interrupted_run_then_paired_scoring(self):
        gold = pilot.select_groups(fixture())
        samples = [SimpleNamespace(sample_id=r["sample_id"]) for r in gold]
        answers = {r["sample_id"]: r["answer"] for r in gold}
        calls = Counter()
        fail_once = [True]
        def engine_for(arm, *args):
            embed = SimpleNamespace(linear_patch_calls=0)
            def infer(sample):
                sid = sample.sample_id
                if arm == "B1" and sid == samples[1].sample_id and fail_once:
                    fail_once.pop()
                    raise RuntimeError("simulated interruption")
                calls[arm, sid] += 1
                embed.linear_patch_calls += 1
                answer = "9" if arm == "B1" and sid == samples[0].sample_id else answers[sid]
                return dict(sample_id=sid, status="ok", prompt="count", image_path="test.png",
                            metrics=dict(latency_seconds=2, input_tokens=150, output_tokens=29),
                            response=f"<evidence>a</evidence><analysis>x</analysis><answer>{answer}</answer>")
            return SimpleNamespace(config={"runtime": {}}, model=embed, infer=infer)
        with TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()), \
                patch.dict("sys.modules", torch=Mock()), patch.object(stage10, "engine_for", side_effect=engine_for), \
                patch.object(pilot, "patch_model", side_effect=lambda model: model):
            root = Path(work)
            args = (stage10, root, root, samples, None, None, {"runtime":{"seed":42}}, None)
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                pilot.predict(*args, "test")
            probe = pilot.probe_gold(gold)
            probe_ids = {r["sample_id"] for r in probe}
            self.assertEqual(len(probe_ids), 6)
            probe_args = (*args[:3], [s for s in samples if s.sample_id in probe_ids], *args[4:])
            pilot.predict(*probe_args, "test", export=False)
            self.assertFalse((root/"predictions/B1/predictions.jsonl").exists())
            reference = {}
            for arm in pilot.ARMS:
                for sid in probe_ids:
                    row = stage10.read(root/"predictions"/arm/"rows"/(sid+".json"))
                    row["metrics"]["latency_seconds"] = 20
                    reference[arm,sid] = row
            settings = dict(seed=42, bootstrap_samples=25, numeric_atol=0, numeric_rtol=0)
            pilot.compare_probe(stage10, root, probe, reference, settings, "test")
            audit = stage10.read(root/"scores/projection-probe.json")
            self.assertEqual(audit["models"]["M2"]["generate_speedup"], 10)
            pilot.predict(*args, "test")
            self.assertEqual(len(calls), 360)
            self.assertEqual(set(calls.values()), {1})
            with self.assertRaises(ValueError):
                pilot.predict(*args, "different")
            result = pilot.score(stage10, root, gold, settings, "test")
            overall = result["subsets"]["all"]
            self.assertEqual((overall["groups"], overall["rows_per_model"]), (60, 180))
            self.assertEqual((overall["wrong_to_correct"], overall["identical_response_count"]), (1, 179))
            self.assertAlmostEqual(overall["M2_minus_B1"]["original_accuracy"]["estimate"], 1/60)
            self.assertEqual(result, json.loads((root/"scores/paired-image.json").read_bytes()))
