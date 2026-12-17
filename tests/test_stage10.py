"""Exercise the evaluation binding, interrupted prediction and same-ID paired scorer on CPU."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts import stage10


class Stage10Tests(unittest.TestCase):
    def test_pending_final_cannot_run(self):
        with TemporaryDirectory() as work:
            root=Path(work)
            stage10.write_json_atomic(root/"selection.pending.json",{"models":{"B3":{"awaiting_formal_run":str(root/"uncommitted")}}})
            with self.assertRaisesRegex(ValueError,"formal 500-step"):
                stage10.frozen(root,"run")

    def test_resume_and_paired_score(self):
        with TemporaryDirectory() as work:
            root=Path(work)
            stage10.write_json_atomic(root/"selection.json",{"fixture":True})
            gold=[dict(sample_id=v,variant=v,counterfactual_group="g",question="count",split="iid",
                       answer=a,evidence_object_ids=["a"],object_regions={"a":{}},task_family="count",
                       image_path="test.png",difficulty=1) for v,a in (("original","2"),("relevant","3"),("irrelevant","2"))]
            inputs={"image":[SimpleNamespace(sample_id=r["sample_id"]) for r in gold]}
            cfg={"runtime":{"seed":42}}
            calls=[]
            fail_once=[True]
            def factory(arm,*args):
                def predict(sample):
                    if arm=="B0" and sample.sample_id=="relevant" and fail_once:
                        fail_once.pop()
                        raise RuntimeError("simulated interruption")
                    calls.append((arm,sample.sample_id))
                    answer=next(r["answer"] for r in gold if r["sample_id"]==sample.sample_id)
                    if arm=="B0" and sample.sample_id=="original": answer="0"
                    return dict(sample_id=sample.sample_id,status="ok",response=f"<evidence>a</evidence><analysis>x</analysis><answer>{answer}</answer>")
                return SimpleNamespace(config={"runtime":{}},infer=predict)
            with patch.dict("sys.modules",torch=Mock()),patch.object(stage10,"engine_for",side_effect=factory):
                with self.assertRaisesRegex(RuntimeError,"simulated interruption"):
                    stage10.infer(root,["B0"],inputs,None,None,cfg,[None,None])
                stage10.infer(root,stage10.ARMS,inputs,None,None,cfg,[None,None])
                self.assertEqual(calls.count(("B0","original")),1)
                self.assertEqual(len(calls),21)
                stage10.write_json_atomic(root/"selection.json",{"fixture":"different"})
                with self.assertRaises(ValueError):
                    stage10.infer(root,["B0"],inputs,None,None,cfg,[None,None])
                stage10.write_json_atomic(root/"selection.json",{"fixture":True})
            cfg={"settings":{"seed":42,"bootstrap_samples":25,"numeric_atol":0,"numeric_rtol":0}}
            stage10.score(root,cfg,gold,inputs)
            pairs=json.loads((root/"scores/paired-image.json").read_bytes())
            self.assertEqual(pairs["B1 minus B0"]["pair_accuracy"]["estimate"],1)
            self.assertAlmostEqual(pairs["B1 minus B0"]["all_accuracy"]["estimate"],1/3)
            self.assertEqual(pairs["M2 minus M1"]["original_accuracy"]["estimate"],0)
