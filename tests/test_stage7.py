"""Regression checks for response masking, multimodal identity and independent RL runs."""
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import unittest

from scripts.audit_stage7 import audit_step
from training.stage7 import token_digest
from training.train_grpo import launch_args
from training.verl_reward import Stage7RewardManager

try:
    import torch
except ImportError:
    torch = None


class Stage7Tests(unittest.TestCase):
    def test_independent_methods(self):
        a = launch_args("B3", Path("/work"), 500, None)
        b = launch_args("B4", Path("/work"), 500, None)
        self.assertEqual(a, [arg.replace("B4", "B3") for arg in b])
        self.assertIn('trainer.resume_mode="disable"', a)

    @unittest.skipUnless(torch is not None, "torch required for response tensor checks")
    def test_reordered_rewards_eos_at_limit_and_right_padding(self):
        pixels = torch.zeros(3)
        prompt = [5, 6]
        response = "<evidence>o1</evidence><analysis>one</analysis><answer>1</answer>"
        tokenizer = SimpleNamespace(decode=lambda *a, **k: response, encode=lambda *a, **k: [3]*8)
        items = []
        for i, (count, ends, gold_answer) in enumerate([(256, True, "1"), (256, False, "2"), (4, True, "1")]):
            gold = dict(sample_id=str(i), split="train", variant="original", counterfactual_group=str(i),
                        question="how many?", answer=gold_answer, task_family="count_by_color_shape",
                        evidence_object_ids=["o1"], object_regions=["o1"])
            info = dict(sample_id=str(i), prompt_sha256=token_digest(prompt), visual_tokens=1,
                        pixels_sha256=sha256(pixels.numpy().tobytes()).hexdigest())
            ids = [3]*(count-1) + [9 if ends else 3] + [9]*(256-count)
            items.append(SimpleNamespace(batch=dict(prompts=torch.tensor([0]+prompt), responses=torch.tensor(ids),
                        attention_mask=torch.tensor([0,1,1]+[1]*count+[0]*(256-count))),
                        non_tensor_batch=dict(extra_info=info, reward_model={"ground_truth":json.dumps(gold)},
                        multi_modal_inputs={"pixel_values": pixels}, generated_uid=str(i), uid=str(i),
                        generated_sample_id=str(i), completion_id=f"completion{i}")))
        class Batch(list):
            @property
            def batch(self):
                return {"responses": torch.stack([item.batch["responses"] for item in self])}
        batch = Batch(reversed(items))
        manager = Stage7RewardManager(tokenizer, 0, None, "data_source", "B3", [9])
        result = manager(batch, return_dict=True)
        self.assertEqual(result["reward_extra_info"]["truncated"], [False, True, False])
        self.assertEqual(result["reward_tensor"].nonzero().tolist(), [[0,3],[2,255]])
        records = [dict(gts=item.non_tensor_batch["reward_model"]["ground_truth"], output=response,
                        **{k:v[i] for k,v in result["reward_extra_info"].items()}) for i,item in enumerate(batch)]
        self.assertEqual(audit_step(records, "B3", 1)["groups"], 3)
        with self.assertRaises(ValueError):
            audit_step(records+records, "B3", 1)
        batch[0].non_tensor_batch["generated_sample_id"] = "different"
        with self.assertRaisesRegex(ValueError, "identity"):
            manager(batch)


if __name__ == "__main__":
    unittest.main()
