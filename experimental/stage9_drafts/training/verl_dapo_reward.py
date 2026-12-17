"""Reuse verified identities/components; apply DAPO length shaping exactly once."""
from rewards.dapo_scoring import METHODS, dapo_score
from training.verl_reward import Stage7RewardManager


class Stage7DAPORewardManager(Stage7RewardManager):
    def __init__(self, tokenizer, num_examine, compute_score, reward_fn_key, method, eos_ids,
                 max_response_length=256, buffer_length=64, penalty_factor=1.0):
        if method not in METHODS:
            raise ValueError("Stage-seven DAPO supports D3/D4 only")
        super().__init__(tokenizer, num_examine, compute_score, reward_fn_key, "B3", eos_ids)
        self.dapo_method = method
        self.length_config = dict(max_response_length=max_response_length,
                                  buffer_length=buffer_length, penalty_factor=penalty_factor)

    def __call__(self, data, return_dict=False):
        result = super().__call__(data, return_dict=True)
        extra = result["reward_extra_info"]
        extra["task_reward"], extra["dapo_length_reward"] = [], []
        for i in range(len(data)):
            scores = dapo_score(extra["answer_reward"][i], extra["format_reward"][i],
                                extra["response_tokens"][i], self.dapo_method, **self.length_config)
            extra["score"][i] = scores["score"]
            for key in ("task_reward", "dapo_length_reward"):
                extra[key].append(scores[key])
            item = data[i]
            width = item.batch["prompts"].numel()
            valid = item.batch["attention_mask"][width:].bool().nonzero().flatten()
            result["reward_tensor"][i].zero_()
            result["reward_tensor"][i, valid[-1]] = scores["score"]
        # Legacy overlong_penalty stays diagnostic only. No second length deduction.
        return result if return_dict else result["reward_tensor"]
