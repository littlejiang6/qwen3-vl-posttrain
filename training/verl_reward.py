"""Single-turn B3/B4 reward manager for verl 0.7.0's DataProto interface."""
from collections import defaultdict
from hashlib import sha256
import json

from evaluation.inference_engine import completion_stop_metrics
from rewards.scoring import WEIGHTS, score_completion
from training.stage7 import RESPONSE_LIMIT, token_digest


def score_response(sample, response, token_length, truncated, method):
    if method not in ("B3", "B4"):
        raise ValueError(f"Unsupported stage-seven method: {method}")
    scores = score_completion(sample, response, token_length=token_length, truncated=truncated)
    result = {name: scores[name] for name in ("answer_reward", "format_valid", "format_reward",
                                               "evidence_f1", "overlong_penalty")}
    result["score"] = sum(weight * scores[name] for name, weight in WEIGHTS[method].items())
    return result


class Stage7RewardManager:
    def __init__(self, tokenizer, num_examine, compute_score, reward_fn_key, method, eos_ids):
        self.tokenizer = tokenizer
        self.method = method
        self.eos_ids = list(eos_ids)

    def __call__(self, data, return_dict=False):
        import torch
        reward = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        extra = defaultdict(list)
        for i in range(len(data)):
            item = data[i]
            meta = item.non_tensor_batch
            source = meta["extra_info"]
            gold = json.loads(meta["reward_model"]["ground_truth"])
            if (gold["sample_id"] != source["sample_id"] or gold["sample_id"] != meta["generated_sample_id"]
                    or str(meta["uid"]) != meta["generated_uid"]):
                raise ValueError("Rollout identity differs from its original prompt")
            mask = item.batch["attention_mask"].bool()
            width = item.batch["prompts"].numel()
            prompt = item.batch["prompts"][mask[:width]].tolist()
            if token_digest(prompt) != source["prompt_sha256"]:
                raise ValueError(f"Rollout prompt/image-token mismatch: {gold['sample_id']}")
            pixels = meta["multi_modal_inputs"]["pixel_values"].detach().cpu().float().contiguous()
            if sha256(pixels.numpy().tobytes()).hexdigest() != source["pixels_sha256"]:
                raise ValueError(f"Rollout pixels differ from the bound image: {gold['sample_id']}")
            valid = mask[width:].nonzero().flatten()
            ids = item.batch["responses"][valid].tolist()
            if not ids or len(ids) > RESPONSE_LIMIT:
                raise ValueError("Invalid single-turn response length")
            text = self.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
            length = len(self.tokenizer.encode(text, add_special_tokens=False))
            stop = completion_stop_metrics(len(ids), ids[-1], self.eos_ids, RESPONSE_LIMIT)
            scores = score_response(gold, text, length, stop["truncated"], self.method)
            reward[i, valid[-1]] = scores["score"]
            scores.update(sample_id=gold["sample_id"], group_uid=str(meta["uid"]), completion_uid=meta["completion_id"],
                          counterfactual_group=gold["counterfactual_group"], variant=gold["variant"],
                          acc=scores["answer_reward"], truncated=stop["truncated"], response_tokens=len(ids),
                          body_tokens=length, visual_tokens=source["visual_tokens"],
                          text_prompt_tokens=len(prompt)-source["visual_tokens"])
            if gold["split"] == "validation":
                scores["generated_ids_json"] = json.dumps(ids)
                scores["logprobs_json"] = json.dumps(item.batch["rollout_log_probs"][valid].tolist())
            for key, value in scores.items():
                extra[key].append(value)
        return {"reward_tensor": reward, "reward_extra_info": dict(extra)} if return_dict else reward
