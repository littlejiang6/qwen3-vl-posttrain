"""Fail closed if a resolved run silently changes the shared DAPO protocol."""
from rewards.dapo_scoring import PROTOCOL


def validate_protocol(config):
    c = config
    actor = c.actor_rollout_ref.actor
    reward = c.reward_model.reward_kwargs
    if (c.pilot.protocol != PROTOCOL or not c.pilot.dynamic_sampling or c.pilot.curriculum
            or c.pilot.filter_metric != "score"):
        raise ValueError("DAPO requires final-score dynamic sampling and no curriculum")
    if (actor.clip_ratio_low != 0.2 or actor.clip_ratio_high != 0.28 or actor.loss_agg_mode != "token-mean"
            or actor.use_kl_loss or actor.kl_loss_coef != 0.0 or c.algorithm.use_kl_in_reward):
        raise ValueError("DAPO clipping/loss/KL protocol changed")
    if (c.algorithm.adv_estimator != "grpo" or not c.algorithm.norm_adv_by_std_in_grpo
            or c.data.max_response_length != 256 or reward.max_response_length != 256
            or reward.buffer_length != 64 or reward.penalty_factor != 1.0):
        raise ValueError("DAPO advantage or length protocol changed")
    if c.reward_manager.name != "Stage7DAPORewardManager" or reward.method not in ("D3", "D4"):
        raise ValueError("Unsupported DAPO reward adapter")
