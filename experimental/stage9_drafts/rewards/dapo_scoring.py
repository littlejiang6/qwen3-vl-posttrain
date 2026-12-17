"""Versioned DAPO reward protocol; legacy stage-six/GRPO weights stay unchanged."""
import math

PROTOCOL = "stage7-dapo-v1"
MAX_RESPONSE_TOKENS = 256
OVERLONG_BUFFER = 64
OVERLONG_FACTOR = 1.0
METHODS = ("D3", "D4")


def soft_overlong_reward(response_tokens, max_response_length=MAX_RESPONSE_TOKENS,
                         buffer_length=OVERLONG_BUFFER, penalty_factor=OVERLONG_FACTOR):
    if (isinstance(response_tokens, bool) or not isinstance(response_tokens, int)
            or not 0 < response_tokens <= max_response_length):
        raise ValueError("Response length must be a positive token count within the hard limit")
    if not 0 < buffer_length <= max_response_length or not math.isfinite(penalty_factor) or penalty_factor <= 0:
        raise ValueError("Invalid DAPO overlong buffer")
    excess = response_tokens - (max_response_length - buffer_length)
    return min(0.0, -excess / buffer_length * penalty_factor)


def dapo_score(answer, format_score, response_tokens, method, *, max_response_length=MAX_RESPONSE_TOKENS,
               buffer_length=OVERLONG_BUFFER, penalty_factor=OVERLONG_FACTOR):
    if method not in METHODS:
        raise ValueError("Only D3/D4 are implemented; evidence/pair rewards require stage-eight acceptance")
    if not all(math.isfinite(float(x)) for x in (answer, format_score)):
        raise ValueError("Non-finite task score")
    length = soft_overlong_reward(response_tokens, max_response_length, buffer_length, penalty_factor)
    task = float(answer) + (0.05 * float(format_score) if method == "D4" else 0.0)
    return dict(task_reward=task, dapo_length_reward=length, score=task + length)
