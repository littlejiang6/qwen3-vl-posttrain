"""Answer correctness reward."""

from evaluation.evaluate_accuracy import score_answer


_UNITS = {"count_by_color_shape": {"个"}, "supplementary_angle": {"度", "°"}, "visual_arithmetic": set()}


def answer_reward(parsed, gold, *, ordered, truncated, task_family=None, atol=0.001):
    """Score only the final answer field, using a fixed absolute tolerance."""
    if not ordered or (truncated and not parsed["parse_success"]):
        return 0.0
    unit = parsed["answer_unit"]
    if unit and task_family in _UNITS and unit not in _UNITS[task_family]:
        return 0.0
    return float(score_answer(parsed, gold, atol=atol)["tolerance_match"])
