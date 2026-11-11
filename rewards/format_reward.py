"""Structured output format reward."""

from evaluation.evaluate_accuracy import ANSWER_ERRORS
from evaluation.parse_output import _SECTIONS, _TAG


def has_ordered_sections(response):
    """Recognize unambiguous partial answers, including a cut-off last section."""
    last_section = -1
    opened = None
    end = 0
    for tag in _TAG.finditer(response):
        name = tag.group(2).lower()
        if opened is None:
            index = _SECTIONS.index(name)
            if response[end:tag.start()].strip() or tag.group(1) or index <= last_section:
                return False
            opened, last_section = name, index
        elif tag.group(1) and name == opened:
            opened = None
        else:
            return False
        end = tag.end()
    return last_section >= 0 and (opened is not None or not response[end:].strip())


def format_reward(parsed, *, ordered):
    if parsed["parse_success"]:
        return 1.0
    if not ordered:
        return 0.0
    usable = (bool(parsed["evidence"]) and "duplicate_evidence" not in parsed["errors"],
              bool(parsed["analysis"]),
              bool(parsed["answer"]) and not ANSWER_ERRORS.intersection(parsed["errors"]))
    return min(sum(usable), 2) * 0.25
