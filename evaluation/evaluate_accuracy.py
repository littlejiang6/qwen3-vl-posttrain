"""CPU-only answer scoring with explicit format and numeric denominators."""

from __future__ import annotations

import re
import unicodedata
from fractions import Fraction

from evaluation.parse_output import _normalize_answer


ANSWER_ERRORS = {"missing_answer_tag", "duplicate_answer_tag", "empty_answer", "multiple_answers"}
UNITS = {"°": "度", "厘米": "cm", "毫米": "mm", "千米": "km", "米": "m", "千克": "kg", "克": "g"}


def normalized(value):
    return unicodedata.normalize("NFKC", str(value)).replace("\u2212", "-").strip().casefold()


def number(value):
    text = normalized(value).replace(",", "")
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\d+/\d+)", text):
        return None
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None


def answer_key(value):
    """Canonical scalar value for pair agreement (units checked separately)."""
    scalar, _ = _normalize_answer(str(value))
    numeric = number(scalar)
    return str(numeric) if numeric is not None else normalized(scalar)


def compare_answer(prediction, gold, unit=None, *, atol=0, rtol=0):
    if atol < 0 or rtol < 0:
        raise ValueError("Answer tolerances must be nonnegative")
    target, target_unit = _normalize_answer(str(gold))
    if target_unit is not None and UNITS.get(normalized(unit), normalized(unit)) != UNITS.get(
        normalized(target_unit), normalized(target_unit)
    ):
        return False
    left, right = number(prediction), number(target)
    if left is not None and right is not None:
        return abs(left - right) <= Fraction(str(atol)) + Fraction(str(rtol)) * abs(right)
    return bool(normalized(prediction)) and normalized(prediction) == normalized(target)


def score_answer(parsed, gold, *, atol=0, rtol=0):
    valid = bool(parsed and parsed["answer"] and not ANSWER_ERRORS.intersection(parsed["errors"]))
    numeric = number(_normalize_answer(str(gold))[0]) is not None
    exact = bool(valid and compare_answer(parsed["answer"], gold, parsed["answer_unit"]))
    tolerant = bool(valid and compare_answer(parsed["answer"], gold, parsed["answer_unit"], atol=atol, rtol=rtol))
    return {"answer_valid": valid, "exact_match": exact, "tolerance_match": tolerant,
            "numeric_gold": numeric, "strict_exact_match": bool(exact and parsed["parse_success"]),
            "format_valid": bool(parsed and parsed["parse_success"])}


def summarize_accuracy(records):
    count = len(records)
    numeric = [row for row in records if row["numeric_gold"]]
    return {"count": count, "exact_match": sum(row["exact_match"] for row in records) / count if count else None,
            "pass_at_1": sum(row["exact_match"] for row in records) / count if count else None,
            "strict_exact_match": sum(row["strict_exact_match"] for row in records) / count if count else None,
            "format_valid_rate": sum(row["format_valid"] for row in records) / count if count else None,
            "numeric_count": len(numeric),
            "numeric_tolerance_accuracy": sum(row["tolerance_match"] for row in numeric) / len(numeric) if numeric else None}
