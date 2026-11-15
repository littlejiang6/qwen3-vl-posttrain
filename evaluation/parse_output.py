"""Parse the EviGRPO-VL evidence, analysis, and answer response format.

This module has no model dependencies. A malformed completion returns a
structured failure; it never raises because the model omitted a tag.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

#它用来识别模型回答中的 <evidence>、</analysis>、<answer> 等标签
_TAG = re.compile(r"<\s*(/?)\s*(evidence|analysis|answer)\s*>", re.IGNORECASE)

_SECTIONS = ("evidence", "analysis", "answer")

#用来识别 evidence 内容中的分隔符
_EVIDENCE_SEPARATOR = re.compile(r"[,，;；、\n]+")

#用来识别答案开头的“答案：”一类前缀
_ANSWER_PREFIX = re.compile(r"^(?:答案|最终答案|answer|final answer)\s*[:：]\s*", re.I)

#用来检查答案里是否出现“多个候选答案”的连接写法，独立的英文 or/and  |  中文的 或者/或/和  |  两边可带空格的 /
_MULTIPLE_ALTERNATIVES = re.compile(r"\b(?:or|and)\b|(?:或者|或|和)|\s*/\s*", re.I)

#用于匹配数字文本的正则表达式字符串，支持正负号、千位分隔逗号、小数和 /整数 形式
_NUMERIC = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?"

#它匹配一个数字，后面可带单位，数字和单位之间允许有空白，且必须匹配整个字符串
_NUMBER_WITH_UNIT = re.compile(
    rf"^(?P<number>{_NUMERIC})\s*(?P<unit>°|度|个|cm|mm|km|m|kg|g|厘米|毫米|千米|米|千克|克)?$",
    re.I,
)


_TWO_NUMBERS = re.compile(rf"^{_NUMERIC}\s*[,，;；、]\s*{_NUMERIC}$")


def _normalize_answer(raw: str) -> tuple[str, str | None]:
    value = unicodedata.normalize("NFKC", raw).replace("\u2212", "-").strip()
    value = _ANSWER_PREFIX.sub("", value).strip()
    value = value.rstrip(".。!！;； ").strip()
    match = _NUMBER_WITH_UNIT.fullmatch(value)
    if match:
        number = match.group("number").replace(",", "")
        unit = match.group("unit")
        return number, unit
    return value, None


def _has_multiple_answers(answer: str) -> bool:
    if _TWO_NUMBERS.fullmatch(answer):
        return True
    # A fraction such as 1/2 is one answer, while "left/right" is ambiguous.
    if re.fullmatch(r"[+-]?\d+\s*/\s*\d+", answer):
        return False
    if _MULTIPLE_ALTERNATIVES.search(answer):
        return True
    return bool(re.search(r"[,，;；、\n]", answer))


def parse_output(response: str) -> dict[str, Any]:
    """Return parsed fields and explicit validation errors for one completion.

    ``answer`` is normalized conservatively: outer whitespace, a common
    "Answer:" prefix, terminal punctuation, and a recognized numeric unit
    are removed. ``answer_raw`` retains the model's text inside the tag.
    """
    if not isinstance(response, str):
        raise TypeError("response must be a string")

    result: dict[str, Any] = {
        "evidence": [],
        "analysis": "",
        "answer": "",
        "answer_raw": "",
        "answer_unit": None,
        "parse_success": False,
        "errors": [],
    }
    errors: list[str] = result["errors"]
    #找出 response 中所有符合 _TAG 规则的标签，并保存为列表
    tags = list(_TAG.finditer(response))

    #re.Match[str] 表示：正则表达式在字符串（str）中找到的一次匹配结果对象
    positions: dict[tuple[str, str], list[re.Match[str]]] = {}
    for tag in tags:
        name = tag.group(2).lower()
        kind = "close" if tag.group(1) else "open"
        positions.setdefault((name, kind), []).append(tag)

    for name in _SECTIONS:
        opens = positions.get((name, "open"), [])
        closes = positions.get((name, "close"), [])
        if not opens or not closes:
            errors.append(f"missing_{name}_tag")
        if len(opens) > 1 or len(closes) > 1:
            errors.append(f"duplicate_{name}_tag")

    expected = [
        ("evidence", "open"), ("evidence", "close"),
        ("analysis", "open"), ("analysis", "close"),
        ("answer", "open"), ("answer", "close"),
    ]
    actual = [
        (tag.group(2).lower(), "close" if tag.group(1) else "open")
        for tag in tags
    ]
    if len(tags) == len(expected) and actual != expected:
        errors.append("invalid_tag_order")

    contents: dict[str, str] = {}
    for name in _SECTIONS:
        opens = positions.get((name, "open"), [])
        closes = positions.get((name, "close"), [])
        if len(opens) == len(closes) == 1 and opens[0].end() <= closes[0].start():
            contents[name] = response[opens[0].end():closes[0].start()].strip()

    if len(tags) == len(expected) and actual == expected:
        before = response[:tags[0].start()]
        after = response[tags[-1].end():]
        between = [
            response[tags[i].end():tags[i + 1].start()]
            for i in (1, 3)
        ]
        if any(part.strip() for part in (before, after, *between)):
            errors.append("unexpected_text_outside_tags")

    evidence_raw = contents.get("evidence", "")
    if evidence_raw:
        result["evidence"] = [
            item.strip() for item in _EVIDENCE_SEPARATOR.split(evidence_raw)
            if item.strip()
        ]
        if len(result["evidence"]) != len(set(result["evidence"])):
            errors.append("duplicate_evidence")
    if "evidence" in contents and not result["evidence"]:
        errors.append("empty_evidence")

    result["analysis"] = contents.get("analysis", "")
    if "analysis" in contents and not result["analysis"]:
        errors.append("empty_analysis")

    answer_raw = contents.get("answer", "")
    result["answer_raw"] = answer_raw
    if "answer" in contents:
        result["answer"], result["answer_unit"] = _normalize_answer(answer_raw)
        if not result["answer"]:
            errors.append("empty_answer")
        elif _has_multiple_answers(result["answer"]):
            errors.append("multiple_answers")

    result["parse_success"] = not errors
    return result
