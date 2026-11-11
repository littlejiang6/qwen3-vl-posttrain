"""Per-category counts from the scene, selected IDs, and explicit written subtotals."""

import re
import unicodedata

from data_engine.config import COLOR_NAMES, SHAPE_NAMES
from data_engine.stage3.program import execute, nodes


def count_terms(scene):
    terms = []
    for node in nodes(scene["program"]):
        if node["op"] == "count":
            value, ids = execute(scene, node)
            terms.append({"category": COLOR_NAMES[node["color"]] + SHAPE_NAMES[node["shape"]],
                          "subtotal": int(value), "ids": [oid for oid in ids if oid != node.get("region")]})
    return terms


def reported_subtotals(analysis, terms):
    analysis = unicodedata.normalize("NFKC", analysis)
    categories = [t["category"] for t in terms]
    result = []
    for category in categories:
        matches = re.findall(re.escape(category) + r"\s*(?:有|为|共|为数)?\s*(\d+)\s*个", analysis)
        digits = (matches[0].lstrip("0") or "0") if len(matches) == 1 else ""
        result.append(int(digits) if categories.count(category) == 1 and 0 < len(digits) <= 9 else None)
    return result


def subtotal_diagnostics(sample, parsed, terms):
    selected = set(parsed["evidence"])
    counts = [len(selected.intersection(t["ids"])) for t in terms]
    claimed = reported_subtotals(parsed["analysis"], terms)
    supported = (counts == claimed) if None not in claimed else None
    exact = (selected == set(sample["evidence_object_ids"]) and len(selected) == len(parsed["evidence"]))
    return {"selected_subtotals": counts, "reported_subtotals": claimed,
            "gold_subtotals": [t["subtotal"] for t in terms], "selected_supports_reported": supported,
            "complete_and_supported": bool(exact and supported and parsed["parse_success"])}
