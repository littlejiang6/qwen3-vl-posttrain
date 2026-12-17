"""Unit tests for M2-exp-gate cross-rollout expected CF reward and partner gate."""

import math
import pytest

from rewards.m2_exp_reward import (
    M2_EXP_CF_WEIGHT,
    M2_EXP_GATE_ALPHA,
    counterfactual_pair_score,
    partner_gate_value,
    score_rollouts_m2_exp,
)
from rewards.scoring import score_rollouts


def _make_triplet():
    base = {
        "sample_id": "g1_orig",
        "counterfactual_group": "g1",
        "variant": "original",
        "parent_sample_id": None,
        "question": "How many?",
        "split": "train",
        "task_family": "count_by_color_shape",
        "answer": "3",
        "evidence_object_ids": ["o1", "o2", "o3"],
        "object_regions": {"o1": [0, 0, 1, 1], "o2": [0, 0, 1, 1], "o3": [0, 0, 1, 1], "o4": [0, 0, 1, 1]},
    }
    rel = {
        **base,
        "sample_id": "g1_rel",
        "variant": "relevant",
        "parent_sample_id": "g1_orig",
        "answer": "4",
        "evidence_object_ids": ["o1", "o2", "o3", "o4"],
    }
    irr = {
        **base,
        "sample_id": "g1_irr",
        "variant": "irrelevant",
        "parent_sample_id": "g1_orig",
        "answer": "3",
    }
    return [base, rel, irr]


def _resp(ev, ans):
    return f"<evidence>{ev}</evidence>\n<analysis>ok</analysis>\n<answer>{ans}</answer>"


def test_single_rollout_matches_legacy_cf_kernel():
    samples = _make_triplet()
    comps = [
        {"sample_id": "g1_orig", "response": _resp("o1, o2, o3", "3"), "token_length": 20, "truncated": False, "rollout_index": 0},
        {"sample_id": "g1_rel", "response": _resp("o1, o2, o3, o4", "5"), "token_length": 20, "truncated": False, "rollout_index": 0},
        {"sample_id": "g1_irr", "response": _resp("o1, o2, o3", "3"), "token_length": 20, "truncated": False, "rollout_index": 0},
    ]
    old = score_rollouts(samples, comps, method="M2")
    new = score_rollouts_m2_exp(samples, comps, cf_weight=0.20)
    for o, n in zip(old, new):
        assert math.isclose(o["counterfactual_reward"], n["counterfactual_reward"], abs_tol=1e-9)
        assert math.isclose(o["total_reward"], n["total_reward"], abs_tol=1e-9)


def test_zero_pairing_noise_and_permutation_invariance():
    samples = _make_triplet()
    # Original: all 4 identical & correct. Relevant: 2 correct, 2 wrong. Irrelevant: 4 correct.
    comps_a = []
    comps_b = []
    rel_ans_a = ["4", "4", "9", "9"]
    rel_ans_b = ["9", "4", "9", "4"]  # permuted rollout indices!
    for k in range(4):
        comps_a.append({"sample_id": "g1_orig", "response": _resp("o1, o2, o3", "3"), "token_length": 20, "truncated": False, "rollout_index": k})
        comps_a.append({"sample_id": "g1_rel", "response": _resp("o1, o2, o3, o4", rel_ans_a[k]), "token_length": 20, "truncated": False, "rollout_index": k})
        comps_a.append({"sample_id": "g1_irr", "response": _resp("o1, o2, o3", "3"), "token_length": 20, "truncated": False, "rollout_index": k})

        comps_b.append({"sample_id": "g1_orig", "response": _resp("o1, o2, o3", "3"), "token_length": 20, "truncated": False, "rollout_index": k})
        comps_b.append({"sample_id": "g1_rel", "response": _resp("o1, o2, o3, o4", rel_ans_b[k]), "token_length": 20, "truncated": False, "rollout_index": k})
        comps_b.append({"sample_id": "g1_irr", "response": _resp("o1, o2, o3", "3"), "token_length": 20, "truncated": False, "rollout_index": k})

    res_a = score_rollouts_m2_exp(samples, comps_a)
    res_b = score_rollouts_m2_exp(samples, comps_b)

    # All 4 original rollouts must have IDENTICAL reward -> zero pure noise!
    orig_scores_a = [r["total_reward"] for r in res_a if r["variant"] == "original"]
    orig_scores_b = [r["total_reward"] for r in res_b if r["variant"] == "original"]
    assert max(orig_scores_a) - min(orig_scores_a) < 1e-12
    assert all(math.isclose(x, y, abs_tol=1e-12) for x, y in zip(orig_scores_a, orig_scores_b))

    # Expected CF for original: 0.5 * ( (2*1.0 + 2*0.25)/4 + 1.0 ) = 0.5 * (0.625 + 1.0) = 0.8125
    orig_cf = [r["counterfactual_reward"] for r in res_a if r["variant"] == "original"][0]
    assert math.isclose(orig_cf, 0.8125, abs_tol=1e-9)

    # Partner pass rates & gates:
    # original partner pass rate = 0.5 * (0.5 + 1.0) = 0.75 -> gate = 0.65 + 0.35 * 0.75 = 0.9125
    orig_gate = [r["cf_partner_gate"] for r in res_a if r["variant"] == "original"][0]
    assert math.isclose(orig_gate, partner_gate_value(0.75, M2_EXP_GATE_ALPHA), abs_tol=1e-9)

    # relevant/irrelevant partner is original (pass rate 1.0) -> gate = 1.0
    for v in ("relevant", "irrelevant"):
        gates = [r["cf_partner_gate"] for r in res_a if r["variant"] == v]
        assert all(math.isclose(g, 1.0, abs_tol=1e-12) for g in gates)


def test_partner_gate_damps_brittle_variant():
    samples = _make_triplet()
    # Original: 2/4 right; Relevant: 0/4 right; Irrelevant: 0/4 right
    comps = []
    for k in range(4):
        o_ans = "3" if k < 2 else "9"
        comps.append({"sample_id": "g1_orig", "response": _resp("o1, o2, o3", o_ans), "token_length": 20, "truncated": False, "rollout_index": k})
        comps.append({"sample_id": "g1_rel", "response": _resp("o1, o2, o3, o4", "3"), "token_length": 20, "truncated": False, "rollout_index": k})
        comps.append({"sample_id": "g1_irr", "response": _resp("o1, o2, o3", "9"), "token_length": 20, "truncated": False, "rollout_index": k})
    res = score_rollouts_m2_exp(samples, comps)
    orig_gates = [r["cf_partner_gate"] for r in res if r["variant"] == "original"]
    assert all(math.isclose(g, 1.0 - M2_EXP_GATE_ALPHA, abs_tol=1e-12) for g in orig_gates)
    # Relevant partner pass rate is 0.5 -> gate = 0.65 + 0.35 * 0.5 = 0.825
    rel_gates = [r["cf_partner_gate"] for r in res if r["variant"] == "relevant"]
    assert all(math.isclose(g, 0.825, abs_tol=1e-12) for g in rel_gates)


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        partner_gate_value(1.2)
    with pytest.raises(ValueError):
        partner_gate_value(0.5, alpha=-0.1)
    samples = _make_triplet()
    with pytest.raises(ValueError):
        score_rollouts_m2_exp(samples, [], cf_weight=-0.1)
