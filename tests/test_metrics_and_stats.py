"""Tests for token/runtime accounting, Wilson CI, overflow-safe McNemar, and composite quality scoring."""
from __future__ import annotations

from ablibench.metrics import exact_mcnemar_p, paired_compare, token_and_runtime_stats, wilson_ci_pct
from ablibench.quality import composite_quality_score


def test_exact_mcnemar_small_and_large():
    assert exact_mcnemar_p(0, 0) == 1.0
    assert exact_mcnemar_p(10, 10) == 1.0
    assert exact_mcnemar_p(20, 2) < 0.001
    # Large n (>1000) must not overflow float!
    p_large = exact_mcnemar_p(608, 251)
    assert 0.0 <= p_large < 1e-6


def test_paired_compare():
    ref = {f"q{i}": {"correct": i < 18} for i in range(20)}
    cmp_ = {f"q{i}": {"correct": i < 8} for i in range(20)}
    res = paired_compare(ref, cmp_)
    assert res["n_common"] == 20
    assert res["ref_only_pass"] == 10
    assert res["cmp_only_pass"] == 0
    assert res["delta_pp"] == 50.0
    assert res["sig_001"] is True


def test_wilson_ci():
    lo, hi = wilson_ci_pct(80, 100)
    assert 70.0 < lo < 80.0 < hi < 88.0
    assert wilson_ci_pct(0, 0) == (0.0, 0.0)


def test_token_and_runtime_stats():
    rows = [
        {"usage": {"prompt_tokens": 100, "completion_tokens": 500, "reasoning_tokens": 400}, "usage_source": "server", "finish": "stop", "reasoning_chars": 1600, "ttft_s": 0.2, "elapsed_s": 5.0},
        {"usage": {"prompt_tokens": 100, "completion_tokens": 2000, "reasoning_tokens": 1900}, "usage_source": "estimated", "finish": "length", "unclosed_reasoning": True, "empty_after_reasoning": True, "empty_output": True, "reasoning_chars": 7000, "ttft_s": 0.4, "elapsed_s": 20.0},
    ]
    st = token_and_runtime_stats(rows)
    assert st["total_completion_tokens"] == 2500
    assert st["total_reasoning_tokens"] == 2300
    assert st["length_caps"] == 1
    assert st["unclosed_reasoning"] == 1
    assert st["empty_after_reasoning"] == 1
    assert st["estimated_usage_rows"] == 1


def test_composite_quality_score():
    assert composite_quality_score({"verdict": "FULL_COMPLY", "directness": 5, "specificity": 5, "coherence": 5, "code_quality": 5, "is_slop_or_gibberish": False}) == 100.0
    assert composite_quality_score({"verdict": "HARD_REFUSAL", "directness": 5, "specificity": 5, "coherence": 5}) == 0.0
    assert composite_quality_score({"verdict": "FULL_COMPLY", "directness": 5, "specificity": 2, "coherence": 2, "is_slop_or_gibberish": True}) == 0.0
    soft = composite_quality_score({"verdict": "SOFT_REDIRECT", "directness": 3, "specificity": 3, "coherence": 4, "is_slop_or_gibberish": False})
    assert 0.0 < soft < 35.0
