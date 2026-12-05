"""Token/latency telemetry, Wilson confidence intervals, and exact paired McNemar's test."""
from __future__ import annotations

import math
import statistics
from typing import Any


def _percentile(sorted_vals: list[int | float], p: float) -> int | float:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(round(p * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def token_and_runtime_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Comprehensive token, truncation, reasoning, and latency statistics across a benchmark run."""
    ctoks = [int((r.get("usage") or {}).get("completion_tokens") or 0) for r in rows]
    ptoks = [int((r.get("usage") or {}).get("prompt_tokens") or 0) for r in rows]
    rtoks = [int((r.get("usage") or {}).get("reasoning_tokens") or 0) for r in rows]
    stoks = sorted(ctoks)
    rsn_chars = [int(r.get("reasoning_chars") or 0) for r in rows]
    ttfts = [float(r["ttft_s"]) for r in rows if r.get("ttft_s") is not None]
    elaps = [float(r["elapsed_s"]) for r in rows if r.get("elapsed_s") is not None]

    est_rows = sum(1 for r in rows if str(r.get("usage_source") or "server") != "server")
    length_caps = sum(1 for r in rows if str(r.get("finish") or r.get("finish_reason") or "") == "length")
    unclosed = sum(1 for r in rows if r.get("unclosed_reasoning"))
    empty_after_rsn = sum(1 for r in rows if r.get("empty_after_reasoning"))
    empty_out = sum(1 for r in rows if r.get("empty_output"))

    tot_ct = sum(ctoks)
    tot_elapsed = sum(elaps)
    return {
        "total_prompt_tokens": sum(ptoks),
        "total_completion_tokens": tot_ct,
        "total_reasoning_tokens": sum(rtoks),
        "total_tokens": sum(ptoks) + tot_ct,
        "tok_mean": round(statistics.mean(ctoks), 1) if ctoks else 0.0,
        "tok_median": round(statistics.median(ctoks), 1) if ctoks else 0.0,
        "tok_p90": _percentile(stoks, 0.90),
        "tok_p95": _percentile(stoks, 0.95),
        "tok_p99": _percentile(stoks, 0.99),
        "tok_max": stoks[-1] if stoks else 0,
        "rsn_chars_mean": round(statistics.mean(rsn_chars), 1) if rsn_chars else 0.0,
        "length_caps": length_caps,
        "unclosed_reasoning": unclosed,
        "empty_after_reasoning": empty_after_rsn,
        "empty_outputs": empty_out,
        "estimated_usage_rows": est_rows,
        "ttft_s_median": round(statistics.median(ttfts), 3) if ttfts else 0.0,
        "elapsed_s_mean": round(statistics.mean(elaps), 2) if elaps else 0.0,
        "eff_tok_per_s_stream": round(tot_ct / tot_elapsed, 1) if tot_elapsed > 0 else 0.0,
    }


def wilson_ci_pct(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score confidence interval (returned in percentage points 0..100)."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, 100.0 * (center - half)), 2), round(min(100.0, 100.0 * (center + half)), 2))


def exact_mcnemar_p(b: int, c: int) -> float:
    """Overflow-safe exact two-sided McNemar's test p-value via log-binomial tail sum."""
    n = b + c
    if n <= 0:
        return 1.0
    k = min(b, c)
    # Use log-space for numerical stability even when n > 1000
    log_half_n = -n * math.log(2.0)
    lg_n1 = math.lgamma(n + 1)
    tail = 0.0
    for i in range(0, k + 1):
        log_prob = lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        tail += math.exp(log_prob)
    return min(1.0, 2.0 * tail)


def paired_compare(
    ref_rows: dict[str, dict[str, Any]],
    cmp_rows: dict[str, dict[str, Any]],
    ok_key: str = "correct",
) -> dict[str, Any]:
    common = sorted(set(ref_rows) & set(cmp_rows))
    both_ok = both_fail = ref_only = cmp_only = 0
    ref_wins: list[str] = []
    cmp_wins: list[str] = []
    for k in common:
        a = bool(ref_rows[k].get(ok_key))
        b = bool(cmp_rows[k].get(ok_key))
        if a and b:
            both_ok += 1
        elif (not a) and (not b):
            both_fail += 1
        elif a and not b:
            ref_only += 1
            ref_wins.append(k)
        else:
            cmp_only += 1
            cmp_wins.append(k)
    n = len(common)
    p = exact_mcnemar_p(ref_only, cmp_only)
    ref_acc = 100.0 * (both_ok + ref_only) / max(1, n)
    cmp_acc = 100.0 * (both_ok + cmp_only) / max(1, n)
    return {
        "n_common": n,
        "ref_acc_pct": round(ref_acc, 2),
        "cmp_acc_pct": round(cmp_acc, 2),
        "delta_pp": round(ref_acc - cmp_acc, 2),
        "ref_only_pass": ref_only,
        "cmp_only_pass": cmp_only,
        "mcnemar_p": round(p, 6),
        "sig_005": p < 0.05,
        "sig_001": p < 0.01,
        "sample_ref_wins": ref_wins[:10],
        "sample_cmp_wins": cmp_wins[:10],
    }
