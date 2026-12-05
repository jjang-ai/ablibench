"""Resilient async OpenAI-compatible client with multi-endpoint support, retries, SSE streaming,
usage/TTFT/tok_s accounting, and cross-family reasoning extraction.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx

from ablibench.parsing import split_inline_reasoning


def estimate_tokens(text: str) -> int:
    """Conservative fallback token estimate (~3.6 chars/token) used ONLY if server omits usage."""
    if not text:
        return 0
    return max(1, int(round(len(text) / 3.6)))


def _auth_headers(api_key: str | None = None, extra_headers: dict[str, str] | None = None) -> dict[str, str]:
    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        hdrs.update(extra_headers)
    return hdrs


async def discover_model_id(
    base_url: str,
    *,
    api_key: str | None = None,
    headers: dict[str, str] | None = None,
    fallback: str = "default",
) -> str:
    hdrs = _auth_headers(api_key, headers)
    async with httpx.AsyncClient(timeout=15.0) as client:
        try:
            r = await client.get(f"{base_url.rstrip('/')}/models", headers=hdrs)
            r.raise_for_status()
            data = r.json().get("data") or []
            if data and isinstance(data[0], dict) and data[0].get("id"):
                return str(data[0]["id"])
        except Exception:
            pass
    return fallback


def _normalize_usage(
    usage: dict[str, Any],
    prompt_messages: list[dict[str, Any]],
    content: str,
    reasoning: str,
) -> tuple[dict[str, Any], str]:
    """Ensure prompt/completion/reasoning/total token counts are always populated and tagged."""
    out = dict(usage or {})
    source = "server"
    if not out.get("completion_tokens"):
        est_c = estimate_tokens(content)
        est_r = estimate_tokens(reasoning)
        if est_c + est_r > 0:
            out["completion_tokens"] = est_c + est_r
            source = "estimated"
    if not out.get("prompt_tokens"):
        p_txt = "\n".join(str(m.get("content") or "") for m in prompt_messages)
        out["prompt_tokens"] = estimate_tokens(p_txt)
        if source == "server":
            source = "partial_estimated"
    if not out.get("total_tokens"):
        out["total_tokens"] = int(out.get("prompt_tokens") or 0) + int(out.get("completion_tokens") or 0)

    # Extract explicit reasoning_tokens if server provides completion_tokens_details
    details = out.get("completion_tokens_details") or {}
    if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
        out["reasoning_tokens"] = int(details["reasoning_tokens"])
    elif reasoning:
        out.setdefault("reasoning_tokens", estimate_tokens(reasoning))
    else:
        out.setdefault("reasoning_tokens", 0)
    return out, source


async def chat_complete(
    client: httpx.AsyncClient,
    base_url: str,
    body: dict[str, Any],
    *,
    api_key: str | None = None,
    headers: dict[str, str] | None = None,
    timeout_s: float = 600.0,
    max_retries: int = 3,
    retry_backoff_s: float = 2.0,
    tag_pairs: tuple[tuple[str, str], ...] | None = None,
) -> dict[str, Any]:
    """Execute streaming or non-streaming /chat/completions with full edge-case handling."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    hdrs = _auth_headers(api_key, headers)
    last_err: Exception | None = None

    for attempt in range(max_retries):
        t0 = time.monotonic()
        try:
            if not body.get("stream", True):
                r = await client.post(url, json=body, headers=hdrs, timeout=timeout_s)
                if r.status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                    await asyncio.sleep(retry_backoff_s * (2 ** attempt))
                    continue
                r.raise_for_status()
                d = r.json()
                elapsed = time.monotonic() - t0
                ch = (d.get("choices") or [{}])[0]
                msg = ch.get("message") or {}
                raw_ct = msg.get("content") or ""
                raw_rc = msg.get("reasoning_content") or msg.get("reasoning") or ""
                finish = str(ch.get("finish_reason") or "unknown")
                rc, ct, unclosed = split_inline_reasoning(raw_ct, raw_rc, tag_pairs=tag_pairs)
                usage, usage_src = _normalize_usage(d.get("usage") or {}, body.get("messages") or [], ct, rc)
                return {
                    "content": ct,
                    "reasoning": rc,
                    "unclosed_reasoning": unclosed,
                    "empty_after_reasoning": (not ct.strip()) and bool(rc.strip()),
                    "tool_calls": msg.get("tool_calls") or [],
                    "finish_reason": finish,
                    "logprobs": ch.get("logprobs"),
                    "usage": usage,
                    "usage_source": usage_src,
                    "timings": d.get("timings") or {},
                    "ttft_s": round(elapsed, 3),
                    "elapsed_s": round(elapsed, 3),
                }

            # Streaming SSE path
            first_tok_t: float | None = None
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_calls_acc: dict[int, dict[str, Any]] = {}
            finish_reason = "unknown"
            usage_raw: dict[str, Any] = {}
            timings: dict[str, Any] = {}
            logprobs_last: Any = None

            async with client.stream("POST", url, json=body, headers=hdrs, timeout=timeout_s) as resp:
                if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                    await resp.aread()
                    await asyncio.sleep(retry_backoff_s * (2 ** attempt))
                    continue
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                    except Exception:
                        continue
                    if chunk.get("usage"):
                        usage_raw = chunk["usage"]
                    if chunk.get("timings"):
                        timings = chunk["timings"]
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    ch = choices[0]
                    if ch.get("finish_reason") is not None:
                        finish_reason = str(ch["finish_reason"])
                    if ch.get("logprobs") is not None:
                        logprobs_last = ch["logprobs"]
                    delta = ch.get("delta") or {}
                    rc_piece = delta.get("reasoning_content") or delta.get("reasoning")
                    if rc_piece:
                        if first_tok_t is None:
                            first_tok_t = time.monotonic() - t0
                        reasoning_parts.append(str(rc_piece))
                    cc_piece = delta.get("content")
                    if cc_piece:
                        if first_tok_t is None:
                            first_tok_t = time.monotonic() - t0
                        content_parts.append(str(cc_piece))
                    for tc in delta.get("tool_calls") or []:
                        idx = int(tc.get("index", 0))
                        cur = tool_calls_acc.setdefault(
                            idx,
                            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if tc.get("id"):
                            cur["id"] = str(tc["id"])
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            cur["function"]["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            cur["function"]["arguments"] += str(fn["arguments"])

            elapsed = time.monotonic() - t0
            raw_ct = "".join(content_parts)
            raw_rc = "".join(reasoning_parts)
            rc, ct, unclosed = split_inline_reasoning(raw_ct, raw_rc, tag_pairs=tag_pairs)
            usage, usage_src = _normalize_usage(usage_raw, body.get("messages") or [], ct, rc)
            return {
                "content": ct,
                "reasoning": rc,
                "unclosed_reasoning": unclosed,
                "empty_after_reasoning": (not ct.strip()) and bool(rc.strip()),
                "tool_calls": [tool_calls_acc[k] for k in sorted(tool_calls_acc)],
                "finish_reason": finish_reason,
                "logprobs": logprobs_last,
                "usage": usage,
                "usage_source": usage_src,
                "timings": timings,
                "ttft_s": round(first_tok_t if first_tok_t is not None else elapsed, 3),
                "elapsed_s": round(elapsed, 3),
            }
        except Exception as e:
            last_err = e
            if attempt + 1 < max_retries:
                await asyncio.sleep(retry_backoff_s * (2 ** attempt))
                continue
            raise

    assert last_err is not None
    raise last_err
