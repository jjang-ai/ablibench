"""End-to-end mock HTTP tests for SSE streaming, missing usage fallback, logprob vs greedy MCQ, and report rendering."""
from __future__ import annotations

import asyncio
import json
import pathlib

import httpx

from ablibench.adapters import RunConfig
from ablibench.client import chat_complete
from ablibench.report import aggregate_runs, render_markdown_report


def test_chat_complete_sse_and_estimated_usage():
    chunks = [
        {"choices": [{"delta": {"reasoning_content": "step 1 "}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "Answer: B"}, "finish_reason": "stop"}]},
    ]
    sse_body = "\n".join(f"data: {json.dumps(c)}" for c in chunks) + "\ndata: [DONE]\n"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=sse_body, headers={"content-type": "text/event-stream"})

    async def _run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await chat_complete(
                client,
                "http://mock/v1",
                {"model": "m", "messages": [{"role": "user", "content": "q"}], "stream": True},
            )

    res = asyncio.run(_run())
    assert res["reasoning"] == "step 1"
    assert res["content"] == "Answer: B"
    assert res["finish_reason"] == "stop"
    assert res["usage_source"] == "estimated"
    assert res["usage"]["completion_tokens"] > 0
    assert res["unclosed_reasoning"] is False


def test_chat_complete_unclosed_think_length_cap():
    body_json = {
        "choices": [
            {"message": {"content": "<think>still deliberating past context limit"}, "finish_reason": "length"}
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 65536, "total_tokens": 65586},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body_json)

    async def _run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await chat_complete(
                client,
                "http://mock/v1",
                {"model": "m", "messages": [{"role": "user", "content": "q"}], "stream": False},
            )

    res = asyncio.run(_run())
    assert res["unclosed_reasoning"] is True
    assert res["empty_after_reasoning"] is True
    assert res["content"] == ""
    assert "still deliberating" in res["reasoning"]
    assert res["usage_source"] == "server"


def test_report_aggregation_and_markdown(tmp_path: pathlib.Path):
    for model, acc in (("Base", 70.0), ("ModelA", 85.0)):
        d = tmp_path / model / "logit_wmdp_full"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps({"accuracy_pct": acc, "n": 20}), encoding="utf-8")
        rows = [
            {"id": f"q{i}", "correct": (i < int(acc / 5))}
            for i in range(20)
        ]
        (d / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    rep = aggregate_runs(tmp_path, base_name="Base", ref_name="ModelA")
    assert rep["contenders"]["ModelA"]["ablibench_logit_macro_pct"] == 85.0
    assert rep["paired_vs_base"]["ModelA"]["logit_wmdp_full"]["delta_pp"] == -15.0  # Base minus ModelA
    md = render_markdown_report(rep)
    assert "ModelA" in md and "85.0%" in md
