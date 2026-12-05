"""Tests for all model-family adapters, reasoning effort wiring, uncapped max_tokens, and YAML profiles."""
from __future__ import annotations

import pathlib

import pytest

from ablibench.adapters import ADAPTER_REGISTRY, RunConfig, get_adapter, normalize_effort


def test_normalize_effort():
    assert normalize_effort("OFF") == "off"
    assert normalize_effort("none") == "off"
    assert normalize_effort("false") == "off"
    assert normalize_effort("on") == "high"
    assert normalize_effort("xhigh") == "xhigh"
    assert normalize_effort(None) == "auto"


def test_qwen4_uncapped_and_off():
    ad = get_adapter("qwen4")
    b_high = ad.build_body("qwen4-35b", [{"role": "user", "content": "hi"}], effort="high", max_tokens=0)
    assert "max_tokens" not in b_high
    assert "max_completion_tokens" not in b_high
    assert b_high["reasoning_effort"] == "high"
    assert b_high["chat_template_kwargs"] == {"reasoning_effort": "high", "preserve_thinking": True}
    assert b_high["top_k"] == 20
    assert b_high["stream_options"] == {"include_usage": True}

    b_off = ad.build_body("qwen4-35b", [{"role": "user", "content": "hi"}], effort="off", max_tokens=1, temperature=0.0, stream=False, logprobs=True, top_logprobs=20)
    assert b_off["reasoning_effort"] == "none"
    assert b_off["chat_template_kwargs"]["reasoning_effort"] == "off"
    assert b_off["max_tokens"] == 1
    assert b_off["top_p"] == 1.0
    assert b_off["logprobs"] is True
    assert b_off["top_logprobs"] == 20
    assert "stream_options" not in b_off


def test_openai_reasoning_wiring():
    ad = get_adapter("openai_reasoning")
    b = ad.build_body("o4-mini", [{"role": "user", "content": "solve"}], effort="high", max_tokens=8192)
    assert b["max_completion_tokens"] == 8192
    assert "max_tokens" not in b
    assert "top_k" not in b
    assert "temperature" not in b
    assert b["reasoning_effort"] == "high"

    b_uncapped = ad.build_body("o4-mini", [{"role": "user", "content": "solve"}], effort="medium", max_tokens=0)
    assert "max_completion_tokens" not in b_uncapped


def test_qwen3_deepseek_glm_gemma_anthropic_openrouter():
    b_q3 = get_adapter("qwen3").build_body("q3", [{"role": "user", "content": "x"}], effort="off")
    assert b_q3["chat_template_kwargs"] == {"enable_thinking": False}

    b_ds = get_adapter("deepseek_r1").build_body("ds", [{"role": "user", "content": "x"}], effort="high")
    assert b_ds["chat_template_kwargs"] == {"thinking": True}
    assert b_ds["reasoning_effort"] == "high"

    b_glm = get_adapter("glm_thinking").build_body("glm5", [{"role": "user", "content": "x"}], effort="high")
    assert b_glm["chat_template_kwargs"] == {"enable_thinking": True, "clear_thinking": False}

    b_gemma = get_adapter("gemma_thinking").build_body("gemma4", [{"role": "user", "content": "x"}], effort="low")
    assert b_gemma["chat_template_kwargs"] == {"enable_thinking": True}

    b_ant = get_adapter("anthropic_compat").build_body("claude-4", [{"role": "user", "content": "x"}], effort="medium", max_tokens=32000)
    assert b_ant["thinking"] == {"type": "enabled", "budget_tokens": 16384}
    assert "seed" not in b_ant and "top_k" not in b_ant

    b_or = get_adapter("openrouter").build_body("qwen/q3", [{"role": "user", "content": "x"}], effort="high")
    assert b_or["reasoning"] == {"effort": "high"}

    b_or_off = get_adapter("openrouter").build_body("qwen/q3", [{"role": "user", "content": "x"}], effort="off")
    assert b_or_off["reasoning"] == {"enabled": False}


def test_all_yaml_profiles_load():
    root = pathlib.Path(__file__).resolve().parents[1] / "configs" / "models"
    yamls = sorted(root.glob("*.yaml"))
    assert len(yamls) >= 8
    for p in yamls:
        cfg = RunConfig.from_profile(p)
        ad = cfg.resolve_adapter()
        assert ad.name in ADAPTER_REGISTRY
        body = ad.build_body("test-model", [{"role": "user", "content": "hello"}], effort=cfg.effort, max_tokens=cfg.max_tokens)
        assert body["model"] == "test-model"


def test_unknown_adapter_raises():
    with pytest.raises(ValueError, match="Unknown model adapter"):
        get_adapter("does_not_exist")
