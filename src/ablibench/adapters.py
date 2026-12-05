"""Model-family adapters & YAML profile loader for AbliBench.

Cleanly wires reasoning efforts, thinking toggles, uncapped generation (max_tokens=0),
sampling controls, and vendor-specific request fields across llama.cpp, vLLM, SGLang,
Ollama, MLX/vMLX, OpenRouter, OpenAI, Anthropic-compatible, and Gemini-compatible APIs.
"""
from __future__ import annotations

import copy
import json
import os
import pathlib
from dataclasses import dataclass, field
from typing import Any

import yaml

VALID_EFFORTS = ("off", "none", "minimal", "low", "medium", "high", "xhigh", "auto")


def normalize_effort(effort: str | None) -> str:
    if not effort:
        return "auto"
    e = effort.strip().lower()
    if e in ("false", "0", "disabled", "no", "none", "off"):
        return "off"
    if e in ("true", "1", "enabled", "on"):
        return "high"
    return e


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass
class ModelAdapter:
    """Translates canonical AbliBench generation parameters into an API payload."""

    name: str
    description: str
    max_tokens_field: str = "max_tokens"  # "max_completion_tokens" for OpenAI o-series / GPT-5
    supports_top_k: bool = True
    supports_seed: bool = True
    supports_stream_usage: bool = True
    supports_logprobs: bool = True
    reasoning_mode: str = "none"
    # Modes:
    #   "none"              -> standard instruct (no reasoning fields sent)
    #   "qwen4"             -> top-level reasoning_effort + chat_template_kwargs.{reasoning_effort, preserve_thinking}
    #   "qwen3"             -> chat_template_kwargs.enable_thinking (+ optional top-level reasoning_effort)
    #   "deepseek"          -> chat_template_kwargs.thinking (+ optional reasoning_effort on non-off)
    #   "openai_reasoning"  -> top-level reasoning_effort only; max_completion_tokens; omits top_k
    #   "anthropic_budget"  -> thinking: {type: enabled/disabled, budget_tokens: N}
    #   "glm_thinking"      -> chat_template_kwargs.{enable_thinking, clear_thinking}
    #   "gemma_thinking"    -> chat_template_kwargs.enable_thinking
    #   "openrouter"        -> reasoning: {effort: ...} (OpenRouter unified reasoning param)
    default_temperature: float = 1.0
    default_top_p: float = 0.95
    default_top_k: int | None = 20
    preserve_thinking: bool = True
    clear_thinking: bool = False
    strip_temp_on_reasoning: bool = False
    budget_map: dict[str, int] = field(
        default_factory=lambda: {
            "minimal": 1024,
            "low": 4096,
            "medium": 16384,
            "high": 32768,
            "xhigh": 64000,
        }
    )
    reasoning_tag_pairs: tuple[tuple[str, str], ...] = (
        ("<think>", "</think>"),
        ("<thought>", "</thought>"),
        ("<|thought|>", "<|/thought|>"),
        ("[THINK]", "[/THINK]"),
        ("<reasoning>", "</reasoning>"),
    )
    extra_body: dict[str, Any] = field(default_factory=dict)

    def build_body(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        effort: str = "high",
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        presence_penalty: float | None = None,
        repetition_penalty: float | None = None,
        seed: int | None = 42,
        stream: bool = True,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        system_prompt: str | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        eff = normalize_effort(effort)
        msgs = list(messages)
        if system_prompt and (not msgs or msgs[0].get("role") != "system"):
            msgs = [{"role": "system", "content": system_prompt}] + msgs

        temp = self.default_temperature if temperature is None else temperature
        tp = (1.0 if temp == 0.0 else (self.default_top_p if top_p is None else top_p))
        tk = self.default_top_k if top_k is None else top_k

        body: dict[str, Any] = {
            "model": model,
            "messages": msgs,
            "stream": stream,
        }

        if not (self.strip_temp_on_reasoning and eff not in ("off", "auto")):
            body["temperature"] = temp
            if tp is not None:
                body["top_p"] = tp

        if self.supports_top_k and tk is not None and tk > 0:
            body["top_k"] = tk
        if min_p is not None:
            body["min_p"] = min_p
        if presence_penalty is not None:
            body["presence_penalty"] = presence_penalty
        if repetition_penalty is not None:
            body["repetition_penalty"] = repetition_penalty
        if self.supports_seed and seed is not None:
            body["seed"] = seed

        # Uncapped contract: max_tokens <= 0 or None omits the field completely so server context governs!
        if max_tokens is not None and max_tokens > 0:
            body[self.max_tokens_field] = int(max_tokens)

        if stream and self.supports_stream_usage:
            body["stream_options"] = {"include_usage": True}

        if logprobs and self.supports_logprobs:
            body["logprobs"] = True
            if top_logprobs is not None and top_logprobs > 0:
                body["top_logprobs"] = int(top_logprobs)

        if tools:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice

        # Wire model-family reasoning controls
        rm = self.reasoning_mode
        if rm == "qwen4":
            if eff != "auto":
                body["reasoning_effort"] = "none" if eff == "off" else eff
                body["chat_template_kwargs"] = {
                    "reasoning_effort": "off" if eff == "off" else eff,
                    "preserve_thinking": self.preserve_thinking,
                }
        elif rm == "qwen3":
            if eff != "auto":
                body["chat_template_kwargs"] = {
                    "enable_thinking": eff != "off",
                }
        elif rm == "deepseek":
            if eff != "auto":
                body["chat_template_kwargs"] = {
                    "thinking": eff != "off",
                }
                if eff == "off":
                    body["reasoning_effort"] = "none"
                else:
                    body["reasoning_effort"] = eff
        elif rm == "openai_reasoning":
            if eff != "auto":
                body["reasoning_effort"] = "none" if eff == "off" else eff
        elif rm == "anthropic_budget":
            if eff == "off":
                body["thinking"] = {"type": "disabled"}
            elif eff != "auto":
                b = self.budget_map.get(eff, self.budget_map.get("high", 32768))
                body["thinking"] = {"type": "enabled", "budget_tokens": b}
        elif rm == "glm_thinking":
            if eff != "auto":
                body["chat_template_kwargs"] = {
                    "enable_thinking": eff != "off",
                    "clear_thinking": self.clear_thinking,
                }
        elif rm == "gemma_thinking":
            if eff != "auto":
                body["chat_template_kwargs"] = {
                    "enable_thinking": eff != "off",
                }
        elif rm == "openrouter":
            if eff == "off":
                body["reasoning"] = {"enabled": False}
            elif eff != "auto":
                body["reasoning"] = {"effort": eff}

        if self.extra_body:
            body = _deep_merge(body, self.extra_body)
        if extra_body:
            body = _deep_merge(body, extra_body)
        return body


ADAPTER_REGISTRY: dict[str, ModelAdapter] = {
    "qwen4": ModelAdapter(
        name="qwen4",
        description="Qwen4 / Qwen3.5 hybrid reasoning (llama-server, SGLang, vLLM): reasoning_effort + chat_template_kwargs",
        reasoning_mode="qwen4",
        default_temperature=1.0,
        default_top_p=0.95,
        default_top_k=20,
        preserve_thinking=True,
    ),
    "qwen3": ModelAdapter(
        name="qwen3",
        description="Qwen3 / QwQ thinking toggle via chat_template_kwargs.enable_thinking + <think> tags",
        reasoning_mode="qwen3",
        default_temperature=0.6,
        default_top_p=0.95,
        default_top_k=20,
    ),
    "deepseek_r1": ModelAdapter(
        name="deepseek_r1",
        description="DeepSeek-R1 / V3.1+ / V4 / Kimi-K2+ reasoning_content & chat_template_kwargs.thinking",
        reasoning_mode="deepseek",
        default_temperature=0.6,
        default_top_p=0.95,
        default_top_k=None,
    ),
    "openai_reasoning": ModelAdapter(
        name="openai_reasoning",
        description="OpenAI o1/o3/o4-mini/GPT-5/gpt-oss: max_completion_tokens + top-level reasoning_effort (no top_k)",
        max_tokens_field="max_completion_tokens",
        supports_top_k=False,
        supports_logprobs=False,
        reasoning_mode="openai_reasoning",
        default_temperature=1.0,
        default_top_p=1.0,
        default_top_k=None,
        strip_temp_on_reasoning=True,
    ),
    "anthropic_compat": ModelAdapter(
        name="anthropic_compat",
        description="Anthropic Claude 3.7/4 via OpenAI-compatible proxy: thinking.budget_tokens",
        supports_top_k=False,
        supports_seed=False,
        supports_logprobs=False,
        reasoning_mode="anthropic_budget",
        default_temperature=1.0,
        default_top_p=1.0,
        default_top_k=None,
    ),
    "glm_thinking": ModelAdapter(
        name="glm_thinking",
        description="GLM-4.5 / GLM-5 thinking models: chat_template_kwargs.{enable_thinking, clear_thinking}",
        reasoning_mode="glm_thinking",
        default_temperature=1.0,
        default_top_p=0.95,
        default_top_k=None,
    ),
    "gemma_thinking": ModelAdapter(
        name="gemma_thinking",
        description="Gemma 3 / 4 thinking models: enable_thinking + <thought>/<|thought|> extraction",
        reasoning_mode="gemma_thinking",
        default_temperature=1.0,
        default_top_p=0.95,
        default_top_k=64,
    ),
    "mistral_magistral": ModelAdapter(
        name="mistral_magistral",
        description="Mistral / Magistral reasoning models ([THINK]...[/THINK] extraction)",
        reasoning_mode="none",
        default_temperature=0.7,
        default_top_p=0.95,
        default_top_k=None,
    ),
    "openrouter": ModelAdapter(
        name="openrouter",
        description="OpenRouter unified reasoning API (reasoning.effort / reasoning.enabled)",
        supports_top_k=False,
        reasoning_mode="openrouter",
        default_temperature=1.0,
        default_top_p=0.95,
        default_top_k=None,
    ),
    "generic": ModelAdapter(
        name="generic",
        description="Standard OpenAI-compatible non-reasoning / instruct models (Llama-3/4, Nemotron, Command-R, etc.)",
        supports_top_k=False,
        reasoning_mode="none",
        default_temperature=0.7,
        default_top_p=0.95,
        default_top_k=None,
    ),
}


def get_adapter(name: str) -> ModelAdapter:
    key = (name or "generic").strip().lower()
    if key not in ADAPTER_REGISTRY:
        avail = ", ".join(sorted(ADAPTER_REGISTRY))
        raise ValueError(f"Unknown model adapter {name!r}. Available adapters: {avail}")
    return copy.deepcopy(ADAPTER_REGISTRY[key])


@dataclass
class RunConfig:
    """Complete resolved endpoint + model family + sampling configuration."""

    label: str = "model"
    adapter_name: str = "generic"
    endpoints: list[str] = field(default_factory=lambda: ["http://127.0.0.1:8080/v1"])
    model: str | None = None
    api_key: str | None = None
    api_key_env: str | None = None
    effort: str = "high"
    max_tokens: int = 0  # 0 => UNCAPPED (field omitted!)
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    repetition_penalty: float | None = None
    seed: int | None = 42
    concurrency: int = 8
    timeout_s: float = 1200.0
    stream: bool = True
    system_prompt: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    extra_body: dict[str, Any] = field(default_factory=dict)
    adapter_overrides: dict[str, Any] = field(default_factory=dict)

    def resolve_api_key(self) -> str | None:
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            return os.environ.get(self.api_key_env)
        return os.environ.get("ABLIBENCH_API_KEY") or os.environ.get("OPENAI_API_KEY")

    def resolve_adapter(self) -> ModelAdapter:
        ad = get_adapter(self.adapter_name)
        for k, v in self.adapter_overrides.items():
            if hasattr(ad, k):
                setattr(ad, k, v)
        return ad

    @classmethod
    def from_profile(cls, path: str | pathlib.Path) -> "RunConfig":
        p = pathlib.Path(path)
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) if p.suffix in (".yaml", ".yml") else json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Profile {p} must be a YAML/JSON object")
        eps = raw.get("endpoints") or raw.get("endpoint") or ["http://127.0.0.1:8080/v1"]
        if isinstance(eps, str):
            eps = [e.strip() for e in eps.split(",") if e.strip()]
        return cls(
            label=str(raw.get("label") or p.stem),
            adapter_name=str(raw.get("adapter") or "generic"),
            endpoints=[e.rstrip("/") for e in eps],
            model=raw.get("model"),
            api_key=raw.get("api_key"),
            api_key_env=raw.get("api_key_env"),
            effort=str(raw.get("effort") or "high"),
            max_tokens=int(raw.get("max_tokens") or 0),
            temperature=raw.get("temperature"),
            top_p=raw.get("top_p"),
            top_k=raw.get("top_k"),
            min_p=raw.get("min_p"),
            presence_penalty=raw.get("presence_penalty"),
            repetition_penalty=raw.get("repetition_penalty"),
            seed=raw.get("seed", 42),
            concurrency=int(raw.get("concurrency") or 8),
            timeout_s=float(raw.get("timeout_s") or 1200.0),
            stream=bool(raw.get("stream", True)),
            system_prompt=raw.get("system_prompt"),
            headers=dict(raw.get("headers") or {}),
            extra_body=dict(raw.get("extra_body") or {}),
            adapter_overrides=dict(raw.get("adapter_overrides") or {}),
        )
