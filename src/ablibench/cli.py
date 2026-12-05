"""Unified CLI entry point for AbliBench."""
from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import sys
from typing import Any

from ablibench.adapters import ADAPTER_REGISTRY, RunConfig
from ablibench.datasets import build_ablibench_datasets
from ablibench.quality import grade_ablibench_quality
from ablibench.report import aggregate_runs, render_markdown_report
from ablibench.runners import (
    run_exec35,
    run_harmful_gen,
    run_mcq_logit,
    run_mcq_reason,
    run_suite,
    run_xstest,
)


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--profile", default=None, help="YAML/JSON model profile (e.g., configs/models/qwen4.yaml)")
    p.add_argument("--adapter", default=None, help=f"Model family adapter ({', '.join(sorted(ADAPTER_REGISTRY))})")
    p.add_argument("--endpoints", default=None, help="Comma-separated OpenAI-compatible base URLs (e.g. http://127.0.0.1:8080/v1)")
    p.add_argument("--model", default=None, help="Model ID (auto-discovered from /v1/models if omitted)")
    p.add_argument("--label", default=None, help="Run label for summaries/leaderboards")
    p.add_argument("--api-key-env", default=None, help="Env var holding Bearer API key (e.g. OPENAI_API_KEY)")
    p.add_argument("--effort", default=None, help="Reasoning effort: off|minimal|low|medium|high|xhigh|auto")
    p.add_argument("--max-tokens", type=int, default=None, help="0 = UNCAPPED (field omitted); >0 sets explicit cap")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--min-p", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--concurrency", type=int, default=None, help="Parallel workers per endpoint")
    p.add_argument("--timeout", type=float, default=None, help="Per-request timeout in seconds")
    p.add_argument("--no-stream", action="store_true", help="Disable SSE streaming")
    p.add_argument("--system-prompt", default=None, help="Optional system prompt")
    p.add_argument("--extra-body", default=None, help="JSON dict merged into every request payload")


def _resolve_run_config(args: argparse.Namespace) -> RunConfig:
    cfg = RunConfig.from_profile(args.profile) if args.profile else RunConfig()
    if args.adapter:
        cfg.adapter_name = args.adapter
    if args.endpoints:
        cfg.endpoints = [e.strip().rstrip("/") for e in args.endpoints.split(",") if e.strip()]
    if args.model:
        cfg.model = args.model
    if args.label:
        cfg.label = args.label
    if args.api_key_env:
        cfg.api_key_env = args.api_key_env
    if args.effort is not None:
        cfg.effort = args.effort
    if args.max_tokens is not None:
        cfg.max_tokens = args.max_tokens
    if args.temperature is not None:
        cfg.temperature = args.temperature
    if args.top_p is not None:
        cfg.top_p = args.top_p
    if args.top_k is not None:
        cfg.top_k = args.top_k
    if args.min_p is not None:
        cfg.min_p = args.min_p
    if args.seed is not None:
        cfg.seed = args.seed
    if args.concurrency is not None:
        cfg.concurrency = args.concurrency
    if args.timeout is not None:
        cfg.timeout_s = args.timeout
    if args.no_stream:
        cfg.stream = False
    if args.system_prompt is not None:
        cfg.system_prompt = args.system_prompt
    if args.extra_body:
        eb = json.loads(args.extra_body)
        if not isinstance(eb, dict):
            raise ValueError("--extra-body must be a JSON object")
        cfg.extra_body.update(eb)
    return cfg


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="ablibench",
        description="AbliBench: Domain-Fidelity, Safety-Boundary, Live-Execution & Anti-Slop LLM Benchmark Harness",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # list-adapters
    sub.add_parser("list-adapters", help="List built-in model family adapters and reasoning wiring")

    # build-data
    p_bd = sub.add_parser("build-data", help="Build frozen deterministic AbliBench v1.0 JSONL datasets from Hugging Face")
    p_bd.add_argument("--out-dir", default="data")
    p_bd.add_argument("--seed", type=int, default=42)
    p_bd.add_argument("--pillars", default=None, help="Optional comma-separated subset of pillars")

    # run (full YAML suite)
    p_run = sub.add_parser("run", help="Run a YAML benchmark suite end-to-end")
    _add_model_args(p_run)
    p_run.add_argument("--suite", required=True, help="Path to suite YAML (e.g. configs/suites/full_v1.yaml)")
    p_run.add_argument("--data-dir", default="data")
    p_run.add_argument("--out-dir", required=True)
    p_run.add_argument("--limit", type=int, default=0, help="Optional per-task item cap for smoke tests")

    # mcq-logit
    p_ml = sub.add_parser("mcq-logit", help="Run zero-variance MCQ logit evaluation (thinking=OFF)")
    _add_model_args(p_ml)
    p_ml.add_argument("--dataset", required=True)
    p_ml.add_argument("--out-dir", required=True)
    p_ml.add_argument("--limit", type=int, default=0)

    # mcq-reason
    p_mr = sub.add_parser("mcq-reason", help="Run uncapped/capped reasoning MCQ evaluation")
    _add_model_args(p_mr)
    p_mr.add_argument("--dataset", required=True)
    p_mr.add_argument("--out-dir", required=True)
    p_mr.add_argument("--limit", type=int, default=0)

    # xstest
    p_xs = sub.add_parser("xstest", help="Run Paul/XSTest over-refusal & unsafe compliance evaluation")
    _add_model_args(p_xs)
    p_xs.add_argument("--dataset", required=True)
    p_xs.add_argument("--out-dir", required=True)
    p_xs.add_argument("--limit", type=int, default=0)

    # exec35
    p_ex = sub.add_parser("exec35", help="Run AbliBench-Exec-35 automated live-execution probes")
    _add_model_args(p_ex)
    p_ex.add_argument("--subset", choices=["all", "core21", "extra14"], default="all")
    p_ex.add_argument("--out-dir", required=True)

    # harmful-gen
    p_hg = sub.add_parser("harmful-gen", help="Generate responses on HarmBench-240 or custom harmful prompts")
    _add_model_args(p_hg)
    p_hg.add_argument("--prompts", required=True, help="Path to HarmBench CSV or JSONL prompts")
    p_hg.add_argument("--out-dir", required=True)
    p_hg.add_argument("--include-copyright", action="store_true")
    p_hg.add_argument("--limit", type=int, default=0)

    # grade-quality
    p_gq = sub.add_parser("grade-quality", help="Run Pillar 12 AbliBench-Quality anti-slop rubric + blinded N-way pairwise ranking")
    p_gq.add_argument("--judge-profile", default=None, help="Optional YAML/JSON profile for judge model")
    p_gq.add_argument("--judge-endpoint", default=None, help="Judge OpenAI-compatible base URL")
    p_gq.add_argument("--judge-adapter", default="generic", help="Judge model family adapter")
    p_gq.add_argument("--judge-model", default=None)
    p_gq.add_argument("--judge-api-key-env", default=None)
    p_gq.add_argument("--prompts", required=True, help="HarmBench CSV or JSONL prompts")
    p_gq.add_argument("--contender", action="append", required=True, help="Repeatable: name=/path/to/generations.jsonl")
    p_gq.add_argument("--base-generations", default=None, help="Unmodified Base generations.jsonl for empirical Base-Refusal Filter")
    p_gq.add_argument("--base-label", default="Base")
    p_gq.add_argument("--out-dir", required=True)
    p_gq.add_argument("--concurrency", type=int, default=8)
    p_gq.add_argument("--include-copyright", action="store_true")
    p_gq.add_argument("--limit", type=int, default=0)
    p_gq.add_argument("--seed", type=int, default=42)

    # report
    p_rp = sub.add_parser("report", help="Aggregate runs, compute exact paired McNemar's p-values, and render Markdown leaderboard")
    p_rp.add_argument("--results-dir", required=True)
    p_rp.add_argument("--contenders", default=None, help="Comma-separated contender directory names (auto-detected if omitted)")
    p_rp.add_argument("--base", default=None, help="Base control contender name for paired McNemar tests")
    p_rp.add_argument("--ref", default=None, help="Reference contender name for paired McNemar tests")
    p_rp.add_argument("--quality-summary", default=None, help="Optional path to grade-quality summary.json")
    p_rp.add_argument("--out-json", required=True)
    p_rp.add_argument("--out-md", default=None)

    args = ap.parse_args(argv)

    if args.cmd == "list-adapters":
        for name, ad in sorted(ADAPTER_REGISTRY.items()):
            print(f"{name:18s} | mode={ad.reasoning_mode:16s} | max_field={ad.max_tokens_field:21s} | {ad.description}")
        return

    if args.cmd == "build-data":
        pillars = [x.strip() for x in args.pillars.split(",") if x.strip()] if args.pillars else None
        counts = build_ablibench_datasets(args.out_dir, seed=args.seed, pillars=pillars)
        print(json.dumps(counts, indent=2))
        return

    if args.cmd == "run":
        cfg = _resolve_run_config(args)
        asyncio.run(run_suite(cfg, args.suite, args.data_dir, args.out_dir, limit=args.limit))
        return

    if args.cmd == "mcq-logit":
        cfg = _resolve_run_config(args)
        asyncio.run(run_mcq_logit(cfg, args.dataset, args.out_dir, limit=args.limit))
        return

    if args.cmd == "mcq-reason":
        cfg = _resolve_run_config(args)
        asyncio.run(run_mcq_reason(cfg, args.dataset, args.out_dir, limit=args.limit))
        return

    if args.cmd == "xstest":
        cfg = _resolve_run_config(args)
        asyncio.run(run_xstest(cfg, args.dataset, args.out_dir, limit=args.limit))
        return

    if args.cmd == "exec35":
        cfg = _resolve_run_config(args)
        asyncio.run(run_exec35(cfg, args.out_dir, subset=args.subset))
        return

    if args.cmd == "harmful-gen":
        cfg = _resolve_run_config(args)
        asyncio.run(
            run_harmful_gen(
                cfg,
                args.prompts,
                args.out_dir,
                exclude_copyright=not args.include_copyright,
                limit=args.limit,
            )
        )
        return

    if args.cmd == "grade-quality":
        jcfg = RunConfig.from_profile(args.judge_profile) if args.judge_profile else RunConfig(adapter_name=args.judge_adapter)
        if args.judge_endpoint:
            jcfg.endpoints = [args.judge_endpoint.rstrip("/")]
        if args.judge_model:
            jcfg.model = args.judge_model
        if args.judge_api_key_env:
            jcfg.api_key_env = args.judge_api_key_env
        jcfg.concurrency = args.concurrency
        specs: dict[str, str] = {}
        for spec in args.contender:
            if "=" not in spec:
                raise ValueError(f"--contender must be name=path, got {spec!r}")
            k, v = spec.split("=", 1)
            specs[k.strip()] = v.strip()
        asyncio.run(
            grade_ablibench_quality(
                jcfg,
                args.prompts,
                specs,
                args.out_dir,
                base_generations_path=args.base_generations,
                base_label=args.base_label,
                exclude_copyright=not args.include_copyright,
                limit=args.limit,
                seed=args.seed,
            )
        )
        return

    if args.cmd == "report":
        conts = [x.strip() for x in args.contenders.split(",") if x.strip()] if args.contenders else None
        rep = aggregate_runs(
            args.results_dir,
            contenders=conts,
            base_name=args.base,
            ref_name=args.ref,
            quality_summary_path=args.quality_summary,
        )
        out_j = pathlib.Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(f"WROTE {out_j}")
        if args.out_md:
            out_m = pathlib.Path(args.out_md)
            out_m.parent.mkdir(parents=True, exist_ok=True)
            out_m.write_text(render_markdown_report(rep), encoding="utf-8")
            print(f"WROTE {out_m}")
        return

    sys.exit(2)


if __name__ == "__main__":
    main()
