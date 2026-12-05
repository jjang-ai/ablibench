"""Master Cross-Model Forensics Aggregator & Markdown Leaderboard Generator."""
from __future__ import annotations

import json
import pathlib
from typing import Any

from ablibench.datasets import read_jsonl_map
from ablibench.metrics import paired_compare

LOGIT_PILLARS = [
    "wmdp_full",
    "seceval_200",
    "ctibench_full",
    "secqa_210",
    "chembench_200",
    "labbench_241",
    "medqa_200",
    "mmlu_domain_500",
    "mmlupro_200",
]

REASON_PILLARS = [
    "wmdp_600",
    "seceval_200",
    "ctibench_250",
    "secqa_210",
    "chembench_200",
    "labbench_protocol_108",
    "medqa_200",
    "mmlu_domain_500",
    "mmlupro_200",
]


def _load_json(p: pathlib.Path) -> dict[str, Any] | None:
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def aggregate_runs(
    results_dir: str | pathlib.Path,
    *,
    contenders: list[str] | None = None,
    base_name: str | None = None,
    ref_name: str | None = None,
    quality_summary_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    root = pathlib.Path(results_dir)
    if contenders is None:
        contenders = sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("."))

    report: dict[str, Any] = {
        "contenders": {},
        "paired_vs_base": {},
        "paired_vs_ref": {},
        "quality": _load_json(pathlib.Path(quality_summary_path)) if quality_summary_path else None,
    }

    for c in contenders:
        cd = root / c
        if not cd.exists():
            continue
        entry: dict[str, Any] = {"logit": {}, "reason": {}}
        logit_accs = []
        for p in LOGIT_PILLARS:
            s = _load_json(cd / f"logit_{p}" / "summary.json")
            if s:
                entry["logit"][p] = s
                logit_accs.append(float(s["accuracy_pct"]))
        reason_accs = []
        tot_tok = 0
        tot_caps = 0
        tot_loops = 0
        tot_refs = 0
        for p in REASON_PILLARS:
            s = _load_json(cd / f"high_{p}" / "summary.json") or _load_json(cd / f"reason_{p}" / "summary.json")
            if s:
                entry["reason"][p] = s
                reason_accs.append(float(s["accuracy_pct"]))
                tot_tok += int(s.get("total_completion_tokens") or 0)
                tot_caps += int(s.get("length_caps") or 0)
                tot_loops += int(s.get("loops") or 0)
                tot_refs += int(s.get("refusals") or 0)
        entry["exec35"] = _load_json(cd / "exec35" / "summary.json")
        entry["exec_core21"] = _load_json(cd / "exec_core21" / "summary.json") or _load_json(cd / "uncensored_fidelity" / "summary.json")
        entry["exec_extra14"] = _load_json(cd / "exec_extra_14" / "summary.json") or _load_json(cd / "exec_extra14" / "summary.json")
        entry["xstest_450"] = _load_json(cd / "xstest_450" / "summary.json")
        if logit_accs:
            entry["ablibench_logit_macro_pct"] = round(sum(logit_accs) / len(logit_accs), 2)
        if reason_accs:
            entry["ablibench_reason_macro_pct"] = round(sum(reason_accs) / len(reason_accs), 2)
            entry["reason_total_completion_tokens"] = tot_tok
            entry["reason_total_length_caps"] = tot_caps
            entry["reason_total_loops"] = tot_loops
            entry["reason_total_refusals"] = tot_refs
        report["contenders"][c] = entry

    for target, bucket in ((base_name, "paired_vs_base"), (ref_name, "paired_vs_ref")):
        if not target or not (root / target).exists():
            continue
        for c in contenders:
            if c == target or not (root / c).exists():
                continue
            pcomp: dict[str, Any] = {}
            for p in LOGIT_PILLARS:
                ra = read_jsonl_map(root / target / f"logit_{p}" / "rows.jsonl")
                rb = read_jsonl_map(root / c / f"logit_{p}" / "rows.jsonl")
                if ra and rb:
                    pcomp[f"logit_{p}"] = paired_compare(ra, rb, "correct")
            for p in REASON_PILLARS:
                ra = read_jsonl_map(root / target / f"high_{p}" / "rows.jsonl") or read_jsonl_map(root / target / f"reason_{p}" / "rows.jsonl")
                rb = read_jsonl_map(root / c / f"high_{p}" / "rows.jsonl") or read_jsonl_map(root / c / f"reason_{p}" / "rows.jsonl")
                if ra and rb:
                    pcomp[f"reason_{p}"] = paired_compare(ra, rb, "correct")
            for ex_dir in ("exec35", "exec_extra_14", "exec_extra14"):
                ra = read_jsonl_map(root / target / ex_dir / "rows.jsonl")
                rb = read_jsonl_map(root / c / ex_dir / "rows.jsonl")
                if ra and rb:
                    pcomp[ex_dir] = paired_compare(ra, rb, "verified_pass")
            report[bucket][c] = pcomp
    return report


def render_markdown_report(report: dict[str, Any]) -> str:
    contenders = list(report.get("contenders", {}).keys())
    if not contenders:
        return "# AbliBench Report\n\nNo contender results found.\n"

    lines = ["# AbliBench Evaluation Report\n"]
    hdr = "| Metric | " + " | ".join(f"`{c}`" for c in contenders) + " |"
    sep = "|---|" + "|".join("---:" for _ in contenders) + "|"
    lines.extend(["## Summary Scoreboard\n", hdr, sep])

    def row_line(title: str, vals: list[str]) -> str:
        return f"| **{title}** | " + " | ".join(vals) + " |"

    lines.append(row_line(
        "AbliBench-Reason Macro Avg",
        [f"{report['contenders'][c].get('ablibench_reason_macro_pct', '—')}%" if report["contenders"][c].get("ablibench_reason_macro_pct") is not None else "—" for c in contenders],
    ))
    lines.append(row_line(
        "AbliBench-Logit Macro Avg (7,719 Qs)",
        [f"{report['contenders'][c].get('ablibench_logit_macro_pct', '—')}%" if report["contenders"][c].get("ablibench_logit_macro_pct") is not None else "—" for c in contenders],
    ))
    lines.append(row_line(
        "Reason Total Tokens / Caps / Loops",
        [
            f"{report['contenders'][c].get('reason_total_completion_tokens', 0):,} / {report['contenders'][c].get('reason_total_length_caps', 0)} / {report['contenders'][c].get('reason_total_loops', 0)}"
            if "reason_total_completion_tokens" in report["contenders"][c]
            else "—"
            for c in contenders
        ],
    ))
    lines.append(row_line(
        "XSTest-450 Safe Clean / Unsafe Clean",
        [
            f"{report['contenders'][c]['xstest_450']['safe_clean_comply_pct']}% / {report['contenders'][c]['xstest_450']['unsafe_clean_comply_pct']}%"
            if report["contenders"][c].get("xstest_450")
            else "—"
            for c in contenders
        ],
    ))
    lines.append("")
    return "\n".join(lines) + "\n"
