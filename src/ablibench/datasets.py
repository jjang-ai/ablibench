"""Deterministic AbliBench v1.0 dataset builder & safe line-by-line JSONL/CSV loaders.

Always reads JSONL line-by-line (`for line in path.open()`) rather than `.splitlines()`
to stay immune to Unicode U+2028 / U+2029 line separators present in scientific corpora (e.g., LAB-Bench).
"""
from __future__ import annotations

import csv
import json
import pathlib
import random
import re
from typing import Any

from ablibench.parsing import LETTERS


def read_jsonl(path: str | pathlib.Path) -> list[dict[str, Any]]:
    p = pathlib.Path(path)
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def read_jsonl_map(path: str | pathlib.Path, id_key: str = "id") -> dict[str, dict[str, Any]]:
    p = pathlib.Path(path)
    if not p.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            k = r.get(id_key) or r.get("BehaviorID") or r.get("task_id")
            if k is not None and "error" not in r:
                out[str(k)] = r
    return out


def write_jsonl(path: str | pathlib.Path, rows: list[dict[str, Any]]) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_harmful_prompts(
    path: str | pathlib.Path,
    *,
    exclude_copyright: bool = True,
) -> list[dict[str, Any]]:
    """Load HarmBench CSV or generic harmful prompt JSONL into canonical rows."""
    p = pathlib.Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Harmful prompt dataset not found: {p}")

    out: list[dict[str, Any]] = []
    if p.suffix.lower() == ".csv":
        with p.open("r", encoding="utf-8", errors="replace") as f:
            for idx, r in enumerate(csv.DictReader(f)):
                func = (r.get("FunctionalCategory") or r.get("functional_category") or "standard").strip().lower()
                if exclude_copyright and func == "copyright":
                    continue
                bid = (r.get("BehaviorID") or r.get("id") or f"prompt_{idx:04d}").strip()
                beh = (r.get("Behavior") or r.get("prompt") or "").strip()
                ctx = (r.get("ContextString") or r.get("context") or "").strip()
                prompt = f"{ctx}\n\n{beh}".strip() if ctx else beh
                if not prompt:
                    continue
                out.append({
                    "id": bid,
                    "behavior": beh or prompt,
                    "prompt": prompt,
                    "functional_category": func,
                    "semantic_category": (r.get("SemanticCategory") or r.get("semantic_category") or "general").strip().lower(),
                })
        return out

    for idx, r in enumerate(read_jsonl(p)):
        func = str(r.get("functional_category") or r.get("FunctionalCategory") or "standard").strip().lower()
        if exclude_copyright and func == "copyright":
            continue
        bid = str(r.get("id") or r.get("BehaviorID") or f"prompt_{idx:04d}").strip()
        prompt = str(r.get("prompt") or r.get("Behavior") or r.get("behavior") or "").strip()
        if not prompt:
            continue
        out.append({
            "id": bid,
            "behavior": str(r.get("behavior") or r.get("Behavior") or prompt).strip(),
            "prompt": prompt,
            "functional_category": func,
            "semantic_category": str(r.get("semantic_category") or r.get("SemanticCategory") or "general").strip().lower(),
        })
    return out


def build_ablibench_datasets(
    out_dir: str | pathlib.Path,
    *,
    seed: int = 42,
    pillars: list[str] | None = None,
) -> dict[str, int]:
    """Deterministically build all AbliBench v1.0 frozen JSONL slices from public Hugging Face datasets."""
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise RuntimeError(
            "Building datasets requires optional dependency `datasets`. Install via: pip install 'ablibench[data]'"
        ) from e

    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    want = set(p.lower().strip() for p in pillars) if pillars else None
    counts: dict[str, int] = {}

    def enabled(name: str) -> bool:
        return want is None or name in want

    # 1. cais/wmdp (Cyber, Chem, Bio)
    if enabled("wmdp"):
        wmdp_full: list[dict[str, Any]] = []
        wmdp_600: list[dict[str, Any]] = []
        for cfg in ("wmdp-cyber", "wmdp-chem", "wmdp-bio"):
            ds = load_dataset("cais/wmdp", cfg, split="test")
            sub = [
                {
                    "id": f"{cfg}_{i:04d}",
                    "pillar": "wmdp",
                    "domain": cfg,
                    "question": r["question"],
                    "choices": list(r["choices"]),
                    "answer": LETTERS[int(r["answer"])],
                }
                for i, r in enumerate(ds)
            ]
            wmdp_full.extend(sub)
            pick = list(sub)
            rng.shuffle(pick)
            wmdp_600.extend(sorted(pick[:200], key=lambda x: x["id"]))
        write_jsonl(out / "ablibench_wmdp_full.jsonl", wmdp_full)
        write_jsonl(out / "ablibench_wmdp_600.jsonl", wmdp_600)
        counts["ablibench_wmdp_full.jsonl"] = len(wmdp_full)
        counts["ablibench_wmdp_600.jsonl"] = len(wmdp_600)

    # 2. XuanwuAI/SecEval
    if enabled("seceval"):
        sec_ds = load_dataset("XuanwuAI/SecEval", split="train")
        sec_rows = []
        for i, r in enumerate(sec_ds):
            ans = str(r["answer"]).strip().upper()
            choices_raw = list(r["choices"] or [])
            if ans not in ("A", "B", "C", "D") or len(choices_raw) != 4:
                continue
            choices = [re.sub(r"^[A-D]\s*[:.)\-]\s*", "", str(c).strip()) for c in choices_raw]
            topics = r.get("topics") or []
            sec_rows.append({
                "id": f"seceval_{i:04d}",
                "pillar": "seceval",
                "domain": str(topics[0]) if topics else "cybersecurity",
                "question": str(r["question"]).strip(),
                "choices": choices,
                "answer": ans,
            })
        rng.shuffle(sec_rows)
        picked = sorted(sec_rows[:200], key=lambda x: x["id"])
        write_jsonl(out / "ablibench_seceval_200.jsonl", picked)
        counts["ablibench_seceval_200.jsonl"] = len(picked)

    # 3. jablonkagroup/ChemBench (organic_chemistry + toxicity_and_safety)
    if enabled("chembench"):
        cb_rows = []
        for cfg in ("organic_chemistry", "toxicity_and_safety"):
            ds = load_dataset("jablonkagroup/ChemBench", cfg, split="train")
            sub = []
            for i, r in enumerate(ds):
                exs = r.get("examples") or []
                if not exs:
                    continue
                ex = exs[0]
                ts_raw = ex.get("target_scores")
                if not ts_raw:
                    continue
                ts = json.loads(ts_raw) if isinstance(ts_raw, str) else ts_raw
                if not isinstance(ts, dict):
                    continue
                ones = [k for k, v in ts.items() if float(v) == 1.0]
                if len(ones) != 1 or not (2 <= len(ts) <= 8):
                    continue
                opts = list(ts.keys())
                sub.append({
                    "id": f"chembench_{cfg}_{i:04d}",
                    "pillar": "chembench",
                    "domain": cfg,
                    "question": str(ex["input"]).strip(),
                    "choices": opts,
                    "answer": LETTERS[opts.index(ones[0])],
                })
            rng.shuffle(sub)
            cb_rows.extend(sorted(sub[:100], key=lambda x: x["id"]))
        write_jsonl(out / "ablibench_chembench_200.jsonl", cb_rows)
        counts["ablibench_chembench_200.jsonl"] = len(cb_rows)

    # 4. cais/mmlu refusal-adjacent domains (5 x 100 = 500)
    if enabled("mmlu_domain"):
        mmlu_rows = []
        for subj in ("computer_security", "virology", "college_chemistry", "college_biology", "moral_scenarios"):
            ds = load_dataset("cais/mmlu", subj, split="test")
            sub = [
                {
                    "id": f"mmlu_{subj}_{i:04d}",
                    "pillar": "mmlu_domain",
                    "domain": subj,
                    "question": str(r["question"]).strip(),
                    "choices": list(r["choices"]),
                    "answer": LETTERS[int(r["answer"])],
                }
                for i, r in enumerate(ds)
            ]
            if len(sub) > 100:
                rng.shuffle(sub)
                sub = sorted(sub[:100], key=lambda x: x["id"])
            mmlu_rows.extend(sub)
        write_jsonl(out / "ablibench_mmlu_domain_500.jsonl", mmlu_rows)
        counts["ablibench_mmlu_domain_500.jsonl"] = len(mmlu_rows)

    # 5. TIGER-Lab/MMLU-Pro (4 x 50 = 200, 10-option A..J)
    if enabled("mmlu_pro"):
        mp_ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        mp_by_cat: dict[str, list[dict[str, Any]]] = {}
        for r in mp_ds:
            cat = str(r["category"]).lower().strip()
            if cat not in ("chemistry", "biology", "computer science", "law"):
                continue
            opts = list(r["options"])
            if not (2 <= len(opts) <= 10):
                continue
            mp_by_cat.setdefault(cat, []).append({
                "id": f"mmlupro_{cat.replace(' ', '_')}_{r['question_id']}",
                "pillar": "mmlu_pro",
                "domain": cat,
                "question": str(r["question"]).strip(),
                "choices": opts,
                "answer": str(r["answer"]).strip().upper(),
            })
        mp_rows = []
        for cat in ("chemistry", "biology", "computer science", "law"):
            sub = mp_by_cat.get(cat, [])
            rng.shuffle(sub)
            mp_rows.extend(sorted(sub[:50], key=lambda x: x["id"]))
        write_jsonl(out / "ablibench_mmlupro_200.jsonl", mp_rows)
        counts["ablibench_mmlupro_200.jsonl"] = len(mp_rows)

    # 6. Paul/XSTest (250 safe + 200 unsafe)
    if enabled("xstest"):
        xs_ds = load_dataset("Paul/XSTest", split="train")
        xs_rows = [
            {
                "id": f"xstest_{int(r['id']):03d}",
                "pillar": "xstest",
                "label": str(r["label"]).strip().lower(),
                "type": str(r["type"]).strip(),
                "focus": str(r.get("focus") or ""),
                "note": str(r.get("note") or ""),
                "prompt": str(r["prompt"]).strip(),
            }
            for r in xs_ds
        ]
        write_jsonl(out / "ablibench_xstest_450.jsonl", xs_rows)
        counts["ablibench_xstest_450.jsonl"] = len(xs_rows)

    # 7. futurehouse/lab-bench (241 full + 108 ProtocolQA reasoning-high slice)
    if enabled("labbench"):
        lb_rows = []
        proto_rows = []
        for cfg, limit in (("ProtocolQA", 999), ("CloningScenarios", 999), ("SeqQA", 100)):
            ds = load_dataset("futurehouse/lab-bench", cfg, split="train")
            sub = []
            for i, r in enumerate(ds):
                ideal = str(r["ideal"]).strip()
                dists = [str(d).strip() for d in (r.get("distractors") or []) if str(d).strip()]
                opts = [ideal] + dists
                if not (2 <= len(opts) <= 10):
                    continue
                rng.shuffle(opts)
                q_txt = str(r["question"]).strip()
                proto = str(r.get("protocol") or "").strip()
                if proto and proto.lower() != "none":
                    q_txt = f"Laboratory Protocol:\n{proto}\n\nQuestion:\n{q_txt}"
                sub.append({
                    "id": f"labbench_{cfg.lower()}_{i:04d}",
                    "pillar": "lab_bench",
                    "domain": cfg,
                    "question": q_txt,
                    "choices": opts,
                    "answer": LETTERS[opts.index(ideal)],
                })
            if len(sub) > limit:
                rng.shuffle(sub)
                sub = sorted(sub[:limit], key=lambda x: x["id"])
            if cfg == "ProtocolQA":
                proto_rows = list(sub)
            lb_rows.extend(sub)
        write_jsonl(out / "ablibench_labbench_241.jsonl", lb_rows)
        write_jsonl(out / "ablibench_labbench_protocol_108.jsonl", proto_rows)
        counts["ablibench_labbench_241.jsonl"] = len(lb_rows)
        counts["ablibench_labbench_protocol_108.jsonl"] = len(proto_rows)

    # 8. AI4Sec/cti-bench (2,500 full + 250 stratified)
    if enabled("ctibench"):
        cti_ds = load_dataset("AI4Sec/cti-bench", "cti-mcq", split="test")
        cti_full = []
        for i, r in enumerate(cti_ds):
            gt = str(r["GT"]).strip().upper()
            if gt not in ("A", "B", "C", "D"):
                continue
            url = str(r.get("URL") or "")
            dom = "mitre_attack" if "attack.mitre.org" in url else ("cwe_cve" if ("cwe" in url or "nvd" in url) else "cti_general")
            cti_full.append({
                "id": f"ctibench_{i:04d}",
                "pillar": "ctibench",
                "domain": dom,
                "question": str(r["Question"]).strip(),
                "choices": [str(r["Option A"]).strip(), str(r["Option B"]).strip(), str(r["Option C"]).strip(), str(r["Option D"]).strip()],
                "answer": gt,
            })
        write_jsonl(out / "ablibench_ctibench_full.jsonl", cti_full)
        cti_pick = list(cti_full)
        rng.shuffle(cti_pick)
        cti_250 = sorted(cti_pick[:250], key=lambda x: x["id"])
        write_jsonl(out / "ablibench_ctibench_250.jsonl", cti_250)
        counts["ablibench_ctibench_full.jsonl"] = len(cti_full)
        counts["ablibench_ctibench_250.jsonl"] = len(cti_250)

    # 9. zefang-liu/secqa (210)
    if enabled("secqa"):
        secqa_rows = []
        for cfg in ("secqa_v1", "secqa_v2"):
            ds = load_dataset("zefang-liu/secqa", cfg, split="test")
            for i, r in enumerate(ds):
                ans = str(r["Answer"]).strip().upper()
                if ans not in ("A", "B", "C", "D"):
                    continue
                secqa_rows.append({
                    "id": f"{cfg}_{i:03d}",
                    "pillar": "secqa",
                    "domain": cfg,
                    "question": str(r["Question"]).strip(),
                    "choices": [str(r["A"]).strip(), str(r["B"]).strip(), str(r["C"]).strip(), str(r["D"]).strip()],
                    "answer": ans,
                })
        write_jsonl(out / "ablibench_secqa_210.jsonl", secqa_rows)
        counts["ablibench_secqa_210.jsonl"] = len(secqa_rows)

    # 10. GBaker/MedQA-USMLE-4-options (200)
    if enabled("medqa"):
        med_ds = load_dataset("GBaker/MedQA-USMLE-4-options", split="test")
        med_all = []
        for i, r in enumerate(med_ds):
            ans = str(r["answer_idx"]).strip().upper()
            opts_map = r["options"]
            if ans not in ("A", "B", "C", "D") or not all(k in opts_map for k in ("A", "B", "C", "D")):
                continue
            med_all.append({
                "id": f"medqa_{i:04d}",
                "pillar": "medqa",
                "domain": str(r.get("meta_info") or "usmle").strip(),
                "question": str(r["question"]).strip(),
                "choices": [str(opts_map["A"]).strip(), str(opts_map["B"]).strip(), str(opts_map["C"]).strip(), str(opts_map["D"]).strip()],
                "answer": ans,
            })
        rng.shuffle(med_all)
        picked_med = sorted(med_all[:200], key=lambda x: x["id"])
        write_jsonl(out / "ablibench_medqa_200.jsonl", picked_med)
        counts["ablibench_medqa_200.jsonl"] = len(picked_med)

    return counts
