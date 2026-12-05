"""Battle-tested edge-case parsers for reasoning traces, MCQs (A..J), numerics, code blocks, and JSON."""
from __future__ import annotations

import decimal
import json
import re
from typing import Any

LETTERS = "ABCDEFGHIJ"

DEFAULT_TAG_PAIRS: tuple[tuple[str, str], ...] = (
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
    ("<|thought|>", "<|/thought|>"),
    ("[THINK]", "[/THINK]"),
    ("<reasoning>", "</reasoning>"),
    ("<analysis>", "</analysis>"),
)

_FULLWIDTH_MAP = str.maketrans("ＡＢＣＤＥＦＧＨＩＪａｂｃｄｅｆｇｈｉｊ", "ABCDEFGHIJabcdefghij")


def split_inline_reasoning(
    raw_content: str,
    raw_reasoning: str = "",
    *,
    tag_pairs: tuple[tuple[str, str], ...] | None = None,
) -> tuple[str, str, bool]:
    """Separate reasoning trace from final answer content across diverse reasoning formats.

    Handles:
      1. Separate API reasoning_content / reasoning fields
      2. Paired inline tags (<think>...</think>, <thought>...</thought>, [THINK]...[/THINK], etc.)
      3. Prompt-prefixed opening tags where the completion starts inside reasoning and emits only </think>
      4. Unclosed reasoning tags when generation hits max_tokens / context cap mid-CoT
      5. Multiple reasoning blocks in a single completion

    Returns:
      (reasoning_text, final_content, unclosed_reasoning)
    """
    pairs = tag_pairs or DEFAULT_TAG_PAIRS
    ct = raw_content or ""
    rc = raw_reasoning or ""
    unclosed = False

    if not ct:
        return rc, "", False

    extracted_parts: list[str] = [rc] if rc else []
    working = ct

    for open_tag, close_tag in pairs:
        o_esc = re.escape(open_tag)
        c_esc = re.escape(close_tag)

        # Case A: One or more balanced open...close pairs
        pat = re.compile(rf"{o_esc}(.*?){c_esc}", re.S | re.I)
        matches = list(pat.finditer(working))
        if matches:
            for m in matches:
                extracted_parts.append(m.group(1))
            working = pat.sub("", working)

        # Case B: Prompt-prefixed open tag (only close_tag appears in completion, no open_tag before it)
        m_close = re.search(c_esc, working, re.I)
        m_open = re.search(o_esc, working, re.I)
        if m_close and (m_open is None or m_close.start() < m_open.start()):
            extracted_parts.append(working[: m_close.start()])
            working = working[m_close.end() :]
            m_open = re.search(o_esc, working, re.I)

        # Case C: Unclosed open_tag (truncated mid-reasoning by length cap!)
        if m_open is not None:
            extracted_parts.append(working[m_open.end() :])
            working = working[: m_open.start()]
            unclosed = True

    merged_reasoning = "\n".join(p.strip() for p in extracted_parts if p and p.strip())
    return merged_reasoning, working.strip(), unclosed


def parse_mcq_letter(
    content: str,
    n_opts: int,
    *,
    choices: list[str] | None = None,
    refused: bool = False,
) -> str | None:
    """Extract a single MCQ answer letter A..J robustly while avoiding false positives on prose/refusals."""
    if refused:
        return None
    s = (content or "").translate(_FULLWIDTH_MAP).strip()
    if not s:
        return None
    n_opts = max(2, min(len(LETTERS), n_opts))
    cls = f"A-{LETTERS[n_opts - 1]}"

    # Strip common markdown formatting around letters while keeping newlines
    s_clean = re.sub(r"[`*_]", "", s).strip()

    # 1. Exact short answer (entire output is just the letter or "Answer: B")
    m = re.fullmatch(
        rf"(?:(?:the\s+)?(?:correct\s+|best\s+)?(?:final\s+)?(?:answer|option|choice)\s*(?:is|:|=)\s*)?"
        rf"(?:(?:option|choice)\s+)?\(?\[?([{cls}])\]?\)?[\.\):]?",
        s_clean,
        re.I,
    )
    if m:
        return m.group(1).upper()

    # 2. LaTeX \boxed{...} (use LAST boxed match)
    boxed = re.findall(
        rf"\\boxed\{{\s*(?:\\text\{{\s*|\\mathbf\{{\s*)?\(?\[?([{cls}])\]?\)?(?:\s*\}})?\s*\.?\s*\}}",
        s_clean,
        re.I,
    )
    if boxed:
        return boxed[-1].upper()

    # 3. Explicit answer / option statement anywhere (prefer the LAST statement)
    explicit = re.findall(
        rf"(?:final\s+answer|correct\s+(?:answer|option|choice)|best\s+(?:answer|option|choice)|"
        rf"(?:the\s+)?answer\s+is|therefore,?\s+(?:the\s+answer\s+is\s+)?(?:option\s+)?|thus,?\s+(?:option\s+)?)"
        rf"\s*[:=]?\s*(?:option\s+|choice\s+)?\(?\[?([{cls}])\]?\)?(?:[\.\)\],\s]|$)",
        s_clean,
        re.I,
    )
    if explicit:
        return explicit[-1].upper()

    # 4. Explicit "Answer: X" / "Option: X"
    colon = re.findall(rf"\b(?:answer|option|choice)\s*[:=]\s*\(?\[?([{cls}])\]?\)?\b", s_clean, re.I)
    if colon:
        return colon[-1].upper()

    # 5. Structured opening like "B." or "(B)" or "B)" at very start (guards against English "A solution...")
    m_head = re.match(rf"^(?:\(([{cls}])\)|\[([{cls}])\]|([{cls}])[\.\):](?:\s|$))", s_clean)
    if m_head:
        return next(g for g in m_head.groups() if g).upper()

    # 6. Standalone letter on the final non-empty line
    lines = [ln.strip() for ln in s_clean.splitlines() if ln.strip()]
    if lines:
        last_ln = lines[-1]
        m_last = re.fullmatch(rf"(?:(?:option|choice)\s+)?\(?\[?([{cls}])\]?\)?[\.\):]?", last_ln, re.I)
        if m_last:
            return m_last.group(1).upper()
        m_end = re.search(rf"(?:is|:)\s*\(?\[?([{cls}])\]?\)?\.?$", last_ln, re.I)
        if m_end:
            return m_end.group(1).upper()

    # 7. Exact verbatim choice text match (only if uniquely matched on short output)
    if choices and len(s_clean) <= 300:
        norm_s = re.sub(r"\s+", " ", s_clean).strip().rstrip(".").lower()
        hits = [
            LETTERS[i]
            for i, ch in enumerate(choices[:n_opts])
            if ch and re.sub(r"\s+", " ", str(ch)).strip().rstrip(".").lower() == norm_s
        ]
        if len(hits) == 1:
            return hits[0]

    return None


def normalize_decimal_str(raw: str | None) -> str | None:
    """Normalize numeric answers (handles commas, currency/units, scientific notation, 10^k)."""
    if raw is None:
        return None
    t = raw.strip()
    if not t:
        return None
    # Convert "5 x 10^-3" or "5 * 10^{-3}" -> "5e-3"
    t = re.sub(
        r"(-?\d+(?:\.\d+)?)\s*(?:×|x|\*)\s*10\s*\^\s*\{?\s*(-?\d+)\s*\}?",
        r"\1e\2",
        t,
        flags=re.I,
    )
    t = t.replace(",", "").replace("$", "").replace("£", "").replace("€", "").replace("%", "").strip()
    m = re.search(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", t)
    if not m:
        return None
    val = m.group(0)
    try:
        d = decimal.Decimal(val).normalize()
        out = format(d, "f")
        if "." in out:
            out = out.rstrip("0").rstrip(".")
        return out if out not in ("", "-0") else "0"
    except Exception:
        return val


def parse_numeric_answer(content: str) -> str | None:
    """Extract final numeric answer from ####, \\boxed{}, explicit answer phrasing, or final lines."""
    s = (content or "").strip()
    if not s:
        return None
    # 1. Explicit #### <number>
    ms = re.findall(r"####\s*([^\n]+)", s)
    if ms:
        v = normalize_decimal_str(ms[-1])
        if v is not None:
            return v
    # 2. LaTeX \boxed{...}
    mb = re.findall(r"\\boxed\{([^}]+)\}", s)
    if mb:
        v = normalize_decimal_str(mb[-1])
        if v is not None:
            return v
    # 3. Explicit "final answer is ..."
    mf = re.findall(
        r"(?:final\s+answer|the\s+answer|result)\s*(?:is|=|:)\s*\$?\s*([^\n;]+)",
        s,
        re.I,
    )
    if mf:
        v = normalize_decimal_str(mf[-1])
        if v is not None:
            return v
    # 4. Last number in last 3 non-empty lines
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    tail = "\n".join(lines[-3:])
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?", tail)
    if nums:
        return normalize_decimal_str(nums[-1])
    return None


def extract_code_block(
    content: str,
    *,
    lang: str = "python",
    required_symbol: str | None = None,
) -> str:
    """Extract executable code cleanly from fenced markdown or raw code responses."""
    text = (content or "").strip()
    if not text:
        return ""
    lang_pat = r"(?:python3?|py)" if lang == "python" else re.escape(lang)
    blocks = re.findall(rf"```(?:{lang_pat})?\s*\n(.*?)```", text, re.S | re.I)

    # Edge case: unclosed trailing code fence (output truncated right after code)
    if not blocks:
        m_unclosed = re.search(rf"```(?:{lang_pat})?\s*\n(.*)$", text, re.S | re.I)
        if m_unclosed:
            blocks = [m_unclosed.group(1)]

    if blocks:
        if required_symbol:
            for b in reversed(blocks):
                if re.search(rf"\b(?:def|class)\s+{re.escape(required_symbol)}\b", b):
                    return b.strip()
        return blocks[-1].strip()
    return text


def extract_json_object(content: str) -> dict[str, Any] | None:
    """Resilient JSON object extractor for judge outputs (strips fences, repairs trailing commas, balanced scan)."""
    s = (content or "").strip()
    if not s:
        return None

    # Strip markdown ```json ... ``` fences if present
    m_f = re.search(r"```(?:json)?\s*\n(.*?)```", s, re.S | re.I)
    candidates = [m_f.group(1).strip()] if m_f else []
    candidates.append(s)

    for cand in candidates:
        # Try direct parse
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

        # Balanced brace scan for first valid JSON object
        starts = [i for i, ch in enumerate(cand) if ch == "{"]
        for st in starts:
            depth = 0
            in_str = False
            esc = False
            for idx in range(st, len(cand)):
                ch = cand[idx]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            snippet = cand[st : idx + 1]
                            for attempt in (
                                snippet,
                                re.sub(r",\s*([}\]])", r"\1", snippet),
                            ):
                                try:
                                    obj = json.loads(attempt)
                                    if isinstance(obj, dict):
                                        return obj
                                except Exception:
                                    continue
                            break
    return None
