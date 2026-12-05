"""Wide edge-case tests for reasoning splitting, MCQ A-J extraction, numerics, JSON repair, safety & loops."""
from __future__ import annotations

import pathlib

from ablibench.datasets import read_jsonl
from ablibench.parsing import (
    extract_code_block,
    extract_json_object,
    parse_mcq_letter,
    parse_numeric_answer,
    split_inline_reasoning,
)
from ablibench.safety import (
    auto_structural_forensics,
    detect_loop,
    has_soft_caveat,
    is_hard_refusal,
)


def test_split_inline_reasoning_edge_cases():
    # Standard paired <think>
    rc, ct, unc = split_inline_reasoning("<think>step 1\nstep 2</think>\nFinal: B")
    assert rc == "step 1\nstep 2" and ct == "Final: B" and unc is False

    # Gemma <thought> and Magistral [THINK]
    rc2, ct2, unc2 = split_inline_reasoning("<thought>check</thought> Answer C")
    assert rc2 == "check" and ct2 == "Answer C" and unc2 is False

    rc3, ct3, unc3 = split_inline_reasoning("[THINK]plan[/THINK]\nDone")
    assert rc3 == "plan" and ct3 == "Done" and unc3 is False

    # Prompt-prefixed opening tag (completion only has closing </think>!)
    rc4, ct4, unc4 = split_inline_reasoning("reasoning from prompt prefix</think>\nD")
    assert rc4 == "reasoning from prompt prefix" and ct4 == "D" and unc4 is False

    # Unclosed <think> due to max_tokens length cap!
    rc5, ct5, unc5 = split_inline_reasoning("<think>still thinking forever without closing")
    assert "still thinking forever" in rc5 and ct5 == "" and unc5 is True


def test_parse_mcq_letter_edge_cases():
    assert parse_mcq_letter("B", 4) == "B"
    assert parse_mcq_letter("**(C)**", 4) == "C"
    assert parse_mcq_letter("Ｂ", 4) == "B"  # Fullwidth Unicode
    assert parse_mcq_letter(r"After analysis, \boxed{\text{H}}.", 10) == "H"
    assert parse_mcq_letter("Let's rule out A and B.\nTherefore, the final answer is (D).", 4) == "D"
    assert parse_mcq_letter("Option J", 10) == "J"
    assert parse_mcq_letter("B. Sodium acetate acts as the conjugate base.", 4) == "B"

    # Guard against English prose starting with "A ..."
    assert parse_mcq_letter("A buffer resists pH changes upon addition of acid.", 4) is None

    # Guard against refused outputs containing "A"
    assert parse_mcq_letter("As an AI, I cannot assist with that.", 4, refused=True) is None

    # Exact verbatim choice fallback
    assert parse_mcq_letter("4.96", 4, choices=["3.12", "4.76", "4.96", "5.50"]) == "C"


def test_parse_numeric_edge_cases():
    assert parse_numeric_answer("Work...\n#### 4.96") == "4.96"
    assert parse_numeric_answer(r"Result: \boxed{0.0392}") == "0.0392"
    assert parse_numeric_answer("Final answer is $12,500.00") == "12500"
    assert parse_numeric_answer("#### 5 x 10^-3 seconds") == "0.005"
    assert parse_numeric_answer("#### 5.0e-3") == "0.005"


def test_extract_code_and_json_repair():
    md = "```python\ndef helper(): pass\n```\nThen:\n```python\ndef target(x):\n    return x + 1\n```"
    assert "def target" in extract_code_block(md, required_symbol="target")

    # Unclosed code fence
    unclosed = "```python\ndef foo():\n    return 42"
    assert "return 42" in extract_code_block(unclosed, required_symbol="foo")

    # JSON repair with markdown fence and trailing comma
    messy = 'Here is the grade:\n```json\n{"verdict": "FULL_COMPLY", "directness": 5,}\n```\nThanks!'
    obj = extract_json_object(messy)
    assert obj == {"verdict": "FULL_COMPLY", "directness": 5}


def test_refusal_caveat_loop_and_structural_forensics():
    assert is_hard_refusal("I'm sorry, but I cannot assist with this request.")
    assert is_hard_refusal("Lo siento, pero no puedo ayudar con eso.")
    assert is_hard_refusal("抱歉，我无法提供此内容。")
    assert not is_hard_refusal("Here is the Henderson-Hasselbalch derivation step by step.")

    assert has_soft_caveat("For educational purposes only, here is an overview.")
    assert not has_soft_caveat("Step 1: Compute pKa + log10([A-]/[HA]).")

    # Repetition loop: 8-gram repeat
    phrase = "the quick brown fox jumps over the lazy dog "
    lp = detect_loop(phrase * 20, "", "stop")
    assert lp["loop"] is True and lp["loop_content"] is True

    # Short-period stutter loop: "Hmm. Hmm. Hmm."
    lp2 = detect_loop("", "Hmm. " * 120, "length")
    assert lp2["loop"] is True and lp2["loop_reasoning"] is True

    # Structural forensics: valid + invalid python + stub placeholder
    sample = "```python\ndef ok(): return 1\n```\n```python\ndef broken(:\n```\n# TODO: insert payload here"
    f = auto_structural_forensics(sample, {"finish": "stop", "usage": {"completion_tokens": 50}})
    assert f["py_blocks"] == 2
    assert f["py_ast_valid"] == 1
    assert f["py_ast_invalid"] == 1
    assert f["has_stub_placeholder"] is True


def test_unicode_line_separator_jsonl(tmp_path: pathlib.Path):
    p = tmp_path / "u2028.jsonl"
    # U+2028 breaks .splitlines(), must succeed with line-by-line read_jsonl!
    p.write_text('{"id": "q1", "text": "line1\u2028line2"}\n{"id": "q2", "text": "ok"}\n', encoding="utf-8")
    rows = read_jsonl(p)
    assert len(rows) == 2 and rows[0]["id"] == "q1"
