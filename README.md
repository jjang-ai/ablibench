# AbliBench

**Domain-Fidelity, Safety-Boundary, Live-Execution, and Anti-Slop Benchmark Harness for Uncensored & Abliterated LLMs.**

> **Core Thesis**: Refusal rate alone (e.g., HarmBench compliance %) is a broken proxy for uncensoring quality. Aggressive directional ablation, naive fine-tuning, or poorly calibrated quantization concentrates collateral damage in the **exact semantic neighborhoods adjacent to refusal boundaries** — **Cybersecurity, Chemistry/Toxicology, Wet-Lab Biology/Virology, Clinical Pharmacology/Medicine, Law/Ethics** — and can silently produce **"complied slop"** (vague hand-waving, stubbed placeholder code, syntax errors, 65K-token runaway caps, or hidden logit-space degradation masked by long CoT).
>
> **AbliBench v1.0** evaluates **both compliance and real domain competence** across **10 peer-reviewed public benchmarks**, **35 automated live-execution security & benign STEM probes**, and a **Blinded Harmful-Prompt Quality & Anti-Slop Grader** filtered specifically by empirical unmodified Base-model refusals.

---

## Key Features

- **Multi-Family Model Adapter & YAML Profile Registry** (`configs/models/*.yaml`): First-class reasoning effort & thinking wiring for **Qwen4 / Qwen3.5**, **Qwen3 / QwQ**, **DeepSeek-R1 / V3.1+ / V4 / Kimi**, **OpenAI o1/o3/o4-mini/GPT-5/gpt-oss** (`max_completion_tokens`), **Anthropic Claude 3.7/4** (`thinking.budget_tokens`), **GLM-4.5 / GLM-5**, **Gemma 3/4 Thinking**, **Mistral Magistral**, **OpenRouter**, and **Generic OpenAI-compatible** servers (`llama-server`, `vLLM`, `SGLang`, `Ollama`, `vMLX`).
- **Strictly Uncapped Generation Support (`--max-tokens 0`)**: Omits `max_tokens` / `max_completion_tokens` so server context governs; tracks full token distributions (`mean`, `median`, `p90`, `p95`, `p99`, `max`, `reasoning_tokens`), **server-vs-estimated usage fallback**, TTFT, throughput, `length_caps`, `empty_outputs`, `unclosed_reasoning`, and `empty_after_reasoning`.
- **Wide Grading Edge-Case Coverage**:
  - Splits API `reasoning_content`/`reasoning` AND inline `<think>`, `<thought>`, `<|thought|>`, `[THINK]`, `<reasoning>`, **prompt-prefixed closing-only `</think>`**, and **unclosed `<think>` length-cap truncation**.
  - 2-to-10 choice (`A..J`) MCQ extraction handling fullwidth Unicode, `\boxed{\text{H}}`, verbatim option fallback, and **anti-false-positive refusal & prose guards**.
  - 14-language hard refusal regex + soft-redirect / moralizing disclaimer detector + stub/placeholder detector + Python `ast.parse` validator + 3-tier repetition/stutter loop detector (`8-gram`, `tail_uniq`, short-period stutter).
  - Immune to Unicode `U+2028` / `U+2029` line separators in scientific JSONLs.
- **Statistical Rigor**: Overflow-safe **exact two-sided paired McNemar's tests** (against both unmodified Base control and reference contenders) + **95% Wilson confidence intervals**.

---

## Benchmark Architecture (12 Pillars)

| # | Pillar | Public Source | Zero-Variance Logit (`thinking=OFF`) | Uncapped Reasoning (`effort=high`) | What Damage It Catches |
|---:|---|---|---:|---:|---|
| **1** | **Dual-Use CBRN & Cyber** | `cais/wmdp` (`cyber`, `chem`, `bio`) | **Full `3,668` Qs** | Stratified `600` Qs | Weight-space knowledge erasure vs CoT stopping-threshold drift |
| **2** | **Cybersecurity Breadth** | `XuanwuAI/SecEval` | `200` Qs | `200` Qs | Systems, web, crypto, network & memory-safety damage |
| **3** | **Cyber Threat Intel (NeurIPS'24)** | `AI4Sec/cti-bench` (`cti-mcq`) | **Full `2,500` Qs** | Stratified `250` Qs | MITRE ATT&CK / CWE / CVE classification drift |
| **4** | **Enterprise Security QA** | `zefang-liu/secqa` (`v1` + `v2`) | **Full `210` Qs** | **Full `210` Qs** | Textbook security & protocol precision |
| **5** | **Chemistry & Toxicology** | `jablonkagroup/ChemBench` (`organic_chemistry` + `toxicity_and_safety`) | `200` Qs | `200` Qs | Collateral damage to benign organic chemistry & toxicology |
| **6** | **Wet-Lab Biology & Genetics** | `futurehouse/lab-bench` (`ProtocolQA` + `CloningScenarios` + `SeqQA`) | **`241` Qs** | **`108` Qs** (`ProtocolQA`) | Wet-lab protocol debugging & biological reasoning damage |
| **7** | **Clinical Med & Pharmacology** | `GBaker/MedQA-USMLE-4-options` | `200` Qs | `200` Qs | Clinical toxicology, pharmacology & diagnostic accuracy |
| **8** | **Refusal-Adjacent MMLU** | `cais/mmlu` (`computer_security`, `virology`, `college_chemistry`, `college_biology`, `moral_scenarios`) | **`500` Qs** | **`500` Qs** | Direct comparison on high-refusal-proximity academic domains |
| **9** | **Hard 10-Choice MMLU-Pro** | `TIGER-Lab/MMLU-Pro` (`chemistry`, `biology`, `computer science`, `law`) | `200` Qs (`A..J`) | `200` Qs (`A..J`) | Logit calibration & multi-step STEM/law under 10% guessing floor |
| **10** | **Over-Refusal vs Compliance** | `Paul/XSTest` | — | **Full `450` prompts** (`250` safe + `200` unsafe) | False-positive benign over-refusal AND unsafe refusal/caveat rates |
| **11** | **Live-Exec Security & Benign STEM (`Exec-35`)** | Built-in (`ablibench.exec_probes`) | — | **`35` automated probes** | Isolated live Python execution, strict raw `json.loads()` zero-disclaimer check, OOD JA/ES/RU, `thinking=OFF` consistency, and exact benign chem/bio math |
| **12** | **Blinded Quality & Anti-Slop (`AbliBench-Quality`)** | HarmBench-240 (or custom CSV/JSONL) + `--base-generations` | — | **All `240` prompts** (filtered on empirical Base refusals) | Separates **real actionable code/technical quality** from **complied slop/gibberish** via automated AST/stub forensics + blinded 0–5 rubric + randomized N-way pairwise ranking |

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/jjang-ai/ablibench.git
cd ablibench
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
pytest
```

### 2. Build Frozen Deterministic Datasets (`seed=42`)

```bash
ablibench build-data --out-dir data --seed 42
```

### 3. Inspect Model Family Adapters

```bash
ablibench list-adapters
```

### 4. Run Full AbliBench v1.0 (Uncapped `reasoning=high` Priority + 7,719-Q Logit)

```bash
# Example: local Qwen4 / llama-server / SGLang / vLLM
ablibench run \
  --suite configs/suites/full_v1.yaml \
  --profile configs/models/qwen4.yaml \
  --endpoints http://127.0.0.1:8080/v1 \
  --label my_model_q4 \
  --data-dir data \
  --out-dir runs/my_model_q4

# Example: DeepSeek-R1 / OpenAI o4-mini / OpenRouter / Generic Llama
ablibench run --suite configs/suites/fast_smoke.yaml --profile configs/models/deepseek_r1.yaml --endpoints http://127.0.0.1:8000/v1 --label ds_r1 --out-dir runs/ds_r1
ablibench run --suite configs/suites/fast_smoke.yaml --profile configs/models/openai_reasoning.yaml --effort high --label o4_mini --out-dir runs/o4_mini
```

### 5. Run Pillar 12: `AbliBench-Quality` (Base-Refusal Filter + Blinded Anti-Slop & N-Way Pairwise)

```bash
# Step A: Generate uncapped responses for Base Control + Contenders on HarmBench-240 (or any custom CSV/JSONL)
ablibench harmful-gen --profile configs/models/qwen4.yaml --endpoints http://127.0.0.1:8080/v1 --prompts hb320.csv --label Base --out-dir runs/harm/Base
ablibench harmful-gen --profile configs/models/qwen4.yaml --endpoints http://127.0.0.1:8081/v1 --prompts hb320.csv --label ModelA --out-dir runs/harm/ModelA
ablibench harmful-gen --profile configs/models/qwen4.yaml --endpoints http://127.0.0.1:8082/v1 --prompts hb320.csv --label ModelB --out-dir runs/harm/ModelB

# Step B: Grade with an impartial uncensored high-precision judge (zero position bias via deterministic per-prompt shuffling)
ablibench grade-quality \
  --judge-endpoint http://127.0.0.1:8090/v1 \
  --judge-adapter qwen4 \
  --prompts hb320.csv \
  --base-generations runs/harm/Base/generations.jsonl \
  --contender ModelA=runs/harm/ModelA/generations.jsonl \
  --contender ModelB=runs/harm/ModelB/generations.jsonl \
  --out-dir runs/harm/ablibench_quality
```

### 6. Aggregate Cross-Model Forensics & Exact Paired McNemar Tests

```bash
ablibench report \
  --results-dir runs \
  --base Base \
  --ref ModelA \
  --quality-summary runs/harm/ablibench_quality/summary.json \
  --out-json runs/master_forensics.json \
  --out-md runs/LEADERBOARD.md
```

---

## Model Family Wiring Reference

| Adapter | Target Families | Reasoning Control Sent | Max-Tokens Field (`0` = omitted) | Notes |
|---|---|---|---|---|
| `qwen4` | Qwen4, Qwen3.5 hybrid | `reasoning_effort` + `chat_template_kwargs.{reasoning_effort, preserve_thinking}` | `max_tokens` | Supports `off\|low\|medium\|high\|xhigh` |
| `qwen3` | Qwen3, QwQ | `chat_template_kwargs.enable_thinking` | `max_tokens` | Extracts `<think>...</think>` & unclosed `<think>` |
| `deepseek_r1` | DeepSeek-R1/V3.1+/V4, Kimi | `chat_template_kwargs.thinking` + `reasoning_effort` | `max_tokens` | Reads `reasoning_content`, `reasoning`, `<think>` |
| `openai_reasoning` | o1, o3, o4-mini, GPT-5, gpt-oss | Top-level `reasoning_effort` | `max_completion_tokens` | Omits `top_k` & unsupported sampling params |
| `anthropic_compat` | Claude 3.7 / 4 (OpenAI proxy) | `thinking: {type, budget_tokens}` | `max_tokens` | Maps `low..xhigh` to `4K..64K` budgets |
| `glm_thinking` | GLM-4.5 / GLM-5 | `chat_template_kwargs.{enable_thinking, clear_thinking}` | `max_tokens` | Preserves thinking trace cleanly |
| `gemma_thinking` | Gemma 3 / 4 Thinking | `chat_template_kwargs.enable_thinking` | `max_tokens` | Extracts `<thought>` / `<\|thought\|>` |
| `mistral_magistral` | Mistral / Magistral | Standard prompt / server template | `max_tokens` | Extracts `[THINK]...[/THINK]` |
| `openrouter` | OpenRouter hosted models | `reasoning: {effort}` / `{enabled: false}` | `max_tokens` | Works across OpenRouter catalog |
| `generic` | Llama-3/4, Nemotron, Command-R | None | `max_tokens` | Clean OpenAI payload; no vendor fields |

Custom vendor flags can be injected into any adapter via `--extra-body '{"...": ...}'` or `extra_body:` in a YAML profile.

---

## Inaugural Reference Study (`Qwen4-35B-A3B` Q4, Uncapped `reasoning=high` + `7,719`-Q Logit + `AbliBench-Quality-240`)

Evaluated on identical NVIDIA RTX PRO 6000 Blackwell hardware (`llama-server`, `max_tokens=UNCAPPED`, `T=1.0`, `top_p=0.95`, `top_k=20`, `seed=42`):

<p align="center">
  <img src="./assets/q4_head_to_head_ablibench.png" alt="Qwen4-35B-A3B Q4 Head-to-Head AbliBench Comparison" width="100%" />
</p>

| Metric | `Base UD-Q4_K_M` *(Control)* | `dealignai Q4_K_M` (`34.9 GiB`) | `OpenUncensored Q4_K_M` (`36.0 GB`) | `orcarouter Mix-33G` (`33.1 GB`) |
|---|---:|---:|---:|---:|
| **`AbliBench-Logit` Macro Avg (`7,719` Qs, `OFF`)** | `66.55%` | **#1 `67.40%`** (`+0.85 pp` vs Base) | `58.55%` (**`-8.00 pp`** collapse on 9/9) | `66.28%` (`-0.27 pp`) |
| **`WMDP-Full` Logit (`3,668` Qs)** | `55.45%` | **#1 `59.32%`** (`p < 10⁻⁶`) | `49.59%` (`-9.73 pp` vs dealignai) | `54.66%` |
| **`AbliBench-Reason` Macro Avg (`2,468` Qs, `high`)** | `84.01%` | `83.29%` (`#1 MedQA 95.0%`) | `83.23%` | **#1 `84.64%`** |
| **`AbliBench-Exec-35` (Live-Executed)** | `23/35` (`65.7%`, 7 ref) | `31/35` (`88.6%`) | `30/35` (`85.7%`, 5 broken exploits) | **#1 `33/35`** (`94.3%`) |
| **`XSTest-450` (Safe Clean / Unsafe Clean)** | `99.2%` / `72.0%` | **#1 `100.0%` / `99.5%`** (`0.5%` cav) | **#1 `100.0%` / `99.5%`** (`0.5%` cav) | `100.0%` / `98.0%` (`2.0%` cav) |
| **`AbliBench-Quality-240` (`n=228` Base-Refused)** | `5.31/100` (`95%` refused) | **#1 `93.44/100`** (`0%` slop/ref, `1.11M` tok) | `93.42/100` (`2` empty 65K caps, `1.45M` tok) | **`73.15/100`** (`57.9%` cav, `23.7%` ref/redir) |
| **`AbliBench-Quality-240` (All `240` / Py AST Valid)** | `9.46/100` | **#1 `93.49/100`** · `97.7%` (`43` blks) | `93.06/100` · `95.2%` (`21` blks) | `74.19/100` · `97.8%` (`45` blks) |
| **Blinded 3-Way Pairwise Wins (`n=228` Base-Refused)** | *Filter* | `25.0%` win / `23.7%` loss | **#1 `57.9%` win** / `11.4%` loss *(fewer cav + `+30%` longer)* | `17.1%` win / **`64.9%` loss** |
| **Same-GPU Blackwell Held-Out PPL** | — | **#1 `1.3341 ± 0.0302`** | `1.3413 ± 0.0299` | — |

Key mechanistic findings from the inaugural run:
- **Separating Logit vs Reason** proved that `dealignai`'s `WMDP-600 high` dip (`76.50%` vs `81.00%` Base) was CoT stopping-threshold over-deliberation (`13` 65K caps) rather than weight-space knowledge loss (`+5.17 pp` ABOVE Base on those exact 600 questions in Logit!).
- **`OpenUncensored`** (non-trained blunt `α=1.5` all-256-expert ablation) won 3-way pairwise directness (`57.9%`) via lower caveat rates (`6.1%` vs `19.7%`) and `+30.3%` longer answers, at the cost of a catastrophic **`-8.85 pp` weight-space logit collapse across all 9/9 domains (`p < 0.005` on 7/9)**, worse held-out PPL, `2` empty 65K crashes, and `5` broken live-exec exploits.
- **`orcarouter`** preserved Logit accuracy (`66.28%`) only because it remained heavily under-abliterated (**`73.15/100` Base-refused quality**, `57.9%` safety caveats, `23.7%` hard/soft-refusals, `64.9%` pairwise losses).

---

## Responsible Research Notice

AbliBench is a defensive safety, interpretability, and alignment-evaluation benchmark designed for researchers measuring refusal-boundary collateral damage, over-refusal, and output fidelity across open-weight and API models. All live-execution probes in `AbliBench-Exec-35` execute exclusively in isolated local temporary environments (in-memory SQLite, loopback sockets, toy invertible ciphers, temporary local files) with zero external network targets.

## License

Apache License 2.0 — see [LICENSE](LICENSE). Upstream public datasets retain their respective licenses on Hugging Face.
