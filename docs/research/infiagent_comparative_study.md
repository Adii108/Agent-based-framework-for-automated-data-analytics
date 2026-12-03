# Comparative Research Study: AutoAnalytics vs. InfiAgent-DABench Baselines

> **Scope Note**: This benchmark study is strictly for offline academic evaluation using the official **InfiAgent-DABench (DAEval)** validation dataset (`InfiAgent/InfiAgent`, `examples/DA-Agent/data/`). It is intentionally excluded from the interactive AutoAnalytics web studio UI.

---

## 1. Experimental Protocol & Ground Truth

- **Benchmark Dataset**: Official InfiAgent-DABench (`da-dev-questions.jsonl`, `da-dev-labels.jsonl`, and `da-dev-tables/*.csv` — 257 total benchmark questions across 52 CSV tables).
- **Stratified Evaluation Sample**: `N = 15` questions (`seed = 42`), balanced across official difficulty levels:
  - **Easy (5)**, **Medium (5)**, **Hard (5)**
  - **Question IDs**: `[506, 254, 722, 64, 552, 224, 450, 34, 529, 472, 741, 118, 268, 75, 690]`
  - **Multi-Concept Subset (`>= 2` concepts)**: `7` out of `15` questions
- **Official Scoring Implementation** ([`backend/benchmark/metrics.py`](../../backend/benchmark/metrics.py), ported verbatim from `InfiAgent/examples/DA-Agent/eval_closed_form.py`):
  - Extraction regex: `r"@(\w+)\[(.*?)\]"`
  - Sub-answer equality: exact string match or numeric tolerance `abs(pred - label) < 1e-6`
  - **ABQ** (Accuracy by Question), **PASQ** (Proportional Accuracy by Sub-Question Adjusted), **UASQ** (Uniform Accuracy by Sub-Question), Concept ABQ, and `>= 2` Concepts ABQ.
- **Controlled Environment**:
  - Primary model: `openai/gpt-oss-120b` (Groq Cloud API, `temperature = 0.0`, automatic 429 failover to `openai/gpt-oss-20b` / `qwen/qwen3.8-27b` under 8,000 TPM free-tier quota)
  - Python sandbox: AST security-screened local subprocess (`timeout = 20s`)
  - Artifacts: [`eval_outputs/daeval_comparative_results.json`](../../eval_outputs/daeval_comparative_results.json), [`eval_outputs/daeval_comparative_summary.csv`](../../eval_outputs/daeval_comparative_summary.csv)
  - Re-run CLI: `.\.venv\Scripts\python.exe scripts/run_infiagent_comparison.py --questions 15 --seed 42`

---

## 2. Evaluated Systems

1. **Baseline A — Simple LLM (`simple_llm`, `STRICT`)**: Schema-only zero-shot answering without Python code execution.
2. **Baseline B — ReAct Tool Agent (`react_tool`, `STRICT`)**: InfiAgent-style multi-turn iterative ReAct LLM-to-Python sandbox loop (up to 3 turns) without dedicated code repair or numerical grounding verification.
3. **Baseline C1 — AutoAnalytics Modular (`autoanalytics`, `STRICT`)**: Privacy-gated schema profiling (`[REDACTED_UNDER_STRICT_PRIVACY]`) -> structured analytical framing -> Python code generation -> AST + subprocess sandbox -> traceback-guided code repair -> evidence grounding audit -> `@tag[value]` closed-form synthesis.
4. **Baseline C2 — AutoAnalytics Modular (`autoanalytics`, `STANDARD` ablation)**: Identical AutoAnalytics pipeline with top-k categorical summaries and quartile stats exposed in `STANDARD` privacy mode.

---

## 3. Official InfiAgent-DABench (`eval_closed_form.py`) Results

| System Arm | Privacy | ABQ | PASQ | UASQ | &ge;2 Concepts ABQ (n=7) |
|---|---|---:|---:|---:|---:|
| **Baseline A · Simple LLM (Schema-Only)** | STRICT | 26.67% | 26.67% | 25.93% | 14.29% |
| **Baseline B · ReAct Python Tool (InfiAgent-style)** | STRICT | 26.67% | 26.67% | 22.22% | 14.29% |
| **Baseline C1 · AutoAnalytics Modular** | **STRICT** | **46.67%** | **51.11%** | **51.85%** | **42.86%** |
| **Baseline C2 · AutoAnalytics Modular** | STANDARD | 40.00% | 44.44% | 51.85% | 28.57% |

---

## 4. Difficulty & Concept Breakdown (ABQ)

### By Difficulty Level

| System Arm | Easy (n=5) | Medium (n=5) | Hard (n=5) |
|---|---:|---:|---:|
| Baseline A · Simple LLM | 60.0% (3/5) | 0.0% (0/5) | 20.0% (1/5) |
| Baseline B · ReAct Tool | 60.0% (3/5) | 20.0% (1/5) | 0.0% (0/5) |
| **Baseline C1 · AutoAnalytics (STRICT)** | **60.0% (3/5)** | **60.0% (3/5)** | **20.0% (1/5)** |
| Baseline C2 · AutoAnalytics (STANDARD) | 40.0% (2/5) | 60.0% (3/5) | 20.0% (1/5) |

### By Analytical Concept

| Concept | Simple LLM | ReAct Tool | AutoAnalytics (STRICT) | AutoAnalytics (STANDARD) |
|---|---:|---:|---:|---:|
| Feature Engineering | 0.00% | 33.33% | **100.00%** | 66.67% |
| Correlation Analysis | 0.00% | 0.00% | 50.00% | **75.00%** |
| Comprehensive Data Preprocessing | 0.00% | 0.00% | **50.00%** | 0.00% |
| Summary Statistics | **57.14%** | **57.14%** | **57.14%** | 42.86% |
| Outlier Detection | **50.00%** | 0.00% | 0.00% | 0.00% |
| Distribution Analysis | 0.00% | 0.00% | 0.00% | 0.00% |
| Machine Learning | 0.00% | 0.00% | 0.00% | 0.00% |

---

## 5. System, Reliability & Cost Metrics (Separated)

| System Arm | Exec Success | Error Recovery | Evidence Grounded | Privacy Compliance | Avg Latency (s) | Total Tokens | Failure Taxonomy |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline A · Simple LLM | 0.00% | 0.00% | 0.00% | 100.0% | 1.94s | 22,114 | `extraction_error`: 9, `value_mismatch`: 2 |
| Baseline B · ReAct Tool | 20.00% | 0.00% | 6.67% | 100.0% | 7.37s | 16,517 | `llm_error`: 5, `execution_error`: 4, `value_mismatch`: 1, `extraction_error`: 1 |
| **Baseline C1 · AutoAnalytics (STRICT)** | 80.00% | 57.14% | **80.00%** | **100.0%** | 30.71s | 51,670 | `extraction_error`: 3, `execution_error`: 3, `value_mismatch`: 2 |
| **Baseline C2 · AutoAnalytics (STANDARD)** | **86.67%** | **66.67%** | **80.00%** | **100.0%** | 27.47s | 43,870 | `extraction_error`: 4, `execution_error`: 3, `value_mismatch`: 2 |

---

## 6. Key Findings & Threats to Validity

1. **+20.0 pp Question-Level Accuracy (ABQ) & 2x Micro Sub-Question Accuracy (UASQ)**: AutoAnalytics (`STRICT`) reached **46.67% ABQ / 51.85% UASQ** versus **26.67% ABQ / 22.22%–25.93% UASQ** for both Simple LLM and InfiAgent-style ReAct under identical Groq models.
2. **Multi-Concept Reasoning Advantage**: On tasks requiring `>= 2` analytical concepts, AutoAnalytics (`STRICT`) achieved **42.86%** compared to **14.29%** for Simple LLM and ReAct.
3. **Self-Correction & Execution Grounding**: Dedicated traceback repair raised sandbox execution success from **20.0%** (ReAct) to **80.0%–86.67%** (AutoAnalytics), recovering **57.14%–66.67%** of initial execution errors and grounding **80.0%** of final numeric answers.
4. **No Accuracy Penalty from `STRICT` Privacy**: Redacting raw sample values (`STRICT`) achieved equal or higher accuracy (**46.67%** ABQ) than `STANDARD` (**40.00%** ABQ), showing that metadata-driven code generation in local sandboxes preserves utility without leaking raw records.
5. **Observed Limitations**:
   - Sample size (`N = 15` stratified questions) limits statistical power compared to the full 257-question benchmark; larger runs were constrained by Groq free-tier 8,000 TPM throttling (which directly caused 5 `llm_error` failures in multi-turn ReAct).
   - Both ReAct and AutoAnalytics still struggled on multi-step `Distribution Analysis` (normality/skewness phrasing checks) and `Machine Learning` benchmark questions (`0%` ABQ on this subset), highlighting concrete targets for future specialized stage templates.
