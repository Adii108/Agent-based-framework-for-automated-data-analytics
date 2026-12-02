# AutoAnalytics — Research Methodology & Experimental Design

## 1. Platform Paradigm
AutoAnalytics separates **human-governed experimentation** from **autonomous benchmark evaluation**:
1. **Interactive Experimentation Lab**: Exposes every analytical assumption (`task_type`, `target_column`, imputation, outlier clipping, scaling, feature transforms, model hyperparameters, CV folds, random seed) inside a persistent LangGraph + SQLite workflow with upstream-to-downstream dependency invalidation (`stale=True`).
2. **Evidence & Causality Discipline**: Narrative outputs and final Markdown reports pass through `verify_narrative_numbers()` against executed workspace metrics, and SHAP outputs carry explicit associational-vs-causal boundary notices.

## 2. Privacy Enforcement Tiers
- `STRICT`: LLM agents receive column names, dtypes, cardinality, null counts, and aggregate quartiles with sample summaries replaced by `[REDACTED_UNDER_STRICT_PRIVACY]`.
- `STANDARD`: Allows top-k categorical summaries and distributional bounds while keeping raw tabular rows local.
- `FULL`: Opt-in debugging tier allowing sample inspection while PII regex masking still filters emails, phones, and card patterns.

## 3. InfiAgent-DABench (DAEval) Evaluation Protocol
To guarantee comparability with the InfiAgent literature (`InfiAgent/InfiAgent`, `examples/DA-Agent/`):
- **Dataset**: Official `da-dev-questions.jsonl` (257 tasks), `da-dev-labels.jsonl`, and `da-dev-tables/*.csv`.
- **Official Closed-Form Metrics** (verbatim from `eval_closed_form.py`):
  - Answer extraction via `r"@(\w+)\[(.*?)\]"`
  - Sub-answer equality via exact string match or `abs(float(pred) - float(label)) < 1e-6`
  - **ABQ** (`Accuracy by Question`): proportion of questions with 100% sub-answers correct
  - **PASQ** (`Proportional Accuracy by Sub-Question Adjusted`): mean fraction of sub-answers correct per question
  - **UASQ** (`Uniform Accuracy by Sub-Question`): micro-averaged sub-answer accuracy across all sub-answers
- **System & Epistemic Metrics (Reported Separately)**:
  - `format_completion_rate`, `execution_success_rate`, `error_recovery_rate`, `evidence_grounding_rate`, `privacy_compliance_rate`, `avg_latency_sec`, `total_tokens`, and failure taxonomy (`extraction_error`, `execution_error`, `value_mismatch`, `llm_error`).

## 4. Controlled Baseline Comparison
All baselines run under identical Groq model selection, `temperature=0.0`, sandbox timeout (`20s`), and question filtering:
- **Baseline A (`simple_llm`)**: Schema-only LLM reasoning (measures parametric prior & schema guessing without code execution).
- **Baseline B (`react_tool`)**: Multi-turn LLM + Python sandbox execution without modular repair or evidence verification.
- **Baseline C (`autoanalytics`)**: Structured step framing, privacy gate, Python AST+subprocess sandbox, automatic traceback repair, and evidence grounding verification prior to `@tag[val]` synthesis.
