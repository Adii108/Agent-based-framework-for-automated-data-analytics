# AutoAnalytics — Master Architecture & Rebuild Plan

**Product Positioning**: An Interactive, Explainable, and Agentic Data Science Experimentation Platform + Reproducible InfiAgent-DABench Research Benchmark Suite.

---

## 1. Current Architecture Assessment

### What Exists & Works Today (Reusable)
- **Resilient Groq LLM Client** (`backend/llm.py`, `backend/config.py`): `tenacity` transient retries, automatic 429 rate-limit model failover (`qwen/qwen3.8-27b` -> `openai/gpt-oss-120b`, `openai/gpt-oss-20b`), token/latency tracking via `contextvars`.
- **Ingestion & Profiling Core** (`backend/tools/ingestion.py`, `backend/tools/profiler.py`): CSV/XLSX/JSON loading with encoding fallback, type/null/cardinality/quartile profiling, correlation detection.
- **Privacy & Sandboxed Execution** (`backend/tools/privacy.py`, `backend/tools/sandbox.py`, `backend/tools/sql.py`): `STRICT`/`STANDARD`/`FULL` sanitization, PII masking, AST security scanner blocking dangerous imports/calls/dunder escapes, subprocess execution with enforced timeout, read-only SQLite wrapper.
- **NL-to-SQL & Adaptive Loop Components** (`backend/agents/nl2sql.py`, `code_generator.py`, `inspector.py`, `evidence_validator.py`): Self-healing SQL retries, LLM Python codegen & repair, numerical claim verification.

### Structural Problems Requiring Rebuild
1. **Chatbot-Only & Auto-Executing Pipeline**: Currently `POST /upload` blindly runs hardcoded e-commerce cleaning, RFM churn, and 90-day ARIMA regardless of dataset domain or user objective, hiding analytical decisions from the user.
2. **In-Memory Ephemeral State**: `_sessions` in `backend/main.py` lives only in RAM, loses experiments/history on restart, lacks dataset versioning, and has no persisted stage dependency invalidation graph.
3. **No True Experimentation / Model Comparison Engine**: Only 1 hardcoded `LogisticRegression` (with fixed RFM features) and 1 `ARIMA` exist — no multi-algorithm candidate selection, consistent splits, cross-validation, hyperparameter tuning, or side-by-side metric/overfitting comparison across classification, regression, clustering, and forecasting.
4. **No Interactive Stage-by-Stage Workspace**: Current UI has 2 tabs (`AI Analyst` and `Advanced Analytics`), not a 3-panel data science laboratory (Workflow Navigator | 10-Section Stage Workspace | Context-Aware AI Analyst) with human-in-the-loop checkpoints and downstream stale-stage tracking.
5. **No Official InfiAgent-DABench Benchmark Mode**: `backend/evaluation/benchmark.py` only evaluates 5 synthetic tasks on `sample_ecommerce.csv` instead of the official 257-question DAEval validation set (`ABQ`, `PASQ`, `UASQ`, baselines, failure analysis, and exportable logs).

---

## 2. Proposed New Architecture

### Three-Layer Modular Architecture
1. **Presentation Layer (`frontend/`)**:
   - **Left Panel**: Adaptive Vertical Workflow Navigator (stages dynamically tailored to task type, showing `pending | in_progress | completed | needs_attention | failed`, dependencies, execution duration, rerun & stale-downstream indicators, plus a dedicated **Research Benchmark Mode** toggle).
   - **Center Panel**: 10-Section Interactive Stage Workspace (`What`, `Why`, `Options`, `Recommended`, `Configuration`, `Expected Output`, `Execution`, `Actual Results`, `Comparison`, `Interpretation`).
   - **Right Panel**: Persistent Context-Aware AI Analyst (grounded in full workspace state, able to explain decisions, compare methods, and trigger approved backend stage actions).
2. **API & Orchestration Layer (`backend/main.py`, `backend/workflow/`, `backend/storage/`)**:
   - Typed FastAPI REST endpoints + async background job queue for long-running training/benchmarking.
   - LangGraph stateful stage orchestrator with human-in-the-loop approval checkpoints (`target_confirmation`, `preprocessing_approval`, `algorithm_selection`) and upstream-to-downstream dependency invalidation.
   - SQLite-backed persistence (`data/autoanalytics_platform.db`) for workspaces, dataset versions, stage states, experiments, model artifact metadata, and benchmark runs.
3. **Deterministic Engines & Specialized LLM Agents (`backend/engines/`, `backend/agents/`, `backend/benchmark/`)**:
   - Strict separation: **LLMs** handle dataset understanding, objective formulation, method recommendations, code generation/repair, contextual Q&A, and evidence-grounded interpretation; **Deterministic Python** handles profiling, preprocessing, EDA, feature engineering, model training, cross-validation, metrics, SHAP, SQL, and official DAEval scoring.

```mermaid
flowchart LR
    UI["3-Panel Lab UI\n(Workflow | Workspace | AI Analyst)"] <-->|REST + Async Jobs| API["FastAPI API Layer"]
    API <--> Store[("SQLite State + Artifact Store\nWorkspaces, Dataset Versions, Experiments")]
    API <--> Orch["LangGraph Stage & HITL Orchestrator"]
    Orch --> Det["Deterministic Engines\n(Dataset, Profiler, Preprocess, EDA,\nFeatures, Train, Eval, SHAP, Sandbox)"]
    Orch --> Agents["Specialized LLM Agents\n(Understand, Formulate, Recommend,\nCodegen/Repair, Assistant, Report)"]
    API <--> Bench["InfiAgent-DABench Suite\n(DAEval Loader, Baselines A/B/C,\nABQ/PASQ/UASQ Scorer)"]
    Agents <--> Privacy["Privacy Gate (STRICT/STANDARD/FULL)"] <--> Groq["Groq LLM Client + Failover"]
```

---

## 3. Old-to-New Module Mapping

| Existing Module | Action | New Role / Location |
|---|---|---|
| `backend/config.py`, `backend/llm.py` | **Keep & Extend** | Resilient Groq client, token/latency tracker, fallback models |
| `backend/tools/ingestion.py`, `cleaning.py`, `preprocessing.py` | **Refactor into Engines** | `backend/engines/dataset_manager.py` & `preprocessing_engine.py` (non-destructive versioned transforms) |
| `backend/tools/profiler.py`, `eda.py` | **Upgrade into Engines** | `backend/engines/profiler_engine.py` & `eda_engine.py` (interactive univariate/bivariate/correlation/group-by/outlier ops) |
| `backend/tools/prediction.py`, `explainability.py` | **Replace/Upgrade** | `backend/engines/feature_engine.py`, `recommender_engine.py`, `training_engine.py`, `evaluation_engine.py`, `explainability_engine.py` |
| `backend/tools/privacy.py`, `sandbox.py`, `sql.py`, `evidence.py` | **Keep & Harden** | Privacy gate, AST/subprocess sandbox, SQLite query engine, evidence verification engine |
| `backend/agents/*` | **Reorganize & Add** | Dataset Understanding, Task Formulation, Algorithm Recommendation, Code Generator/Repair, Context-Aware Assistant, Report Synthesizer |
| `backend/graph.py`, `backend/state.py` | **Rebuild** | Persistent stage-aware `WorkspaceState`, dependency DAG invalidation, LangGraph stage & HITL orchestration |
| `backend/memory/analytical_memory.py` | **Keep & Connect** | Experience heuristics retrieval & storage |
| `backend/evaluation/benchmark.py` | **Replace with DAEval Suite** | `backend/benchmark/` (official DAEval loader, `eval_closed_form` ABQ/PASQ/UASQ scorer, Baselines A/B/C, runner) |
| `frontend/index.html`, `app.js`, `index.css` | **Rebuild** | Minimal dark laboratory 3-panel UI + dedicated Benchmark Workspace view |

---

## 4. Database & State Design (`data/autoanalytics_platform.db`)

SQLite relational schema persisted across restarts:
1. `workspaces`: `id`, `name`, `created_at`, `updated_at`, `privacy_mode` (`STRICT|STANDARD|FULL`), `active_dataset_id`, `active_version_id`, `task_type`, `target_column`, `objective`, `workflow_json`, `pending_hitl_json`.
2. `dataset_versions`: `id`, `workspace_id`, `parent_version_id`, `version_tag`, `file_path`, `row_count`, `col_count`, `config_json`, `profile_json`, `created_at`.
3. `stage_executions`: `id`, `workspace_id`, `stage_id`, `status`, `config_json`, `outputs_json`, `comparison_json`, `interpretation`, `duration_ms`, `stale`, `updated_at`.
4. `experiments`: `id`, `workspace_id`, `dataset_version_id`, `task_type`, `target_column`, `algorithm`, `preprocessing_config_json`, `feature_config_json`, `hyperparameters_json`, `random_seed`, `cv_folds`, `train_metrics_json`, `val_metrics_json`, `artifact_path`, `duration_ms`, `status`, `error_message`, `created_at`.
5. `chat_messages`: `id`, `workspace_id`, `role`, `content`, `stage_context`, `metadata_json`, `created_at`.
6. `jobs`: `id`, `workspace_id`, `job_type`, `status` (`queued|running|completed|failed`), `progress`, `result_json`, `error`, `created_at`, `updated_at`.
7. `benchmark_runs`: `id`, `run_name`, `baseline_name`, `model_name`, `privacy_mode`, `total_questions`, `metrics_json`, `results_json`, `created_at`.

---

## 5. API Design (`backend/main.py`)

- **Workspaces & Privacy**:
  - `POST /api/workspaces`, `GET /api/workspaces`, `GET /api/workspaces/{wid}`
  - `POST /api/workspaces/{wid}/privacy`
- **Dataset & Versioning**:
  - `POST /api/workspaces/{wid}/datasets/upload`
  - `GET /api/workspaces/{wid}/datasets/versions`
  - `POST /api/workspaces/{wid}/datasets/versions/{vid}/activate`
- **Adaptive Workflow & Stages**:
  - `GET /api/workspaces/{wid}/workflow`
  - `POST /api/workspaces/{wid}/stages/{stage_id}/inspect` (returns 10-section metadata: What/Why/Options/Recommended/Config/Expected)
  - `POST /api/workspaces/{wid}/stages/{stage_id}/run` (validates config, runs deterministic/agentic stage, marks downstream stale if upstream changed)
  - `POST /api/workspaces/{wid}/stages/{stage_id}/compare` (runs alternative options side-by-side)
  - `POST /api/workspaces/{wid}/hitl/approve` (human approval checkpoint for objective/target, preprocessing, algorithm choices)
- **Experiments & Explainability**:
  - `POST /api/workspaces/{wid}/experiments/run` (supports async job option)
  - `GET /api/workspaces/{wid}/experiments`, `GET /api/workspaces/{wid}/experiments/compare`
  - `POST /api/workspaces/{wid}/explain/local` (per-row / prediction-level SHAP + error analysis)
  - `GET /api/workspaces/{wid}/jobs/{job_id}`
- **Report & Export**:
  - `GET /api/workspaces/{wid}/report` (structured JSON + Markdown evidence-grounded report)
- **Context-Aware AI Analyst**:
  - `POST /api/workspaces/{wid}/assistant/chat` (reads full workspace + active stage + experiments + privacy mode; returns grounded explanation + optional executable `proposed_action` that only runs if approved or explicitly triggered via `execute_action=true`)
- **Research Benchmark Mode (InfiAgent-DABench)**:
  - `POST /api/benchmark/daeval/sync` (downloads official `da-dev-questions.jsonl`, `da-dev-labels.jsonl`, and CSVs from `InfiAgent/InfiAgent` to local cache)
  - `GET /api/benchmark/daeval/questions`
  - `POST /api/benchmark/run` (runs Baseline A Simple LLM, Baseline B Tool-Using ReAct, or Baseline C AutoAnalytics Agentic; returns `job_id` or results)
  - `GET /api/benchmark/runs`, `GET /api/benchmark/runs/{run_id}`, `GET /api/benchmark/runs/{run_id}/export`

---

## 6. Frontend Component Plan

- **Design Language**: Dark laboratory charcoal/slate (`#0b0d11`, `#12151c`, `#181c24`), crisp `1px` borders, tabular monospace metrics, restrained blue/emerald/amber semantic accents, zero decorative illustrations or gradient clutter.
- **Top Bar**: Brand + Mode Switcher (`Experimentation Lab` | `InfiAgent-DABench Benchmark`), Workspace Selector, Dataset Version Pill, Privacy Mode Badge/Switcher (`STRICT | STANDARD | FULL`).
- **3-Panel Experimentation Lab Grid** (`260px` | `1fr` | `360px`, responsive):
  1. **Left (`WorkflowNav`)**: Adaptive vertical pipeline with status badges, dependency lines/indicators, duration, `Stale` markers when upstream changes, and rerun triggers.
  2. **Middle (`StageWorkspace`)**: Structured 10-section stage renderer (`A. What`, `B. Why`, `C. Options`, `D. Recommended`, `E. Config Form`, `F. Expected Output`, `G. Execute / Async Status`, `H. Actual Results + Charts/Tables`, `I. Side-by-Side Comparison`, `J. Grounded Interpretation`).
  3. **Right (`ContextAssistant`)**: Persistent chat showing active stage & context pills, distinguishing `Computed Result` vs `AI Recommendation` vs `Hypothesis`, with one-click action approval cards when the assistant suggests running a backend operation.
- **Benchmark Mode View**: Separate dedicated lab view to sync DAEval, select baseline (`Simple LLM` / `Tool-Using ReAct` / `AutoAnalytics`) + privacy mode + trial count/subset, monitor progress, and inspect official `ABQ`, `PASQ`, `UASQ`, concept breakdown, additional research metrics, failure analysis, and JSON/CSV export.

---

## 7. Research Benchmark Integration Plan (InfiAgent-DABench)

- **Official Ground Truth Source**: `InfiAgent/InfiAgent` (`examples/DA-Agent/data/da-dev-questions.jsonl`, `da-dev-labels.jsonl`, `da-dev-tables/*.csv` — 257 questions).
- **Exact Official Scoring** (reproduced from `eval_closed_form.py`):
  - Regex `r"@(\w+)\[(.*?)\]"` answer extraction.
  - Equality: `response == label` or `abs(float(response) - float(label)) < 1e-6`.
  - **ABQ** (`evaluate_accuracy_by_question`), **PASQ** (`evaluate_accuracy_proportional_by_sub_question_adjusted`), **UASQ** (`evaluate_accuracy_by_sub_question`), plus concept-level accuracy and `>= 2 concepts` accuracy.
- **Controlled Baselines**:
  - **Baseline A (Simple LLM)**: Zero-shot/direct prompt with schema context only (no Python execution sandbox).
  - **Baseline B (Tool-Using ReAct Agent)**: Iterative LLM-to-Python sandbox loop (same Groq model, temperature, timeout, max steps) without structured planning/inspection/evidence gating.
  - **Baseline C (AutoAnalytics Modular Agent)**: Full task understanding -> privacy gate -> planning -> validation -> Python sandbox -> inspection/code repair/replanning -> evidence extraction -> `@answer[val]` closed-form synthesis.
- **Separated Metric Reporting**: Official DAEval metrics (`ABQ`, `PASQ`, `UASQ`) cleanly separated from system/research metrics (Task Completion, Execution Success, Plan Validity, Error Detection, Recovery Rate, Evidence Grounding, Latency, Token Usage, Privacy Compliance).

---

## 8. Phased Implementation Checklist

- [x] **Phase 1**: Repository audit, official InfiAgent-DABench inspection, `xgboost` dependency setup, and architectural specification (`docs/architecture/rebuild-plan.md`).
- [x] **Phase 2**: SQLite persistence (`backend/storage/`), typed workspace/experiment/workflow schemas (`backend/state.py`), LangGraph workflow orchestrator (`backend/workflow/`).
- [x] **Phase 3**: Core deterministic engines (`dataset_manager`, `understanding_engine`, `preprocessing_engine`, `eda_engine`, `feature_engine`, `recommender_engine`, `training_engine`, `evaluation_engine`, `explainability_engine`, `reporting_engine`).
- [x] **Phase 4**: Experiment tracking, dataset versioning, reproducibility seeds, and async job execution.
- [x] **Phase 5**: New 3-panel minimal dark data science laboratory UI (`frontend/`).
- [x] **Phase 6**: Context-aware AI Analyst connected to workspace state & backend action execution.
- [x] **Phase 7**: Official InfiAgent-DABench loader, `ABQ`/`PASQ`/`UASQ` scorer, Baselines A/B/C, and Benchmark Workspace UI.
- [x] **Phase 8**: Comprehensive unit, API, multi-dataset, and benchmark tests (21/21 passing in pytest).
- [x] **Phase 9**: Documentation (`README.md`, `docs/architecture/rebuild-plan.md`, `docs/research/methodology.md`) + final GitHub push.
