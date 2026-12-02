# AutoAnalytics — Interactive, Explainable, Agentic Data Science Platform

**AutoAnalytics** is a three-panel interactive data science experimentation platform and reproducible **InfiAgent-DABench (DAEval)** research evaluation suite powered by **FastAPI**, **LangGraph**, **Groq LLMs**, **SQLite**, **Scikit-learn**, **XGBoost**, **Statsmodels**, **SHAP**, and **Chart.js**.

---

## Key Capabilities

### 1. Three-Panel Data Science Laboratory UI (`frontend/`)
- **Left Panel — Adaptive Analytical Workflow**: Dynamically adapts stages to the confirmed objective (`descriptive`, `classification`, `regression`, `clustering`, `forecasting`), tracks stage dependencies, shows execution durations, supports human-in-the-loop (HITL) approval checkpoints, and marks downstream stages `STALE` automatically whenever upstream data versions or configurations change.
- **Center Panel — 10-Section Transparent Stage Workspace (`A–J`)**: Every stage exposes:
  - **A.** What are we doing? | **B.** Why is this required?
  - **C.** Available options | **D.** Recommended approach
  - **E.** Tunable input configuration | **F.** Expected output
  - **G.** Synchronous / async execution | **H.** Real outputs & interactive Chart.js plots
  - **I.** Side-by-side comparison | **J.** Grounded interpretation & evidence boundaries
- **Right Panel — Context-Aware AI Analyst**: Reads workspace state, active stage outputs, experiment leaderboard, SHAP attributions, and privacy mode; distinguishes `[Computed Result]`, `[AI Recommendation]`, `[Hypothesis]`, and `[Unverified Suggestion]`; proposes one-click backend actions for human approval.

### 2. Core Analytical & ML Engines (`backend/engines/`)
- **Immutable Dataset Versioning (`dataset_manager.py`)**: Raw files stored untouched as `v1_raw`; preprocessing and feature engineering produce versioned `.pkl` snapshots with full lineage (`v2_prep_...`, `v3_feat_...`).
- **Dataset Understanding & Formulation (`understanding_engine.py`)**: Privacy-gated domain understanding + candidate task/target ambiguity detection without blindly assuming churn or ML.
- **Preprocessing, Interactive EDA & Feature Engineering (`preprocessing_engine.py`, `eda_engine.py`, `feature_engine.py`)**: Median/Mean/Mode/KNN/Drop imputation, IQR/Z-score outlier strategies, encoding/scaling, Pearson vs Spearman correlation, group-by tables, calendar extraction, `log1p`, polynomial interactions, Mutual Information ranking, and PCA.
- **Algorithm Recommender, Controlled Training & Evaluation (`recommender_engine.py`, `training_engine.py`, `evaluation_engine.py`)**: Leak-free `ColumnTransformer` pipelines fit strictly on training folds across **Classification** (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `XGBClassifier`), **Regression** (`LinearRegression`, `Ridge`, `DecisionTreeRegressor`, `RandomForestRegressor`, `XGBRegressor`), **Clustering** (`KMeans`, `DBSCAN`, `AgglomerativeClustering`), and **Forecasting** (`ARIMA`, `ExponentialSmoothing`), with K-fold CV, reproducibility seeds, overfitting-gap flags, and persisted `.pkl` model artifacts.
- **Explainability & Grounded Reporting (`explainability_engine.py`, `reporting_engine.py`)**: Real `TreeExplainer` / `LinearExplainer` / `KernelExplainer` global + local SHAP attributions, worst-error residual/misclassification cohorts, explicit correlation-vs-causation caveats, and `verify_narrative_numbers()` audit checks.
- **Privacy Enforcement (`STRICT` / `STANDARD` / `FULL`)**: Enforced across all workspace profiling, LLM reasoning prompts, sandboxed code generation, and benchmark trials.

### 3. Research Benchmark Mode — InfiAgent-DABench (`backend/benchmark/`)
- **Official DAEval Loader (`daeval_loader.py`)**: Syncs and caches official `da-dev-questions.jsonl` (257 questions), `da-dev-labels.jsonl`, and `da-dev-tables/*.csv` from `InfiAgent/InfiAgent`.
- **Official Closed-Form Scorer (`metrics.py`)**: Exact port of `eval_closed_form.py` (`@tag[value]`, `1e-6` numeric tolerance, **ABQ**, **PASQ**, **UASQ**, concept breakdown, `>=2` concepts ABQ), strictly separated from system metrics (`format_completion_rate`, `execution_success_rate`, `error_recovery_rate`, `evidence_grounding_rate`, `avg_latency_sec`, `total_tokens`, failure taxonomy).
- **Controlled Baselines (`baselines.py`, `runner.py`)**:
  - **Baseline A (`simple_llm`)**: Schema-only zero-shot LLM without Python sandbox.
  - **Baseline B (`react_tool`)**: Iterative ReAct Python sandbox loop without planning/inspection/evidence gating.
  - **Baseline C (`autoanalytics`)**: Modular Plan -> Privacy Gate -> Python Sandbox -> Traceback Repair -> Evidence Check -> Closed-Form Synthesis.

---

## Quickstart

1. **Configure `.env`**:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   # GROQ_MODEL=qwen/qwen3.8-27b
   # GROQ_FALLBACK_MODELS=openai/gpt-oss-120b,openai/gpt-oss-20b
   ```

2. **Start FastAPI + Lab UI**:
   ```powershell
   .\.venv\Scripts\uvicorn.exe backend.main:app --host 0.0.0.0 --port 8000
   ```
   Open `http://localhost:8000`.

3. **Docker**:
   ```bash
   docker compose up --build -d
   ```

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests/test_storage_and_workflow.py backend/tests/test_engines_part1.py backend/tests/test_ml_engines.py backend/tests/test_platform_api.py backend/tests/test_benchmark_dabench.py backend/tests/test_agentic_research.py -v
```
