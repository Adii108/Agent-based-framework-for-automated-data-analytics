# AutoAnalytics: Evidence-Grounded, Privacy-Aware Autonomous Data Analytics

AutoAnalytics is a full-stack autonomous data analytics platform built with **FastAPI**, **LangGraph**, **LangChain + Groq**, **Pandas**, **Scikit-learn**, **Statsmodels**, and **SHAP**.

---

## Core Architecture & Capabilities

- **Unified Hybrid Analytics & Adaptive Research Pipeline** ([`backend/graph.py`](backend/graph.py), [`backend/main.py`](backend/main.py)):
  - **Dataset Ingestion & Profiling**: Supports `.csv`, `.xlsx`/`.xls`, and `.json` ([`ingestion.py`](backend/tools/ingestion.py)), automated cleaning ([`cleaning.py`](backend/tools/cleaning.py)), EDA ([`eda.py`](backend/tools/eda.py)), SQLite persistence ([`database.py`](backend/database/database.py)), and privacy-safe schema profiling ([`profiler.py`](backend/tools/profiler.py)).
  - **Conversational AI Analyst (`POST /chat`)**: Classifies intent across SQL lookup, adaptive Python/Pandas analysis (`python_analysis`), prediction, explainability (SHAP), insights, recommendations, and general chat ([`orchestrator.py`](backend/agents/orchestrator.py)).
  - **Self-Healing NL-to-SQL**: Generates read-only SQLite queries with up to 2 LLM error-correction retries ([`nl2sql.py`](backend/agents/nl2sql.py), [`sql.py`](backend/tools/sql.py)).
  - **12-Stage Adaptive Research Pipeline**: Task decomposition ([`task_understanding.py`](backend/agents/task_understanding.py)), privacy gating ([`privacy.py`](backend/tools/privacy.py)), analytical memory retrieval/persistence ([`analytical_memory.py`](backend/memory/analytical_memory.py)), DAG planning & validation ([`planner.py`](backend/agents/planner.py), [`plan_validator.py`](backend/agents/plan_validator.py)), **LLM Python/Pandas code generation & traceback code repair** ([`code_generator.py`](backend/agents/code_generator.py)), **AST-screened subprocess sandbox with enforced timeouts** ([`sandbox.py`](backend/tools/sandbox.py)), tripartite execution inspection ([`inspector.py`](backend/agents/inspector.py)), adaptive replanning ([`replanner.py`](backend/agents/replanner.py)), evidence extraction & numerical claim verification ([`evidence.py`](backend/tools/evidence.py), [`evidence_validator.py`](backend/agents/evidence_validator.py)), and grounded report synthesis ([`reporter.py`](backend/agents/reporter.py)).
  - **ML & Explainability**: Leak-free temporal RFM Logistic Regression churn prediction, ARIMA time-series forecasting with 14-day holdout validation ([`prediction.py`](backend/tools/prediction.py)), and SHAP feature attribution ([`explainability.py`](backend/tools/explainability.py)).
  - **Privacy Tiers (`STRICT` / `STANDARD` / `FULL`)**: Enforced across profiling, SQL generation/formatting, Python code generation, and error feedback (`GET/POST /privacy`).
  - **Resilient LLM Client**: Groq Cloud API (`qwen/qwen3.8-27b` primary with automatic rate-limit failover and token/latency telemetry in [`backend/llm.py`](backend/llm.py)).

---

## Quickstart (Local `.venv`)

1. **Configure `.env`**:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   # Optional overrides:
   # GROQ_MODEL=qwen/qwen3.8-27b
   # GROQ_FALLBACK_MODELS=openai/gpt-oss-120b,openai/gpt-oss-20b
   ```

2. **Activate `.venv` & Start Server**:
   ```powershell
   .\.venv\Scripts\uvicorn.exe backend.main:app --host 0.0.0.0 --port 8000
   ```
   Open `http://localhost:8000` in your browser.

---

## Docker Deployment

```bash
docker compose up --build -d
```
The service exposes port `8000`, mounts `./data` for persistence, reads `.env` via `env_file`, and includes a `/health` check.

---

## Running Tests

```powershell
# Automated research + API + chat + sandbox integration tests
.\.venv\Scripts\pytest.exe backend/tests/test_agentic_research.py backend/tests/test_api_and_chat.py -v

# Part 1-3 end-to-end verification scripts
.\.venv\Scripts\python.exe backend/tests/test_part1.py
.\.venv\Scripts\python.exe backend/tests/test_part2.py
.\.venv\Scripts\python.exe backend/tests/test_part3.py
```
