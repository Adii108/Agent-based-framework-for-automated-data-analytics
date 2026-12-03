"""FastAPI application -- entry point for the AutoAnalytics backend."""

import os
import shutil
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.config import DATABASE_PATH
from backend.database.database import execute_sql, get_schema, load_dataframe_to_table
from backend.graph import get_chat_graph, get_pipeline, get_research_pipeline
from backend.llm import get_usage_snapshot, reset_usage_tracker
from backend.state import PrivacyMode
from backend.tools.privacy import PRIVACY_POLICY_DEFINITIONS, sanitize_data_profile
from backend.tools.profiler import profile_dataset_file


# ── Request/Response Models ───────────────────────────────────────


class ChatRequest(BaseModel):
    message: str
    conversation_id: str | None = None
    privacy_mode: PrivacyMode | None = None
    use_research: bool = False


class PrivacyRequest(BaseModel):
    mode: PrivacyMode
    conversation_id: str | None = None


class QueryRequest(BaseModel):
    sql: str
    conversation_id: str | None = None


class ExplainRequest(BaseModel):
    customer_id: str
    conversation_id: str | None = None


# ── Session-Keyed Application State ───────────────────────────────

UPLOAD_DIR = os.path.join("data", "uploads")
_sessions: dict[str, dict] = {}


def _get_session(conversation_id: str | None = None) -> dict:
    """Return or initialize state for the given session/conversation ID."""
    sid = (conversation_id or "default").strip() or "default"
    if sid not in _sessions:
        db_file = DATABASE_PATH if sid == "default" else os.path.join("data", f"analytics_{sid}.db")
        _sessions[sid] = {
            "session_id": sid,
            "pipeline_results": None,
            "data_context": None,
            "dataset_path": None,
            "db_path": db_file,
            "conversation_history": [],
            "privacy_mode": "STRICT",
        }
    return _sessions[sid]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle."""
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs("data", exist_ok=True)
    yield
    if os.path.exists(UPLOAD_DIR):
        shutil.rmtree(UPLOAD_DIR, ignore_errors=True)


# ── FastAPI app ───────────────────────────────────────────────────

app = FastAPI(
    title="AutoAnalytics",
    description="Evidence-Grounded, Privacy-Aware Autonomous Data Analytics Framework",
    version="0.4.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helpers ───────────────────────────────────────────────────────


def _safe_prediction_payload(prediction: dict) -> dict:
    """Strip non-serializable model/DataFrame objects from prediction results."""
    safe_prediction = {}
    if not prediction:
        return safe_prediction
    churn = prediction.get("churn", {})
    if churn:
        safe_prediction["churn"] = {
            k: v for k, v in churn.items() if k not in ("model", "feature_data")
        }
    forecast = prediction.get("forecast", {})
    if forecast:
        safe_prediction["forecast"] = forecast
    return safe_prediction


# ── Endpoints ─────────────────────────────────────────────────────


@app.get("/health")
async def health():
    """Health check."""
    return {"status": "healthy", "version": "0.4.0"}


@app.get("/privacy")
async def get_privacy(conversation_id: str | None = Query(default=None)):
    """Return active privacy mode and policy definition."""
    session = _get_session(conversation_id)
    mode: PrivacyMode = session["privacy_mode"]
    return {
        "privacy_mode": mode,
        "policy": PRIVACY_POLICY_DEFINITIONS[mode],
    }


@app.post("/privacy")
async def set_privacy(request: PrivacyRequest):
    """Update active privacy mode (STRICT, STANDARD, FULL) for the session."""
    session = _get_session(request.conversation_id)
    session["privacy_mode"] = request.mode
    return {
        "privacy_mode": request.mode,
        "policy": PRIVACY_POLICY_DEFINITIONS[request.mode],
    }


@app.get("/status")
async def get_status(conversation_id: str | None = Query(default=None)):
    """Return whether a dataset is loaded and its summary metadata."""
    session = _get_session(conversation_id)
    results = session.get("pipeline_results")
    if not results:
        return {"loaded": False, "privacy_mode": session["privacy_mode"]}

    schema = results.get("schema_info", {})
    cleaning = results.get("cleaning_report", {})
    return {
        "loaded": True,
        "dataset": os.path.basename(session.get("dataset_path") or "dataset.csv"),
        "dataset_path": session.get("dataset_path"),
        "num_rows": cleaning.get("final_rows") or schema.get("num_rows"),
        "num_columns": schema.get("num_columns"),
        "columns": [c["name"] for c in schema.get("columns", [])] if isinstance(schema.get("columns"), list) else [],
        "privacy_mode": session["privacy_mode"],
    }


@app.post("/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    conversation_id: str | None = Query(default=None),
):
    """Upload a CSV/Excel/JSON file, run the data pipeline, profile it, and load into SQLite."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    safe_filename = os.path.basename(file.filename)
    ext = os.path.splitext(safe_filename)[1].lower()
    if ext not in (".csv", ".xlsx", ".xls", ".json"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format: {ext}. Use CSV, Excel, or JSON.",
        )

    session = _get_session(conversation_id)
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    file_path = os.path.join(UPLOAD_DIR, safe_filename)
    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)

    reset_usage_tracker()
    try:
        pipeline = get_pipeline()
        result = pipeline.invoke({
            "dataset_name": file_path,
            "errors": [],
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")

    # Build privacy-safe DataProfile
    try:
        data_profile = profile_dataset_file(file_path)
    except Exception:
        data_profile = None

    db_path = session["db_path"]
    cleaned = result.get("cleaned_data")
    if cleaned:
        try:
            df = pd.DataFrame(cleaned)
            load_info = load_dataframe_to_table(df, "transactions", db_path)
        except Exception as e:
            result.setdefault("errors", []).append(f"SQLite load error: {str(e)}")
            load_info = {"status": "failed", "error": str(e)}
    else:
        load_info = {"status": "skipped", "reason": "No cleaned data available"}

    session["pipeline_results"] = result
    session["data_context"] = data_profile
    session["dataset_path"] = file_path
    session["conversation_history"] = []

    errors = result.get("errors", [])
    schema = result.get("schema_info", {})
    cleaning = result.get("cleaning_report", {})
    eda = result.get("eda_results", {})
    prediction = result.get("prediction_results", {})

    response = {
        "status": "success" if not errors else "completed_with_errors",
        "dataset": safe_filename,
        "privacy_mode": session["privacy_mode"],
        "schema": {
            "num_rows": schema.get("num_rows"),
            "num_columns": schema.get("num_columns"),
            "columns": [c["name"] for c in schema.get("columns", [])],
        },
        "cleaning_summary": {
            "initial_rows": cleaning.get("initial_rows"),
            "final_rows": cleaning.get("final_rows"),
            "missing_values_handled": cleaning.get("total_missing", 0),
            "duplicates_removed": cleaning.get("duplicates_removed", 0),
        },
        "database": load_info,
        "eda_available": bool(eda),
        "predictions_available": bool(prediction),
        "resource_usage": get_usage_snapshot(),
        "errors": errors,
    }

    churn = prediction.get("churn", {})
    if churn and "error" not in churn:
        response["churn_summary"] = {
            "total_customers": churn.get("total_customers"),
            "predicted_churned": churn.get("predicted_churned"),
            "model_accuracy": churn.get("model_accuracy"),
        }

    forecast = prediction.get("forecast", {})
    if forecast and "error" not in forecast:
        summary = forecast.get("summary", {})
        response["forecast_summary"] = {
            "trend": summary.get("trend"),
            "forecast_avg": summary.get("forecast_avg"),
            "last_30_days_avg": summary.get("last_30_days_avg"),
        }

    return response


@app.get("/dataset")
async def get_dataset_info(conversation_id: str | None = Query(default=None)):
    """Return current dataset info and schema."""
    session = _get_session(conversation_id)
    results = session.get("pipeline_results")
    if not results:
        raise HTTPException(status_code=404, detail="No dataset loaded. Upload a file first.")

    return {
        "dataset_path": session.get("dataset_path"),
        "schema": results.get("schema_info", {}),
        "privacy_mode": session["privacy_mode"],
    }


@app.post("/analyze")
async def analyze(conversation_id: str | None = Query(default=None)):
    """Return full analysis results (EDA, cleaning report, preprocessing)."""
    session = _get_session(conversation_id)
    results = session.get("pipeline_results")
    if not results:
        raise HTTPException(status_code=404, detail="No dataset loaded. Upload a file first.")

    return {
        "schema": results.get("schema_info", {}),
        "cleaning_report": results.get("cleaning_report", {}),
        "preprocessing_report": results.get("preprocessing_report", {}),
        "eda_results": results.get("eda_results", {}),
        "errors": results.get("errors", []),
    }


@app.post("/chat")
async def chat(request: ChatRequest):
    """Conversational analytics endpoint supporting SQL, Python research execution, ML, XAI, insights & recs."""
    session = _get_session(request.conversation_id)
    if not session.get("pipeline_results"):
        raise HTTPException(
            status_code=400,
            detail="No dataset loaded. Upload a file first via /upload.",
        )

    if request.privacy_mode:
        session["privacy_mode"] = request.privacy_mode

    privacy_mode: PrivacyMode = session["privacy_mode"]
    db_path = session["db_path"]
    history = session.get("conversation_history", [])
    pipeline_results = session["pipeline_results"]
    dataset_path = session.get("dataset_path") or "data/sample_ecommerce.csv"

    reset_usage_tracker()

    try:
        if request.use_research:
            research_pipeline = get_research_pipeline()
            result = research_pipeline.invoke(
                {
                    "user_task": request.message,
                    "user_query": request.message,
                    "dataset_name": dataset_path,
                    "privacy_mode": privacy_mode,
                    "iteration_count": 0,
                    "max_iterations": 3,
                    "step_index": 0,
                    "code_retry_count": 0,
                },
                config={"recursion_limit": 60},
            )
            intent = "python_analysis"
            new_hist = list(history)
            new_hist.append({"role": "user", "content": request.message})
            new_hist.append({"role": "assistant", "content": result.get("chat_response", "")})
            session["conversation_history"] = new_hist
        else:
            chat_graph = get_chat_graph()
            result = chat_graph.invoke({
                "user_query": request.message,
                "dataset_name": dataset_path,
                "db_path": db_path,
                "privacy_mode": privacy_mode,
                "conversation_history": history,
                "errors": [],
                "prediction_results": pipeline_results.get("prediction_results", {}),
                "xai_results": pipeline_results.get("xai_results", {}),
                "eda_results": pipeline_results.get("eda_results", {}),
                "insight_results": pipeline_results.get("insight_results", {}),
                "recommendation_results": pipeline_results.get("recommendation_results", {}),
            })
            intent = result.get("intent", "general_chat")
            session["conversation_history"] = result.get("conversation_history", history)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat error: {str(e)}")

    sql_result = result.get("sql_result", {})
    sql_query = result.get("sql_query", "")
    exec_history = result.get("execution_history", [])
    evidence = result.get("evidence", [])
    ev_val = result.get("evidence_validation") or {}
    trace = result.get("trace", [])
    usage = get_usage_snapshot()

    python_code = None
    if exec_history:
        python_code = "\n\n# --- Next Step ---\n".join(
            rec.get("code", "") for rec in exec_history if rec.get("code")
        )

    analysis_details = {
        "intent": intent,
        "privacy_mode": privacy_mode,
        "task_understood": bool(intent),
        "relevant_data_identified": bool(
            sql_query or exec_history or intent in ("prediction", "insight", "recommendation", "explain")
        ),
        "analysis_executed": bool(sql_result or exec_history or result.get("chat_response")),
        "evidence_collected": bool(sql_result.get("success") or evidence or result.get("chat_response")),
        "result_validated": bool(ev_val.get("is_grounded", True)),
        "evidence_status": ev_val.get("status") if ev_val else ("SQL_VERIFIED" if sql_result.get("success") else "GROUNDED"),
        "sql_query": sql_query or None,
        "sql_success": sql_result.get("success") if sql_result else None,
        "row_count": sql_result.get("row_count") if sql_result else None,
        "python_code": python_code,
        "steps_executed": len(exec_history) if exec_history else (1 if sql_query else 0),
        "evidence_items": evidence[:10],
        "trace": trace,
        "resource_usage": usage,
    }

    response = {
        "answer": result.get("chat_response", ""),
        "intent": intent,
        "privacy_mode": privacy_mode,
        "conversation_id": session["session_id"],
        "analysis_details": analysis_details,
    }

    if intent == "sql_query" and sql_result.get("success"):
        response["sql"] = sql_query
        response["data"] = sql_result.get("data", [])
        response["columns"] = sql_result.get("columns", [])
        response["row_count"] = sql_result.get("row_count", 0)
    elif exec_history:
        response["evidence"] = evidence
        response["final_report"] = result.get("final_report")

    return response


@app.post("/analyze/research")
async def run_research_analysis(request: ChatRequest):
    """Run any analytical question explicitly through the 12-stage adaptive research pipeline."""
    request.use_research = True
    return await chat(request)


@app.post("/query")
async def direct_query(request: QueryRequest):
    """Execute a read-only SQL query directly."""
    session = _get_session(request.conversation_id)
    db_path = session["db_path"]

    if not os.path.exists(db_path):
        raise HTTPException(status_code=404, detail="Database not found. Upload a dataset first.")

    from backend.tools.sql import run_sql_query
    return run_sql_query(db_path, request.sql)


@app.get("/predict")
async def get_predictions(conversation_id: str | None = Query(default=None)):
    """Return churn predictions and revenue forecast."""
    session = _get_session(conversation_id)
    results = session.get("pipeline_results")
    if not results:
        raise HTTPException(status_code=404, detail="No dataset loaded. Upload a file first.")

    prediction = results.get("prediction_results", {})
    if not prediction:
        raise HTTPException(status_code=404, detail="No predictions available. Analyze a dataset first.")

    return _safe_prediction_payload(prediction)


@app.get("/predict/churn")
async def get_churn_predictions(conversation_id: str | None = Query(default=None)):
    """Return churn predictions only."""
    session = _get_session(conversation_id)
    results = session.get("pipeline_results")
    if not results:
        raise HTTPException(status_code=404, detail="No dataset loaded. Upload a file first.")

    churn = results.get("prediction_results", {}).get("churn", {})
    if not churn:
        raise HTTPException(status_code=404, detail="No churn predictions available.")

    return {k: v for k, v in churn.items() if k not in ("model", "feature_data")}


@app.get("/predict/forecast")
async def get_forecast(conversation_id: str | None = Query(default=None)):
    """Return revenue forecast only."""
    session = _get_session(conversation_id)
    results = session.get("pipeline_results")
    if not results:
        raise HTTPException(status_code=404, detail="No dataset loaded. Upload a file first.")

    forecast = results.get("prediction_results", {}).get("forecast", {})
    if not forecast:
        raise HTTPException(status_code=404, detail="No forecast available.")

    return forecast


@app.post("/explain")
async def explain_customer(request: ExplainRequest):
    """Explain why a specific customer is predicted to churn (SHAP)."""
    session = _get_session(request.conversation_id)
    results = session.get("pipeline_results")
    if not results:
        raise HTTPException(status_code=404, detail="No dataset loaded. Upload a file first.")

    prediction = results.get("prediction_results", {})
    xai = results.get("xai_results", {})

    churn = prediction.get("churn", {})
    shap_results = xai.get("shap", {})

    if not churn or "error" in churn:
        raise HTTPException(status_code=404, detail=churn.get("error", "No churn model available."))
    if not shap_results or "error" in shap_results:
        raise HTTPException(status_code=404, detail=shap_results.get("error", "No SHAP explanations available."))

    from backend.tools.explainability import explain_customer_churn
    explanation = explain_customer_churn(request.customer_id, churn, shap_results)

    if "error" in explanation:
        raise HTTPException(status_code=404, detail=explanation["error"])

    return explanation


@app.get("/explain/global")
async def get_global_importance(conversation_id: str | None = Query(default=None)):
    """Return global SHAP feature importance for the churn model."""
    session = _get_session(conversation_id)
    results = session.get("pipeline_results")
    if not results:
        raise HTTPException(status_code=404, detail="No dataset loaded. Upload a file first.")

    shap_results = results.get("xai_results", {}).get("shap", {})
    if not shap_results or "error" in shap_results:
        raise HTTPException(status_code=404, detail="No SHAP data available.")

    return {
        "global_importance": shap_results.get("global_importance", []),
        "base_value": shap_results.get("base_value"),
    }


@app.get("/insights")
async def get_insights(conversation_id: str | None = Query(default=None)):
    """Return LLM-generated business insights."""
    session = _get_session(conversation_id)
    results = session.get("pipeline_results")
    if not results:
        raise HTTPException(status_code=404, detail="No dataset loaded. Upload a file first.")

    insights = results.get("insight_results", {})
    if not insights:
        raise HTTPException(status_code=404, detail="No insights available.")

    return insights


@app.get("/recommendations")
async def get_recommendations(conversation_id: str | None = Query(default=None)):
    """Return LLM-generated business recommendations."""
    session = _get_session(conversation_id)
    results = session.get("pipeline_results")
    if not results:
        raise HTTPException(status_code=404, detail="No dataset loaded. Upload a file first.")

    recs = results.get("recommendation_results", {})
    if not recs:
        raise HTTPException(status_code=404, detail="No recommendations available.")

    return recs


@app.get("/results")
async def get_results(conversation_id: str | None = Query(default=None)):
    """Return latest pipeline results (privacy-sanitized)."""
    session = _get_session(conversation_id)
    results = session.get("pipeline_results")
    if not results:
        raise HTTPException(status_code=404, detail="No dataset loaded. Upload a file first.")

    privacy_mode: PrivacyMode = session["privacy_mode"]
    raw_profile = session.get("data_context")
    sanitized_profile = sanitize_data_profile(raw_profile, mode=privacy_mode) if raw_profile else None

    return {
        "schema_info": results.get("schema_info", {}),
        "cleaning_report": results.get("cleaning_report", {}),
        "preprocessing_report": results.get("preprocessing_report", {}),
        "eda_results": results.get("eda_results", {}),
        "prediction_results": _safe_prediction_payload(results.get("prediction_results", {})),
        "xai_results": results.get("xai_results", {}),
        "insight_results": results.get("insight_results", {}),
        "recommendation_results": results.get("recommendation_results", {}),
        "data_context": sanitized_profile,
        "privacy_mode": privacy_mode,
        "errors": results.get("errors", []),
    }


@app.get("/schema")
async def get_db_schema(conversation_id: str | None = Query(default=None)):
    """Return the SQLite database schema."""
    session = _get_session(conversation_id)
    db_path = session["db_path"]

    if not os.path.exists(db_path):
        raise HTTPException(status_code=404, detail="Database not found. Upload a dataset first.")

    return get_schema(db_path)


# ── Platform Interactive Lab Router ───────────────────────────────

from backend.platform_api import platform_router

app.include_router(platform_router)


@app.middleware("http")
async def _no_cache_frontend_assets(request, call_next):
    response = await call_next(request)
    if request.url.path in ("/", "/index.html", "/index.css", "/app.js"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


# ── Static Frontend Mounting ──────────────────────────────────────

frontend_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
if os.path.exists(frontend_dir):
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
