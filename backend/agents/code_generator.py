"""LLM Python/Pandas Code Generator & Repair Agent for AutoAnalytics.

Generates executable analytical Python scripts from PlanSteps and DataProfiles
without exposing raw tabular rows under STRICT privacy, and repairs failed
scripts using traceback feedback.
"""

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from backend.config import GROQ_API_KEY
from backend.llm import invoke_llm, strip_code_fences
from backend.state import DataProfile, PlanStep, PrivacyMode, TaskSpecification
from backend.tools.privacy import mask_pii_in_text


CODEGEN_SYSTEM_PROMPT = """You are an expert Python Data Scientist writing clean, self-contained Pandas/NumPy/Scikit-learn analysis code.

Environment pre-loaded in scope:
- `df`: pandas.DataFrame containing the active dataset (already cleaned/loaded locally)
- `pd`: pandas
- `np`: numpy
- `sklearn`, `statsmodels`, `scipy`
- Helper functions: `run_eda(df)`, `predict_churn(df)`, `generate_forecast(df)`, `generate_shap_explanation(model, X, feature_names)`
- Prior step outputs (if any): `step_<id>_output`

Strict Rules:
1. Return ONLY valid executable Python code. No markdown fences, no prose explanations.
2. NEVER import os, sys, subprocess, shutil, socket, requests, urllib, http, multiprocessing, or call open(), eval(), exec(), __import__(), getattr().
3. Always use ONLY column names present in the provided schema (`available_columns`). Check column existence before indexing when uncertain.
4. Store your final structured answer/metrics in a JSON-serializable dict variable named `result = {...}` (convert numpy scalars via `float()` / `int()`, DataFrames via `.to_dict(orient='records')` capped at top 25 rows).
5. Also `print(...)` a concise, factual summary of the computed numbers.
"""


REPAIR_SYSTEM_PROMPT = """You are an expert Python debugger fixing a failed Pandas/analytics script.

Environment pre-loaded in scope:
- `df` (pandas.DataFrame), `pd`, `np`, `sklearn`, `statsmodels`, `scipy`
- Helper functions: `run_eda`, `predict_churn`, `generate_forecast`, `generate_shap_explanation`

Strict Rules:
1. Return ONLY the corrected executable Python code. No markdown fences, no explanations.
2. NEVER import banned modules (os, sys, subprocess, requests, etc.) or call open/eval/exec/__import__/getattr.
3. Store final metrics/answers in `result = {...}` as JSON-serializable Python types and print a concise summary.
4. Use ONLY valid column names from `available_columns`.
"""


def _build_schema_context(data_context: DataProfile | dict[str, Any], privacy_mode: PrivacyMode) -> dict[str, Any]:
    """Build a privacy-compliant schema summary for code generation."""
    cols = {}
    for col_name, col_info in list((data_context.get("columns") or {}).items())[:30]:
        entry: dict[str, Any] = {
            "dtype": col_info.get("dtype"),
            "semantic_type": col_info.get("semantic_type"),
            "null_count": col_info.get("null_count"),
            "unique_count": col_info.get("unique_count"),
        }
        if col_info.get("stats"):
            entry["stats"] = col_info["stats"]
        if privacy_mode != "STRICT" and col_info.get("sample_summary"):
            entry["sample_summary"] = col_info["sample_summary"]
        cols[col_name] = entry

    return {
        "row_count": data_context.get("row_count"),
        "available_columns": list(cols.keys()),
        "columns": cols,
        "numeric_columns": data_context.get("numeric_columns", []),
        "categorical_columns": data_context.get("categorical_columns", []),
        "datetime_columns": data_context.get("datetime_columns", []),
        "date_range": data_context.get("date_range", {}),
    }


def generate_python_code(
    step: PlanStep,
    task_spec: TaskSpecification | None,
    data_context: DataProfile | dict[str, Any],
    prior_outputs: dict[str, Any] | None = None,
    privacy_mode: PrivacyMode = "STRICT",
    model_name: str | None = None,
) -> str:
    """Synthesize Python/Pandas code for an analytical PlanStep via Groq LLM, with template fallback."""
    from backend.tools.sandbox import generate_code_for_step

    if not GROQ_API_KEY:
        return generate_code_for_step(step, data_context)

    schema_ctx = _build_schema_context(data_context, privacy_mode)
    prior_keys = list((prior_outputs or {}).keys())
    payload = (
        f"User Goal: {(task_spec or {}).get('user_goal', '')}\n"
        f"Analytical Question: {(task_spec or {}).get('analytical_question', '')}\n"
        f"Current Step (id={step.get('id', 1)}): {step.get('objective', '')}\n"
        f"Operation Type: {step.get('operation', 'aggregate')}\n"
        f"Suggested Columns: {step.get('required_data', [])}\n"
        f"Expected Output: {step.get('expected_output', '')}\n"
        f"Available Prior Step Variables: {prior_keys}\n"
        f"Dataset Schema ({privacy_mode} privacy): {schema_ctx}\n"
    )
    try:
        code = invoke_llm(
            [
                SystemMessage(content=CODEGEN_SYSTEM_PROMPT),
                HumanMessage(content=payload),
            ],
            temperature=0.0,
            max_tokens=1024,
            model_name=model_name,
        )
        cleaned = strip_code_fences(code)
        if cleaned:
            return cleaned
    except Exception:
        pass

    return generate_code_for_step(step, data_context)


def repair_python_code(
    failed_code: str,
    error_message: str,
    step: PlanStep,
    data_context: DataProfile | dict[str, Any],
    privacy_mode: PrivacyMode = "STRICT",
    model_name: str | None = None,
) -> str:
    """Repair a failed Python analytical script using traceback feedback."""
    from backend.tools.sandbox import generate_code_for_step

    if not GROQ_API_KEY:
        return generate_code_for_step(step, data_context)

    safe_error = mask_pii_in_text(error_message) if privacy_mode != "FULL" else error_message
    if privacy_mode == "STRICT" and len(safe_error) > 400:
        safe_error = safe_error[:400] + "... [TRUNCATED_UNDER_STRICT_PRIVACY]"

    schema_ctx = _build_schema_context(data_context, privacy_mode)
    payload = (
        f"Step Objective: {step.get('objective', '')}\n"
        f"Available Columns: {schema_ctx['available_columns']}\n"
        f"Schema: {schema_ctx}\n\n"
        f"Failed Python Code:\n{failed_code}\n\n"
        f"Error Message:\n{safe_error}\n\n"
        f"Write the repaired Python code:"
    )
    try:
        code = invoke_llm(
            [
                SystemMessage(content=REPAIR_SYSTEM_PROMPT),
                HumanMessage(content=payload),
            ],
            temperature=0.0,
            max_tokens=1024,
            model_name=model_name,
        )
        cleaned = strip_code_fences(code)
        if cleaned:
            return cleaned
    except Exception:
        pass

    return generate_code_for_step(step, data_context)
