"""Adaptive Re-Planning Agent for AutoAnalytics.

Implements differentiated recovery strategies:
- CODE_ERROR -> Local code repair (handled by code_repair_node)
- ANALYSIS_ERROR / DATA_ERROR / STATISTICAL_WARNING -> LLM + rule methodological re-planning
- INSUFFICIENT_EVIDENCE -> Supplementary step augmentation
- TASK_MISMATCH -> Task re-interpretation
- Iteration bounding & loop prevention
"""

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from backend.config import GROQ_API_KEY
from backend.llm import invoke_llm, parse_json_response
from backend.state import (
    AnalyticalPlan,
    AutoAnalyticsState,
    DataProfile,
    ExecutionInspection,
    TaskSpecification,
)


MAX_DEFAULT_ITERATIONS = 3
MAX_CODE_RETRIES = 2

REPLAN_SYSTEM_PROMPT = """You are an Adaptive Data Analytics Replanner.
An earlier analytical plan or execution failed validation or encountered an analytical/data issue.
Revise the analytical plan JSON to recover cleanly using ONLY available columns in the dataset schema.

Return ONLY a valid JSON object matching:
{
  "goal": "...",
  "strategy": "Adapted strategy explanation",
  "steps": [
    {
      "id": 1,
      "objective": "...",
      "operation": "aggregate" | "filter" | "correlation" | "statistical_test" | "time_series_forecast" | "feature_engineering" | "classification" | "regression" | "explainability" | "summary",
      "required_data": ["col1"],
      "expected_output": "...",
      "depends_on": []
    }
  ],
  "assumptions": ["..."],
  "validation_criteria": ["..."]
}
"""


def should_continue_adaptive_loop(state: AutoAnalyticsState) -> str:
    """LangGraph conditional edge router based on inspection outcome and budget."""
    iter_count = state.get("iteration_count", 0)
    max_iters = state.get("max_iterations", MAX_DEFAULT_ITERATIONS)
    code_retries = state.get("code_retry_count", 0)

    plan = state.get("analytical_plan") or {"steps": []}
    steps = plan.get("steps", [])
    step_idx = int(state.get("step_index", 0) or 0)

    # 1. Inspection & budget check
    inspection = state.get("inspection_result")
    if not inspection:
        return "route_to_reporting" if iter_count >= max_iters else "route_to_evidence_extraction"

    outcome = inspection.get("outcome", "SUCCESS")
    action = inspection.get("suggested_action", "PROCEED")

    if outcome == "SUCCESS" or action == "PROCEED":
        if step_idx < len(steps):
            return "route_to_next_step"
        return "route_to_evidence_extraction"

    if outcome == "CODE_ERROR" and code_retries < MAX_CODE_RETRIES:
        return "route_to_code_repair"

    if iter_count >= max_iters:
        return "route_to_reporting"

    if outcome in ("ANALYSIS_ERROR", "DATA_ERROR", "STATISTICAL_WARNING", "CODE_ERROR"):
        return "route_to_replanner"
    elif outcome == "INSUFFICIENT_EVIDENCE":
        return "route_to_supplement_evidence"
    elif outcome == "TASK_MISMATCH":
        return "route_to_task_understanding"
    else:
        return "route_to_reporting"


def _deterministic_adapt_plan(
    current_plan: AnalyticalPlan,
    inspection: ExecutionInspection,
    data_context: DataProfile,
) -> AnalyticalPlan:
    """Deterministic fallback plan adapter."""
    outcome = inspection.get("outcome", "ANALYSIS_ERROR")
    details = inspection.get("details", "")
    target_step_id = inspection.get("target_step_id", 1)

    steps = list(current_plan.get("steps", []))
    new_steps = []

    if outcome == "DATA_ERROR":
        available_numeric = data_context.get("numeric_columns", []) or list(
            (data_context.get("columns") or {}).keys()
        )[:2]
        for s in steps:
            s_copy = dict(s)
            if s.get("id") == target_step_id:
                s_copy["required_data"] = available_numeric[:2]
                s_copy["objective"] = f"Adapted step {target_step_id} using verified columns {available_numeric[:2]}"
            new_steps.append(s_copy)
    elif outcome == "INSUFFICIENT_EVIDENCE":
        new_steps = list(steps)
        supp_id = len(steps) + 1
        cat_cols = data_context.get("categorical_columns", [])
        num_cols = data_context.get("numeric_columns", [])
        new_steps.append({
            "id": supp_id,
            "objective": "Compute granular cross-sectional distributions to supplement evidence",
            "operation": "aggregate",
            "required_data": cat_cols[:1] + num_cols[:1],
            "expected_output": "Segment-level breakdown table",
            "depends_on": [target_step_id],
            "status": "pending",
        })
    else:
        for s in steps:
            s_copy = dict(s)
            if s.get("id") == target_step_id:
                s_copy["operation"] = "aggregate"
                s_copy["objective"] = f"Fallback simplified aggregation for step {target_step_id}"
            new_steps.append(s_copy)

    return {
        "goal": current_plan.get("goal", "Adapted Goal"),
        "strategy": f"Adapted Strategy in response to {outcome}: {details[:60]}",
        "steps": new_steps or steps,
        "assumptions": current_plan.get("assumptions", []) + [f"Adapted after {outcome}"],
        "validation_criteria": current_plan.get("validation_criteria", []),
    }


def adapt_plan(
    current_plan: AnalyticalPlan,
    inspection: ExecutionInspection,
    data_context: DataProfile,
    task_spec: TaskSpecification | None = None,
) -> AnalyticalPlan:
    """Mutate and adapt analytical plan using LLM reasoning with deterministic fallback."""
    outcome = inspection.get("outcome", "ANALYSIS_ERROR")
    details = inspection.get("details", "")

    if GROQ_API_KEY and data_context.get("columns"):
        try:
            payload = {
                "task_spec": task_spec or {},
                "previous_plan": current_plan,
                "failure_outcome": outcome,
                "failure_details": details[:400],
                "available_columns": list((data_context.get("columns") or {}).keys())[:25],
                "numeric_columns": data_context.get("numeric_columns", []),
                "categorical_columns": data_context.get("categorical_columns", []),
                "datetime_columns": data_context.get("datetime_columns", []),
            }
            content = invoke_llm(
                [
                    SystemMessage(content=REPLAN_SYSTEM_PROMPT),
                    HumanMessage(content=f"Revise plan:\n{json.dumps(payload, indent=2)}"),
                ],
                temperature=0.0,
                max_tokens=800,
            )
            parsed = parse_json_response(content)
            steps = []
            for s in parsed.get("steps", []):
                steps.append({
                    "id": int(s.get("id", len(steps) + 1)),
                    "objective": s.get("objective", ""),
                    "operation": s.get("operation", "aggregate"),
                    "required_data": s.get("required_data", []),
                    "expected_output": s.get("expected_output", ""),
                    "depends_on": [int(d) for d in s.get("depends_on", [])],
                    "status": "pending",
                })
            if steps:
                return {
                    "goal": parsed.get("goal", current_plan.get("goal", "Adapted Goal")),
                    "strategy": f"Adapted Strategy ({outcome}): {parsed.get('strategy', details[:60])}",
                    "steps": steps,
                    "assumptions": parsed.get("assumptions", current_plan.get("assumptions", [])),
                    "validation_criteria": parsed.get("validation_criteria", current_plan.get("validation_criteria", [])),
                }
        except Exception:
            pass

    return _deterministic_adapt_plan(current_plan, inspection, data_context)


def adaptive_replanning_node(state: AutoAnalyticsState) -> dict[str, Any]:
    """LangGraph node executing analytical plan adaptation."""
    curr_plan = state.get("analytical_plan") or {"goal": "", "strategy": "", "steps": []}
    inspection = state.get("inspection_result") or {
        "outcome": "ANALYSIS_ERROR",
        "details": "Replanning requested",
        "suggested_action": "REPLAN",
        "target_step_id": 1,
    }
    data_ctx = state.get("data_context") or {}
    task_spec = state.get("task_spec")

    adapted = adapt_plan(curr_plan, inspection, data_ctx, task_spec)
    new_iter = state.get("iteration_count", 0) + 1

    trace_entry = {
        "node": "adaptive_replanner",
        "iteration": new_iter,
        "trigger_outcome": inspection["outcome"],
        "new_step_count": len(adapted["steps"]),
    }

    return {
        "analytical_plan": adapted,
        "step_index": 0,
        "code_retry_count": 0,
        "current_code": "",
        "iteration_count": new_iter,
        "replanning_reason": f"Adapted on iteration {new_iter} due to {inspection['outcome']}",
        "trace": (state.get("trace") or []) + [trace_entry],
    }
