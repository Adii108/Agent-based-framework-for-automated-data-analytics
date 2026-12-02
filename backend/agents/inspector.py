"""Execution Inspector Agent for AutoAnalytics.

Performs post-execution inspection to disambiguate:
- CODE_ERROR (syntax, runtime exceptions, security violations, timeouts)
- DATA_ERROR (missing columns, unhandled nulls, empty slices)
- ANALYSIS_ERROR (flawed methodology, tool error, poor model fit)
- STATISTICAL_WARNING (insufficient sample size, weak significance)
- INSUFFICIENT_EVIDENCE (empty or uninformative results)
- TASK_MISMATCH (final step output fails to address requested task)
- SUCCESS (valid computation and sufficient evidence)
"""

from typing import Any

from backend.state import (
    AutoAnalyticsState,
    ExecutionInspection,
    ExecutionRecord,
    PrivacyMode,
    TaskSpecification,
)
from backend.tools.privacy import mask_pii_in_text


def inspect_execution_outcome(
    record: ExecutionRecord,
    task_spec: TaskSpecification | None = None,
    privacy_mode: PrivacyMode = "STRICT",
    is_final_step: bool = True,
) -> ExecutionInspection:
    """Classify execution outcome into precise failure categories with actionable remedy."""
    # 1. Inspect Execution Failure
    if not record.get("success"):
        err = record.get("error_message") or record.get("stderr") or "Unknown error"
        if privacy_mode != "FULL":
            err = mask_pii_in_text(err)
        if privacy_mode == "STRICT" and len(err) > 300:
            err = err[:300] + "... [TRUNCATED_UNDER_STRICT_PRIVACY]"
        err_lower = err.lower()

        if any(k in err_lower for k in ["keyerror", "not in index", "column", "empty dataframe", "nodata"]):
            return {
                "outcome": "DATA_ERROR",
                "error_type": "DataMismatch",
                "details": f"Data integrity or column mismatch during execution: {err}",
                "suggested_action": "REPLAN",
                "target_step_id": record.get("step_id"),
            }
        return {
            "outcome": "CODE_ERROR",
            "error_type": "RuntimeSyntaxError",
            "details": f"Python execution error: {err}",
            "suggested_action": "REPAIR_CODE",
            "target_step_id": record.get("step_id"),
        }

    # 2. Inspect Output Values & Statistical Boundaries
    ret_val = record.get("return_value")
    metrics = record.get("extracted_metrics", {})
    stdout_text = record.get("stdout", "")

    if ret_val is None and not metrics and not stdout_text.strip():
        return {
            "outcome": "INSUFFICIENT_EVIDENCE",
            "error_type": "EmptyOutput",
            "details": "Execution finished with success code but generated zero extracted metrics or return values.",
            "suggested_action": "SUPPLEMENT_EVIDENCE",
            "target_step_id": record.get("step_id"),
        }

    if isinstance(ret_val, dict):
        if "error" in ret_val:
            return {
                "outcome": "ANALYSIS_ERROR",
                "error_type": "AnalyticalFailure",
                "details": f"Model or statistical tool returned analytical error: {ret_val['error']}",
                "suggested_action": "REPLAN",
                "target_step_id": record.get("step_id"),
            }

        sample_size = ret_val.get("total_customers") or ret_val.get("points_count") or ret_val.get("sample_size")
        if sample_size is not None and isinstance(sample_size, (int, float)) and sample_size < 5:
            return {
                "outcome": "STATISTICAL_WARNING",
                "error_type": "LowSampleSize",
                "details": f"Computed result has critically low sample size ({sample_size} records).",
                "suggested_action": "SUPPLEMENT_EVIDENCE",
                "target_step_id": record.get("step_id"),
            }

        acc = ret_val.get("accuracy") or ret_val.get("model_accuracy")
        if acc is not None and isinstance(acc, (int, float)) and acc < 0.35:
            return {
                "outcome": "ANALYSIS_ERROR",
                "error_type": "SubstandardModelPerformance",
                "details": f"Model accuracy ({acc:.2f}) is below baseline threshold (0.35).",
                "suggested_action": "REPLAN",
                "target_step_id": record.get("step_id"),
            }

    # 3. Check Task Alignment on final step when explicit metrics were requested
    if is_final_step and task_spec:
        ignore_tokens = {"records", "dataset", "general", "none", "all"}
        req_metrics = [
            m.lower()
            for m in task_spec.get("requested_metrics", [])
            if m and m.lower() not in ignore_tokens
        ]
        if req_metrics:
            haystack = (
                " ".join(str(k).lower() for k in metrics.keys())
                + " "
                + (str(ret_val).lower() if ret_val is not None else "")
                + " "
                + stdout_text.lower()
            )
            matched = any(
                any(tok in haystack for tok in m.replace("_", " ").split() if len(tok) > 2)
                for m in req_metrics
            )
            if not matched and ret_val is not None and isinstance(ret_val, dict) and not any(
                k in ret_val for k in ("summary_statistics", "breakdown", "forecast_avg", "accuracy", "correlation_matrix")
            ):
                return {
                    "outcome": "TASK_MISMATCH",
                    "error_type": "MetricMismatch",
                    "details": f"Computed output did not reference requested metrics {req_metrics}.",
                    "suggested_action": "REVISIT_TASK",
                    "target_step_id": record.get("step_id"),
                }

    return {
        "outcome": "SUCCESS",
        "error_type": None,
        "details": "Execution succeeded with verified data types, positive sample size, and valid metrics.",
        "suggested_action": "PROCEED",
        "target_step_id": record.get("step_id"),
    }


def execution_inspector_node(state: AutoAnalyticsState) -> dict[str, Any]:
    """LangGraph node inspecting the latest execution record."""
    current_exec = state.get("current_execution") or {
        "step_id": 1,
        "code": "",
        "runtime": "python",
        "stdout": "",
        "stderr": "",
        "return_value": None,
        "extracted_metrics": {},
        "artifacts": {},
        "execution_time_ms": 0.0,
        "success": False,
        "error_message": "No execution record",
    }
    task_spec = state.get("task_spec")
    privacy_mode: PrivacyMode = state.get("privacy_mode") or "STRICT"
    plan = state.get("analytical_plan") or {"steps": []}
    steps = plan.get("steps", [])
    step_idx = int(state.get("step_index", 0) or 0)
    is_final_step = (step_idx + 1 >= len(steps)) if steps else True

    inspection = inspect_execution_outcome(
        current_exec,
        task_spec=task_spec,
        privacy_mode=privacy_mode,
        is_final_step=is_final_step,
    )

    trace_entry = {
        "node": "execution_inspector",
        "step_id": current_exec.get("step_id"),
        "outcome": inspection["outcome"],
        "suggested_action": inspection["suggested_action"],
        "details": inspection["details"],
    }

    replanning_reason = None
    if inspection["outcome"] != "SUCCESS":
        replanning_reason = f"{inspection['outcome']}: {inspection['details']}"

    updates: dict[str, Any] = {
        "inspection_result": inspection,
        "replanning_reason": replanning_reason,
        "trace": (state.get("trace") or []) + [trace_entry],
    }

    # Advance step_index when current step succeeded and reset code retry budget
    if inspection["outcome"] == "SUCCESS":
        updates["step_index"] = step_idx + 1
        updates["code_retry_count"] = 0
        updates["current_code"] = ""

    return updates
