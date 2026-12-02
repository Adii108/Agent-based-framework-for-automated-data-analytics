"""Evidence-Grounded Reporting Agent for AutoAnalytics.

Synthesizes structured FinalReport objects and markdown answers strictly grounded
in validated evidence and verified execution outputs.
"""

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from backend.agents.evidence_validator import verify_narrative_numbers
from backend.config import GROQ_API_KEY
from backend.llm import invoke_llm
from backend.state import (
    AnalyticalPlan,
    AutoAnalyticsState,
    EvidenceItem,
    EvidenceValidation,
    ExecutionRecord,
    FinalReport,
    TaskSpecification,
)


SYNTHESIS_SYSTEM_PROMPT = """You are an Evidence-Grounded Data Analytics Reporter.
Write a concise, direct, factual answer to the user's question based STRICTLY on the computed results below.

Rules:
1. ONLY quote numbers, categories, and findings present in the computed outputs below. Never invent or round arbitrarily beyond clear formatting.
2. Do NOT claim causation unless a causal test was explicitly performed; state associations carefully.
3. Keep the answer clear, well-structured, and directly responsive to the user's question."""


def _synthesize_llm_answer(
    task_spec: TaskSpecification,
    evidence: list[EvidenceItem],
    execution_history: list[ExecutionRecord] | None,
) -> str | None:
    """Use Groq LLM to synthesize a direct answer grounded in execution outputs."""
    if not GROQ_API_KEY or not (evidence or execution_history):
        return None

    exec_outputs = [
        {
            "step_id": r.get("step_id"),
            "stdout": r.get("stdout", "")[:800],
            "return_value": r.get("return_value"),
        }
        for r in (execution_history or [])
        if r.get("success")
    ]
    payload = {
        "question": task_spec.get("user_goal", ""),
        "evidence_claims": [
            {"metric": e.get("metric_name"), "value": e.get("metric_value"), "claim": e.get("claim")}
            for e in evidence[:12]
        ],
        "execution_outputs": exec_outputs[-3:],
    }
    try:
        answer = invoke_llm(
            [
                SystemMessage(content=SYNTHESIS_SYSTEM_PROMPT),
                HumanMessage(content=f"Synthesize direct answer from:\n{json.dumps(payload, default=str)[:4000]}"),
            ],
            temperature=0.1,
            max_tokens=700,
        )
        num_check = verify_narrative_numbers(answer, evidence, execution_history)
        if not num_check["grounded"] and num_check["unverified_numbers"]:
            answer += (
                "\n\n*(Verification note: numerical check flagged unverified tokens "
                + ", ".join(num_check["unverified_numbers"][:5])
                + "; refer to the verified evidence table below.)*"
            )
        return answer
    except Exception:
        return None


def generate_final_report(
    task_spec: TaskSpecification,
    plan: AnalyticalPlan,
    evidence: list[EvidenceItem],
    evidence_validation: EvidenceValidation,
    execution_history: list[ExecutionRecord] | None = None,
    use_llm: bool = False,
) -> FinalReport:
    """Generate a structured, evidence-grounded final analytical report."""
    goal = task_spec.get("user_goal", "Analytical Query")
    task_type = task_spec.get("task_type", "descriptive")
    val_status = evidence_validation.get("status", "VALID")

    key_findings = [item.get("claim", "") for item in evidence if item.get("claim")]
    if not key_findings:
        key_findings = ["Analysis completed; no empirical anomalies or strong signals detected."]

    evidence_table = []
    for item in evidence:
        evidence_table.append({
            "metric": item.get("metric_name", ""),
            "value": item.get("metric_value", ""),
            "confidence": f"{item.get('confidence_score', 0.9):.0%}",
            "step_id": item.get("step_id", 1),
            "code_ref": item.get("code_reference", "")[:60],
        })

    direct_ans = None
    if use_llm:
        direct_ans = _synthesize_llm_answer(task_spec, evidence, execution_history)

    if not direct_ans:
        if task_type == "forecasting":
            fc_items = [e for e in evidence if "forecast" in e.get("metric_name", "")]
            direct_ans = fc_items[0]["claim"] if fc_items else f"Completed time-series forecasting for '{goal}'."
        elif task_type in ("predictive", "classification"):
            churn_items = [e for e in evidence if "churn" in e.get("metric_name", "")]
            direct_ans = churn_items[0]["claim"] if churn_items else f"Completed predictive classification for '{goal}'."
        else:
            direct_ans = (
                evidence[0]["claim"]
                if evidence and len(evidence) == 1
                else f"Completed analytical investigation for '{goal}'. Primary findings are detailed below."
            )

    methodology = plan.get("strategy", "Multi-step analytical synthesis using sandboxed Pandas and statistical modeling.")

    limitations = [
        "Analysis is bounded by the historical timeframe and data quality of the uploaded dataset.",
        "Observational relationships indicate statistical associations rather than proven causal mechanisms.",
    ]
    if val_status == "INSUFFICIENT":
        limitations.append("Warning: Some requested analytical dimensions lacked complete empirical data.")

    recommendations = []
    if task_type in ("predictive", "classification"):
        recommendations.append("Deploy targeted re-engagement campaigns for customers in the top predicted churn decile.")
        recommendations.append("Incentivize recent purchasing behavior to address recency as a primary churn driver.")
    elif task_type == "forecasting":
        recommendations.append("Align inventory and procurement schedules to support projected demand trajectory.")
        recommendations.append("Monitor high-variance categories to prevent stockouts during peak forecast intervals.")
    else:
        recommendations.append("Review the top computed segments and metrics in the evidence table to prioritize actions.")

    traceability = {
        "steps_planned": len(plan.get("steps", [])),
        "evidence_items_count": len(evidence),
        "validation_status": val_status,
        "is_grounded": evidence_validation.get("is_grounded", True),
    }

    return {
        "direct_answer": direct_ans,
        "key_findings": key_findings,
        "evidence_table": evidence_table,
        "methodology_summary": methodology,
        "limitations": limitations,
        "recommendations": recommendations,
        "evidence_status": val_status,
        "traceability_summary": traceability,
    }


def format_report_to_markdown(report: FinalReport) -> str:
    """Format FinalReport into rich, GitHub-flavored markdown."""
    md_lines = [f"### Direct Answer\n{report['direct_answer']}\n"]

    md_lines.append("### Key Findings (Evidence-Grounded)")
    for f in report["key_findings"]:
        md_lines.append(f"- **Finding**: {f}")
    md_lines.append("")

    if report["evidence_table"]:
        md_lines.append("### Traceable Evidence Table")
        md_lines.append("| Metric | Computed Value | Confidence | Step | Source Code Ref |")
        md_lines.append("|---|---|---|---|---|")
        for row in report["evidence_table"][:15]:
            md_lines.append(
                f"| `{row['metric']}` | {row['value']} | {row['confidence']} | Step {row['step_id']} | `{row['code_ref']}` |"
            )
        md_lines.append("")

    md_lines.append(f"### Methodology\n{report['methodology_summary']}\n")

    if report["recommendations"]:
        md_lines.append("### Strategic Recommendations")
        for rec in report["recommendations"]:
            md_lines.append(f"1. {rec}")
        md_lines.append("")

    if report["limitations"]:
        md_lines.append("### Assumptions & Limitations")
        for lim in report["limitations"]:
            md_lines.append(f"- *Note*: {lim}")
        md_lines.append("")

    md_lines.append(
        f"> **Validation Status**: `{report['evidence_status']}` | **Empirically Grounded**: `{report['traceability_summary']['is_grounded']}`"
    )

    return "\n".join(md_lines)


def reporting_node(state: AutoAnalyticsState) -> dict[str, Any]:
    """LangGraph node synthesizing the final report and response string."""
    task_spec = state.get("task_spec") or {
        "user_goal": state.get("user_task", "Analysis"),
        "task_type": "descriptive",
        "entities": [],
        "requested_metrics": [],
        "constraints": [],
        "expected_output": "",
        "is_ambiguous": False,
        "clarification_needed": "",
        "required_analysis_categories": ["eda"],
    }
    plan = state.get("analytical_plan") or {"goal": "", "strategy": "", "steps": []}
    evidence = state.get("evidence") or []
    evidence_val = state.get("evidence_validation") or {
        "is_grounded": True,
        "status": "VALID",
        "supported_claims": [],
        "unsupported_claims": [],
        "issues": [],
        "missing_evidence": [],
        "suggested_replanning_goals": [],
    }
    history = state.get("execution_history") or []

    report = generate_final_report(
        task_spec,
        plan,
        evidence,
        evidence_val,
        execution_history=history,
        use_llm=True,
    )
    markdown_response = format_report_to_markdown(report)

    trace_entry = {
        "node": "reporting",
        "evidence_status": report["evidence_status"],
        "is_grounded": report["traceability_summary"]["is_grounded"],
    }

    return {
        "final_report": report,
        "chat_response": markdown_response,
        "evidence": evidence,
        "evidence_validation": evidence_val,
        "trace": (state.get("trace") or []) + [trace_entry],
    }
