"""Persistent, context-aware AI Analyst grounded in workspace state and real executions."""

from __future__ import annotations

import re
from typing import Any

from backend.agents.code_generator import generate_python_code, repair_python_code
from backend.engines.dataset_manager import load_active_dataframe
from backend.llm import invoke_llm
from backend.state import PrivacyMode
from backend.storage.database import PlatformStore
from backend.tools.privacy import PRIVACY_POLICY_DEFINITIONS, mask_pii_in_text, sanitize_data_profile
from backend.tools.sandbox import execute_sandboxed_code
from backend.workflow.orchestrator import WorkflowOrchestrator


def _build_workspace_context_bundle(
    store: PlatformStore,
    workspace_id: str,
    active_stage: str = "",
) -> dict[str, Any]:
    ws = store.get_workspace(workspace_id)
    if not ws:
        raise ValueError(f"Workspace '{workspace_id}' not found.")

    privacy_mode: PrivacyMode = ws.get("privacy_mode", "STRICT")
    ver = store.get_active_dataset_version(workspace_id)
    sanitized_profile = (
        sanitize_data_profile(ver["profile"], mode=privacy_mode)
        if ver and ver.get("profile")
        else {}
    )
    stages = store.list_stage_executions(workspace_id)
    experiments = store.list_experiments(workspace_id)

    stage_summaries = []
    for st in stages:
        stage_summaries.append(
            {
                "stage_id": st["stage_id"],
                "status": st["status"],
                "stale": st["stale"],
                "interpretation": st.get("interpretation", ""),
            }
        )

    exp_summaries = []
    for e in experiments[:8]:
        exp_summaries.append(
            {
                "id": e["id"],
                "algorithm": e["algorithm"],
                "status": e["status"],
                "val_metrics": e.get("val_metrics", {}),
                "train_metrics": e.get("train_metrics", {}),
                "cv_metrics": e.get("cv_metrics", {}),
            }
        )

    xai_stage = next((s for s in stages if s["stage_id"] == "explainability"), None)
    xai_top = []
    if xai_stage:
        xai_top = (
            xai_stage.get("outputs", {})
            .get("actual_results", {})
            .get("global_importance", [])[:5]
        )

    return {
        "workspace": {
            "id": ws["id"],
            "name": ws["name"],
            "privacy_mode": privacy_mode,
            "task_type": ws.get("task_type", "unassigned"),
            "target_column": ws.get("target_column"),
            "objective": ws.get("objective", ""),
            "active_version_tag": ver.get("version_tag") if ver else None,
        },
        "active_stage": active_stage,
        "sanitized_profile": sanitized_profile,
        "stage_summaries": stage_summaries,
        "experiments": exp_summaries,
        "top_shap_drivers": xai_top,
    }


def _detect_proposed_action(
    message: str,
    ws: dict[str, Any],
    active_stage: str,
) -> dict[str, Any] | None:
    """Detect whether the user is asking for an executable workflow action."""
    msg = message.lower()

    if any(k in msg for k in ("compare preprocessing", "compare cleaning", "compare imputation")):
        return {
            "action_type": "compare_stage",
            "stage_id": "preprocessing",
            "label": "Compare Preprocessing Strategies Side-by-Side",
            "params": {"configs": []},
        }
    if any(k in msg for k in ("run eda", "spearman", "correlation", "histogram")):
        method = "spearman" if "spearman" in msg else "pearson"
        return {
            "action_type": "run_stage",
            "stage_id": "eda",
            "label": f"Run Exploratory Data Analysis ({method})",
            "params": {"config": {"corr_method": method}},
        }
    if any(k in msg for k in ("train", "compare model", "xgboost", "random forest", "run experiment")):
        algos: list[str] = []
        task_type = ws.get("task_type", "descriptive")
        if task_type == "classification":
            if "random forest" in msg:
                algos.append("RandomForestClassifier")
            if "xgboost" in msg or "xgb" in msg:
                algos.append("XGBClassifier")
            if "logistic" in msg:
                algos.append("LogisticRegression")
            if not algos:
                algos = ["LogisticRegression", "RandomForestClassifier", "XGBClassifier"]
        elif task_type == "regression":
            if "random forest" in msg:
                algos.append("RandomForestRegressor")
            if "xgboost" in msg or "xgb" in msg:
                algos.append("XGBRegressor")
            if "ridge" in msg or "linear" in msg:
                algos.append("Ridge")
            if not algos:
                algos = ["Ridge", "RandomForestRegressor", "XGBRegressor"]
        if algos:
            return {
                "action_type": "run_stage",
                "stage_id": "model_training",
                "label": f"Train Candidate Models ({', '.join(algos)})",
                "params": {"config": {"algorithms": algos}},
            }
    if any(k in msg for k in ("shap", "explainability", "feature importance", "error analysis")):
        return {
            "action_type": "run_stage",
            "stage_id": "explainability",
            "label": "Compute SHAP Global & Local Explainability",
            "params": {"config": {}},
        }
    if any(k in msg for k in ("final report", "research report", "compile report")):
        return {
            "action_type": "run_stage",
            "stage_id": "final_report",
            "label": "Compile Evidence-Verified Final Report",
            "params": {"config": {}},
        }
    return None


def _needs_sandbox_computation(message: str) -> bool:
    msg = message.lower()
    triggers = (
        "how many",
        "what is the average",
        "mean of",
        "median of",
        "total ",
        "sum of",
        "count ",
        "top ",
        "highest",
        "lowest",
        "calculate",
        "compute",
        "filter",
        "group by",
        "correlation between",
        "percentage",
    )
    return any(t in msg for t in triggers)


def execute_assistant_action(
    orchestrator: WorkflowOrchestrator,
    workspace_id: str,
    proposed_action: dict[str, Any],
) -> dict[str, Any]:
    """Execute an approved backend stage/compare action triggered via assistant."""
    atype = proposed_action.get("action_type")
    stage_id = proposed_action.get("stage_id", "")
    params = proposed_action.get("params") or {}
    if atype == "run_stage":
        return orchestrator.run_stage(workspace_id, stage_id, params.get("config", {}))
    if atype == "compare_stage":
        return orchestrator.compare_stage(workspace_id, stage_id, params.get("configs", []))
    return {"ok": False, "error": f"Unsupported action_type: {atype}"}


def answer_workspace_question(
    store: PlatformStore,
    orchestrator: WorkflowOrchestrator,
    workspace_id: str,
    message: str,
    active_stage: str = "",
    execute_action: bool = False,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Handle Context-Aware AI Analyst interaction cleanly."""
    clean_msg = mask_pii_in_text(message.strip())
    store.add_chat_message(
        workspace_id=workspace_id,
        role="user",
        content=clean_msg,
        stage_context=active_stage,
    )

    ctx = _build_workspace_context_bundle(store, workspace_id, active_stage=active_stage)
    ws = store.get_workspace(workspace_id) or {}
    privacy_mode: PrivacyMode = ws.get("privacy_mode", "STRICT")
    proposed_action = _detect_proposed_action(clean_msg, ws, active_stage)
    action_result: dict[str, Any] | None = None
    sandbox_output: dict[str, Any] | None = None

    if execute_action and proposed_action is not None:
        action_result = execute_assistant_action(orchestrator, workspace_id, proposed_action)
        ctx = _build_workspace_context_bundle(store, workspace_id, active_stage=active_stage)

    # Run Python sandbox computation for ad-hoc quantitative questions if dataset loaded
    if ws.get("active_version_id") and _needs_sandbox_computation(clean_msg) and use_llm:
        try:
            df, _ = load_active_dataframe(store, workspace_id)
            step = {
                "id": 99,
                "objective": clean_msg,
                "operation": "aggregate",
                "required_data": [],
                "expected_output": "Structured dict result",
            }
            task_spec = {"user_goal": clean_msg, "analytical_question": clean_msg}
            code = generate_python_code(
                step=step,
                task_spec=task_spec,
                data_context=ctx["sanitized_profile"],
                privacy_mode=privacy_mode,
            )
            exec_rec = execute_sandboxed_code(code, df, step_id=99, use_subprocess=True)
            if not exec_rec.get("success") and exec_rec.get("error_message"):
                repaired = repair_python_code(
                    failed_code=code,
                    error_message=exec_rec["error_message"],
                    step=step,
                    data_context=ctx["sanitized_profile"],
                    privacy_mode=privacy_mode,
                )
                exec_rec = execute_sandboxed_code(repaired, df, step_id=99, use_subprocess=True)
                code = repaired
            if exec_rec.get("success"):
                sandbox_output = {
                    "code": code,
                    "result": exec_rec.get("result"),
                    "stdout": exec_rec.get("stdout", ""),
                }
        except Exception:
            sandbox_output = None

    # Build grounded assistant narrative
    reply_text = ""
    if use_llm:
        policy = PRIVACY_POLICY_DEFINITIONS.get(privacy_mode, PRIVACY_POLICY_DEFINITIONS["STRICT"])
        history = store.list_chat_messages(workspace_id, limit=12)
        history_txt = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
        prompt = (
            "You are the AutoAnalytics Context-Aware AI Analyst inside a scientific experimentation platform.\n"
            f"Privacy Policy: {policy['policy_description']}\n"
            f"Workspace Context (JSON): {ctx}\n"
            f"Sandbox Execution Result (if any): {sandbox_output}\n"
            f"Executed Action Result (if any): {action_result}\n"
            f"Proposed Action Card (if any): {proposed_action}\n"
            f"Recent Conversation:\n{history_txt}\n\n"
            "Strict Epistemic Rules:\n"
            "1. Only report numbers explicitly present in Workspace Context, Sandbox Execution Result, or Executed Action Result.\n"
            "2. Explicitly label statements using tags where applicable:\n"
            "   - `[Computed Result]` for observed workspace/sandbox outputs\n"
            "   - `[AI Recommendation]` for suggested methods/configurations\n"
            "   - `[Hypothesis]` for plausible analytical hypotheses to verify\n"
            "   - `[Unverified Suggestion]` if mentioning any uncomputed external idea\n"
            "3. Never confuse correlation or SHAP attribution with causation.\n"
            "4. Be concise, technical, and transparent.\n\n"
            f"User Question: {clean_msg}"
        )
        try:
            reply_text = invoke_llm(prompt, temperature=0.0, max_tokens=700).strip()
        except Exception:
            reply_text = ""

    if not reply_text:
        parts: list[str] = []
        ws_info = ctx["workspace"]
        parts.append(
            f"[Computed Result] Active workspace `{ws_info['name']}` | version `{ws_info['active_version_tag']}` "
            f"| task `{ws_info['task_type']}` | privacy `{ws_info['privacy_mode']}`"
            + (f" | stage `{active_stage}`." if active_stage else ".")
        )
        if ctx["experiments"]:
            top_e = ctx["experiments"][0]
            parts.append(
                f"[Computed Result] Latest experiment: `{top_e['algorithm']}` -> validation={top_e['val_metrics']}."
            )
        if ctx["top_shap_drivers"]:
            parts.append(
                f"[Computed Result] Top SHAP driver: `{ctx['top_shap_drivers'][0]['feature']}`."
            )
        if sandbox_output:
            parts.append(f"[Computed Result] Sandbox output: {sandbox_output['result']}")
        if action_result:
            parts.append(
                f"[Computed Result] Action executed (`{proposed_action['stage_id'] if proposed_action else ''}`): ok={action_result.get('ok')}."
            )
        elif proposed_action:
            parts.append(
                f"[AI Recommendation] You can approve running `{proposed_action['label']}` using the action button below."
            )
        reply_text = "\n\n".join(parts)

    reply_text = mask_pii_in_text(reply_text)
    msg_meta = {
        "proposed_action": proposed_action,
        "action_executed": bool(action_result is not None),
        "sandbox_output": sandbox_output,
        "privacy_mode": privacy_mode,
    }
    saved = store.add_chat_message(
        workspace_id=workspace_id,
        role="assistant",
        content=reply_text,
        stage_context=active_stage,
        metadata=msg_meta,
    )
    return {
        "message": saved,
        "reply": reply_text,
        "proposed_action": proposed_action,
        "action_result": action_result,
        "sandbox_output": sandbox_output,
        "context_summary": {
            "active_stage": active_stage,
            "task_type": ws.get("task_type", "unassigned"),
            "active_version_tag": ctx["workspace"]["active_version_tag"],
            "privacy_mode": privacy_mode,
        },
    }
