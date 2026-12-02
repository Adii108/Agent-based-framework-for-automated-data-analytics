"""Dataset domain understanding and privacy-gated problem formulation engine."""

from __future__ import annotations

from typing import Any

import pandas as pd

from backend.engines.dataset_manager import compute_quality_diagnostics, load_active_dataframe
from backend.llm import invoke_llm, parse_json_response
from backend.state import HITLCheckpoint, PlatformTaskType, PrivacyMode
from backend.storage.database import PlatformStore
from backend.tools.privacy import PRIVACY_POLICY_DEFINITIONS, sanitize_data_profile
from backend.workflow.stages import adapt_workflow_for_task


def extract_candidate_signals(
    df: pd.DataFrame, profile: dict[str, Any]
) -> dict[str, Any]:
    """Deterministically extract analytical task feasibility and target candidates."""
    row_count = len(df)
    num_cols = list(profile.get("numeric_columns", []))
    cat_cols = list(profile.get("categorical_columns", []))
    dt_cols = list(profile.get("datetime_columns", []))
    id_cols = list(profile.get("id_columns", []))

    classification_targets: list[dict[str, Any]] = []
    regression_targets: list[dict[str, Any]] = []

    for col in df.columns:
        col_str = str(col)
        if col_str in id_cols:
            continue
        s = df[col].dropna()
        if len(s) == 0:
            continue
        nunique = int(s.nunique())
        if nunique <= 1:
            continue

        # Binary or multi-class low-cardinality candidate
        if col_str in cat_cols or (pd.api.types.is_numeric_dtype(s) and 2 <= nunique <= 10):
            if 2 <= nunique <= 15:
                vc = s.value_counts(normalize=True)
                min_share = round(float(vc.min()), 4)
                classification_targets.append(
                    {
                        "column": col_str,
                        "n_classes": nunique,
                        "minority_class_share": min_share,
                        "imbalanced": min_share < 0.2,
                    }
                )
        # Continuous numeric candidate (id_cols already excluded above)
        if col_str in num_cols and (nunique > 10 or (pd.api.types.is_float_dtype(s) and nunique > 5)):
            regression_targets.append(
                {
                    "column": col_str,
                    "nunique": nunique,
                    "mean": round(float(s.mean()), 4),
                    "std": round(float(s.std()), 4) if len(s) > 1 else 0.0,
                }
            )

    candidate_tasks: list[dict[str, Any]] = [
        {
            "task_type": "descriptive",
            "feasible": True,
            "reason": "Descriptive statistics, cohort breakdown, and correlation analysis are valid on any tabular dataset.",
        }
    ]
    if classification_targets:
        candidate_tasks.append(
            {
                "task_type": "classification",
                "feasible": True,
                "candidate_targets": [c["column"] for c in classification_targets],
                "reason": f"{len(classification_targets)} discrete low-cardinality column(s) can serve as a supervised label.",
            }
        )
    if regression_targets:
        candidate_tasks.append(
            {
                "task_type": "regression",
                "feasible": True,
                "candidate_targets": [c["column"] for c in regression_targets],
                "reason": f"{len(regression_targets)} continuous numeric column(s) can serve as a regression target.",
            }
        )
    if len(num_cols) >= 2:
        candidate_tasks.append(
            {
                "task_type": "clustering",
                "feasible": True,
                "reason": f"{len(num_cols)} numeric features allow unsupervised segmentation.",
            }
        )
    if dt_cols and regression_targets and row_count >= 12:
        candidate_tasks.append(
            {
                "task_type": "forecasting",
                "feasible": True,
                "date_columns": dt_cols,
                "candidate_targets": [c["column"] for c in regression_targets],
                "reason": "Datetime column(s) plus continuous metrics allow temporal forecasting.",
            }
        )

    is_ambiguous = len(candidate_tasks) > 2 or (
        len(classification_targets) + len(regression_targets) > 1
    )
    return {
        "classification_targets": classification_targets,
        "regression_targets": regression_targets,
        "datetime_columns": dt_cols,
        "id_columns": id_cols,
        "numeric_count": len(num_cols),
        "categorical_count": len(cat_cols),
        "candidate_tasks": candidate_tasks,
        "is_ambiguous": is_ambiguous,
    }


def analyze_dataset_understanding(
    df: pd.DataFrame,
    profile: dict[str, Any],
    privacy_mode: PrivacyMode = "STRICT",
    use_llm: bool = True,
) -> dict[str, Any]:
    """Generate a privacy-respecting Dataset Understanding Report."""
    signals = extract_candidate_signals(df, profile)
    diagnostics = compute_quality_diagnostics(df, profile)
    sanitized_profile = sanitize_data_profile(profile, mode=privacy_mode)

    llm_summary: dict[str, Any] = {}
    if use_llm:
        policy = PRIVACY_POLICY_DEFINITIONS.get(privacy_mode, PRIVACY_POLICY_DEFINITIONS["STRICT"])
        prompt = (
            "You are a senior data scientist evaluating a newly uploaded dataset.\n"
            f"Privacy Policy: {policy['policy_description']}\n"
            f"Sanitized Schema & Metadata (JSON): {sanitized_profile}\n"
            f"Candidate Analytical Signals: {signals}\n"
            f"Quality Warnings: {diagnostics['warnings']}\n\n"
            "Rules:\n"
            "1. Do NOT invent rows, values, or metrics not present above.\n"
            "2. Do NOT assume a single target column or ML task if multiple valid interpretations exist.\n"
            "3. Return strictly valid JSON with keys:\n"
            '  "domain_assessment": string,\n'
            '  "entity_granularity": string,\n'
            '  "recommended_starting_tasks": list of short strings,\n'
            '  "ambiguities_to_confirm": list of strings,\n'
            '  "key_risks": list of strings.\n'
        )
        try:
            raw = invoke_llm(prompt, temperature=0.0, max_tokens=700)
            parsed = parse_json_response(raw)
            if isinstance(parsed, dict) and parsed.get("domain_assessment"):
                llm_summary = parsed
        except Exception:
            llm_summary = {}

    if not llm_summary:
        cols_preview = ", ".join(list(profile.get("columns", {}).keys())[:8])
        llm_summary = {
            "domain_assessment": (
                f"Tabular dataset `{profile.get('dataset_name', 'dataset')}` with "
                f"{profile.get('row_count', len(df))} rows and {profile.get('column_count', len(df.columns))} columns "
                f"({cols_preview})."
            ),
            "entity_granularity": (
                f"Likely keyed by {', '.join(signals['id_columns'])}"
                if signals["id_columns"]
                else "Row-level observations (no unique identifier column flagged)."
            ),
            "recommended_starting_tasks": [t["task_type"] for t in signals["candidate_tasks"]],
            "ambiguities_to_confirm": (
                [
                    "Multiple plausible analytical objectives and target columns exist; confirm task_type and target_column in Problem Formulation."
                ]
                if signals["is_ambiguous"]
                else []
            ),
            "key_risks": diagnostics["warnings"] or ["No structural risks detected from metadata."],
        }

    return {
        "privacy_mode": privacy_mode,
        "sanitized_profile": sanitized_profile,
        "signals": signals,
        "warnings": diagnostics["warnings"],
        "understanding_report": llm_summary,
    }


def run_dataset_identification_stage(
    workspace_id: str, config: dict[str, Any], store: PlatformStore
) -> dict[str, Any]:
    """Stage runner for dataset_identification."""
    ws = store.get_workspace(workspace_id)
    if not ws:
        raise ValueError("Workspace not found.")
    df, ver = load_active_dataframe(store, workspace_id)
    prof = ver.get("profile") or {}
    privacy_mode: PrivacyMode = (config or {}).get("privacy_mode") or ws.get("privacy_mode", "STRICT")
    use_llm = bool((config or {}).get("use_llm", True))
    report = analyze_dataset_understanding(df, prof, privacy_mode=privacy_mode, use_llm=use_llm)
    ur = report["understanding_report"]
    return {
        "status": "completed",
        "summary": f"{len(report['signals']['candidate_tasks'])} feasible task types ({privacy_mode})",
        "outputs": {"actual_results": report},
        "interpretation": (
            f"Domain Assessment ({privacy_mode} privacy): {ur.get('domain_assessment', '')} "
            f"Feasible tasks: {', '.join(t['task_type'] for t in report['signals']['candidate_tasks'])}."
        ),
    }


def inspect_problem_formulation_stage(
    workspace_id: str, store: PlatformStore
) -> dict[str, Any]:
    """Provide dynamic target column & task options grounded in the active dataset."""
    ws = store.get_workspace(workspace_id)
    if not ws or not ws.get("active_version_id"):
        return {}
    df, ver = load_active_dataframe(store, workspace_id)
    signals = extract_candidate_signals(df, ver.get("profile") or {})
    all_targets = [c["column"] for c in signals["classification_targets"]] + [
        c["column"] for c in signals["regression_targets"]
    ]
    all_targets = list(dict.fromkeys(all_targets))
    rec_task = "descriptive"
    rec_target = ""
    if signals["regression_targets"] and not signals["classification_targets"]:
        rec_task = "descriptive"
        rec_target = signals["regression_targets"][0]["column"]
    elif signals["classification_targets"]:
        rec_task = "descriptive"
        rec_target = signals["classification_targets"][0]["column"]

    return {
        "config_schema": {
            "task_type": {
                "type": "string",
                "enum": [t["task_type"] for t in signals["candidate_tasks"]],
                "default": ws.get("task_type") if ws.get("task_type") != "unassigned" else rec_task,
            },
            "target_column": {
                "type": "string",
                "enum": [""] + all_targets,
                "default": ws.get("target_column") or "",
            },
            "date_column": {
                "type": "string",
                "enum": [""] + signals["datetime_columns"],
                "default": signals["datetime_columns"][0] if signals["datetime_columns"] else "",
            },
            "objective": {
                "type": "string",
                "default": ws.get("objective") or "",
            },
            "confirm_checkpoint": {
                "type": "boolean",
                "default": False,
            },
        },
        "recommended": {
            "task_type": rec_task,
            "suggested_targets": all_targets,
            "reason": (
                "Multiple tasks are valid for this dataset. Confirm your objective and target variable explicitly rather than guessing."
                if signals["is_ambiguous"]
                else f"Detected candidate target(s): {', '.join(all_targets) or 'None (unsupervised/descriptive)'}."
            ),
        },
    }


def run_problem_formulation_stage(
    workspace_id: str, config: dict[str, Any], store: PlatformStore
) -> dict[str, Any]:
    """Stage runner for problem_formulation with explicit HITL validation."""
    ws = store.get_workspace(workspace_id)
    if not ws:
        raise ValueError("Workspace not found.")
    df, ver = load_active_dataframe(store, workspace_id)
    signals = extract_candidate_signals(df, ver.get("profile") or {})

    task_type: PlatformTaskType = (config or {}).get("task_type") or "descriptive"
    target_column: str | None = (config or {}).get("target_column") or None
    date_column: str | None = (config or {}).get("date_column") or None
    objective: str = (config or {}).get("objective") or f"Execute {task_type} analytics on {ver.get('original_filename', 'dataset')}"
    confirm = bool((config or {}).get("confirm_checkpoint", False))

    # Validate compatibility instead of silently fabricating invalid runs
    if task_type in ("classification", "regression", "forecasting"):
        if not target_column or target_column not in df.columns:
            raise ValueError(
                f"Task type '{task_type}' requires a valid target_column from dataset columns: {list(df.columns)}"
            )
    if task_type == "forecasting" and (not date_column or date_column not in df.columns):
        dt_candidates = signals["datetime_columns"]
        if dt_candidates:
            date_column = dt_candidates[0]
        else:
            raise ValueError("Forecasting requires a datetime column, but none was detected or provided.")
    if task_type == "clustering":
        if signals["numeric_count"] < 2:
            raise ValueError("Clustering requires at least 2 numeric columns.")
        target_column = None

    # Adapt workflow immediately to match task_type
    current_wf = ws.get("workflow") or []
    adapted_wf = adapt_workflow_for_task(current_wf, task_type)
    store.update_workspace(
        workspace_id,
        task_type=task_type,
        target_column=target_column,
        objective=objective,
        workflow=adapted_wf,
    )

    decision = {
        "task_type": task_type,
        "target_column": target_column,
        "date_column": date_column,
        "objective": objective,
    }
    checkpoint: HITLCheckpoint | None = None
    status = "completed"
    if not confirm:
        status = "needs_attention"
        checkpoint = {
            "checkpoint_id": f"hitl_pf_{workspace_id}",
            "stage_id": "problem_formulation",
            "title": "Confirm Analytical Objective & Target",
            "prompt": (
                f"Proposed task: `{task_type}`"
                + (f" on target `{target_column}`" if target_column else "")
                + ". Approve this formulation to unlock downstream stages or adjust parameters."
            ),
            "proposed_decision": decision,
            "options": [{"id": t["task_type"], "reason": t["reason"]} for t in signals["candidate_tasks"]],
            "status": "pending",
        }

    return {
        "status": status,
        "hitl_approved": confirm,
        "hitl_checkpoint": checkpoint,
        "summary": f"{task_type}" + (f" ({target_column})" if target_column else ""),
        "outputs": {
            "actual_results": {
                **decision,
                "adapted_stage_ids": [s["stage_id"] for s in adapted_wf],
                "candidate_signals": signals,
            }
        },
        "interpretation": (
            f"Workflow adapted for `{task_type}`"
            + (f" targeting `{target_column}`" if target_column else "")
            + f" ({len(adapted_wf)} active stages)."
        ),
    }
