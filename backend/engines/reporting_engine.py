"""Evidence-verified final findings and Markdown research report compiler."""

from __future__ import annotations

from typing import Any

from backend.agents.evidence_validator import verify_narrative_numbers
from backend.storage.database import PlatformStore


def compile_workspace_report(
    store: PlatformStore,
    workspace_id: str,
    include_experiments: bool = True,
    include_explainability: bool = True,
) -> dict[str, Any]:
    """Compile a strictly grounded report from persisted stage & experiment executions."""
    ws = store.get_workspace(workspace_id)
    if not ws:
        raise ValueError("Workspace not found.")
    versions = store.list_dataset_versions(workspace_id)
    stages = store.list_stage_executions(workspace_id)
    experiments = store.list_experiments(workspace_id) if include_experiments else []

    stage_map = {s["stage_id"]: s for s in stages}
    active_ver = store.get_active_dataset_version(workspace_id)

    sections: list[dict[str, Any]] = []
    md_lines: list[str] = [
        f"# AutoAnalytics Research Report — {ws['name']}",
        "",
        f"- **Workspace ID**: `{ws['id']}`",
        f"- **Task Type**: `{ws.get('task_type', 'unassigned')}`",
        f"- **Target Column**: `{ws.get('target_column') or 'N/A'}`",
        f"- **Privacy Policy**: `{ws.get('privacy_mode', 'STRICT')}`",
        f"- **Objective**: {ws.get('objective') or 'Not specified'}",
        "",
    ]

    # Dataset Lineage
    md_lines.append("## 1. Dataset Lineage")
    for v in versions:
        marker = " (active)" if active_ver and v["id"] == active_ver["id"] else ""
        md_lines.append(
            f"- `{v['version_tag']}`{marker}: {v['row_count']} rows x {v['col_count']} cols"
        )
    sections.append({"title": "Dataset Lineage", "versions": versions})

    # Executed Stages Summary
    md_lines.extend(["", "## 2. Executed Pipeline Stages"])
    for st in stages:
        stale_note = " [STALE]" if st.get("stale") else ""
        md_lines.append(
            f"- **{st['stage_id']}** ({st['status']}{stale_note}, {st['duration_ms']} ms): {st.get('interpretation', '')}"
        )
    sections.append({"title": "Executed Stages", "count": len(stages)})

    # Experiments Leaderboard
    if experiments:
        md_lines.extend(["", "## 3. Controlled Experiment Results"])
        for exp in experiments:
            if exp["status"] != "completed":
                continue
            md_lines.append(
                f"- `{exp['algorithm']}` (seed={exp['random_seed']}, version={exp['dataset_version_id']}): "
                f"validation={exp['val_metrics']}, cv={exp['cv_metrics']}"
            )
        sections.append({"title": "Experiments", "experiments": experiments})

    # Explainability Highlights
    if include_explainability and "explainability" in stage_map:
        xai = stage_map["explainability"].get("outputs", {}).get("actual_results", {})
        if xai:
            top_feats = [f"{g['feature']} ({g.get('mean_abs_shap', g.get('importance', 0))})" for g in xai.get("global_importance", [])[:5]]
            md_lines.extend(["", "## 4. Explainability & Error Analysis"])
            md_lines.append(f"- Method: {xai.get('method', 'SHAP')}")
            if top_feats:
                md_lines.append(f"- Top Attributions: {', '.join(top_feats)}")
            md_lines.append(f"- Causal Boundary: {xai.get('disclaimer', '')}")

    markdown_report = "\n".join(md_lines)

    # Verify numerical grounding across executed records
    verified_payload = {
        "versions": [{"rows": v["row_count"], "cols": v["col_count"]} for v in versions],
        "experiments": [
            {"val": e.get("val_metrics"), "train": e.get("train_metrics"), "cv": e.get("cv_metrics"), "seed": e.get("random_seed")}
            for e in experiments
        ],
        "stages": [s.get("outputs") for s in stages],
    }
    raw_grounding = verify_narrative_numbers(
        markdown_report,
        evidence=[{"metric_name": "workspace_evidence", "metric_value": verified_payload}],
        execution_history=[],
    )
    checked = int(raw_grounding.get("checked", 0))
    unverified_cnt = len(raw_grounding.get("unverified_numbers", []))
    grounding = {
        **raw_grounding,
        "grounded_claims": max(checked - unverified_cnt, 0),
        "grounding_rate": round(max(checked - unverified_cnt, 0) / max(checked, 1), 4) if checked > 0 else 1.0,
    }

    return {
        "workspace_id": workspace_id,
        "markdown": markdown_report,
        "sections": sections,
        "evidence_grounding": grounding,
        "limitations": [
            "Results depend on active dataset version, preprocessing choices, and random seed.",
            "SHAP and statistical correlations are associational, not causal proof.",
        ],
    }


def run_final_report_stage(
    workspace_id: str, config: dict[str, Any], store: PlatformStore
) -> dict[str, Any]:
    rep = compile_workspace_report(
        store,
        workspace_id,
        include_experiments=bool((config or {}).get("include_experiments", True)),
        include_explainability=bool((config or {}).get("include_explainability", True)),
    )
    gr = rep["evidence_grounding"]
    return {
        "status": "completed",
        "summary": f"Report compiled (grounding rate: {gr.get('grounding_rate', 1.0)})",
        "outputs": {"actual_results": rep},
        "interpretation": (
            f"Compiled structured research report covering {len(rep['sections'])} report section(s). "
            f"Evidence grounding rate: {gr.get('grounding_rate', 1.0)} ({gr.get('grounded_claims', 0)} checked numbers)."
        ),
    }
