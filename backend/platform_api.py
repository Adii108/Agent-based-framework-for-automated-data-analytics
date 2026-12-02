"""Modular FastAPI API router for workspaces, adaptive workflow stages, experiments, SHAP, and AI assistant."""

from __future__ import annotations

import os
from typing import Any

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from backend.benchmark.daeval_loader import load_daeval_items, sync_daeval_dataset
from backend.benchmark.runner import export_benchmark_run_csv, run_daeval_benchmark
from backend.config import GROQ_MODEL
from backend.engines.assistant_engine import answer_workspace_question, execute_assistant_action
from backend.engines.dataset_manager import (
    ingest_uploaded_dataset,
    run_data_profiling_stage,
    run_dataset_upload_stage,
)
from backend.engines.eda_engine import compare_eda_stage, inspect_eda_stage, run_eda_stage
from backend.engines.evaluation_engine import evaluate_workspace_experiments, run_evaluation_stage
from backend.engines.explainability_engine import explain_experiment, run_explainability_stage
from backend.engines.feature_engine import compare_feature_stage, run_feature_engineering_stage
from backend.engines.preprocessing_engine import compare_preprocessing_stage, run_preprocessing_stage
from backend.engines.recommender_engine import inspect_algorithm_selection_stage, run_algorithm_selection_stage
from backend.engines.reporting_engine import compile_workspace_report, run_final_report_stage
from backend.engines.training_engine import run_model_training_stage, train_and_log_experiment
from backend.engines.understanding_engine import (
    inspect_problem_formulation_stage,
    run_dataset_identification_stage,
    run_problem_formulation_stage,
)
from backend.state import PrivacyMode
from backend.storage.database import PlatformStore, get_store
from backend.tools.privacy import PRIVACY_POLICY_DEFINITIONS
from backend.workflow.orchestrator import WorkflowOrchestrator


# ── Request Models ────────────────────────────────────────────────

class WorkspaceCreateRequest(BaseModel):
    name: str = "Untitled Experiment"
    privacy_mode: PrivacyMode = "STRICT"


class WorkspacePrivacyRequest(BaseModel):
    mode: PrivacyMode


class StageRunRequest(BaseModel):
    config: dict[str, Any] = {}


class StageCompareRequest(BaseModel):
    configs: list[dict[str, Any]] = []


class HITLApproveRequest(BaseModel):
    stage_id: str
    approved: bool = True
    decision: dict[str, Any] | None = None
    user_notes: str = ""


class ExperimentRunRequest(BaseModel):
    algorithms: list[str]
    hyperparameters_by_algo: dict[str, dict[str, Any]] = {}
    random_seed: int = 42
    test_size: float = 0.2
    cv_folds: int = 5
    date_column: str | None = None
    run_async: bool = False


class LocalExplainRequest(BaseModel):
    experiment_id: str | None = None
    sample_index: int = 0
    max_background: int = 100


class AssistantChatRequest(BaseModel):
    message: str
    active_stage: str = ""
    execute_action: bool = False
    use_llm: bool = True


class AssistantExecuteActionRequest(BaseModel):
    proposed_action: dict[str, Any]


# ── Orchestrator Assembly ─────────────────────────────────────────

def build_orchestrator(store: PlatformStore) -> WorkflowOrchestrator:
    orch = WorkflowOrchestrator(store)
    orch.register_stage_handler("dataset_upload", run_dataset_upload_stage)
    orch.register_stage_handler("dataset_identification", run_dataset_identification_stage)
    orch.register_stage_handler("data_profiling", run_data_profiling_stage)
    orch.register_stage_handler(
        "problem_formulation",
        run_problem_formulation_stage,
        inspector=inspect_problem_formulation_stage,
    )
    orch.register_stage_handler(
        "preprocessing",
        run_preprocessing_stage,
        comparator=compare_preprocessing_stage,
    )
    orch.register_stage_handler(
        "eda",
        run_eda_stage,
        comparator=compare_eda_stage,
        inspector=inspect_eda_stage,
    )
    orch.register_stage_handler(
        "feature_engineering",
        run_feature_engineering_stage,
        comparator=compare_feature_stage,
    )
    orch.register_stage_handler(
        "algorithm_selection",
        run_algorithm_selection_stage,
        inspector=inspect_algorithm_selection_stage,
    )
    orch.register_stage_handler("model_training", run_model_training_stage)
    orch.register_stage_handler("evaluation", run_evaluation_stage)
    orch.register_stage_handler("explainability", run_explainability_stage)
    orch.register_stage_handler("final_report", run_final_report_stage)
    return orch


_orchestrator_cache: dict[str, WorkflowOrchestrator] = {}


def _deps(db_path: str | None = None) -> tuple[PlatformStore, WorkflowOrchestrator]:
    store = get_store(db_path)
    key = store.db_path
    if key not in _orchestrator_cache:
        _orchestrator_cache[key] = build_orchestrator(store)
    return store, _orchestrator_cache[key]


platform_router = APIRouter(prefix="/api", tags=["platform"])


# ── Workspace & Privacy Endpoints ─────────────────────────────────

@platform_router.post("/workspaces")
def create_workspace(req: WorkspaceCreateRequest):
    store, orch = _deps()
    ws = store.create_workspace(name=req.name, privacy_mode=req.privacy_mode)
    orch.ensure_workflow(ws["id"])
    return store.get_workspace(ws["id"])


@platform_router.get("/workspaces")
def list_workspaces():
    store, _ = _deps()
    return {"workspaces": store.list_workspaces()}


@platform_router.get("/workspaces/{wid}")
def get_workspace_detail(wid: str):
    store, orch = _deps()
    ws = store.get_workspace(wid)
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found.")
    orch.ensure_workflow(wid)
    return {
        "workspace": store.get_workspace(wid),
        "versions": store.list_dataset_versions(wid),
        "experiments": store.list_experiments(wid),
    }


@platform_router.delete("/workspaces/{wid}")
def delete_workspace(wid: str):
    store, _ = _deps()
    if not store.delete_workspace(wid):
        raise HTTPException(status_code=404, detail="Workspace not found.")
    return {"deleted": True, "workspace_id": wid}


@platform_router.post("/workspaces/{wid}/privacy")
def set_workspace_privacy(wid: str, req: WorkspacePrivacyRequest):
    store, _ = _deps()
    ws = store.update_workspace(wid, privacy_mode=req.mode)
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found.")
    return {
        "workspace": ws,
        "policy": PRIVACY_POLICY_DEFINITIONS[req.mode],
    }


# ── Dataset Upload & Version Endpoints ────────────────────────────

@platform_router.post("/workspaces/{wid}/datasets/upload")
async def upload_workspace_dataset(
    wid: str,
    file: UploadFile | None = File(default=None),
    sample_dataset: str | None = Form(default=None),
    sample_query: str | None = Query(default=None, alias="sample"),
):
    store, orch = _deps()
    ws = store.get_workspace(wid)
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found.")

    chosen_sample = (sample_dataset or sample_query or "").strip()
    if file is not None and file.filename:
        raw_bytes = await file.read()
        ing = ingest_uploaded_dataset(
            store, wid, filename=file.filename, file_bytes=raw_bytes
        )
    elif chosen_sample:
        sample_path = os.path.join("data", os.path.basename(chosen_sample))
        if not os.path.exists(sample_path):
            raise HTTPException(status_code=404, detail=f"Sample dataset '{chosen_sample}' not found.")
        ing = ingest_uploaded_dataset(
            store, wid, filename=os.path.basename(chosen_sample), source_path=sample_path
        )
    else:
        raise HTTPException(status_code=400, detail="Provide an uploaded file or sample dataset.")

    # Auto-record dataset_upload stage as completed cleanly
    orch.run_stage(wid, "dataset_upload", {})
    return {
        "ok": True,
        "version": ing["version"],
        "diagnostics": ing["diagnostics"],
        "workspace": store.get_workspace(wid),
    }


@platform_router.get("/workspaces/{wid}/datasets/versions")
def list_dataset_versions(wid: str):
    store, _ = _deps()
    ws = store.get_workspace(wid)
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found.")
    return {
        "active_version_id": ws.get("active_version_id"),
        "versions": store.list_dataset_versions(wid),
    }


@platform_router.post("/workspaces/{wid}/datasets/versions/{vid}/activate")
def activate_version(wid: str, vid: str):
    store, orch = _deps()
    ver = store.activate_dataset_version(wid, vid)
    if not ver:
        raise HTTPException(status_code=404, detail="Dataset version not found.")
    wf = orch.ensure_workflow(wid)
    # Mark downstream analytical stages stale because active data version changed
    to_mark = [
        s["stage_id"] for s in wf
        if s["stage_id"] != "dataset_upload" and s.get("status") != "pending"
    ]
    if to_mark:
        store.mark_stages_stale(wid, to_mark, f"Active dataset switched to `{ver['version_tag']}`.")
        for s in wf:
            if s["stage_id"] in to_mark:
                s["stale"] = True
                s["stale_reason"] = f"Active dataset switched to `{ver['version_tag']}`."
        store.update_workspace(wid, workflow=wf)
    return {"ok": True, "active_version": ver, "workspace": store.get_workspace(wid)}


# ── Adaptive Workflow & Stage Endpoints ───────────────────────────

@platform_router.get("/workspaces/{wid}/workflow")
def get_workflow(wid: str):
    store, orch = _deps()
    wf = orch.ensure_workflow(wid)
    ws = store.get_workspace(wid)
    return {"workflow": wf, "workspace": ws}


@platform_router.post("/workspaces/{wid}/stages/{stage_id}/inspect")
@platform_router.get("/workspaces/{wid}/stages/{stage_id}/inspect")
def inspect_stage(wid: str, stage_id: str):
    _, orch = _deps()
    try:
        return orch.inspect_stage(wid, stage_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@platform_router.post("/workspaces/{wid}/stages/{stage_id}/run")
def run_stage(wid: str, stage_id: str, req: StageRunRequest):
    _, orch = _deps()
    res = orch.run_stage(wid, stage_id, req.config)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("error", "Stage failed."))
    return res


@platform_router.post("/workspaces/{wid}/stages/{stage_id}/compare")
def compare_stage(wid: str, stage_id: str, req: StageCompareRequest):
    _, orch = _deps()
    res = orch.compare_stage(wid, stage_id, req.configs)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("error", "Comparison failed."))
    return res


@platform_router.post("/workspaces/{wid}/hitl/approve")
def hitl_approve(wid: str, req: HITLApproveRequest):
    _, orch = _deps()
    res = orch.approve_hitl(
        wid,
        stage_id=req.stage_id,
        approved=req.approved,
        decision=req.decision,
        user_notes=req.user_notes,
    )
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("error", "HITL failed."))
    return res


# ── Experiments, Async Jobs & Explainability ──────────────────────

def _run_experiments_job(
    job_id: str,
    wid: str,
    req: ExperimentRunRequest,
    db_path: str,
) -> None:
    store, orch = _deps(db_path)
    store.update_job(job_id, status="running", progress=0.1)
    try:
        results = []
        total = max(len(req.algorithms), 1)
        for idx, algo in enumerate(req.algorithms):
            rec = train_and_log_experiment(
                store=store,
                workspace_id=wid,
                algorithm=algo,
                hyperparameters=req.hyperparameters_by_algo.get(algo, {}),
                random_seed=req.random_seed,
                test_size=req.test_size,
                cv_folds=req.cv_folds,
                date_column=req.date_column,
            )
            results.append(rec)
            store.update_job(job_id, progress=round((idx + 1) / total, 2))
        orch.run_stage(wid, "evaluation", {})
        store.update_job(
            job_id,
            status="completed",
            progress=1.0,
            result={"experiments": results},
        )
    except Exception as exc:
        store.update_job(job_id, status="failed", error=str(exc))


@platform_router.post("/workspaces/{wid}/experiments/run")
def run_experiments(wid: str, req: ExperimentRunRequest, background_tasks: BackgroundTasks):
    store, orch = _deps()
    ws = store.get_workspace(wid)
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found.")
    if req.run_async:
        job = store.create_job(wid, "train_experiments")
        background_tasks.add_task(_run_experiments_job, job["id"], wid, req, store.db_path)
        return {"async": True, "job": job}

    records = [
        train_and_log_experiment(
            store=store,
            workspace_id=wid,
            algorithm=algo,
            hyperparameters=req.hyperparameters_by_algo.get(algo, {}),
            random_seed=req.random_seed,
            test_size=req.test_size,
            cv_folds=req.cv_folds,
            date_column=req.date_column,
        )
        for algo in req.algorithms
    ]
    eval_res = None
    if any(r["status"] == "completed" for r in records):
        eval_res = orch.run_stage(wid, "evaluation", {})
    return {"async": False, "experiments": records, "evaluation": eval_res}


@platform_router.get("/workspaces/{wid}/experiments")
def list_experiments(wid: str):
    store, _ = _deps()
    return {"experiments": store.list_experiments(wid)}


@platform_router.get("/workspaces/{wid}/experiments/compare")
def compare_experiments(wid: str, primary_metric: str = Query(default="auto")):
    store, _ = _deps()
    try:
        return evaluate_workspace_experiments(store, wid, primary_metric=primary_metric)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@platform_router.post("/workspaces/{wid}/explain/local")
def explain_local(wid: str, req: LocalExplainRequest):
    store, _ = _deps()
    try:
        return explain_experiment(
            store,
            wid,
            experiment_id=req.experiment_id,
            sample_index=req.sample_index,
            max_background=req.max_background,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@platform_router.get("/workspaces/{wid}/jobs/{job_id}")
def get_job_status(wid: str, job_id: str):
    store, _ = _deps()
    job = store.get_job(job_id)
    if not job or job["workspace_id"] != wid:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@platform_router.get("/workspaces/{wid}/report")
def get_workspace_report(wid: str):
    store, _ = _deps()
    try:
        return compile_workspace_report(store, wid)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ── Context-Aware AI Analyst Endpoints ────────────────────────────

@platform_router.get("/workspaces/{wid}/assistant/history")
def get_assistant_history(wid: str):
    store, _ = _deps()
    return {"messages": store.list_chat_messages(wid)}


@platform_router.post("/workspaces/{wid}/assistant/chat")
def assistant_chat(wid: str, req: AssistantChatRequest):
    store, orch = _deps()
    try:
        return answer_workspace_question(
            store=store,
            orchestrator=orch,
            workspace_id=wid,
            message=req.message,
            active_stage=req.active_stage,
            execute_action=req.execute_action,
            use_llm=req.use_llm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@platform_router.post("/workspaces/{wid}/assistant/execute-action")
def assistant_execute(wid: str, req: AssistantExecuteActionRequest):
    _, orch = _deps()
    res = execute_assistant_action(orch, wid, req.proposed_action)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("error", "Action failed."))
    return res


# ── InfiAgent-DABench (DAEval) Benchmark Endpoints ────────────────

class BenchmarkSyncRequest(BaseModel):
    max_tables: int | None = 30
    force: bool = False


class BenchmarkRunRequest(BaseModel):
    baseline_name: str = "autoanalytics"
    run_name: str = ""
    limit: int = 10
    level: str | None = None
    concept: str | None = None
    privacy_mode: PrivacyMode = "STRICT"
    model_name: str = GROQ_MODEL


@platform_router.post("/benchmark/daeval/sync")
def benchmark_sync_daeval(req: BenchmarkSyncRequest):
    try:
        return sync_daeval_dataset(max_tables=req.max_tables, force=req.force)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"DAEval sync failed: {exc}") from exc


@platform_router.get("/benchmark/daeval/questions")
def benchmark_list_questions(
    limit: int = Query(default=50, ge=1, le=300),
    level: str | None = Query(default=None),
    concept: str | None = Query(default=None),
):
    items = load_daeval_items(limit=limit, level=level, concept=concept)
    return {"total": len(items), "questions": items}


@platform_router.post("/benchmark/run")
def benchmark_run(req: BenchmarkRunRequest):
    store, _ = _deps()
    try:
        return run_daeval_benchmark(
            store=store,
            baseline_name=req.baseline_name,
            run_name=req.run_name,
            limit=req.limit,
            level=req.level,
            concept=req.concept,
            privacy_mode=req.privacy_mode,
            model_name=req.model_name,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@platform_router.get("/benchmark/runs")
def benchmark_list_runs():
    store, _ = _deps()
    return {"runs": store.list_benchmark_runs()}


@platform_router.get("/benchmark/runs/{run_id}")
def benchmark_get_run(run_id: str):
    store, _ = _deps()
    run = store.get_benchmark_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Benchmark run not found.")
    return run


@platform_router.get("/benchmark/runs/{run_id}/export")
def benchmark_export_run(run_id: str, fmt: str = Query(default="csv")):
    store, _ = _deps()
    run = store.get_benchmark_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Benchmark run not found.")
    if fmt.lower() == "json":
        return run
    csv_text = export_benchmark_run_csv(run)
    return PlainTextResponse(
        csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{run_id}.csv"'},
    )
