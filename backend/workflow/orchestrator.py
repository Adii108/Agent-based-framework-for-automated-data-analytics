"""LangGraph-based adaptive workflow orchestrator with HITL checkpoints and downstream invalidation."""

from __future__ import annotations

import time
import uuid
from typing import Any, Callable, TypedDict

from langgraph.graph import END, StateGraph

from backend.state import PlatformTaskType, WorkflowStage
from backend.storage.database import PlatformStore
from backend.workflow.stages import (
    STAGE_BLUEPRINTS,
    adapt_workflow_for_task,
    build_initial_workflow,
    build_stage_output_template,
    get_downstream_stage_ids,
)

StageRunnerFn = Callable[[str, dict[str, Any], PlatformStore], dict[str, Any]]


class _StageGraphState(TypedDict, total=False):
    workspace_id: str
    stage_id: str
    config: dict[str, Any]
    compare_configs: list[dict[str, Any]]
    result: dict[str, Any]
    error: str | None


class WorkflowOrchestrator:
    """Coordinates interactive stage inspection, execution, comparison, HITL approval,
    and upstream-to-downstream dependency invalidation using LangGraph + SQLite.
    """

    def __init__(self, store: PlatformStore):
        self.store = store
        self._runners: dict[str, StageRunnerFn] = {}
        self._comparators: dict[str, Callable[[str, list[dict[str, Any]], PlatformStore], dict[str, Any]]] = {}
        self._inspectors: dict[str, Callable[[str, PlatformStore], dict[str, Any]]] = {}
        self._graph = self._compile_stage_graph()

    def register_stage_handler(
        self,
        stage_id: str,
        runner: StageRunnerFn,
        comparator: Callable[[str, list[dict[str, Any]], PlatformStore], dict[str, Any]] | None = None,
        inspector: Callable[[str, PlatformStore], dict[str, Any]] | None = None,
    ) -> None:
        self._runners[stage_id] = runner
        if comparator is not None:
            self._comparators[stage_id] = comparator
        if inspector is not None:
            self._inspectors[stage_id] = inspector

    def _compile_stage_graph(self):
        graph = StateGraph(_StageGraphState)

        def validate_node(state: _StageGraphState) -> _StageGraphState:
            ws = self.store.get_workspace(state["workspace_id"])
            if not ws:
                return {"error": f"Workspace {state['workspace_id']} not found."}
            workflow: list[WorkflowStage] = ws.get("workflow") or build_initial_workflow(
                ws.get("task_type", "unassigned")  # type: ignore[arg-type]
            )
            stage = next((s for s in workflow if s["stage_id"] == state["stage_id"]), None)
            if not stage:
                return {"error": f"Stage '{state['stage_id']}' is not in the current adaptive workflow."}
            # Mark in_progress
            self._update_stage_status(ws["id"], workflow, state["stage_id"], "in_progress", clear_stale=True)
            return {"error": None}

        def route_after_validate(state: _StageGraphState) -> str:
            return "error_end" if state.get("error") else "execute"

        def execute_node(state: _StageGraphState) -> _StageGraphState:
            wid = state["workspace_id"]
            sid = state["stage_id"]
            runner = self._runners.get(sid)
            if runner is None:
                return {"error": f"No execution engine registered for stage '{sid}'."}
            t0 = time.perf_counter()
            try:
                out = runner(wid, state.get("config", {}), self.store)
                duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                out.setdefault("duration_ms", duration_ms)
                return {"result": out, "error": None}
            except Exception as exc:
                duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {"error": str(exc), "result": {"duration_ms": duration_ms}}

        def persist_node(state: _StageGraphState) -> _StageGraphState:
            wid = state["workspace_id"]
            sid = state["stage_id"]
            ws = self.store.get_workspace(wid)
            if not ws:
                return state
            workflow = ws.get("workflow") or []
            if state.get("error"):
                dur = float((state.get("result") or {}).get("duration_ms", 0.0))
                self.store.upsert_stage_execution(
                    workspace_id=wid,
                    stage_id=sid,
                    status="failed",
                    config=state.get("config", {}),
                    outputs={"error": state["error"]},
                    interpretation=f"Stage failed during real execution: {state['error']}",
                    duration_ms=dur,
                    stale=False,
                )
                self._update_stage_status(wid, workflow, sid, "failed", duration_ms=dur, summary=str(state["error"])[:140])
                return state

            res = state.get("result") or {}
            status = res.get("status", "completed")
            dur = float(res.get("duration_ms", 0.0))
            self.store.upsert_stage_execution(
                workspace_id=wid,
                stage_id=sid,
                status=status,
                config=state.get("config", {}),
                outputs=res.get("outputs", res),
                comparison=res.get("comparison", {}),
                interpretation=res.get("interpretation", ""),
                duration_ms=dur,
                stale=False,
                stale_reason="",
            )
            # Re-fetch workspace in case runner adapted workflow (e.g. problem_formulation)
            ws_fresh = self.store.get_workspace(wid) or ws
            workflow_fresh = ws_fresh.get("workflow") or workflow
            self._update_stage_status(
                wid,
                workflow_fresh,
                sid,
                status,
                duration_ms=dur,
                summary=res.get("summary", ""),
                clear_stale=True,
                hitl_approved=bool(res.get("hitl_approved", False)),
            )

            # Invalidate downstream stages that were already completed/failed/needs_attention
            downstream_ids = get_downstream_stage_ids(workflow_fresh, sid)
            reason = f"Upstream stage '{STAGE_BLUEPRINTS.get(sid, {}).get('title', sid)}' changed or re-ran."
            to_mark: list[str] = []
            for st in workflow_fresh:
                if st["stage_id"] in downstream_ids and st.get("status") != "pending":
                    st["stale"] = True
                    st["stale_reason"] = reason
                    to_mark.append(st["stage_id"])
            if to_mark:
                self.store.mark_stages_stale(wid, to_mark, reason)
                self.store.update_workspace(wid, workflow=workflow_fresh)

            # Handle optional HITL checkpoint raised by runner
            if res.get("hitl_checkpoint"):
                self.store.update_workspace(wid, pending_hitl=res["hitl_checkpoint"])

            return state

        def error_end_node(state: _StageGraphState) -> _StageGraphState:
            return state

        graph.add_node("validate", validate_node)
        graph.add_node("execute", execute_node)
        graph.add_node("persist", persist_node)
        graph.add_node("error_end", error_end_node)

        graph.set_entry_point("validate")
        graph.add_conditional_edges(
            "validate",
            route_after_validate,
            {"execute": "execute", "error_end": "error_end"},
        )
        graph.add_edge("execute", "persist")
        graph.add_edge("persist", END)
        graph.add_edge("error_end", END)
        return graph.compile()

    def _update_stage_status(
        self,
        workspace_id: str,
        workflow: list[WorkflowStage],
        stage_id: str,
        status: str,
        duration_ms: float | None = None,
        summary: str | None = None,
        clear_stale: bool = False,
        hitl_approved: bool | None = None,
    ) -> list[WorkflowStage]:
        for st in workflow:
            if st["stage_id"] == stage_id:
                st["status"] = status  # type: ignore[typeddict-item]
                if duration_ms is not None:
                    st["duration_ms"] = duration_ms
                if summary is not None:
                    st["summary"] = summary
                if clear_stale:
                    st["stale"] = False
                    st["stale_reason"] = ""
                if hitl_approved is not None:
                    st["hitl_approved"] = hitl_approved
                break
        self.store.update_workspace(workspace_id, workflow=workflow)
        return workflow

    def ensure_workflow(self, workspace_id: str) -> list[WorkflowStage]:
        ws = self.store.get_workspace(workspace_id)
        if not ws:
            raise ValueError(f"Workspace '{workspace_id}' not found.")
        wf = ws.get("workflow") or []
        if not wf:
            wf = build_initial_workflow(ws.get("task_type", "unassigned"))  # type: ignore[arg-type]
            self.store.update_workspace(workspace_id, workflow=wf)
        return wf

    def set_task_type(
        self,
        workspace_id: str,
        task_type: PlatformTaskType,
        target_column: str | None = None,
        objective: str = "",
    ) -> dict[str, Any]:
        wf = self.ensure_workflow(workspace_id)
        adapted = adapt_workflow_for_task(wf, task_type)
        ws = self.store.update_workspace(
            workspace_id,
            task_type=task_type,
            target_column=target_column,
            objective=objective,
            workflow=adapted,
        )
        return ws  # type: ignore[return-value]

    def inspect_stage(self, workspace_id: str, stage_id: str) -> StageOutput:
        wf = self.ensure_workflow(workspace_id)
        stage_meta = next((s for s in wf if s["stage_id"] == stage_id), None)
        rec = self.store.get_stage_execution(workspace_id, stage_id)
        payload = build_stage_output_template(stage_id, stage_meta, rec)
        inspector = self._inspectors.get(stage_id)
        if inspector is not None:
            dynamic = inspector(workspace_id, self.store)
            for key in ("what", "why", "options", "recommended", "config_schema", "expected_output", "current_config"):
                if key in dynamic and dynamic[key] is not None:
                    if key == "current_config" and rec and rec.get("config"):
                        continue
                    payload[key] = dynamic[key]  # type: ignore[literal-required]
        return payload

    def run_stage(
        self, workspace_id: str, stage_id: str, config: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        self.ensure_workflow(workspace_id)
        out_state = self._graph.invoke(
            {
                "workspace_id": workspace_id,
                "stage_id": stage_id,
                "config": config or {},
            }
        )
        if out_state.get("error"):
            return {
                "ok": False,
                "error": out_state["error"],
                "stage": self.inspect_stage(workspace_id, stage_id),
                "workspace": self.store.get_workspace(workspace_id),
            }
        return {
            "ok": True,
            "stage": self.inspect_stage(workspace_id, stage_id),
            "workspace": self.store.get_workspace(workspace_id),
        }

    def compare_stage(
        self,
        workspace_id: str,
        stage_id: str,
        configs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        comparator = self._comparators.get(stage_id)
        if comparator is None:
            return {"ok": False, "error": f"Comparison not supported for stage '{stage_id}'."}
        comp = comparator(workspace_id, configs, self.store)
        existing = self.store.get_stage_execution(workspace_id, stage_id)
        if existing:
            self.store.upsert_stage_execution(
                workspace_id=workspace_id,
                stage_id=stage_id,
                status=existing["status"],
                config=existing["config"],
                outputs=existing["outputs"],
                comparison=comp,
                interpretation=comp.get("interpretation", existing.get("interpretation", "")),
                duration_ms=existing["duration_ms"],
                stale=existing["stale"],
                stale_reason=existing["stale_reason"],
            )
        else:
            self.store.upsert_stage_execution(
                workspace_id=workspace_id,
                stage_id=stage_id,
                status="completed",
                comparison=comp,
                interpretation=comp.get("interpretation", ""),
            )
        return {
            "ok": True,
            "comparison": comp,
            "stage": self.inspect_stage(workspace_id, stage_id),
        }

    def approve_hitl(
        self,
        workspace_id: str,
        stage_id: str,
        approved: bool = True,
        decision: dict[str, Any] | None = None,
        user_notes: str = "",
    ) -> dict[str, Any]:
        ws = self.store.get_workspace(workspace_id)
        if not ws:
            return {"ok": False, "error": f"Workspace '{workspace_id}' not found."}
        wf = self.ensure_workflow(workspace_id)
        pending = ws.get("pending_hitl")
        if pending and pending.get("stage_id") == stage_id:
            pending["status"] = "approved" if approved else "rejected"
            pending["user_notes"] = user_notes
            if decision:
                pending["proposed_decision"] = decision
        if approved:
            self._update_stage_status(
                workspace_id,
                wf,
                stage_id,
                "completed",
                hitl_approved=True,
                clear_stale=True,
            )
            self.store.update_workspace(workspace_id, pending_hitl=None)
            if decision and stage_id == "problem_formulation" and decision.get("task_type"):
                self.set_task_type(
                    workspace_id,
                    decision["task_type"],
                    target_column=decision.get("target_column"),
                    objective=decision.get("objective", ""),
                )
        else:
            self._update_stage_status(
                workspace_id,
                wf,
                stage_id,
                "needs_attention",
                hitl_approved=False,
                summary=user_notes or "Rejected by user; adjust configuration.",
            )
            self.store.update_workspace(workspace_id, pending_hitl=pending)

        return {
            "ok": True,
            "workspace": self.store.get_workspace(workspace_id),
            "stage": self.inspect_stage(workspace_id, stage_id),
        }
