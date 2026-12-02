"""Tests for SQLite PlatformStore persistence and adaptive workflow orchestration."""

from __future__ import annotations

import os
import tempfile

from backend.storage.database import PlatformStore


def test_platform_store_crud_and_stale_tracking():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_platform.db")
        store = PlatformStore(db_path)

        ws = store.create_workspace(name="Churn Experiment", privacy_mode="STRICT")
        assert ws["id"].startswith("ws_")
        assert ws["privacy_mode"] == "STRICT"
        assert ws["task_type"] == "unassigned"

        ver1 = store.save_dataset_version(
            workspace_id=ws["id"],
            version_tag="v1_raw",
            file_path="data/sample_ecommerce.csv",
            original_filename="sample_ecommerce.csv",
            row_count=100,
            col_count=8,
            profile={"row_count": 100, "col_count": 8},
        )
        ver2 = store.save_dataset_version(
            workspace_id=ws["id"],
            parent_version_id=ver1["id"],
            version_tag="v2_median_iqr",
            file_path="data/v2.parquet",
            original_filename="sample_ecommerce.csv",
            row_count=98,
            col_count=8,
            config={"missing": "median", "outliers": "iqr_clip"},
        )
        versions = store.list_dataset_versions(ws["id"])
        assert len(versions) == 2
        active = store.get_active_dataset_version(ws["id"])
        assert active is not None and active["id"] == ver2["id"]

        # Switch back to v1_raw
        store.activate_dataset_version(ws["id"], ver1["id"])
        active = store.get_active_dataset_version(ws["id"])
        assert active is not None and active["id"] == ver1["id"]

        # Stage execution + downstream stale marking
        store.upsert_stage_execution(
            workspace_id=ws["id"],
            stage_id="preprocessing",
            status="completed",
            config={"missing": "median"},
            outputs={"rows_after": 98},
            duration_ms=42.5,
        )
        store.upsert_stage_execution(
            workspace_id=ws["id"],
            stage_id="model_training",
            status="completed",
            outputs={"best": "RandomForest"},
            duration_ms=310.0,
        )
        store.mark_stages_stale(
            ws["id"],
            ["model_training"],
            reason="Upstream stage 'preprocessing' was re-executed.",
        )
        stg = store.get_stage_execution(ws["id"], "model_training")
        assert stg is not None and stg["stale"] is True
        assert "preprocessing" in stg["stale_reason"]

        # Experiment logging
        exp = store.save_experiment(
            {
                "workspace_id": ws["id"],
                "dataset_version_id": ver2["id"],
                "task_type": "classification",
                "target_column": "churn",
                "algorithm": "RandomForestClassifier",
                "random_seed": 42,
                "cv_folds": 5,
                "train_metrics": {"f1": 0.91},
                "val_metrics": {"f1": 0.84},
                "duration_ms": 120.4,
            }
        )
        assert exp["id"].startswith("exp_")
        assert len(store.list_experiments(ws["id"])) == 1

        # Chat messages, jobs, and benchmark runs
        store.add_chat_message(ws["id"], "user", "Why Random Forest?", stage_context="algorithm_selection")
        msgs = store.list_chat_messages(ws["id"])
        assert len(msgs) == 1 and msgs[0]["stage_context"] == "algorithm_selection"

        job = store.create_job(ws["id"], "train_experiments")
        store.update_job(job["id"], status="completed", progress=1.0, result={"count": 2})
        loaded_job = store.get_job(job["id"])
        assert loaded_job is not None and loaded_job["status"] == "completed"

        bench = store.save_benchmark_run(
            run_name="daeval_trial",
            baseline_name="autoanalytics",
            model_name="openai/gpt-oss-120b",
            privacy_mode="STRICT",
            total_questions=10,
            metrics={"ABQ": 0.6, "PASQ": 0.65, "UASQ": 0.7},
            results=[{"id": 1, "correctness": {"a": True}}],
        )
        assert bench["metrics"]["ABQ"] == 0.6
        assert len(store.list_benchmark_runs()) == 1


def test_adaptive_workflow_and_downstream_stale_invalidation():
    from backend.workflow.orchestrator import WorkflowOrchestrator
    from backend.workflow.stages import insert_custom_stage

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_wf.db")
        store = PlatformStore(db_path)
        orch = WorkflowOrchestrator(store)

        ws = store.create_workspace(name="Adaptive Test")
        wf = orch.ensure_workflow(ws["id"])
        assert [s["stage_id"] for s in wf] == [
            "dataset_upload",
            "dataset_identification",
            "data_profiling",
            "problem_formulation",
        ]

        # Descriptive skips ML training/algorithm stages
        ws_desc = orch.set_task_type(ws["id"], "descriptive", objective="Explore revenue")
        desc_ids = [s["stage_id"] for s in ws_desc["workflow"]]
        assert "model_training" not in desc_ids
        assert "algorithm_selection" not in desc_ids
        assert desc_ids[-1] == "final_report"

        # Classification unlocks ML stages
        ws_cls = orch.set_task_type(ws["id"], "classification", target_column="churn")
        cls_ids = [s["stage_id"] for s in ws_cls["workflow"]]
        assert "model_training" in cls_ids
        assert "explainability" in cls_ids

        # Register mock deterministic stage runners and test LangGraph execution + stale propagation
        orch.register_stage_handler(
            "problem_formulation",
            lambda wid, cfg, st: {
                "status": "needs_attention",
                "summary": "Confirm target churn",
                "outputs": {"actual_results": {"task_type": cfg.get("task_type", "classification")}},
                "hitl_checkpoint": {
                    "checkpoint_id": "chk_1",
                    "stage_id": "problem_formulation",
                    "title": "Confirm Objective",
                    "prompt": "Confirm churn classification",
                    "status": "pending",
                    "proposed_decision": {"task_type": "classification", "target_column": "churn"},
                },
            },
        )
        orch.register_stage_handler(
            "preprocessing",
            lambda wid, cfg, st: {
                "status": "completed",
                "summary": f"strategy={cfg.get('missing_strategy', 'median')}",
                "outputs": {"actual_results": {"missing_strategy": cfg.get("missing_strategy", "median")}},
            },
        )
        orch.register_stage_handler(
            "eda",
            lambda wid, cfg, st: {
                "status": "completed",
                "summary": "EDA done",
                "outputs": {"actual_results": {"corr": 0.42}},
            },
        )

        r1 = orch.run_stage(ws["id"], "problem_formulation", {"task_type": "classification"})
        assert r1["ok"] is True
        assert r1["workspace"]["pending_hitl"] is not None

        approved = orch.approve_hitl(
            ws["id"],
            "problem_formulation",
            approved=True,
            decision={"task_type": "classification", "target_column": "churn", "objective": "Predict churn"},
        )
        assert approved["workspace"]["pending_hitl"] is None

        orch.run_stage(ws["id"], "preprocessing", {"missing_strategy": "median"})
        orch.run_stage(ws["id"], "eda", {})

        # Rerun preprocessing -> EDA must be marked stale
        orch.run_stage(ws["id"], "preprocessing", {"missing_strategy": "drop_rows"})
        eda_stage = orch.inspect_stage(ws["id"], "eda")
        assert eda_stage["stale"] is True
        assert "Data Preprocessing" in eda_stage["stale_reason"]

        # Dynamic custom stage insertion
        custom_wf = insert_custom_stage(
            approved["workspace"]["workflow"],
            "imbalance_check",
            "Class Imbalance Diagnostics",
            depends_on=["preprocessing"],
            after_stage_id="preprocessing",
        )
        assert any(s["stage_id"] == "imbalance_check" for s in custom_wf)
