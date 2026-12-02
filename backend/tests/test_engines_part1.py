"""Tests for DatasetManager, UnderstandingEngine, Preprocessing, EDA, and Feature engines."""

from __future__ import annotations

import os
import tempfile

import pandas as pd

from backend.engines.dataset_manager import (
    ingest_uploaded_dataset,
    load_active_dataframe,
    run_data_profiling_stage,
)
from backend.engines.understanding_engine import (
    analyze_dataset_understanding,
    run_dataset_identification_stage,
    run_problem_formulation_stage,
)
from backend.storage.database import PlatformStore
from backend.workflow.orchestrator import WorkflowOrchestrator


def test_dataset_manager_and_understanding_on_sample_datasets(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        monkeypatch.setattr("backend.engines.dataset_manager.DATASETS_ROOT", os.path.join(tmpdir, "datasets"))
        store = PlatformStore(os.path.join(tmpdir, "test.db"))
        ws = store.create_workspace(name="Clinical Lab Test", privacy_mode="STRICT")

        # 1. Ingest a generic clinical dataset without mutating source
        df_clinical = pd.DataFrame(
            {
                "patient_id": [f"PT_{i:03d}" for i in range(60)],
                "visit_date": pd.date_range("2025-01-01", periods=60, freq="D").astype(str),
                "age": [25 + (i % 45) for i in range(60)],
                "biomarker_a": [1.2 + (i % 9) * 0.45 for i in range(60)],
                "ward": ["Cardiology" if i % 2 == 0 else "Oncology" for i in range(60)],
                "outcome": [1 if (i % 3 == 0) else 0 for i in range(60)],
            }
        )
        clin_csv = os.path.join(tmpdir, "clinical.csv")
        df_clinical.to_csv(clin_csv, index=False)

        ing = ingest_uploaded_dataset(
            store, ws["id"], filename="clinical.csv", source_path=clin_csv
        )
        assert ing["version"]["version_tag"] == "v1_raw"
        assert ing["version"]["row_count"] == 60
        assert os.path.exists(ing["version"]["file_path"])

        df, ver = load_active_dataframe(store, ws["id"])
        assert len(df) == 60

        # 1b. Also verify sklearn-style metadata-header CSV (like breast_cancer.csv) does not collapse into MultiIndex
        bc_csv = os.path.join(tmpdir, "breast_cancer.csv")
        with open(bc_csv, "w", encoding="utf-8") as f:
            f.write("5,4,malignant,benign\n")
            for r in range(5):
                f.write(f"17.9,10.3,122.8,0.118,{r % 2}\n")
        ws_bc = store.create_workspace(name="Breast Cancer Parse Test")
        ing_bc = ingest_uploaded_dataset(store, ws_bc["id"], filename="breast_cancer.csv", source_path=bc_csv)
        assert ing_bc["version"]["col_count"] == 5
        assert ing_bc["version"]["row_count"] == 5

        # 2. Profiling
        prof_res = run_data_profiling_stage(ws["id"], {}, store)
        assert prof_res["status"] == "completed"
        assert "actual_results" in prof_res["outputs"]
        assert prof_res["outputs"]["actual_results"]["row_count"] == len(df)

        # 3. Privacy-gated understanding (offline deterministic check)
        u_res = analyze_dataset_understanding(df, ver["profile"], privacy_mode="STRICT", use_llm=False)
        for col_meta in u_res["sanitized_profile"]["columns"].values():
            assert col_meta["sample_summary"] == ["[REDACTED_UNDER_STRICT_PRIVACY]"]
        assert len(u_res["signals"]["candidate_tasks"]) >= 2

        # 4. Full orchestrator flow with descriptive -> problem formulation HITL adaptation
        orch = WorkflowOrchestrator(store)
        orch.register_stage_handler("data_profiling", run_data_profiling_stage)
        orch.register_stage_handler(
            "dataset_identification",
            lambda wid, cfg, st: run_dataset_identification_stage(wid, {**cfg, "use_llm": False}, st),
        )
        orch.register_stage_handler("problem_formulation", run_problem_formulation_stage)

        r_id = orch.run_stage(ws["id"], "dataset_identification", {})
        assert r_id["ok"] is True

        r_pf = orch.run_stage(ws["id"], "problem_formulation", {"task_type": "descriptive"})
        assert r_pf["ok"] is True
        assert r_pf["workspace"]["pending_hitl"] is not None
        # Adaptive workflow skipped ML training for descriptive analytics
        wf_ids = [s["stage_id"] for s in r_pf["workspace"]["workflow"]]
        assert "model_training" not in wf_ids

        # 5. Also verify on a completely different non-ecommerce dataset domain (clinical/housing regression)
        df_housing = pd.DataFrame(
            {
                "property_id": [f"P{i}" for i in range(40)],
                "sqft": [1000 + i * 35 for i in range(40)],
                "bedrooms": [2 + (i % 3) for i in range(40)],
                "neighborhood": ["North" if i % 2 == 0 else "South" for i in range(40)],
                "price_usd": [180000 + i * 4200 + (i % 5) * 1500 for i in range(40)],
            }
        )
        housing_csv = os.path.join(tmpdir, "housing.csv")
        df_housing.to_csv(housing_csv, index=False)

        ws2 = store.create_workspace(name="Housing Regression Test", privacy_mode="STANDARD")
        ing2 = ingest_uploaded_dataset(
            store, ws2["id"], filename="housing.csv", source_path=housing_csv
        )
        u2 = analyze_dataset_understanding(df_housing, ing2["profile"], privacy_mode="STANDARD", use_llm=False)
        assert any(t["task_type"] == "regression" for t in u2["signals"]["candidate_tasks"])
        assert any(c["column"] == "price_usd" for c in u2["signals"]["regression_targets"])


def test_preprocessing_eda_and_feature_engineering_engines(monkeypatch):
    from backend.engines.eda_engine import compare_eda_stage, run_eda_stage
    from backend.engines.feature_engine import compare_feature_stage, run_feature_engineering_stage
    from backend.engines.preprocessing_engine import compare_preprocessing_stage, run_preprocessing_stage

    with tempfile.TemporaryDirectory() as tmpdir:
        monkeypatch.setattr("backend.engines.dataset_manager.DATASETS_ROOT", os.path.join(tmpdir, "datasets"))
        store = PlatformStore(os.path.join(tmpdir, "test_prep.db"))
        ws = store.create_workspace(name="Prep EDA Feature Test")

        df = pd.DataFrame(
            {
                "order_date": ["2025-01-01", "2025-01-02", "2025-01-02", "2025-01-03", "2025-01-04", "2025-01-05"] * 5,
                "region": ["North", "South", "South", "East", "West", None] * 5,
                "spend": [100.0, 250.0, 250.0, None, 5000.0, 140.0] * 5,
                "units": [1, 2, 2, 3, 50, 2] * 5,
                "target": [10.0, 22.0, 22.0, 30.0, 120.0, 15.0] * 5,
            }
        )
        raw_csv = os.path.join(tmpdir, "raw.csv")
        df.to_csv(raw_csv, index=False)
        ing = ingest_uploaded_dataset(store, ws["id"], filename="raw.csv", source_path=raw_csv)
        store.update_workspace(ws["id"], task_type="regression", target_column="target")

        # 1. Preprocessing creates v2 without mutating v1_raw
        prep_res = run_preprocessing_stage(
            ws["id"],
            {"missing_strategy": "median", "duplicate_strategy": "keep_first", "outlier_strategy": "iqr_clip"},
            store,
        )
        assert prep_res["status"] == "completed"
        versions = store.list_dataset_versions(ws["id"])
        assert len(versions) == 2
        assert versions[0]["row_count"] == 30  # v1_raw untouched
        assert versions[1]["row_count"] < 30   # duplicates removed in v2

        # Side-by-side preprocessing comparison
        cmp_prep = compare_preprocessing_stage(ws["id"], [], store)
        assert len(cmp_prep["rows"]) == 3

        # 2. Interactive EDA + Pearson vs Spearman compare
        eda_res = run_eda_stage(ws["id"], {"primary_column": "spend", "group_by": "region"}, store)
        assert eda_res["outputs"]["actual_results"]["univariate"]["kind"] == "histogram"
        assert len(eda_res["outputs"]["actual_results"]["groupby_table"]) >= 2
        cmp_eda = compare_eda_stage(ws["id"], [], store)
        assert "pearson_top_pairs" in cmp_eda and "spearman_top_pairs" in cmp_eda

        # 3. Feature Engineering creates v3 with calendar + log1p features + mutual info ranking
        feat_res = run_feature_engineering_stage(
            ws["id"],
            {"extract_date_parts": True, "log_transform_skewed": True, "selection_method": "none"},
            store,
        )
        assert feat_res["status"] == "completed"
        ar = feat_res["outputs"]["actual_results"]
        assert "order_date_month" in ar["added_columns"]
        assert len(ar["mutual_info_ranking"]) >= 2
        assert len(store.list_dataset_versions(ws["id"])) == 3

        cmp_feat = compare_feature_stage(ws["id"], [], store)
        assert len(cmp_feat["rows"]) == 3
