"""Tests for Algorithm Recommender, Training, Evaluation, Explainability (SHAP), and Reporting."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd

from backend.engines.dataset_manager import ingest_uploaded_dataset
from backend.engines.evaluation_engine import run_evaluation_stage
from backend.engines.explainability_engine import run_explainability_stage
from backend.engines.recommender_engine import run_algorithm_selection_stage
from backend.engines.reporting_engine import run_final_report_stage
from backend.engines.training_engine import run_model_training_stage
from backend.storage.database import PlatformStore


def _setup_workspace(tmpdir: str, df: pd.DataFrame, name: str, task_type: str, target_column: str | None):
    store = PlatformStore(os.path.join(tmpdir, f"{name}.db"))
    ws = store.create_workspace(name=name)
    csv_path = os.path.join(tmpdir, f"{name}.csv")
    df.to_csv(csv_path, index=False)
    ingest_uploaded_dataset(store, ws["id"], filename=f"{name}.csv", source_path=csv_path)
    store.update_workspace(ws["id"], task_type=task_type, target_column=target_column)
    return store, ws


def test_classification_experiments_evaluation_shap_and_report(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        monkeypatch.setattr("backend.engines.dataset_manager.DATASETS_ROOT", os.path.join(tmpdir, "datasets"))
        monkeypatch.setattr("backend.engines.training_engine.EXPERIMENTS_ROOT", os.path.join(tmpdir, "experiments"))

        rng = np.random.default_rng(42)
        n = 80
        f1 = rng.normal(0, 1, n)
        f2 = rng.uniform(0, 10, n)
        cat = rng.choice(["A", "B", "C"], n)
        target = ((f1 + 0.3 * (f2 - 5) + (cat == "A").astype(float)) > 0).astype(int)
        df = pd.DataFrame({"signal_a": f1, "signal_b": f2, "segment": cat, "label": target})

        store, ws = _setup_workspace(tmpdir, df, "cls_test", "classification", "label")

        sel = run_algorithm_selection_stage(
            ws["id"],
            {"selected_algorithms": ["LogisticRegression", "RandomForestClassifier", "XGBClassifier"]},
            store,
        )
        assert len(sel["outputs"]["actual_results"]["selected_algorithms"]) == 3

        tr = run_model_training_stage(
            ws["id"],
            {"algorithms": ["LogisticRegression", "RandomForestClassifier", "XGBClassifier"], "cv_folds": 3},
            store,
        )
        assert tr["status"] == "completed"
        exps = tr["outputs"]["actual_results"]["experiments"]
        assert all(e["status"] == "completed" for e in exps)
        assert all("f1" in e["val_metrics"] for e in exps)

        ev = run_evaluation_stage(ws["id"], {}, store)
        lb = ev["outputs"]["actual_results"]["leaderboard"]
        assert len(lb) == 3

        # Store stage outputs so report & SHAP can reference them
        store.upsert_stage_execution(ws["id"], "evaluation", "completed", outputs=ev["outputs"])

        xai = run_explainability_stage(ws["id"], {"experiment_id": exps[1]["id"]}, store)
        ar = xai["outputs"]["actual_results"]
        assert len(ar["global_importance"]) >= 3
        assert "local_explanation" in ar and len(ar["local_explanation"]["top_contributions"]) >= 1
        assert "NOT establish causal" in ar["disclaimer"]
        store.upsert_stage_execution(ws["id"], "explainability", "completed", outputs=xai["outputs"])

        rep = run_final_report_stage(ws["id"], {}, store)
        assert "AutoAnalytics Research Report" in rep["outputs"]["actual_results"]["markdown"]
        assert rep["outputs"]["actual_results"]["evidence_grounding"]["grounding_rate"] >= 0.5


def test_regression_clustering_and_forecasting_engines(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        monkeypatch.setattr("backend.engines.dataset_manager.DATASETS_ROOT", os.path.join(tmpdir, "datasets"))
        monkeypatch.setattr("backend.engines.training_engine.EXPERIMENTS_ROOT", os.path.join(tmpdir, "experiments"))

        rng = np.random.default_rng(7)
        # 1. Regression
        df_reg = pd.DataFrame(
            {
                "x1": rng.normal(10, 3, 60),
                "x2": rng.uniform(1, 20, 60),
                "y": lambda d: 0.0,
            }
        )
        df_reg["y"] = 2.5 * df_reg["x1"] - 0.8 * df_reg["x2"] + rng.normal(0, 0.5, 60)
        st_r, ws_r = _setup_workspace(tmpdir, df_reg, "reg_test", "regression", "y")
        tr_r = run_model_training_stage(
            ws_r["id"], {"algorithms": ["Ridge", "XGBRegressor"], "cv_folds": 3}, st_r
        )
        assert all("r2" in e["val_metrics"] for e in tr_r["outputs"]["actual_results"]["experiments"])
        xai_r = run_explainability_stage(ws_r["id"], {}, st_r)
        assert len(xai_r["outputs"]["actual_results"]["error_analysis"]["worst_residuals"]) >= 1

        # 2. Clustering
        df_clu = pd.DataFrame({"a": rng.normal(0, 1, 50), "b": rng.normal(5, 2, 50)})
        st_c, ws_c = _setup_workspace(tmpdir, df_clu, "clu_test", "clustering", None)
        tr_c = run_model_training_stage(ws_c["id"], {"algorithms": ["KMeans", "DBSCAN"]}, st_c)
        ev_c = run_evaluation_stage(ws_c["id"], {}, st_c)
        assert len(ev_c["outputs"]["actual_results"]["leaderboard"]) == 2
        assert "silhouette" in tr_c["outputs"]["actual_results"]["experiments"][0]["val_metrics"]

        # 3. Forecasting
        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        df_fc = pd.DataFrame(
            {
                "date": dates.astype(str),
                "demand": [100 + i * 2 + (i % 4) * 3 for i in range(30)],
            }
        )
        st_f, ws_f = _setup_workspace(tmpdir, df_fc, "fc_test", "forecasting", "demand")
        tr_f = run_model_training_stage(
            ws_f["id"],
            {"algorithms": ["ARIMA", "ExponentialSmoothing"], "date_column": "date"},
            st_f,
        )
        exps_f = tr_f["outputs"]["actual_results"]["experiments"]
        assert all("rmse" in e["val_metrics"] for e in exps_f)
