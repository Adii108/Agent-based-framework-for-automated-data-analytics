"""End-to-end API integration tests for the AutoAnalytics Experimentation Platform."""

from __future__ import annotations

import os
import tempfile

from fastapi.testclient import TestClient

from backend.main import app


def test_platform_end_to_end_api_lifecycle(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = os.path.join(tmpdir, "api_platform.db")
        monkeypatch.setattr("backend.storage.database.DEFAULT_PLATFORM_DB_PATH", db_file)
        monkeypatch.setattr("backend.storage.database._default_store", None)
        monkeypatch.setattr("backend.engines.dataset_manager.DATASETS_ROOT", os.path.join(tmpdir, "datasets"))
        monkeypatch.setattr("backend.engines.training_engine.EXPERIMENTS_ROOT", os.path.join(tmpdir, "experiments"))

        client = TestClient(app)

        # 1. Create workspace + privacy policy toggle
        r_ws = client.post("/api/workspaces", json={"name": "Biomarker Lab", "privacy_mode": "STRICT"})
        assert r_ws.status_code == 200
        wid = r_ws.json()["id"]

        r_priv = client.post(f"/api/workspaces/{wid}/privacy", json={"mode": "STANDARD"})
        assert r_priv.status_code == 200
        assert r_priv.json()["workspace"]["privacy_mode"] == "STANDARD"

        # 2. Upload generic non-sales dataset A (telemetry/sensor CSV)
        import numpy as np
        import pandas as pd

        rng = np.random.default_rng(42)
        n = 50
        df_a = pd.DataFrame(
            {
                "recorded_at": pd.date_range("2025-01-01", periods=n, freq="D").astype(str),
                "sensor_zone": rng.choice(["North", "South", "East"], n),
                "voltage": rng.normal(220, 5, n),
                "temperature": rng.uniform(20, 45, n),
                "power_output": np.zeros(n),
            }
        )
        df_a["power_output"] = 1.4 * df_a["voltage"] - 0.9 * df_a["temperature"] + rng.normal(0, 2, n)
        csv_a = os.path.join(tmpdir, "sensors.csv")
        df_a.to_csv(csv_a, index=False)

        with open(csv_a, "rb") as f:
            r_up = client.post(
                f"/api/workspaces/{wid}/datasets/upload",
                files={"file": ("sensors.csv", f, "text/csv")},
            )
        assert r_up.status_code == 200, r_up.text
        v1_id = r_up.json()["version"]["id"]
        assert r_up.json()["version"]["version_tag"] == "v1_raw"

        # 3. Data profiling + identification (offline LLM skip for fast deterministic CI)
        r_prof = client.post(f"/api/workspaces/{wid}/stages/data_profiling/run", json={"config": {}})
        assert r_prof.status_code == 200
        assert r_prof.json()["stage"]["status"] == "completed"

        r_id = client.post(
            f"/api/workspaces/{wid}/stages/dataset_identification/run",
            json={"config": {"use_llm": False}},
        )
        assert r_id.status_code == 200

        # 4. Problem Formulation -> HITL pending -> Approve as regression targeting power_output
        r_pf = client.post(
            f"/api/workspaces/{wid}/stages/problem_formulation/run",
            json={"config": {"task_type": "regression", "target_column": "power_output", "confirm_checkpoint": False}},
        )
        assert r_pf.status_code == 200
        assert r_pf.json()["workspace"]["pending_hitl"] is not None

        r_hitl = client.post(
            f"/api/workspaces/{wid}/hitl/approve",
            json={
                "stage_id": "problem_formulation",
                "approved": True,
                "decision": {"task_type": "regression", "target_column": "power_output", "objective": "Predict sensor power output"},
            },
        )
        assert r_hitl.status_code == 200
        assert r_hitl.json()["workspace"]["pending_hitl"] is None

        # 5. Preprocessing (creates v2) + Side-by-side Comparison
        r_prep = client.post(
            f"/api/workspaces/{wid}/stages/preprocessing/run",
            json={"config": {"missing_strategy": "median", "outlier_strategy": "iqr_clip"}},
        )
        assert r_prep.status_code == 200
        r_prep_cmp = client.post(f"/api/workspaces/{wid}/stages/preprocessing/compare", json={"configs": []})
        assert r_prep_cmp.status_code == 200
        assert len(r_prep_cmp.json()["comparison"]["rows"]) == 3

        # 6. Interactive EDA + Feature Engineering
        r_eda = client.post(f"/api/workspaces/{wid}/stages/eda/run", json={"config": {"corr_method": "spearman"}})
        assert r_eda.status_code == 200
        r_feat = client.post(
            f"/api/workspaces/{wid}/stages/feature_engineering/run",
            json={"config": {"extract_date_parts": True, "log_transform_skewed": False}},
        )
        assert r_feat.status_code == 200

        # 7. Algorithm selection & Model training (2 algorithms)
        r_alg = client.post(
            f"/api/workspaces/{wid}/stages/algorithm_selection/run",
            json={"config": {"selected_algorithms": ["Ridge", "RandomForestRegressor"], "cv_folds": 3}},
        )
        assert r_alg.status_code == 200

        r_exp = client.post(
            f"/api/workspaces/{wid}/experiments/run",
            json={"algorithms": ["Ridge", "RandomForestRegressor"], "cv_folds": 3, "random_seed": 42},
        )
        assert r_exp.status_code == 200
        exps = r_exp.json()["experiments"]
        assert len(exps) == 2
        assert all(e["status"] == "completed" for e in exps)

        # 8. Compare experiments + Local SHAP + Report
        r_cmp = client.get(f"/api/workspaces/{wid}/experiments/compare")
        assert r_cmp.status_code == 200
        assert len(r_cmp.json()["leaderboard"]) == 2

        r_xai = client.post(
            f"/api/workspaces/{wid}/explain/local",
            json={"experiment_id": exps[1]["id"], "sample_index": 0},
        )
        assert r_xai.status_code == 200
        assert len(r_xai.json()["global_importance"]) >= 1

        r_rep = client.get(f"/api/workspaces/{wid}/report")
        assert r_rep.status_code == 200
        assert "AutoAnalytics Research Report" in r_rep.json()["markdown"]

        # 9. Context-Aware AI Analyst (propose + execute action)
        r_chat = client.post(
            f"/api/workspaces/{wid}/assistant/chat",
            json={
                "message": "Run EDA with Spearman correlation",
                "active_stage": "eda",
                "execute_action": True,
                "use_llm": False,
            },
        )
        assert r_chat.status_code == 200
        assert r_chat.json()["proposed_action"]["stage_id"] == "eda"
        assert r_chat.json()["action_result"]["ok"] is True

        # 10. Switch back to v1_raw and confirm downstream stages become stale
        r_act = client.post(f"/api/workspaces/{wid}/datasets/versions/{v1_id}/activate")
        assert r_act.status_code == 200
        wf = r_act.json()["workspace"]["workflow"]
        eda_meta = next(s for s in wf if s["stage_id"] == "eda")
        assert eda_meta["stale"] is True

        # 11. Upload Dataset B (clinical binary classification) into SAME workspace and confirm Dataset B flows cleanly end-to-end!
        df_b = pd.DataFrame(
            {
                "marker_1": rng.normal(0, 1, 45),
                "marker_2": rng.uniform(0, 10, 45),
                "diagnosis": rng.choice(["malignant", "benign"], 45),
            }
        )
        csv_b = os.path.join(tmpdir, "clinical_b.csv")
        df_b.to_csv(csv_b, index=False)
        with open(csv_b, "rb") as f:
            r_up2 = client.post(
                f"/api/workspaces/{wid}/datasets/upload",
                files={"file": ("clinical_b.csv", f, "text/csv")},
            )
        assert r_up2.status_code == 200
        # Workflow & target reset for Dataset B
        assert r_up2.json()["workspace"]["task_type"] == "unassigned"
        assert r_up2.json()["workspace"]["target_column"] is None

        # Formulate Dataset B as classification targeting diagnosis, preprocess (must branch from clinical_b, NOT sensors.csv!) & train
        r_pf2 = client.post(
            f"/api/workspaces/{wid}/stages/problem_formulation/run",
            json={"config": {"task_type": "classification", "target_column": "diagnosis", "confirm_checkpoint": True}},
        )
        assert r_pf2.status_code == 200
        r_prep2 = client.post(
            f"/api/workspaces/{wid}/stages/preprocessing/run",
            json={"config": {"missing_strategy": "median"}},
        )
        assert r_prep2.status_code == 200
        assert r_prep2.json()["stage"]["actual_results"]["after_shape"]["cols"] == 3
        r_eda2 = client.post(f"/api/workspaces/{wid}/stages/eda/run", json={"config": {}})
        assert r_eda2.status_code == 200
        assert r_eda2.json()["stage"]["actual_results"]["primary_column"] in ("marker_1", "marker_2")
