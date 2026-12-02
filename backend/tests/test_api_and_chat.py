"""Integration tests for FastAPI endpoints, privacy controls, subprocess sandbox, and AI chat."""

import os
import sys
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from backend.main import app
from backend.tools.sandbox import execute_sandboxed_code, validate_code_safety
from backend.agents.evidence_validator import verify_narrative_numbers


DATA_PATH = os.path.join("data", "sample_ecommerce.csv")
SALES_SAMPLE_PATH = os.path.join("data", "uploads", "sales_sample.csv")


def test_sandbox_timeout_and_security():
    """Verify subprocess timeout enforcement and dunder attribute blocking."""
    df = pd.DataFrame({"a": [1, 2, 3]})

    # Dunder escape blocked by AST validator
    safe, violations = validate_code_safety("x = ().__class__.__bases__[0]")
    assert safe is False
    assert any("dunder" in v.lower() for v in violations)

    # Infinite loop terminated cleanly by subprocess timeout
    rec = execute_sandboxed_code("while True:\n    pass", df, timeout_sec=2.0, use_subprocess=True)
    assert rec["success"] is False
    assert "TimeoutError" in (rec["error_message"] or "")


def test_narrative_numeric_verification():
    """Verify numerical grounding checks detect fabricated numbers."""
    evidence = [
        {"id": "e1", "claim": "Total revenue is 35116713.88", "metric_name": "total_revenue", "metric_value": 35116713.88}
    ]
    ok = verify_narrative_numbers("Total revenue reached 35,116,713.88 across all regions.", evidence)
    assert ok["grounded"] is True

    bad = verify_narrative_numbers("Total revenue reached 99,999,999.00 across all regions.", evidence)
    assert bad["grounded"] is False
    assert len(bad["unverified_numbers"]) >= 1


def test_api_health_privacy_upload_and_chat():
    """End-to-end API flow: health, privacy toggle, upload, results, SQL, explain, and AI chat."""
    client = TestClient(app)
    sid = "pytest_sess"

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "healthy"

    # Privacy toggle
    r_priv = client.post("/privacy", json={"mode": "STANDARD", "conversation_id": sid})
    assert r_priv.status_code == 200
    assert r_priv.json()["privacy_mode"] == "STANDARD"

    r_priv_strict = client.post("/privacy", json={"mode": "STRICT", "conversation_id": sid})
    assert r_priv_strict.status_code == 200
    assert r_priv_strict.json()["privacy_mode"] == "STRICT"

    # Upload CSV if sample fixture exists
    if not os.path.exists(DATA_PATH):
        pytest.skip("Optional legacy sample fixture removed")
    with open(DATA_PATH, "rb") as f:
        r_up = client.post(
            f"/upload?conversation_id={sid}",
            files={"file": ("sample_ecommerce.csv", f, "text/csv")},
        )
    assert r_up.status_code == 200, r_up.text
    up_data = r_up.json()
    assert up_data["status"] == "success"
    assert up_data["eda_available"] is True
    assert "churn_summary" in up_data
    assert up_data["churn_summary"]["model_accuracy"] < 0.99  # Leak-free temporal split

    # Results respect STRICT privacy
    r_res = client.get(f"/results?conversation_id={sid}")
    assert r_res.status_code == 200
    res_data = r_res.json()
    assert res_data["privacy_mode"] == "STRICT"
    assert res_data["prediction_results"]["forecast"]["model_info"]["order"] != "LinearTrendFallback"

    # Direct SQL query
    r_sql = client.post(
        "/query",
        json={
            "sql": "SELECT product_category, ROUND(SUM(revenue), 2) AS total_rev FROM transactions GROUP BY product_category ORDER BY total_rev DESC;",
            "conversation_id": sid,
        },
    )
    assert r_sql.status_code == 200
    assert r_sql.json()["success"] is True
    assert len(r_sql.json()["data"]) == 5

    # Customer SHAP explain
    top_cust = res_data["prediction_results"]["churn"]["predictions"][0]["customer_id"]
    r_exp = client.post("/explain", json={"customer_id": top_cust, "conversation_id": sid})
    assert r_exp.status_code == 200
    assert len(r_exp.json()["top_factors"]) > 0

    # AI Chat (SQL query path)
    r_chat_sql = client.post(
        "/chat",
        json={"message": "What is the total revenue by product category?", "conversation_id": sid},
    )
    assert r_chat_sql.status_code == 200, r_chat_sql.text
    chat_sql = r_chat_sql.json()
    assert len(chat_sql["answer"]) > 10
    assert chat_sql["analysis_details"]["resource_usage"]["llm_calls"] >= 1

    # AI Chat (Deep Research Python path)
    r_chat_py = client.post(
        "/chat",
        json={
            "message": "Compute the correlation between quantity and revenue.",
            "conversation_id": sid,
            "use_research": True,
        },
    )
    assert r_chat_py.status_code == 200, r_chat_py.text
    chat_py = r_chat_py.json()
    assert chat_py["intent"] == "python_analysis"
    assert chat_py["analysis_details"]["python_code"]
    assert len(chat_py["evidence"]) >= 1

    # Cleanup session DB file created during test
    sess_db = os.path.join("data", f"analytics_{sid}.db")
    if os.path.exists(sess_db):
        os.remove(sess_db)


def test_upload_alternate_schema_sales_sample():
    """Verify uploading a dataset with different column conventions does not crash."""
    if not os.path.exists(SALES_SAMPLE_PATH):
        pytest.skip("sales_sample.csv not present")
    client = TestClient(app)
    sid = "pytest_sales"
    with open(SALES_SAMPLE_PATH, "rb") as f:
        r_up = client.post(
            f"/upload?conversation_id={sid}",
            files={"file": ("sales_sample.csv", f, "text/csv")},
        )
    assert r_up.status_code == 200, r_up.text
    assert r_up.json()["eda_available"] is True

    sess_db = os.path.join("data", f"analytics_{sid}.db")
    if os.path.exists(sess_db):
        os.remove(sess_db)
