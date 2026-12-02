"""Tests for official InfiAgent-DABench (DAEval) ABQ/PASQ/UASQ scorer, loader, and baselines."""

from __future__ import annotations

import json
import os
import tempfile

from fastapi.testclient import TestClient

from backend.benchmark.metrics import (
    compute_separated_benchmark_metrics,
    evaluate_accuracy_by_question,
    evaluate_accuracy_by_sub_question,
    evaluate_accuracy_proportional_by_sub_question_adjusted,
    evaluate_closed_form_record,
    extract_format,
    is_equal,
)
from backend.benchmark.runner import run_daeval_benchmark
from backend.main import app
from backend.storage.database import PlatformStore


def test_official_eval_closed_form_parity():
    # Exact format extraction
    ext = extract_format("The results are @mean_fare[32.20] and @count[891].")
    assert ext == {"mean_fare": "32.20", "count": "891"}

    # Exact & 1e-6 tolerance numeric equality
    assert is_equal("32.2000001", "32.20") is True
    assert is_equal("32.25", "32.20") is False
    assert is_equal("Southampton", "Southampton") is True

    # Two questions:
    # Q1 has 2 sub-answers -> both right -> ABQ=1, PASQ=1.0, UASQ=2/2
    # Q2 has 2 sub-answers -> 1 right, 1 wrong -> ABQ=0, PASQ=0.5, UASQ=1/2
    r1 = evaluate_closed_form_record("@a[10] @b[2.5]", [["a", "10"], ["b", "2.5"]])
    r2 = evaluate_closed_form_record("@c[5] @d[99]", [["c", "5"], ["d", "100"]])
    records = [
        {**r1, "concepts": ["Summary Statistics"], "expected_keys": ["a", "b"], "execution_attempted": True, "execution_success": True},
        {**r2, "concepts": ["Correlation Analysis", "Outlier Detection"], "expected_keys": ["c", "d"], "execution_attempted": True, "execution_success": False, "repair_attempted": True},
    ]

    assert evaluate_accuracy_by_question(records) == 0.5
    assert evaluate_accuracy_proportional_by_sub_question_adjusted(records) == 0.75
    assert evaluate_accuracy_by_sub_question(records) == 0.75

    sep = compute_separated_benchmark_metrics(records)
    assert sep["official_daeval"]["ABQ"] == 0.5
    assert sep["official_daeval"]["PASQ"] == 0.75
    assert sep["official_daeval"]["UASQ"] == 0.75
    assert sep["official_daeval"]["ge_2_concepts_count"] == 1
    assert sep["system_metrics"]["format_completion_rate"] == 1.0
    assert sep["system_metrics"]["execution_success_rate"] == 0.5


def test_daeval_runner_and_api_with_cached_fixture(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        daeval_dir = os.path.join(tmpdir, "daeval")
        tables_dir = os.path.join(daeval_dir, "tables")
        os.makedirs(tables_dir, exist_ok=True)

        # Write local DAEval fixture CSV, questions.jsonl, labels.jsonl
        with open(os.path.join(tables_dir, "titanic_mini.csv"), "w", encoding="utf-8") as f:
            f.write("PassengerId,Survived,Age,Fare\n1,1,22,7.25\n2,1,38,71.28\n3,0,26,7.92\n4,1,35,53.1\n")

        with open(os.path.join(daeval_dir, "da-dev-questions.jsonl"), "w", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "id": 101,
                        "question": "Calculate the total Fare sum and count of Survived == 1.",
                        "concepts": ["Summary Statistics"],
                        "constraints": "Round to 2 decimals.",
                        "format": "@fare_sum[num] @survived_cnt[int]",
                        "file_name": "titanic_mini.csv",
                        "level": "easy",
                    }
                )
                + "\n"
            )
        with open(os.path.join(daeval_dir, "da-dev-labels.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": 101, "common_answers": [["fare_sum", "139.55"], ["survived_cnt", "3"]]}) + "\n")

        monkeypatch.setattr("backend.benchmark.daeval_loader.DAEVAL_CACHE_DIR", daeval_dir)
        monkeypatch.setattr("backend.storage.database.DEFAULT_PLATFORM_DB_PATH", os.path.join(tmpdir, "bench.db"))
        monkeypatch.setattr("backend.storage.database._default_store", None)

        # Stub LLM in baselines + code_generator for deterministic zero-quota CI test
        monkeypatch.setattr(
            "backend.benchmark.baselines.invoke_llm",
            lambda *a, **k: "@fare_sum[139.55] @survived_cnt[3]",
        )
        monkeypatch.setattr(
            "backend.benchmark.baselines.generate_python_code",
            lambda **k: "result = {'fare_sum': round(float(df['Fare'].sum()), 2), 'survived_cnt': int((df['Survived'] == 1).sum())}\nprint(result)",
        )

        store = PlatformStore(os.path.join(tmpdir, "bench_direct.db"))
        run_res = run_daeval_benchmark(store, baseline_name="autoanalytics", limit=1)
        assert run_res["metrics"]["official_daeval"]["ABQ"] == 1.0
        assert run_res["metrics"]["official_daeval"]["PASQ"] == 1.0
        assert run_res["metrics"]["system_metrics"]["execution_success_rate"] == 1.0

        # Also test API routes
        client = TestClient(app)
        r_q = client.get("/api/benchmark/daeval/questions?limit=5")
        assert r_q.status_code == 200
        assert r_q.json()["total"] == 1

        r_run = client.post("/api/benchmark/run", json={"baseline_name": "autoanalytics", "limit": 1})
        assert r_run.status_code == 200
        run_id = r_run.json()["id"]
        assert r_run.json()["metrics"]["official_daeval"]["ABQ"] == 1.0

        r_exp = client.get(f"/api/benchmark/runs/{run_id}/export?fmt=csv")
        assert r_exp.status_code == 200
        assert "titanic_mini.csv" in r_exp.text
