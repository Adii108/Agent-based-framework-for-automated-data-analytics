"""Benchmark orchestrator: executes DAEval trials, persists runs, and exports CSV/JSON reports."""

from __future__ import annotations

import csv
import io
from typing import Any

from backend.benchmark.baselines import evaluate_item_with_baseline
from backend.benchmark.daeval_loader import ensure_table_csv, load_daeval_items, sync_daeval_dataset
from backend.benchmark.metrics import compute_separated_benchmark_metrics
from backend.config import GROQ_MODEL
from backend.state import PrivacyMode
from backend.storage.database import PlatformStore


def run_daeval_benchmark(
    store: PlatformStore,
    baseline_name: str = "autoanalytics",
    run_name: str = "",
    limit: int = 10,
    level: str | None = None,
    concept: str | None = None,
    privacy_mode: PrivacyMode = "STRICT",
    model_name: str = GROQ_MODEL,
) -> dict[str, Any]:
    """Run controlled DAEval benchmark trial and persist official + system metrics."""
    items = load_daeval_items(limit=limit, level=level, concept=concept)
    if not items:
        sync_daeval_dataset(max_tables=min(limit or 20, 40))
        items = load_daeval_items(limit=limit, level=level, concept=concept)
    if not items:
        raise RuntimeError("No DAEval items loaded. Sync InfiAgent-DABench first.")

    results: list[dict[str, Any]] = []
    for item in items:
        if not item.get("table_cached") and item.get("file_name"):
            ensure_table_csv(item["file_name"])
        results.append(
            evaluate_item_with_baseline(
                item,
                baseline_name=baseline_name,
                privacy_mode=privacy_mode,
                model_name=model_name,
            )
        )

    metrics = compute_separated_benchmark_metrics(results)
    final_name = run_name or f"daeval_{baseline_name}_n{len(results)}"
    saved = store.save_benchmark_run(
        run_name=final_name,
        baseline_name=baseline_name,
        model_name=model_name,
        privacy_mode=privacy_mode,
        total_questions=len(results),
        metrics=metrics,
        results=results,
    )
    return saved


def export_benchmark_run_csv(run_record: dict[str, Any]) -> str:
    """Export per-question benchmark evaluation records as CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "id",
            "file_name",
            "level",
            "concepts",
            "is_exact_abq",
            "failure_category",
            "execution_attempted",
            "execution_success",
            "repair_attempted",
            "evidence_grounded",
            "latency_sec",
            "total_tokens",
            "expected_answers",
            "extracted",
        ]
    )
    for r in run_record.get("results", []):
        writer.writerow(
            [
                r.get("id"),
                r.get("file_name"),
                r.get("level"),
                "|".join(r.get("concepts", [])),
                r.get("is_exact_abq"),
                r.get("failure_category") or "",
                r.get("execution_attempted"),
                r.get("execution_success"),
                r.get("repair_attempted"),
                r.get("evidence_grounded"),
                r.get("latency_sec"),
                r.get("total_tokens"),
                r.get("expected_answers"),
                r.get("extracted"),
            ]
        )
    return buf.getvalue()
