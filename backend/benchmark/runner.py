"""Benchmark orchestrator: executes DAEval trials, persists runs, and exports CSV/JSON reports."""

from __future__ import annotations

import csv
import io
import json
import os
from datetime import datetime, timezone
from typing import Any

from backend.benchmark.baselines import evaluate_item_with_baseline
from backend.benchmark.daeval_loader import (
    ensure_daeval_metadata,
    ensure_table_csv,
    load_daeval_items,
    select_stratified_daeval_items,
    sync_daeval_dataset,
)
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
    items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run controlled DAEval benchmark trial and persist official + system metrics."""
    if items is None:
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


def run_comparative_study(
    store: PlatformStore,
    total_questions: int = 18,
    seed: int = 42,
    model_name: str = "openai/gpt-oss-120b",
    output_dir: str = "eval_outputs",
) -> dict[str, Any]:
    """Execute controlled comparative study on stratified DAEval questions across:
    1. Baseline A: Simple LLM (schema-only, no Python execution)
    2. Baseline B: Tool-Using ReAct (InfiAgent-style Python loop, STRICT privacy)
    3. Baseline C1: AutoAnalytics Modular Agent (STRICT privacy)
    4. Baseline C2: AutoAnalytics Modular Agent (STANDARD privacy ablation)
    """
    ensure_daeval_metadata()
    items = select_stratified_daeval_items(total=total_questions, seed=seed)
    if not items:
        raise RuntimeError("Failed to select DAEval items.")

    for it in items:
        if it.get("file_name"):
            ensure_table_csv(it["file_name"])
            it["table_cached"] = True

    arms: list[tuple[str, str, PrivacyMode, str]] = [
        ("Baseline A (Simple LLM, Schema-Only)", "simple_llm", "STRICT", f"study_simple_llm_n{len(items)}"),
        ("Baseline B (ReAct Python Tool Agent — InfiAgent-style)", "react_tool", "STRICT", f"study_react_tool_n{len(items)}"),
        ("Baseline C1 (AutoAnalytics Modular, STRICT)", "autoanalytics", "STRICT", f"study_autoanalytics_strict_n{len(items)}"),
        ("Baseline C2 (AutoAnalytics Modular, STANDARD)", "autoanalytics", "STANDARD", f"study_autoanalytics_standard_n{len(items)}"),
    ]

    runs: list[dict[str, Any]] = []
    for label, bname, priv, rname in arms:
        run_rec = run_daeval_benchmark(
            store=store,
            baseline_name=bname,
            run_name=rname,
            privacy_mode=priv,
            model_name=model_name,
            items=items,
        )
        run_rec["arm_label"] = label
        runs.append(run_rec)

    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "daeval_comparative_results.json")
    csv_path = os.path.join(output_dir, "daeval_comparative_summary.csv")

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "InfiAgent-DABench (DAEval official da-dev-questions.jsonl & da-dev-labels.jsonl)",
        "model_name": model_name,
        "seed": seed,
        "total_questions": len(items),
        "question_ids": [it["id"] for it in items],
        "level_counts": {
            lvl: sum(1 for it in items if str(it.get("level", "")).lower() == lvl)
            for lvl in ("easy", "medium", "hard")
        },
        "runs": runs,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "arm_label", "baseline_name", "privacy_mode", "model_name", "total_questions",
            "ABQ", "PASQ", "UASQ", "ge_2_concepts_abq",
            "format_completion_rate", "execution_success_rate", "error_recovery_rate",
            "evidence_grounding_rate", "privacy_compliance_rate",
            "avg_latency_sec", "total_tokens", "avg_tokens_per_question", "failure_taxonomy",
        ])
        for r in runs:
            off = r["metrics"]["official_daeval"]
            sysm = r["metrics"]["system_metrics"]
            w.writerow([
                r["arm_label"], r["baseline_name"], r["privacy_mode"], r["model_name"], r["total_questions"],
                off["ABQ"], off["PASQ"], off["UASQ"], off["ge_2_concepts_abq"],
                sysm["format_completion_rate"], sysm["execution_success_rate"], sysm["error_recovery_rate"],
                sysm["evidence_grounding_rate"], sysm["privacy_compliance_rate"],
                sysm["avg_latency_sec"], sysm["total_tokens"], sysm["avg_tokens_per_question"],
                json.dumps(r["metrics"]["failure_taxonomy"]),
            ])

    return {
        "json_path": json_path,
        "csv_path": csv_path,
        "summary": payload,
    }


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
