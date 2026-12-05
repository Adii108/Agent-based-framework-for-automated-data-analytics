"""Standalone research CLI for running controlled InfiAgent-DABench (DAEval) comparative studies.

This script is strictly for offline academic benchmarking and comparative evaluation
outside the AutoAnalytics web studio UI.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backend.benchmark.runner import run_comparative_study
from backend.storage.database import PlatformStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled InfiAgent-DABench comparative study.")
    parser.add_argument("--questions", type=int, default=50, help="Stratified number of DAEval questions (max 257).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stratified selection.")
    parser.add_argument("--model", type=str, default="qwen/qwen3.8-27b", help="Groq model identifier.")
    parser.add_argument("--no-standard", action="store_true", help="Skip STANDARD privacy ablation arm.")
    parser.add_argument("--output-dir", type=str, default="eval_outputs", help="Directory for JSON/CSV artifacts.")
    parser.add_argument("--db", type=str, default="data/autoanalytics_platform.db", help="SQLite store path.")
    args = parser.parse_args()

    store = PlatformStore(args.db)
    res = run_comparative_study(
        store=store,
        total_questions=args.questions,
        seed=args.seed,
        model_name=args.model,
        output_dir=args.output_dir,
        include_standard_ablation=not args.no_standard,
    )
    print(f"Saved JSON: {res['json_path']}")
    print(f"Saved CSV:  {res['csv_path']}")
    for r in res["summary"]["runs"]:
        off = r["metrics"]["official_daeval"]
        sysm = r["metrics"]["system_metrics"]
        print(
            f"{r['arm_label']}: ABQ={off['ABQ']} PASQ={off['PASQ']} UASQ={off['UASQ']} "
            f"Exec={sysm['execution_success_rate']} Rec={sysm['error_recovery_rate']} "
            f"Grd={sysm['evidence_grounding_rate']} Lat={sysm['avg_latency_sec']}s"
        )


if __name__ == "__main__":
    main()
