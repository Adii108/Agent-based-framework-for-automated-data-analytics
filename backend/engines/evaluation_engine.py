"""Model evaluation, generalization-gap detection, and side-by-side comparison engine."""

from __future__ import annotations

from typing import Any

from backend.storage.database import PlatformStore


def _primary_metric_for_task(task_type: str, requested: str = "auto") -> tuple[str, bool]:
    """Return (metric_key, higher_is_better)."""
    if requested and requested != "auto":
        lower_better = requested in ("mae", "mse", "rmse", "mape", "davies_bouldin")
        return requested, not lower_better
    if task_type == "classification":
        return "f1", True
    if task_type == "regression":
        return "r2", True
    if task_type == "forecasting":
        return "rmse", False
    if task_type == "clustering":
        return "silhouette", True
    return "accuracy", True


def evaluate_workspace_experiments(
    store: PlatformStore,
    workspace_id: str,
    primary_metric: str = "auto",
    experiment_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Compare completed experiments on validation metrics and overfitting gaps."""
    ws = store.get_workspace(workspace_id)
    if not ws:
        raise ValueError("Workspace not found.")
    task_type = ws.get("task_type", "descriptive")
    all_exps = [
        e for e in store.list_experiments(workspace_id)
        if e.get("status") == "completed" and (not experiment_ids or e["id"] in experiment_ids)
    ]
    if not all_exps:
        raise ValueError("No completed experiments found to evaluate.")

    metric_key, higher_is_better = _primary_metric_for_task(task_type, primary_metric)
    leaderboard: list[dict[str, Any]] = []

    for exp in all_exps:
        tr = exp.get("train_metrics") or {}
        va = exp.get("val_metrics") or {}
        cv = exp.get("cv_metrics") or {}
        score = va.get(metric_key)
        tr_score = tr.get(metric_key)
        gap: float | None = None
        overfitting_risk = "low"
        if isinstance(score, (int, float)) and isinstance(tr_score, (int, float)):
            gap = round(float(tr_score - score) if higher_is_better else float(score - tr_score), 4)
            if gap > 0.15:
                overfitting_risk = "high"
            elif gap > 0.07:
                overfitting_risk = "moderate"

        leaderboard.append(
            {
                "experiment_id": exp["id"],
                "algorithm": exp["algorithm"],
                "dataset_version_id": exp["dataset_version_id"],
                "primary_metric": metric_key,
                "val_primary": score,
                "train_primary": tr_score,
                "generalization_gap": gap,
                "overfitting_risk": overfitting_risk,
                "cv_mean": cv.get("mean"),
                "cv_std": cv.get("std"),
                "val_metrics": va,
                "train_metrics": tr,
                "duration_ms": exp["duration_ms"],
                "hyperparameters": exp["hyperparameters"],
            }
        )

    valid_rows = [r for r in leaderboard if isinstance(r["val_primary"], (int, float))]
    if valid_rows:
        valid_rows.sort(key=lambda r: float(r["val_primary"]), reverse=higher_is_better)
        invalid_rows = [r for r in leaderboard if not isinstance(r["val_primary"], (int, float))]
        leaderboard = valid_rows + invalid_rows

    winner = leaderboard[0] if leaderboard else None
    notes: list[str] = []
    if winner:
        notes.append(
            f"Top validation `{metric_key}` achieved by `{winner['algorithm']}` ({winner['val_primary']})."
        )
        if winner.get("overfitting_risk") == "high":
            notes.append(
                f"Warning: `{winner['algorithm']}` shows a high train-vs-validation gap ({winner['generalization_gap']}); consider a simpler/regularized candidate."
            )
        if task_type == "classification" and isinstance(winner["val_metrics"].get("accuracy"), float) and isinstance(winner["val_metrics"].get("f1"), float):
            if winner["val_metrics"]["accuracy"] - winner["val_metrics"]["f1"] > 0.15:
                notes.append("Large gap between Accuracy and F1 indicates class imbalance sensitivity.")

    return {
        "task_type": task_type,
        "primary_metric": metric_key,
        "higher_is_better": higher_is_better,
        "leaderboard": leaderboard,
        "best_experiment_id": winner["experiment_id"] if winner else None,
        "best_algorithm": winner["algorithm"] if winner else None,
        "notes": notes,
    }


def run_evaluation_stage(
    workspace_id: str, config: dict[str, Any], store: PlatformStore
) -> dict[str, Any]:
    res = evaluate_workspace_experiments(
        store,
        workspace_id,
        primary_metric=(config or {}).get("primary_metric", "auto"),
        experiment_ids=(config or {}).get("experiment_ids") or None,
    )
    winner = res["leaderboard"][0]
    return {
        "status": "completed",
        "summary": f"Best: {winner['algorithm']} ({res['primary_metric']}={winner['val_primary']})",
        "outputs": {"actual_results": res},
        "comparison": {"rows": res["leaderboard"], "primary_metric": res["primary_metric"]},
        "interpretation": " ".join(res["notes"]),
    }
