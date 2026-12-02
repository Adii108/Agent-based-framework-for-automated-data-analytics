"""SHAP global/local explainability and worst-error analysis engine."""

from __future__ import annotations

import os
import pickle
from typing import Any

import numpy as np
import shap

from backend.storage.database import PlatformStore


def _extract_shap_values(
    pipeline: Any, X_background: np.ndarray, X_eval: np.ndarray, task_type: str
) -> tuple[np.ndarray, float, str]:
    """Compute real SHAP attributions using TreeExplainer, LinearExplainer, or KernelExplainer."""
    model = pipeline.named_steps["model"]
    method_used = "SHAP"
    base_val = 0.0

    # Tree-based models
    model_name = type(model).__name__
    if any(k in model_name for k in ("Tree", "Forest", "XGB")):
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_eval)
        ev = explainer.expected_value
        method_used = f"TreeExplainer ({model_name})"
    elif any(k in model_name for k in ("Logistic", "Linear", "Ridge")):
        explainer = shap.LinearExplainer(model, X_background)
        sv = explainer.shap_values(X_eval)
        ev = explainer.expected_value
        method_used = f"LinearExplainer ({model_name})"
    else:
        bg = shap.sample(X_background, min(25, len(X_background)), random_state=42)
        fn = model.predict_proba if (task_type == "classification" and hasattr(model, "predict_proba")) else model.predict
        explainer = shap.KernelExplainer(fn, bg)
        sv = explainer.shap_values(X_eval)
        ev = explainer.expected_value
        method_used = f"KernelExplainer ({model_name})"

    # Normalize multi-output / 3D SHAP outputs into 2D (n_samples, n_features)
    if isinstance(sv, list):
        sv_arr = np.asarray(sv[1] if len(sv) > 1 else sv[0], dtype=float)
    else:
        sv_arr = np.asarray(sv, dtype=float)
        if sv_arr.ndim == 3:
            cls_idx = 1 if sv_arr.shape[2] > 1 else 0
            sv_arr = sv_arr[:, :, cls_idx]

    if isinstance(ev, (list, np.ndarray)):
        ev_arr = np.asarray(ev).ravel()
        base_val = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
    else:
        base_val = float(ev)

    return sv_arr, base_val, method_used


def explain_experiment(
    store: PlatformStore,
    workspace_id: str,
    experiment_id: str | None = None,
    sample_index: int = 0,
    max_background: int = 100,
) -> dict[str, Any]:
    """Compute global SHAP importance, local prediction attribution, and error analysis."""
    exps = [e for e in store.list_experiments(workspace_id) if e.get("status") == "completed"]
    if not exps:
        raise ValueError("No completed experiments available to explain.")
    exp = next((e for e in exps if e["id"] == experiment_id), exps[0]) if experiment_id else exps[0]

    artifact_path = exp.get("artifact_path", "")
    if not artifact_path or not os.path.exists(artifact_path):
        raise FileNotFoundError(f"Experiment artifact missing: {artifact_path}")
    with open(artifact_path, "rb") as f:
        bundle = pickle.load(f)

    task_type = bundle["task_type"]
    disclaimer = (
        "SHAP values and feature attributions quantify associational contributions under the trained "
        "model and sample distribution; they do NOT establish causal relationships."
    )

    if task_type == "forecasting":
        residuals = np.asarray(bundle["residuals"], dtype=float)
        worst_idx = np.argsort(np.abs(residuals))[::-1][:5]
        error_cases = [
            {
                "date": bundle["test_dates"][i],
                "actual": round(float(bundle["y_test"][i]), 4),
                "predicted": round(float(bundle["y_pred"][i]), 4),
                "abs_error": round(float(abs(residuals[i])), 4),
            }
            for i in worst_idx
        ]
        return {
            "experiment_id": exp["id"],
            "algorithm": exp["algorithm"],
            "task_type": task_type,
            "method": "Temporal Holdout Residual Diagnostics",
            "global_importance": [],
            "local_explanation": {},
            "error_analysis": {"worst_periods": error_cases, "mean_abs_residual": round(float(np.mean(np.abs(residuals))), 4)},
            "disclaimer": disclaimer,
        }

    if task_type == "clustering":
        X_mat = np.asarray(bundle["X_matrix"], dtype=float)
        feat_names = bundle["feature_names"]
        labels = np.asarray(bundle["labels"])
        global_imp: list[dict[str, Any]] = []
        # Feature variance across clusters as cluster separation driver
        valid_mask = labels != -1
        if valid_mask.any():
            df_m = np.abs(
                np.vstack([X_mat[labels == lbl].mean(axis=0) for lbl in np.unique(labels[valid_mask])])
                - X_mat[valid_mask].mean(axis=0)
            ).mean(axis=0)
            for fname, score in sorted(zip(feat_names, df_m), key=lambda t: t[1], reverse=True)[:12]:
                global_imp.append({"feature": str(fname), "importance": round(float(score), 4)})
        return {
            "experiment_id": exp["id"],
            "algorithm": exp["algorithm"],
            "task_type": task_type,
            "method": "Cluster Centroid Separation Attribution",
            "global_importance": global_imp,
            "local_explanation": {},
            "error_analysis": {"noise_count": int((labels == -1).sum())},
            "disclaimer": disclaimer,
        }

    # Supervised Classification or Regression
    pipeline = bundle["pipeline"]
    prep = pipeline.named_steps["preprocessor"]
    feat_names = [str(f).replace("num__", "").replace("cat__", "") for f in bundle["feature_names_transformed"]]

    X_train_t = np.asarray(prep.transform(bundle["X_train"]), dtype=float)
    X_test_t = np.asarray(prep.transform(bundle["X_test"]), dtype=float)
    bg = X_train_t[: min(max_background, len(X_train_t))]
    ev_slice = X_test_t[: min(max_background, len(X_test_t))]

    sv_arr, base_val, method_used = _extract_shap_values(pipeline, bg, ev_slice, task_type)
    mean_abs = np.mean(np.abs(sv_arr), axis=0)
    mean_signed = np.mean(sv_arr, axis=0)
    global_importance = [
        {
            "feature": feat_names[i],
            "mean_abs_shap": round(float(mean_abs[i]), 5),
            "mean_signed_shap": round(float(mean_signed[i]), 5),
        }
        for i in np.argsort(mean_abs)[::-1][:15]
    ]

    safe_idx = min(max(0, int(sample_index)), len(ev_slice) - 1)
    row_sv = sv_arr[safe_idx]
    local_contribs = [
        {
            "feature": feat_names[i],
            "shap_value": round(float(row_sv[i]), 5),
            "feature_value": round(float(ev_slice[safe_idx, i]), 4),
        }
        for i in np.argsort(np.abs(row_sv))[::-1][:10]
    ]
    local_explanation = {
        "sample_index": safe_idx,
        "dataset_row_index": int(bundle["test_indices"][safe_idx]),
        "base_value": round(base_val, 5),
        "actual": bundle["y_test"][safe_idx],
        "predicted": bundle["y_pred"][safe_idx],
        "top_contributions": local_contribs,
    }

    # Worst-error analysis on validation rows
    y_true = np.asarray(bundle["y_test"])
    y_pred = np.asarray(bundle["y_pred"])
    error_analysis: dict[str, Any] = {}
    if task_type == "regression":
        abs_err = np.abs(y_true.astype(float) - y_pred.astype(float))
        worst = np.argsort(abs_err)[::-1][:5]
        error_analysis["worst_residuals"] = [
            {
                "row_index": int(bundle["test_indices"][i]),
                "actual": round(float(y_true[i]), 4),
                "predicted": round(float(y_pred[i]), 4),
                "abs_error": round(float(abs_err[i]), 4),
            }
            for i in worst
        ]
    else:
        mismatches = np.where(y_true != y_pred)[0]
        error_analysis["misclassified_count"] = int(len(mismatches))
        error_analysis["validation_total"] = int(len(y_true))
        error_analysis["misclassified_samples"] = [
            {
                "row_index": int(bundle["test_indices"][i]),
                "actual": int(y_true[i]) if isinstance(y_true[i], (np.integer, int)) else str(y_true[i]),
                "predicted": int(y_pred[i]) if isinstance(y_pred[i], (np.integer, int)) else str(y_pred[i]),
            }
            for i in mismatches[:5]
        ]

    return {
        "experiment_id": exp["id"],
        "algorithm": exp["algorithm"],
        "task_type": task_type,
        "method": method_used,
        "global_importance": global_importance,
        "local_explanation": local_explanation,
        "error_analysis": error_analysis,
        "disclaimer": disclaimer,
    }


def run_explainability_stage(
    workspace_id: str, config: dict[str, Any], store: PlatformStore
) -> dict[str, Any]:
    res = explain_experiment(
        store=store,
        workspace_id=workspace_id,
        experiment_id=(config or {}).get("experiment_id") or None,
        sample_index=int((config or {}).get("sample_index", 0)),
        max_background=int((config or {}).get("max_background", 100)),
    )
    top_f = res["global_importance"][0]["feature"] if res["global_importance"] else "N/A"
    return {
        "status": "completed",
        "summary": f"{res['method']} (top driver: {top_f})",
        "outputs": {"actual_results": res},
        "interpretation": (
            f"Computed `{res['method']}` for `{res['algorithm']}` (top driver: `{top_f}`). "
            f"{res['disclaimer']}"
        ),
    }
