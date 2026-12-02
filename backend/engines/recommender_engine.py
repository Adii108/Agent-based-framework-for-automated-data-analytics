"""Task-aware algorithm recommendation engine with transparent trade-offs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from backend.engines.dataset_manager import load_active_dataframe
from backend.llm import invoke_llm, parse_json_response
from backend.state import PrivacyMode
from backend.storage.database import PlatformStore
from backend.tools.privacy import sanitize_data_profile

ALGORITHM_CATALOG: dict[str, list[dict[str, Any]]] = {
    "classification": [
        {
            "id": "LogisticRegression",
            "name": "Logistic Regression",
            "description": "Linear probabilistic classifier using L2 regularization.",
            "why_suitable": "Fast interpretable linear baseline providing well-calibrated probabilities.",
            "pros": ["Fast training", "High interpretability", "Calibrated probabilities"],
            "cons": ["Captures only linear decision boundaries without feature engineering"],
            "compute_cost": "Low",
            "interpretability": "High",
            "requirements": "Numeric/encoded scaled features",
            "recommended_params": {"C": 1.0, "max_iter": 1000},
        },
        {
            "id": "DecisionTreeClassifier",
            "name": "Decision Tree Classifier",
            "description": "Non-parametric rule-based hierarchical partitioning classifier.",
            "why_suitable": "Captures threshold interactions directly without feature scaling.",
            "pros": ["Captures nonlinear thresholds", "Human-readable rules", "Scale-invariant"],
            "cons": ["Prone to overfitting if depth is unconstrained"],
            "compute_cost": "Low",
            "interpretability": "High",
            "requirements": "Clean categorical/numeric features",
            "recommended_params": {"max_depth": 5, "min_samples_leaf": 3},
        },
        {
            "id": "RandomForestClassifier",
            "name": "Random Forest Classifier",
            "description": "Bagged ensemble of decorrelated decision trees.",
            "why_suitable": "Strong variance reduction on noisy tabular data with mixed feature scales.",
            "pros": ["Strong out-of-the-box accuracy", "Handles nonlinear interactions", "Resistant to outliers"],
            "cons": ["Larger memory footprint", "Less transparent than single tree"],
            "compute_cost": "Medium",
            "interpretability": "Medium",
            "requirements": "Tabular numeric/categorical features",
            "recommended_params": {"n_estimators": 120, "max_depth": 8},
        },
        {
            "id": "XGBClassifier",
            "name": "XGBoost Classifier",
            "description": "Regularized gradient-boosted decision tree ensemble.",
            "why_suitable": "Often achieves peak tabular predictive performance by correcting residual errors sequentially.",
            "pros": ["High predictive accuracy", "Built-in L1/L2 tree regularization", "Native TreeSHAP support"],
            "cons": ["Requires tuning to avoid overfitting small datasets"],
            "compute_cost": "Medium",
            "interpretability": "Medium",
            "requirements": "Encoded numeric/categorical features",
            "recommended_params": {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.08},
        },
    ],
    "regression": [
        {
            "id": "LinearRegression",
            "name": "Ordinary Least Squares Regression",
            "description": "Unregularized linear regression minimizing squared residuals.",
            "why_suitable": "Clean baseline for additive linear relationships.",
            "pros": ["Exact closed-form coefficients", "Maximum interpretability", "Instant fit"],
            "cons": ["Sensitive to multicollinearity and extreme outliers"],
            "compute_cost": "Low",
            "interpretability": "High",
            "requirements": "Numeric/encoded features",
            "recommended_params": {},
        },
        {
            "id": "Ridge",
            "name": "Ridge Regression (L2)",
            "description": "Linear regression with L2 coefficient shrinkage.",
            "why_suitable": "Stabilizes weights when correlated predictors or wide feature sets exist.",
            "pros": ["Reduces collinearity variance", "Interpretable weights", "Fast"],
            "cons": ["Assumes linear additive effects"],
            "compute_cost": "Low",
            "interpretability": "High",
            "requirements": "Scaled numeric/encoded features",
            "recommended_params": {"alpha": 1.0},
        },
        {
            "id": "DecisionTreeRegressor",
            "name": "Decision Tree Regressor",
            "description": "Piecewise-constant regression tree.",
            "why_suitable": "Captures nonlinear threshold regimes simply.",
            "pros": ["Nonlinear splits", "No feature scaling needed"],
            "cons": ["Stepwise predictions cannot extrapolate linearly"],
            "compute_cost": "Low",
            "interpretability": "High",
            "requirements": "Tabular features",
            "recommended_params": {"max_depth": 5, "min_samples_leaf": 3},
        },
        {
            "id": "RandomForestRegressor",
            "name": "Random Forest Regressor",
            "description": "Bagged ensemble of regression trees.",
            "why_suitable": "Low-variance nonlinear regressor resilient to noisy predictors.",
            "pros": ["Handles interactions robustly", "Minimal hyperparameter sensitivity"],
            "cons": ["Cannot extrapolate outside training target bounds"],
            "compute_cost": "Medium",
            "interpretability": "Medium",
            "requirements": "Tabular features",
            "recommended_params": {"n_estimators": 120, "max_depth": 8},
        },
        {
            "id": "XGBRegressor",
            "name": "XGBoost Regressor",
            "description": "Gradient-boosted decision trees for continuous targets.",
            "why_suitable": "Excels on structured tabular regression with complex interactions.",
            "pros": ["High accuracy", "Fast TreeSHAP attribution"],
            "cons": ["Can overfit small N if depth/learning_rate too high"],
            "compute_cost": "Medium",
            "interpretability": "Medium",
            "requirements": "Tabular features",
            "recommended_params": {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.08},
        },
    ],
    "clustering": [
        {
            "id": "KMeans",
            "name": "K-Means Clustering",
            "description": "Centroid-based spherical partitioning into K clusters.",
            "why_suitable": "Fast, standard baseline when an approximate cluster count K is desired.",
            "pros": ["Fast O(n*k)", "Clear cluster centroids"],
            "cons": ["Assumes convex/isotropic clusters", "Requires choosing K"],
            "compute_cost": "Low",
            "interpretability": "High",
            "requirements": "Scaled numeric features",
            "recommended_params": {"n_clusters": 3},
        },
        {
            "id": "DBSCAN",
            "name": "DBSCAN Density Clustering",
            "description": "Density-based spatial clustering that flags sparse noise points (-1).",
            "why_suitable": "Discovers arbitrary cluster shapes and isolates anomalies without specifying K.",
            "pros": ["Finds non-spherical clusters", "Automatically labels outliers as noise"],
            "cons": ["Sensitive to eps neighborhood distance and varying densities"],
            "compute_cost": "Low",
            "interpretability": "Medium",
            "requirements": "Scaled numeric features",
            "recommended_params": {"eps": 0.8, "min_samples": 5},
        },
        {
            "id": "AgglomerativeClustering",
            "name": "Agglomerative Hierarchical Clustering",
            "description": "Bottom-up hierarchical linkage clustering.",
            "why_suitable": "Captures nested cluster hierarchy cleanly on small-to-medium datasets.",
            "pros": ["Deterministic linkage structure", "Flexible cluster shapes"],
            "cons": ["Quadratic memory/time on very large N"],
            "compute_cost": "Medium",
            "interpretability": "Medium",
            "requirements": "Scaled numeric features",
            "recommended_params": {"n_clusters": 3, "linkage": "ward"},
        },
    ],
    "forecasting": [
        {
            "id": "ARIMA",
            "name": "ARIMA Time-Series Model",
            "description": "Autoregressive Integrated Moving Average model evaluated on chronological holdout.",
            "why_suitable": "Principled parametric model for stationary or differenced univariate series.",
            "pros": ["Explicit AR/I/MA lag orders", "Confidence intervals"],
            "cons": ["Assumes univariate linear temporal dynamics"],
            "compute_cost": "Medium",
            "interpretability": "High",
            "requirements": "Chronological datetime + numeric target",
            "recommended_params": {"p": 2, "d": 1, "q": 1, "horizon": 14},
        },
        {
            "id": "ExponentialSmoothing",
            "name": "Holt-Winters Exponential Smoothing",
            "description": "Adaptive level and trend exponential smoothing.",
            "why_suitable": "Robust short-horizon baseline that handles level shifts smoothly.",
            "pros": ["Fast fit", "Resilient on shorter time series"],
            "cons": ["Limited without explicit exogenous drivers"],
            "compute_cost": "Low",
            "interpretability": "High",
            "requirements": "Chronological datetime + numeric target",
            "recommended_params": {"trend": "add", "horizon": 14},
        },
    ],
}


def recommend_algorithms(
    task_type: str,
    df: pd.DataFrame,
    profile: dict[str, Any] | None = None,
    privacy_mode: PrivacyMode = "STRICT",
    use_llm: bool = False,
) -> dict[str, Any]:
    """Generate task-specific algorithm recommendations & transparent rationale."""
    candidates = ALGORITHM_CATALOG.get(task_type, [])
    if not candidates:
        return {
            "task_type": task_type,
            "options": [],
            "recommended_algorithms": [],
            "reason": f"Task type '{task_type}' does not use predictive/clustering model training.",
        }

    n_rows = len(df)
    default_selected = [c["id"] for c in candidates[: min(3, len(candidates))]]
    if task_type in ("classification", "regression") and n_rows >= 50:
        # Compare an interpretable linear baseline + tree ensemble + boosting
        ids = [c["id"] for c in candidates]
        default_selected = [x for x in [ids[0], ids[-2], ids[-1]] if x in ids]

    reason = (
        f"Selected {len(default_selected)} complementary algorithms ({', '.join(default_selected)}) "
        f"for `{task_type}` (N={n_rows}) balancing linear interpretability and tree/ensemble capacity."
    )

    if use_llm and profile:
        sanitized = sanitize_data_profile(profile, mode=privacy_mode)
        prompt = (
            f"Task type: {task_type}. Dataset summary: {sanitized['row_count']} rows, "
            f"{sanitized['column_count']} cols.\nCandidates: {[c['id'] for c in candidates]}.\n"
            'Return strict JSON: {"recommended_algorithms": [...], "reason": "..."}.'
        )
        try:
            parsed = parse_json_response(invoke_llm(prompt, temperature=0.0, max_tokens=300))
            valid_ids = {c["id"] for c in candidates}
            rec_list = [a for a in parsed.get("recommended_algorithms", []) if a in valid_ids]
            if rec_list:
                default_selected = rec_list
                reason = str(parsed.get("reason") or reason)
        except Exception:
            pass

    return {
        "task_type": task_type,
        "options": candidates,
        "recommended_algorithms": default_selected,
        "reason": reason,
    }


def inspect_algorithm_selection_stage(
    workspace_id: str, store: PlatformStore
) -> dict[str, Any]:
    ws = store.get_workspace(workspace_id)
    if not ws:
        return {}
    task_type = ws.get("task_type", "descriptive")
    candidates = ALGORITHM_CATALOG.get(task_type, [])
    rec_ids = [c["id"] for c in candidates[: min(3, len(candidates))]]
    if ws.get("active_version_id"):
        try:
            df, ver = load_active_dataframe(store, workspace_id)
            rec = recommend_algorithms(task_type, df, ver.get("profile"), ws.get("privacy_mode", "STRICT"), use_llm=False)
            candidates = rec["options"]
            rec_ids = rec["recommended_algorithms"]
            reason = rec["reason"]
        except Exception:
            reason = "Select candidate algorithms for controlled comparison."
    else:
        reason = "Upload a dataset first."

    return {
        "options": candidates,
        "recommended": {"selected_algorithms": rec_ids, "reason": reason},
        "config_schema": {
            "selected_algorithms": {
                "type": "array",
                "enum": [c["id"] for c in candidates],
                "default": rec_ids,
            },
            "random_seed": {"type": "integer", "default": 42},
            "test_size": {"type": "number", "default": 0.2, "min": 0.1, "max": 0.4},
            "cv_folds": {"type": "integer", "default": 5, "min": 2, "max": 10},
        },
    }


def run_algorithm_selection_stage(
    workspace_id: str, config: dict[str, Any], store: PlatformStore
) -> dict[str, Any]:
    ws = store.get_workspace(workspace_id)
    if not ws:
        raise ValueError("Workspace not found.")
    df, ver = load_active_dataframe(store, workspace_id)
    task_type = ws.get("task_type", "descriptive")
    rec = recommend_algorithms(
        task_type,
        df,
        ver.get("profile"),
        privacy_mode=ws.get("privacy_mode", "STRICT"),
        use_llm=bool((config or {}).get("use_llm", False)),
    )
    valid_ids = {c["id"] for c in rec["options"]}
    chosen = (config or {}).get("selected_algorithms") or rec["recommended_algorithms"]
    chosen = [a for a in chosen if a in valid_ids]
    if not chosen and rec["options"]:
        chosen = rec["recommended_algorithms"]

    hyper_defaults = {
        c["id"]: c.get("recommended_params", {})
        for c in rec["options"]
        if c["id"] in chosen
    }
    return {
        "status": "completed",
        "hitl_approved": True,
        "summary": f"{len(chosen)} algorithm(s): {', '.join(chosen)}",
        "outputs": {
            "actual_results": {
                "task_type": task_type,
                "selected_algorithms": chosen,
                "random_seed": int((config or {}).get("random_seed", 42)),
                "test_size": float((config or {}).get("test_size", 0.2)),
                "cv_folds": int((config or {}).get("cv_folds", 5)),
                "hyperparameters_by_algo": hyper_defaults,
                "reason": rec["reason"],
            }
        },
        "interpretation": f"Approved `{len(chosen)}` candidate algorithm(s) for `{task_type}`: {', '.join(chosen)}. {rec['reason']}",
    }
