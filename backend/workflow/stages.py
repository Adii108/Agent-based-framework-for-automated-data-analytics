"""Adaptive workflow stage templates, dependency graph, and 10-section metadata contract."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from typing import Any

from backend.state import PlatformTaskType, StageOutput, WorkflowStage

STAGE_BLUEPRINTS: dict[str, dict[str, Any]] = {
    "dataset_upload": {
        "title": "Dataset Upload",
        "depends_on": [],
        "hitl_required": False,
        "what": "Ingest a tabular dataset (CSV, Excel, JSON) and store an immutable raw snapshot (v1_raw).",
        "why": "Every downstream analytical operation, experiment, and comparison must trace back to an untouched source dataset version.",
        "expected_output": "Dataset file validation, row/column counts, initial version ID (v1_raw), and schema signature.",
        "config_schema": {
            "sample_dataset": {"type": "string", "enum": ["sample_ecommerce.csv", "sales_sample.csv"], "default": ""},
        },
        "options": [
            {
                "id": "upload_csv_excel_json",
                "name": "Upload Local File (CSV / XLSX / JSON)",
                "description": "Upload your own tabular dataset with automatic delimiter and encoding fallback.",
                "pros": ["Preserves original file untouched", "Creates v1_raw lineage"],
                "cons": ["Single-table upload per workspace"],
                "compute_cost": "Minimal",
                "interpretability": "Full",
                "requirements": "Valid CSV, Excel, or JSON file",
                "recommended_params": {},
            },
        ],
    },
    "dataset_identification": {
        "title": "Dataset Identification",
        "depends_on": ["dataset_upload"],
        "hitl_required": False,
        "what": "Inspect schema metadata, temporal coverage, ID columns, cardinality, and privacy-sanitized context to identify the dataset domain and analytical possibilities.",
        "why": "Understanding what entities and signals exist prevents applying wrong domain assumptions (such as forcing churn or forecasting onto unrelated datasets).",
        "expected_output": "Structured Dataset Understanding Report: domain assessment, entity granularity, candidate analytical tasks, potential target variables, and data risks.",
        "config_schema": {
            "privacy_mode": {"type": "string", "enum": ["STRICT", "STANDARD", "FULL"], "default": "STRICT"},
        },
        "options": [
            {
                "id": "hybrid_understanding",
                "name": "Deterministic Signals + LLM Domain Understanding",
                "description": "Extracts statistical structural signals locally and uses privacy-gated LLM reasoning to propose valid analytical directions.",
                "pros": ["Respects privacy tier", "Detects ambiguities instead of guessing"],
                "cons": ["Requires LLM call for semantic domain summary"],
                "compute_cost": "Low",
                "interpretability": "High",
                "requirements": "Active dataset version",
                "recommended_params": {"privacy_mode": "STRICT"},
            },
        ],
    },
    "data_profiling": {
        "title": "Data Profiling & Quality",
        "depends_on": ["dataset_upload"],
        "hitl_required": False,
        "what": "Compute exact column distributions, missingness rates, duplicate rows, cardinality, IQR outlier counts, and numeric correlations.",
        "why": "Quality diagnostics expose missingness, constant columns, skewness, and leakage risks before cleaning or modeling.",
        "expected_output": "Column-level quality table, missing/outlier summary, correlation matrix, and quality warning list.",
        "config_schema": {
            "iqr_multiplier": {"type": "number", "default": 1.5, "min": 1.0, "max": 5.0},
            "high_cardinality_threshold": {"type": "integer", "default": 50, "min": 10, "max": 500},
        },
        "options": [
            {
                "id": "full_statistical_profile",
                "name": "Full Deterministic Quality & Distribution Profile",
                "description": "Computes exact counts, quartiles, skewness, duplicates, and correlation warnings deterministically.",
                "pros": ["100% reproducible", "Zero raw-data leakage to LLMs"],
                "cons": ["Pairwise correlation limited to numeric columns"],
                "compute_cost": "Low",
                "interpretability": "Full",
                "requirements": "Active dataset version",
                "recommended_params": {"iqr_multiplier": 1.5},
            },
        ],
    },
    "problem_formulation": {
        "title": "Problem Formulation",
        "depends_on": ["dataset_identification", "data_profiling"],
        "hitl_required": True,
        "what": "Define the analytical task type, target column (if supervised), evaluation metric priority, and business objective, with human confirmation.",
        "why": "Workflow structure depends on the objective: descriptive analytics skips ML training, while classification, regression, clustering, and forecasting require tailored pipelines and metrics.",
        "expected_output": "Confirmed task specification, selected target column, and adapted downstream workflow stages.",
        "config_schema": {
            "task_type": {"type": "string", "enum": ["descriptive", "classification", "regression", "clustering", "forecasting"], "default": "descriptive"},
            "target_column": {"type": "string", "default": ""},
            "objective": {"type": "string", "default": ""},
            "date_column": {"type": "string", "default": ""},
            "primary_metric": {"type": "string", "default": "auto"},
        },
        "options": [
            {"id": "descriptive", "name": "Descriptive & Diagnostic Analytics", "description": "Explore distributions, segments, KPIs, and statistical relationships without ML modeling.", "pros": ["Fast", "High interpretability", "No overfitting risk"], "cons": ["No predictive generalization"], "compute_cost": "Low", "interpretability": "Full", "requirements": "Any tabular dataset", "recommended_params": {"task_type": "descriptive"}},
            {"id": "classification", "name": "Supervised Classification", "description": "Predict a discrete category or binary outcome with precision/recall/F1/ROC-AUC.", "pros": ["Actionable predictions", "Supports SHAP attribution"], "cons": ["Requires clean labeled target"], "compute_cost": "Medium", "interpretability": "High", "requirements": "Categorical/binary target", "recommended_params": {"task_type": "classification"}},
            {"id": "regression", "name": "Supervised Regression", "description": "Predict a continuous numeric quantity evaluated by MAE, RMSE, and R².", "pros": ["Quantifies magnitude", "Supports SHAP attribution"], "cons": ["Sensitive to outliers/scale"], "compute_cost": "Medium", "interpretability": "High", "requirements": "Numeric continuous target", "recommended_params": {"task_type": "regression"}},
            {"id": "clustering", "name": "Unsupervised Clustering", "description": "Discover natural segments evaluated via Silhouette, Davies-Bouldin, and Calinski-Harabasz.", "pros": ["No target labels needed"], "cons": ["Sensitive to feature scaling"], "compute_cost": "Medium", "interpretability": "Medium", "requirements": ">= 2 numeric features", "recommended_params": {"task_type": "clustering"}},
            {"id": "forecasting", "name": "Time-Series Forecasting", "description": "Predict future values over ordered time steps using temporal holdout evaluation.", "pros": ["Captures trend/seasonality"], "cons": ["Requires ordered date/time column"], "compute_cost": "Medium", "interpretability": "High", "requirements": "Datetime column + numeric target", "recommended_params": {"task_type": "forecasting"}},
        ],
    },
    "preprocessing": {
        "title": "Data Preprocessing",
        "depends_on": ["problem_formulation"],
        "hitl_required": True,
        "what": "Handle missing values, duplicate rows, outliers, categorical encoding, and numeric scaling as a versioned, non-destructive transform.",
        "why": "Imputation, outlier handling, and scaling directly affect variance, bias, and model convergence; testing alternatives reveals dataset sensitivity.",
        "expected_output": "Before/after data quality diagnostics, new dataset version tag, and optional side-by-side comparison across cleaning strategies.",
        "config_schema": {
            "missing_strategy": {"type": "string", "enum": ["median", "mean", "mode", "knn_impute", "drop_rows"], "default": "median"},
            "duplicate_strategy": {"type": "string", "enum": ["keep_first", "drop_all", "ignore"], "default": "keep_first"},
            "outlier_strategy": {"type": "string", "enum": ["iqr_clip", "zscore_filter", "none"], "default": "iqr_clip"},
            "scaling": {"type": "string", "enum": ["none", "standard", "robust", "minmax"], "default": "none"},
            "encoding": {"type": "string", "enum": ["none", "onehot", "ordinal", "frequency"], "default": "none"},
        },
        "options": [
            {"id": "median_iqr_safe", "name": "Median Impute + IQR Clip + Keep First Duplicate", "description": "Robust baseline preserving row count while curbing extreme values.", "pros": ["Resistant to skew", "Minimal row loss"], "cons": ["Clips genuine extremes"], "compute_cost": "Low", "interpretability": "High", "requirements": "Any dataset", "recommended_params": {"missing_strategy": "median", "outlier_strategy": "iqr_clip", "duplicate_strategy": "keep_first"}},
            {"id": "knn_robust", "name": "KNN Imputation + Standard/Robust Prep", "description": "Multivariate imputation for numeric gaps using nearest neighbors.", "pros": ["Preserves multivariate structure"], "cons": ["Slower on large tables"], "compute_cost": "Medium", "interpretability": "Medium", "requirements": ">= 2 numeric features", "recommended_params": {"missing_strategy": "knn_impute", "outlier_strategy": "none", "duplicate_strategy": "keep_first"}},
            {"id": "strict_drop", "name": "Drop Missing Rows + Z-Score Outlier Filter", "description": "Removes incomplete rows and extreme outliers rather than imputing.", "pros": ["No synthetic imputed values"], "cons": ["Can shrink dataset substantially"], "compute_cost": "Low", "interpretability": "High", "requirements": "Low missingness", "recommended_params": {"missing_strategy": "drop_rows", "outlier_strategy": "zscore_filter", "duplicate_strategy": "keep_first"}},
        ],
    },
    "eda": {
        "title": "Exploratory Data Analysis",
        "depends_on": ["preprocessing"],
        "hitl_required": False,
        "what": "Analyze univariate distributions, bivariate relationships, target associations, group-by aggregations, and outlier structure.",
        "why": "Empirical EDA uncovers nonlinear patterns, dominant cohorts, skew, and collinearity before modeling or conclusions.",
        "expected_output": "Interactive distribution charts, correlation heatmap data, group-by tables, and grounded statistical insights.",
        "config_schema": {
            "primary_column": {"type": "string", "default": ""},
            "secondary_column": {"type": "string", "default": ""},
            "group_by": {"type": "string", "default": ""},
            "corr_method": {"type": "string", "enum": ["pearson", "spearman"], "default": "pearson"},
            "bins": {"type": "integer", "default": 12, "min": 5, "max": 40},
        },
        "options": [
            {"id": "pearson_eda", "name": "Full EDA + Pearson Correlation", "description": "Distributions, group-by breakdowns, and linear correlation matrix.", "pros": ["Standard linear relationship check"], "cons": ["Sensitive to extreme skew"], "compute_cost": "Low", "interpretability": "Full", "requirements": "Cleaned or raw dataset", "recommended_params": {"corr_method": "pearson"}},
            {"id": "spearman_eda", "name": "Full EDA + Spearman Rank Correlation", "description": "Monotonic rank correlation robust to heavy tails and non-normality.", "pros": ["Robust to outliers and skew"], "cons": ["Only captures monotonic order"], "compute_cost": "Low", "interpretability": "Full", "requirements": "Numeric features", "recommended_params": {"corr_method": "spearman"}},
        ],
    },
    "feature_engineering": {
        "title": "Feature Engineering",
        "depends_on": ["eda"],
        "hitl_required": False,
        "what": "Transform skewed features, extract calendar components, create polynomial/interaction features, or select informative predictors.",
        "why": "Representation quality often determines model generalization more than algorithm complexity, especially for linear and distance-based models.",
        "expected_output": "Engineered feature set, new dataset version tag, mutual-information/variance ranking, and exact column delta.",
        "config_schema": {
            "extract_date_parts": {"type": "boolean", "default": True},
            "log_transform_skewed": {"type": "boolean", "default": False},
            "selection_method": {"type": "string", "enum": ["none", "variance_threshold", "mutual_info_kbest"], "default": "none"},
            "k_best": {"type": "integer", "default": 10, "min": 2, "max": 50},
            "polynomial_degree": {"type": "integer", "default": 1, "min": 1, "max": 2},
            "apply_pca": {"type": "boolean", "default": False},
            "pca_components": {"type": "integer", "default": 3, "min": 2, "max": 20},
        },
        "options": [
            {"id": "baseline_date_features", "name": "Calendar Extraction Only (Interpretable)", "description": "Extracts year/month/day/dayofweek from datetime columns without opaque transforms.", "pros": ["Preserves domain interpretability"], "cons": ["Does not capture nonlinear interactions"], "compute_cost": "Low", "interpretability": "Full", "requirements": "Active dataset", "recommended_params": {"extract_date_parts": True, "log_transform_skewed": False}},
            {"id": "skew_and_kbest", "name": "Log1p Skew Transform + Mutual Info Selection", "description": "Reduces positive skew and ranks top predictive features.", "pros": ["Helps linear models", "Reduces noise"], "cons": ["Requires positive/zero values for log1p"], "compute_cost": "Low", "interpretability": "High", "requirements": "Supervised target recommended", "recommended_params": {"log_transform_skewed": True, "selection_method": "mutual_info_kbest"}},
        ],
    },
    "algorithm_selection": {
        "title": "Algorithm Selection",
        "depends_on": ["feature_engineering"],
        "hitl_required": True,
        "what": "Review task-appropriate candidate algorithms, trade-offs, assumptions, and hyperparameters, then approve models for controlled comparison.",
        "why": "Different algorithms trade off bias, variance, speed, and interpretability; selecting multiple candidates enables fair empirical benchmarking.",
        "expected_output": "Approved list of candidate algorithms and hyperparameter presets ready for experiment execution.",
        "config_schema": {
            "selected_algorithms": {"type": "array", "default": []},
            "random_seed": {"type": "integer", "default": 42},
            "test_size": {"type": "number", "default": 0.2, "min": 0.1, "max": 0.4},
            "cv_folds": {"type": "integer", "default": 5, "min": 2, "max": 10},
        },
        "options": [],
    },
    "model_training": {
        "title": "Model Training & Execution",
        "depends_on": ["algorithm_selection"],
        "hitl_required": False,
        "what": "Train approved candidate models using leak-free train-only preprocessing pipelines, consistent splits, K-fold CV, and fixed random seeds.",
        "why": "Controlled training on identical splits guarantees valid apples-to-apples comparison across experiments.",
        "expected_output": "Saved experiment records, serialized model artifacts, training durations, and train/validation/CV metrics.",
        "config_schema": {
            "algorithms": {"type": "array", "default": []},
            "random_seed": {"type": "integer", "default": 42},
            "test_size": {"type": "number", "default": 0.2},
            "cv_folds": {"type": "integer", "default": 5},
            "hyperparameters_by_algo": {"type": "object", "default": {}},
        },
        "options": [],
    },
    "evaluation": {
        "title": "Evaluation & Comparison",
        "depends_on": ["model_training"],
        "hitl_required": False,
        "what": "Compare trained models on validation metrics, train-vs-validation generalization gaps, cross-validation variance, confusion matrices / residual plots.",
        "why": "Selecting solely by training score or accuracy hides overfitting, class imbalance blindness, or high variance.",
        "expected_output": "Side-by-side experiment leaderboard, generalization gap flags, diagnostic plots, and evidence-grounded recommendation.",
        "config_schema": {
            "primary_metric": {"type": "string", "default": "auto"},
            "experiment_ids": {"type": "array", "default": []},
        },
        "options": [],
    },
    "explainability": {
        "title": "Explainability & Error Analysis",
        "depends_on": ["evaluation"],
        "hitl_required": False,
        "what": "Compute global and local SHAP feature attributions, analyze worst residuals or misclassifications, and state correlation vs causation boundaries.",
        "why": "Understanding why predictions happen — and where models fail — is essential for scientific rigor and safe deployment.",
        "expected_output": "SHAP global importance, sample local prediction explanations, worst-error cohort table, and causal caveat statement.",
        "config_schema": {
            "experiment_id": {"type": "string", "default": ""},
            "sample_index": {"type": "integer", "default": 0, "min": 0},
            "max_background": {"type": "integer", "default": 100, "min": 20, "max": 500},
        },
        "options": [
            {"id": "shap_global_local", "name": "SHAP Global + Local + Error Cohort Analysis", "description": "Uses exact TreeExplainer/LinearExplainer where supported with permutation fallback.", "pros": ["Model-grounded attributions", "Inspects failure cases"], "cons": ["Associational, not causal"], "compute_cost": "Medium", "interpretability": "High", "requirements": "Trained experiment artifact", "recommended_params": {"sample_index": 0}},
        ],
    },
    "final_report": {
        "title": "Final Findings & Report",
        "depends_on": ["eda"],
        "hitl_required": False,
        "what": "Synthesize all verified workspace outputs, dataset lineage, experiment metrics, SHAP drivers, and limitations into an auditable research report.",
        "why": "Every reported metric must trace back to an executed stage or experiment, flagged by the numerical evidence validator.",
        "expected_output": "Structured JSON + downloadable Markdown research report with verified numbers and explicit limitations.",
        "config_schema": {
            "include_experiments": {"type": "boolean", "default": True},
            "include_explainability": {"type": "boolean", "default": True},
        },
        "options": [
            {"id": "evidence_verified_report", "name": "Evidence-Verified Research Report", "description": "Compiles executed outputs and runs numerical grounding verification.", "pros": ["Auditable", "Flags unsupported claims"], "cons": ["Restricted to executed evidence"], "compute_cost": "Low", "interpretability": "Full", "requirements": "At least EDA or Profiling completed", "recommended_params": {}},
        ],
    },
}

TASK_STAGE_SEQUENCES: dict[str, list[str]] = {
    "unassigned": [
        "dataset_upload",
        "dataset_identification",
        "data_profiling",
        "problem_formulation",
    ],
    "descriptive": [
        "dataset_upload",
        "dataset_identification",
        "data_profiling",
        "problem_formulation",
        "preprocessing",
        "eda",
        "final_report",
    ],
    "classification": [
        "dataset_upload",
        "dataset_identification",
        "data_profiling",
        "problem_formulation",
        "preprocessing",
        "eda",
        "feature_engineering",
        "algorithm_selection",
        "model_training",
        "evaluation",
        "explainability",
        "final_report",
    ],
    "regression": [
        "dataset_upload",
        "dataset_identification",
        "data_profiling",
        "problem_formulation",
        "preprocessing",
        "eda",
        "feature_engineering",
        "algorithm_selection",
        "model_training",
        "evaluation",
        "explainability",
        "final_report",
    ],
    "clustering": [
        "dataset_upload",
        "dataset_identification",
        "data_profiling",
        "problem_formulation",
        "preprocessing",
        "eda",
        "feature_engineering",
        "algorithm_selection",
        "model_training",
        "evaluation",
        "explainability",
        "final_report",
    ],
    "forecasting": [
        "dataset_upload",
        "dataset_identification",
        "data_profiling",
        "problem_formulation",
        "preprocessing",
        "eda",
        "feature_engineering",
        "algorithm_selection",
        "model_training",
        "evaluation",
        "explainability",
        "final_report",
    ],
}


def build_initial_workflow(task_type: PlatformTaskType = "unassigned") -> list[WorkflowStage]:
    """Build an ordered adaptive workflow stage list for the requested task type."""
    seq = TASK_STAGE_SEQUENCES.get(task_type, TASK_STAGE_SEQUENCES["unassigned"])
    stages: list[WorkflowStage] = []
    for idx, sid in enumerate(seq):
        bp = STAGE_BLUEPRINTS[sid]
        deps = list(bp["depends_on"])
        if sid == "final_report" and task_type != "descriptive":
            deps = ["explainability"]
        stages.append(
            {
                "stage_id": sid,
                "title": bp["title"],
                "order": idx + 1,
                "status": "pending",
                "depends_on": deps,
                "stale": False,
                "stale_reason": "",
                "duration_ms": 0.0,
                "summary": "",
                "hitl_required": bool(bp.get("hitl_required", False)),
                "hitl_approved": False,
            }
        )
    return stages


def adapt_workflow_for_task(
    existing_workflow: list[WorkflowStage],
    task_type: PlatformTaskType,
) -> list[WorkflowStage]:
    """Adapt an existing workflow cleanly when the user confirms/changes task_type,
    preserving already completed upstream stage statuses while adapting downstream stages.
    """
    existing_by_id = {s["stage_id"]: deepcopy(s) for s in existing_workflow}
    template = build_initial_workflow(task_type)
    adapted: list[WorkflowStage] = []
    for st in template:
        sid = st["stage_id"]
        if sid in existing_by_id:
            prev = existing_by_id[sid]
            prev["order"] = st["order"]
            prev["depends_on"] = st["depends_on"]
            adapted.append(prev)
        else:
            adapted.append(st)
    # Keep any custom stages inserted dynamically
    template_ids = {s["stage_id"] for s in template}
    for sid, prev in existing_by_id.items():
        if sid not in STAGE_BLUEPRINTS and sid not in template_ids:
            prev["order"] = len(adapted) + 1
            adapted.append(prev)
    return adapted


def insert_custom_stage(
    workflow: list[WorkflowStage],
    stage_id: str,
    title: str,
    depends_on: list[str],
    after_stage_id: str | None = None,
) -> list[WorkflowStage]:
    """Dynamically add a task-specific stage (e.g., imbalance_handling, cohort_analysis)."""
    wf = deepcopy(workflow)
    if any(s["stage_id"] == stage_id for s in wf):
        return wf
    new_stage: WorkflowStage = {
        "stage_id": stage_id,
        "title": title,
        "order": len(wf) + 1,
        "status": "pending",
        "depends_on": list(depends_on),
        "stale": False,
        "stale_reason": "",
        "duration_ms": 0.0,
        "summary": "",
        "hitl_required": False,
        "hitl_approved": False,
    }
    insert_at = len(wf)
    if after_stage_id:
        for i, s in enumerate(wf):
            if s["stage_id"] == after_stage_id:
                insert_at = i + 1
                break
    wf.insert(insert_at, new_stage)
    for i, s in enumerate(wf):
        s["order"] = i + 1
    return wf


def get_downstream_stage_ids(
    workflow: list[WorkflowStage], stage_id: str
) -> list[str]:
    """Compute transitive downstream stage IDs dependent on stage_id."""
    dependents: dict[str, list[str]] = {}
    for st in workflow:
        for dep in st.get("depends_on", []):
            dependents.setdefault(dep, []).append(st["stage_id"])
    visited: list[str] = []
    seen = {stage_id}
    queue: deque[str] = deque([stage_id])
    while queue:
        curr = queue.popleft()
        for child in dependents.get(curr, []):
            if child not in seen:
                seen.add(child)
                visited.append(child)
                queue.append(child)
    return visited


def build_stage_output_template(
    stage_id: str,
    stage_meta: WorkflowStage | None = None,
    execution_record: dict[str, Any] | None = None,
) -> StageOutput:
    """Assemble a 10-section StageOutput contract from blueprint + persisted execution."""
    bp = STAGE_BLUEPRINTS.get(
        stage_id,
        {
            "title": stage_meta.get("title", stage_id) if stage_meta else stage_id,
            "what": "Custom task-driven analytical stage.",
            "why": "Dynamically inserted to support task requirements.",
            "expected_output": "Verified analytical outputs.",
            "config_schema": {},
            "options": [],
        },
    )
    rec = execution_record or {}
    outputs = rec.get("outputs", {})
    default_rec = (
        {"option_id": bp["options"][0]["id"], "reason": bp["options"][0]["description"]}
        if bp.get("options")
        else {}
    )
    return {
        "stage_id": stage_id,
        "title": stage_meta.get("title", bp["title"]) if stage_meta else bp["title"],
        "status": rec.get("status") or (stage_meta.get("status") if stage_meta else "pending"),
        "stale": bool(rec.get("stale", stage_meta.get("stale", False) if stage_meta else False)),
        "stale_reason": rec.get("stale_reason") or (stage_meta.get("stale_reason", "") if stage_meta else ""),
        "duration_ms": float(rec.get("duration_ms", stage_meta.get("duration_ms", 0.0) if stage_meta else 0.0)),
        "updated_at": rec.get("updated_at", ""),
        "what": outputs.get("what") or bp["what"],
        "why": outputs.get("why") or bp["why"],
        "options": outputs.get("options") or bp.get("options", []),
        "recommended": outputs.get("recommended") or default_rec,
        "config_schema": outputs.get("config_schema") or bp.get("config_schema", {}),
        "current_config": rec.get("config", {}),
        "expected_output": outputs.get("expected_output") or bp["expected_output"],
        "actual_results": outputs.get("actual_results", outputs if "actual_results" not in outputs else outputs["actual_results"]),
        "comparison": rec.get("comparison", {}),
        "interpretation": rec.get("interpretation", ""),
    }
