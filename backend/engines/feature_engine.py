"""Deterministic, reversible Feature Engineering engine with mutual-info selection."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import PolynomialFeatures

from backend.engines.dataset_manager import load_active_dataframe, save_derived_dataset_version
from backend.storage.database import PlatformStore


def apply_feature_engineering(
    df: pd.DataFrame,
    config: dict[str, Any],
    task_type: str = "descriptive",
    target_column: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create, transform, or select features without mutating target_column."""
    t0 = time.perf_counter()
    work = df.copy()
    before_cols = list(work.columns)

    extract_date_parts = bool(config.get("extract_date_parts", True))
    log_transform_skewed = bool(config.get("log_transform_skewed", False))
    selection_method = config.get("selection_method", "none")
    k_best = int(config.get("k_best", 10))
    poly_degree = int(config.get("polynomial_degree", 1))
    apply_pca = bool(config.get("apply_pca", False))
    pca_components = int(config.get("pca_components", 3))

    added_cols: list[str] = []
    transformed_cols: list[str] = []
    dropped_cols: list[str] = []
    mi_scores: list[dict[str, Any]] = []

    # 1. Extract calendar features from datetime-like columns
    if extract_date_parts:
        for col in list(work.columns):
            if col == target_column:
                continue
            col_l = str(col).lower()
            is_dt = pd.api.types.is_datetime64_any_dtype(work[col]) or (
                work[col].dtype == object and ("date" in col_l or "time" in col_l)
            )
            if is_dt:
                parsed = pd.to_datetime(work[col], errors="coerce")
                if parsed.notna().mean() >= 0.5:
                    for suffix, vals in (
                        ("year", parsed.dt.year),
                        ("month", parsed.dt.month),
                        ("dayofweek", parsed.dt.dayofweek),
                    ):
                        new_name = f"{col}_{suffix}"
                        if new_name not in work.columns:
                            work[new_name] = vals.fillna(-1).astype(int)
                            added_cols.append(new_name)

    # 2. Log1p transform for skewed positive numeric features
    if log_transform_skewed:
        for col in list(work.select_dtypes(include=[np.number]).columns):
            if col == target_column or pd.api.types.is_bool_dtype(work[col]):
                continue
            s = work[col].dropna()
            if len(s) >= 5 and float(s.min()) >= 0 and abs(float(s.skew())) >= 1.0:
                new_col = f"{col}_log1p"
                if new_col not in work.columns:
                    work[new_col] = np.log1p(work[col].fillna(0).clip(lower=0))
                    added_cols.append(new_col)
                    transformed_cols.append(col)

    # 3. Polynomial features (degree == 2, capped at top 4 numeric columns to avoid explosion)
    if poly_degree == 2:
        num_feats = [
            c for c in work.select_dtypes(include=[np.number]).columns
            if c != target_column and not pd.api.types.is_bool_dtype(work[c])
        ][:4]
        if len(num_feats) >= 2:
            poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
            mat = poly.fit_transform(work[num_feats].fillna(0))
            names = poly.get_feature_names_out(num_feats)
            for idx, name in enumerate(names):
                if " " in name:
                    clean_name = name.replace(" ", "_x_")
                    if clean_name not in work.columns:
                        work[clean_name] = mat[:, idx]
                        added_cols.append(clean_name)

    # 4. Compute Mutual Information ranking if supervised target present
    num_feats = [
        c for c in work.select_dtypes(include=[np.number]).columns
        if c != target_column and not pd.api.types.is_bool_dtype(work[c])
    ]
    if target_column and target_column in work.columns and num_feats:
        valid_mask = work[target_column].notna()
        X_mi = work.loc[valid_mask, num_feats].fillna(0)
        y_mi = work.loc[valid_mask, target_column]
        if len(X_mi) >= 5:
            n_nbr = min(3, max(1, len(X_mi) - 1))
            if task_type == "classification" or not pd.api.types.is_numeric_dtype(y_mi):
                y_enc = pd.factorize(y_mi)[0]
                scores = mutual_info_classif(X_mi, y_enc, n_neighbors=n_nbr, random_state=42)
            else:
                scores = mutual_info_regression(X_mi, y_mi.astype(float), n_neighbors=n_nbr, random_state=42)
            for col_name, sc in sorted(zip(num_feats, scores), key=lambda t: t[1], reverse=True):
                mi_scores.append({"feature": str(col_name), "mutual_info": round(float(sc), 5)})

    # 5. Feature selection
    if selection_method == "variance_threshold" and num_feats:
        vt = VarianceThreshold(threshold=1e-5)
        vt.fit(work[num_feats].fillna(0))
        keep_set = {col for col, keep in zip(num_feats, vt.get_support()) if keep}
        for col in num_feats:
            if col not in keep_set:
                work = work.drop(columns=[col])
                dropped_cols.append(col)
    elif selection_method == "mutual_info_kbest" and mi_scores and len(num_feats) > k_best:
        keep_top = {m["feature"] for m in mi_scores[:k_best]}
        for col in num_feats:
            if col not in keep_top:
                work = work.drop(columns=[col])
                dropped_cols.append(col)

    # 6. Optional PCA dimensionality reduction on numeric features (keeps non-numeric + target intact)
    pca_explained: list[float] = []
    if apply_pca:
        pca_feats = [
            c for c in work.select_dtypes(include=[np.number]).columns
            if c != target_column and not pd.api.types.is_bool_dtype(work[c])
        ]
        n_comp = min(max(2, pca_components), len(pca_feats))
        if n_comp >= 2:
            pca = PCA(n_components=n_comp, random_state=42)
            comps = pca.fit_transform(work[pca_feats].fillna(0))
            pca_explained = [round(float(v), 4) for v in pca.explained_variance_ratio_]
            work = work.drop(columns=pca_feats)
            dropped_cols.extend(pca_feats)
            for i in range(n_comp):
                cname = f"pca_comp_{i + 1}"
                work[cname] = comps[:, i]
                added_cols.append(cname)

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    report = {
        "config": {
            "extract_date_parts": extract_date_parts,
            "log_transform_skewed": log_transform_skewed,
            "selection_method": selection_method,
            "k_best": k_best,
            "polynomial_degree": poly_degree,
            "apply_pca": apply_pca,
            "pca_components": pca_components,
        },
        "before_columns_count": len(before_cols),
        "after_columns_count": len(work.columns),
        "added_columns": added_cols,
        "transformed_columns": transformed_cols,
        "dropped_columns": dropped_cols,
        "mutual_info_ranking": mi_scores[:15],
        "pca_explained_variance_ratio": pca_explained,
        "duration_ms": duration_ms,
    }
    return work, report


def run_feature_engineering_stage(
    workspace_id: str, config: dict[str, Any], store: PlatformStore
) -> dict[str, Any]:
    """Stage runner for feature_engineering — saves a derived DatasetVersion."""
    ws = store.get_workspace(workspace_id)
    if not ws:
        raise ValueError("Workspace not found.")
    df, active_ver = load_active_dataframe(store, workspace_id)
    df_feat, report = apply_feature_engineering(
        df,
        config or {},
        task_type=ws.get("task_type", "descriptive"),
        target_column=ws.get("target_column"),
    )
    new_ver = save_derived_dataset_version(
        store=store,
        workspace_id=workspace_id,
        parent_version_id=active_ver["id"],
        df_new=df_feat,
        tag_prefix="feat",
        config=report["config"],
        original_filename=active_ver.get("original_filename", "dataset"),
    )
    report["new_version_id"] = new_ver["id"]
    report["new_version_tag"] = new_ver["version_tag"]
    return {
        "status": "completed",
        "summary": f"{new_ver['version_tag']}: +{len(report['added_columns'])} / -{len(report['dropped_columns'])} cols",
        "outputs": {"actual_results": report},
        "interpretation": (
            f"Feature engineering created `{new_ver['version_tag']}` "
            f"({report['before_columns_count']} -> {report['after_columns_count']} columns; "
            f"added {len(report['added_columns'])}, dropped {len(report['dropped_columns'])})."
        ),
    }


def compare_feature_stage(
    workspace_id: str, configs: list[dict[str, Any]], store: PlatformStore
) -> dict[str, Any]:
    """Compare alternative feature engineering configurations cleanly."""
    ws = store.get_workspace(workspace_id)
    if not ws:
        raise ValueError("Workspace not found.")
    df, _ = load_active_dataframe(store, workspace_id)
    candidate_configs = configs or [
        {"extract_date_parts": True, "log_transform_skewed": False, "selection_method": "none"},
        {"extract_date_parts": True, "log_transform_skewed": True, "selection_method": "mutual_info_kbest", "k_best": 8},
        {"extract_date_parts": True, "polynomial_degree": 2, "selection_method": "variance_threshold"},
    ]
    rows: list[dict[str, Any]] = []
    for idx, cfg in enumerate(candidate_configs):
        _, rep = apply_feature_engineering(
            df,
            cfg,
            task_type=ws.get("task_type", "descriptive"),
            target_column=ws.get("target_column"),
        )
        rows.append(
            {
                "label": f"Feature Set {idx + 1}",
                "config": rep["config"],
                "after_columns_count": rep["after_columns_count"],
                "added_count": len(rep["added_columns"]),
                "dropped_count": len(rep["dropped_columns"]),
                "top_mi_feature": rep["mutual_info_ranking"][0]["feature"] if rep["mutual_info_ranking"] else None,
                "duration_ms": rep["duration_ms"],
            }
        )
    return {
        "rows": rows,
        "interpretation": f"Compared {len(rows)} feature sets across dimensionality and mutual information ranking.",
    }
