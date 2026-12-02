"""Non-destructive, versioned preprocessing engine with multi-strategy comparison."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder, RobustScaler, StandardScaler

from backend.engines.dataset_manager import (
    compute_quality_diagnostics,
    load_active_dataframe,
    save_derived_dataset_version,
)
from backend.storage.database import PlatformStore


def apply_preprocessing(
    df: pd.DataFrame,
    config: dict[str, Any],
    target_column: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply configurable cleaning, outlier handling, encoding, and scaling without mutating input df."""
    t0 = time.perf_counter()
    work = df.copy()
    before_rows, before_cols = work.shape
    before_nulls = int(work.isnull().sum().sum())
    before_dups = int(work.duplicated().sum())

    missing_strategy = config.get("missing_strategy", "median")
    dup_strategy = config.get("duplicate_strategy", "keep_first")
    outlier_strategy = config.get("outlier_strategy", "iqr_clip")
    encoding = config.get("encoding", "none")
    scaling = config.get("scaling", "none")

    actions: list[str] = []

    # 1. Duplicate handling
    if dup_strategy == "keep_first" and before_dups > 0:
        work = work.drop_duplicates(keep="first")
        actions.append(f"Dropped {before_rows - len(work)} duplicate row(s) (keep_first).")
    elif dup_strategy == "drop_all" and before_dups > 0:
        work = work.drop_duplicates(keep=False)
        actions.append(f"Removed all {before_rows - len(work)} duplicate occurrences (drop_all).")

    # 2. Missing value handling
    nulls_before = int(work.isnull().sum().sum())
    if nulls_before > 0:
        if missing_strategy == "drop_rows":
            work = work.dropna()
            actions.append(f"Dropped rows with missing values ({nulls_before} missing cells cleared).")
        elif missing_strategy == "knn_impute":
            num_cols = [
                c for c in work.select_dtypes(include=[np.number]).columns
                if c != target_column and work[c].notna().any()
            ]
            if num_cols:
                n_neighbors = min(5, max(1, len(work) - 1))
                imputer = KNNImputer(n_neighbors=n_neighbors)
                work[num_cols] = imputer.fit_transform(work[num_cols])
                actions.append(f"Applied KNNImputer (k={n_neighbors}) to {len(num_cols)} numeric column(s).")
            for col in work.columns:
                if work[col].isnull().any():
                    mode_vals = work[col].mode(dropna=True)
                    work[col] = work[col].fillna(mode_vals.iloc[0] if len(mode_vals) > 0 else "Unknown")
        else:
            for col in work.columns:
                if not work[col].isnull().any():
                    continue
                if pd.api.types.is_numeric_dtype(work[col]) and not pd.api.types.is_bool_dtype(work[col]):
                    if missing_strategy == "mean":
                        fill_val = work[col].mean()
                    elif missing_strategy == "mode":
                        m = work[col].mode(dropna=True)
                        fill_val = m.iloc[0] if len(m) > 0 else 0
                    else:
                        fill_val = work[col].median()
                    work[col] = work[col].fillna(0 if pd.isna(fill_val) else fill_val)
                else:
                    m = work[col].mode(dropna=True)
                    work[col] = work[col].fillna(m.iloc[0] if len(m) > 0 else "Unknown")
            actions.append(f"Imputed {nulls_before} missing cell(s) using `{missing_strategy}` strategy.")

    # 3. Outlier handling (never modify target_column)
    num_feature_cols = [
        c for c in work.select_dtypes(include=[np.number]).columns
        if not pd.api.types.is_bool_dtype(work[c]) and c != target_column
    ]
    outliers_affected = 0
    if outlier_strategy == "iqr_clip" and len(work) >= 4:
        for col in num_feature_cols:
            s = work[col]
            q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
            iqr = q3 - q1
            if iqr > 0:
                lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                cnt = int(((s < lower) | (s > upper)).sum())
                if cnt > 0:
                    work[col] = s.clip(lower=lower, upper=upper)
                    outliers_affected += cnt
        actions.append(f"IQR-clipped {outliers_affected} extreme cell(s) across {len(num_feature_cols)} numeric features.")
    elif outlier_strategy == "zscore_filter" and len(work) >= 6 and num_feature_cols:
        mask = pd.Series(True, index=work.index)
        for col in num_feature_cols:
            std = float(work[col].std())
            if std > 0:
                z = (work[col] - work[col].mean()).abs() / std
                mask &= z <= 3.0
        removed = int((~mask).sum())
        if removed > 0 and mask.sum() >= 5:
            work = work.loc[mask].copy()
            outliers_affected = removed
            actions.append(f"Filtered {removed} row(s) exceeding |z| > 3.0.")

    # 4. Optional categorical encoding (skip datetime, target, and unique IDs)
    cat_cols = [
        c for c in work.select_dtypes(include=["object", "category"]).columns
        if c != target_column and work[c].nunique(dropna=True) <= 25
    ]
    if encoding != "none" and cat_cols:
        if encoding == "onehot":
            work = pd.get_dummies(work, columns=cat_cols, drop_first=False, dtype=int)
            actions.append(f"One-hot encoded {len(cat_cols)} low-cardinality categorical column(s).")
        elif encoding == "ordinal":
            enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            work[cat_cols] = enc.fit_transform(work[cat_cols].astype(str))
            actions.append(f"Ordinal encoded {len(cat_cols)} categorical column(s).")
        elif encoding == "frequency":
            for col in cat_cols:
                freqs = work[col].value_counts(normalize=True)
                work[col] = work[col].map(freqs).astype(float)
            actions.append(f"Frequency encoded {len(cat_cols)} categorical column(s).")

    # 5. Optional numeric scaling (exclude target column)
    scale_cols = [
        c for c in work.select_dtypes(include=[np.number]).columns
        if not pd.api.types.is_bool_dtype(work[c]) and c != target_column and work[c].nunique(dropna=True) > 2
    ]
    if scaling != "none" and scale_cols and len(work) > 1:
        scaler_map = {
            "standard": StandardScaler(),
            "robust": RobustScaler(),
            "minmax": MinMaxScaler(),
        }
        scaler = scaler_map.get(scaling)
        if scaler is not None:
            work[scale_cols] = scaler.fit_transform(work[scale_cols])
            actions.append(f"Applied `{scaling}` scaling to {len(scale_cols)} numeric column(s).")

    work = work.reset_index(drop=True)
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    after_rows, after_cols = work.shape
    after_nulls = int(work.isnull().sum().sum())

    report = {
        "config": {
            "missing_strategy": missing_strategy,
            "duplicate_strategy": dup_strategy,
            "outlier_strategy": outlier_strategy,
            "encoding": encoding,
            "scaling": scaling,
        },
        "before_shape": {"rows": before_rows, "cols": before_cols},
        "after_shape": {"rows": after_rows, "cols": after_cols},
        "rows_retained_pct": round((after_rows / max(before_rows, 1)) * 100.0, 2),
        "before_missing_cells": before_nulls,
        "after_missing_cells": after_nulls,
        "before_duplicate_rows": before_dups,
        "after_duplicate_rows": int(work.duplicated().sum()) if len(work) else 0,
        "outliers_affected": outliers_affected,
        "actions": actions or ["No modifications needed under selected configuration."],
        "duration_ms": duration_ms,
    }
    return work, report


def run_preprocessing_stage(
    workspace_id: str, config: dict[str, Any], store: PlatformStore
) -> dict[str, Any]:
    """Stage runner for preprocessing — creates a new versioned dataset snapshot."""
    ws = store.get_workspace(workspace_id)
    if not ws:
        raise ValueError("Workspace not found.")
    df, active_ver = load_active_dataframe(store, workspace_id)

    # Always branch preprocessing from v1_raw when re-running preprocessing so strategies remain independent!
    versions = store.list_dataset_versions(workspace_id)
    raw_ver = next((v for v in versions if v.get("version_tag") == "v1_raw"), active_ver)
    df_source, _ = (
        (df, active_ver)
        if raw_ver["id"] == active_ver["id"]
        else (load_active_dataframe(store, workspace_id)[0], active_ver)
    )
    if raw_ver["id"] != active_ver["id"]:
        from backend.engines.dataset_manager import load_version_dataframe
        df_source = load_version_dataframe(raw_ver)

    target_col = ws.get("target_column")
    df_clean, report = apply_preprocessing(df_source, config or {}, target_column=target_col)
    tag_suffix = f"prep_{report['config']['missing_strategy']}_{report['config']['outlier_strategy']}"
    new_ver = save_derived_dataset_version(
        store=store,
        workspace_id=workspace_id,
        parent_version_id=raw_ver["id"],
        df_new=df_clean,
        tag_prefix=tag_suffix,
        config=report["config"],
        original_filename=raw_ver.get("original_filename", "dataset"),
    )
    after_diag = compute_quality_diagnostics(df_clean, new_ver.get("profile"))
    report["new_version_id"] = new_ver["id"]
    report["new_version_tag"] = new_ver["version_tag"]
    report["source_version_tag"] = raw_ver["version_tag"]
    report["post_quality_warnings"] = after_diag["warnings"]

    return {
        "status": "completed",
        "hitl_approved": True,
        "summary": f"{new_ver['version_tag']}: {report['after_shape']['rows']} rows ({report['rows_retained_pct']}% kept)",
        "outputs": {"actual_results": report},
        "interpretation": (
            f"Preprocessed `{raw_ver['version_tag']}` into `{new_ver['version_tag']}` "
            f"({report['before_shape']['rows']} -> {report['after_shape']['rows']} rows, "
            f"{report['before_missing_cells']} -> {report['after_missing_cells']} missing cells). "
            + " ".join(report["actions"])
        ),
    }


def compare_preprocessing_stage(
    workspace_id: str, configs: list[dict[str, Any]], store: PlatformStore
) -> dict[str, Any]:
    """Run multiple preprocessing strategies non-destructively side-by-side."""
    ws = store.get_workspace(workspace_id)
    if not ws:
        raise ValueError("Workspace not found.")
    versions = store.list_dataset_versions(workspace_id)
    raw_ver = next((v for v in versions if v.get("version_tag") == "v1_raw"), None)
    if raw_ver:
        from backend.engines.dataset_manager import load_version_dataframe
        df_source = load_version_dataframe(raw_ver)
    else:
        df_source, _ = load_active_dataframe(store, workspace_id)

    target_col = ws.get("target_column")
    candidate_configs = configs or [
        {"missing_strategy": "median", "duplicate_strategy": "keep_first", "outlier_strategy": "iqr_clip", "scaling": "none"},
        {"missing_strategy": "knn_impute", "duplicate_strategy": "keep_first", "outlier_strategy": "none", "scaling": "robust"},
        {"missing_strategy": "drop_rows", "duplicate_strategy": "keep_first", "outlier_strategy": "zscore_filter", "scaling": "none"},
    ]

    rows: list[dict[str, Any]] = []
    for idx, cfg in enumerate(candidate_configs):
        _, rep = apply_preprocessing(df_source, cfg, target_column=target_col)
        rows.append(
            {
                "label": f"Option {idx + 1}: {rep['config']['missing_strategy']} + {rep['config']['outlier_strategy']}",
                "config": rep["config"],
                "rows_after": rep["after_shape"]["rows"],
                "cols_after": rep["after_shape"]["cols"],
                "rows_retained_pct": rep["rows_retained_pct"],
                "missing_remaining": rep["after_missing_cells"],
                "outliers_affected": rep["outliers_affected"],
                "duration_ms": rep["duration_ms"],
            }
        )

    best = max(rows, key=lambda r: (r["missing_remaining"] == 0, r["rows_retained_pct"], -r["duration_ms"]))
    return {
        "rows": rows,
        "recommended_label": best["label"],
        "interpretation": (
            f"Compared {len(rows)} preprocessing strategies on `{raw_ver['version_tag'] if raw_ver else 'active'}`. "
            f"`{best['label']}` achieves {best['rows_retained_pct']}% row retention with {best['missing_remaining']} remaining missing cells."
        ),
    }
