"""Immutable dataset ingestion, versioned snapshots, and statistical quality profiling."""

from __future__ import annotations

import os
import shutil
import time
import uuid
from typing import Any

import numpy as np
import pandas as pd

from backend.storage.database import PlatformStore
from backend.tools.ingestion import load_dataset
from backend.tools.profiler import profile_dataframe

DATASETS_ROOT = os.environ.get(
    "AUTOANALYTICS_DATASETS_DIR",
    os.path.join("data", "datasets"),
)


def _workspace_dataset_dir(workspace_id: str) -> str:
    path = os.path.join(DATASETS_ROOT, workspace_id)
    os.makedirs(path, exist_ok=True)
    return path


def load_version_dataframe(version_record: dict[str, Any]) -> pd.DataFrame:
    """Load a DataFrame from a DatasetVersion record (.pkl or tabular file)."""
    file_path = version_record["file_path"]
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file missing: {file_path}")
    if file_path.endswith(".pkl") or file_path.endswith(".pickle"):
        return pd.read_pickle(file_path)
    return load_dataset(file_path)


def load_active_dataframe(
    store: PlatformStore, workspace_id: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return (DataFrame, active DatasetVersion) for the workspace."""
    ver = store.get_active_dataset_version(workspace_id)
    if not ver:
        raise ValueError("No dataset uploaded or active in this workspace.")
    return load_version_dataframe(ver), ver


def resolve_raw_root_version(
    store: PlatformStore, workspace_id: str
) -> dict[str, Any]:
    """Walk parent_version_id from the active version to its immutable raw upload root."""
    versions = store.list_dataset_versions(workspace_id)
    if not versions:
        raise ValueError("No dataset versions found in this workspace.")
    by_id = {v["id"]: v for v in versions}
    curr = store.get_active_dataset_version(workspace_id) or versions[-1]
    seen: set[str] = set()
    while curr and curr["id"] not in seen:
        seen.add(curr["id"])
        if curr.get("config", {}).get("immutable_raw"):
            return curr
        pid = curr.get("parent_version_id")
        if pid and pid in by_id:
            curr = by_id[pid]
        else:
            break
    raw_candidates = [v for v in versions if v.get("config", {}).get("immutable_raw") or str(v.get("version_tag", "")).endswith("_raw")]
    return raw_candidates[-1] if raw_candidates else curr


def compute_quality_diagnostics(
    df: pd.DataFrame,
    profile: dict[str, Any] | None = None,
    iqr_multiplier: float = 1.5,
    high_cardinality_threshold: int = 50,
) -> dict[str, Any]:
    """Compute deterministic data quality metrics, warnings, skewness, and correlations."""
    prof = profile or profile_dataframe(df)
    row_count = int(len(df))
    col_count = int(len(df.columns))
    dup_count = int(df.duplicated().sum()) if row_count > 0 else 0
    dup_pct = round((dup_count / row_count) * 100.0, 2) if row_count > 0 else 0.0

    total_cells = max(row_count * max(col_count, 1), 1)
    total_nulls = int(df.isnull().sum().sum())
    missing_pct = round((total_nulls / total_cells) * 100.0, 2)

    constant_cols: list[str] = []
    high_card_cols: list[str] = []
    skewed_cols: dict[str, float] = {}
    outlier_summary: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []

    for col in df.columns:
        s = df[col]
        nunique = int(s.nunique(dropna=True))
        if nunique <= 1 and row_count > 0:
            constant_cols.append(str(col))
        if not pd.api.types.is_numeric_dtype(s) and nunique > high_cardinality_threshold:
            high_card_cols.append(str(col))

        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            non_null = s.dropna()
            if len(non_null) >= 4:
                skew_val = float(non_null.skew())
                if abs(skew_val) >= 1.0:
                    skewed_cols[str(col)] = round(skew_val, 3)
                q1 = float(non_null.quantile(0.25))
                q3 = float(non_null.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    lower = q1 - iqr_multiplier * iqr
                    upper = q3 + iqr_multiplier * iqr
                    outliers = int(((non_null < lower) | (non_null > upper)).sum())
                    if outliers > 0:
                        outlier_summary[str(col)] = {
                            "outlier_count": outliers,
                            "outlier_pct": round((outliers / len(non_null)) * 100.0, 2),
                            "lower_fence": round(lower, 4),
                            "upper_fence": round(upper, 4),
                        }

    if dup_count > 0:
        warnings.append(f"{dup_count} exact duplicate row(s) detected ({dup_pct}%).")
    if total_nulls > 0:
        warnings.append(f"{total_nulls} missing cell(s) detected ({missing_pct}% overall).")
    if constant_cols:
        warnings.append(f"Constant/zero-variance column(s): {', '.join(constant_cols)}.")
    if high_card_cols:
        warnings.append(
            f"High-cardinality categorical column(s) (> {high_cardinality_threshold} unique): {', '.join(high_card_cols)}."
        )
    if skewed_cols:
        warnings.append(f"Strongly skewed numeric column(s): {', '.join(skewed_cols.keys())}.")

    # Numeric correlation pairs (|r| >= 0.7)
    num_df = df.select_dtypes(include=[np.number])
    high_corr_pairs: list[dict[str, Any]] = []
    corr_matrix: dict[str, dict[str, float]] = {}
    if num_df.shape[1] >= 2 and len(num_df) >= 3:
        corr = num_df.corr(numeric_only=True).fillna(0.0)
        corr_matrix = {
            str(r): {str(c): round(float(corr.loc[r, c]), 4) for c in corr.columns}
            for r in corr.index
        }
        cols = list(corr.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                val = float(corr.iloc[i, j])
                if abs(val) >= 0.7:
                    high_corr_pairs.append(
                        {"col_a": str(cols[i]), "col_b": str(cols[j]), "correlation": round(val, 4)}
                    )

    return {
        "profile": prof,
        "row_count": row_count,
        "column_count": col_count,
        "duplicate_rows": dup_count,
        "duplicate_pct": dup_pct,
        "total_missing_cells": total_nulls,
        "missing_cell_pct": missing_pct,
        "constant_columns": constant_cols,
        "high_cardinality_columns": high_card_cols,
        "skewed_columns": skewed_cols,
        "outlier_summary": outlier_summary,
        "high_correlation_pairs": high_corr_pairs,
        "correlation_matrix": corr_matrix,
        "warnings": warnings,
    }


def ingest_uploaded_dataset(
    store: PlatformStore,
    workspace_id: str,
    filename: str,
    file_bytes: bytes | None = None,
    source_path: str | None = None,
) -> dict[str, Any]:
    """Store an untouched raw dataset snapshot and create DatasetVersion v1_raw."""
    t0 = time.perf_counter()
    ws_dir = _workspace_dataset_dir(workspace_id)
    safe_name = os.path.basename(filename).replace("..", "")
    raw_filename = f"v1_raw_{uuid.uuid4().hex[:6]}_{safe_name}"
    dest_path = os.path.join(ws_dir, raw_filename)

    if file_bytes is not None:
        with open(dest_path, "wb") as f:
            f.write(file_bytes)
    elif source_path is not None:
        if not os.path.exists(source_path):
            raise FileNotFoundError(f"Source dataset not found: {source_path}")
        shutil.copy2(source_path, dest_path)
    else:
        raise ValueError("Either file_bytes or source_path must be provided.")

    existing = store.list_dataset_versions(workspace_id)
    raw_tag = "v1_raw" if not existing else f"v{len(existing) + 1}_raw"

    df = load_dataset(dest_path)
    prof = profile_dataframe(df, dataset_name=safe_name, dataset_path=dest_path)
    diagnostics = compute_quality_diagnostics(df, prof)

    version = store.save_dataset_version(
        workspace_id=workspace_id,
        version_tag=raw_tag,
        file_path=dest_path,
        original_filename=safe_name,
        row_count=len(df),
        col_count=len(df.columns),
        config={"source": safe_name, "immutable_raw": True},
        profile=prof,
        activate=True,
    )
    store.update_workspace(workspace_id, active_dataset_id=version["id"], active_version_id=version["id"])
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "version": version,
        "profile": prof,
        "diagnostics": diagnostics,
        "duration_ms": duration_ms,
    }


def save_derived_dataset_version(
    store: PlatformStore,
    workspace_id: str,
    parent_version_id: str,
    df_new: pd.DataFrame,
    tag_prefix: str,
    config: dict[str, Any],
    original_filename: str = "",
) -> dict[str, Any]:
    """Save a transformed DataFrame as a new non-destructive DatasetVersion (.pkl)."""
    existing_versions = store.list_dataset_versions(workspace_id)
    next_num = len(existing_versions) + 1
    version_tag = f"v{next_num}_{tag_prefix}"
    ws_dir = _workspace_dataset_dir(workspace_id)
    pkl_path = os.path.join(ws_dir, f"{version_tag}_{uuid.uuid4().hex[:6]}.pkl")
    df_new.to_pickle(pkl_path)

    prof = profile_dataframe(
        df_new,
        dataset_name=original_filename or version_tag,
        dataset_path=pkl_path,
    )
    return store.save_dataset_version(
        workspace_id=workspace_id,
        parent_version_id=parent_version_id,
        version_tag=version_tag,
        file_path=pkl_path,
        original_filename=original_filename,
        row_count=len(df_new),
        col_count=len(df_new.columns),
        config=config,
        profile=prof,
        activate=True,
    )


def _build_local_preview(df: pd.DataFrame, prof: dict[str, Any], max_rows: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    preview_df = df.head(max_rows).copy()
    for col in preview_df.columns:
        preview_df[col] = preview_df[col].apply(
            lambda v: None if pd.isna(v) else (round(float(v), 4) if isinstance(v, (float, np.floating)) else (int(v) if isinstance(v, (int, np.integer)) else str(v)))
        )
    preview_rows = preview_df.to_dict(orient="records")
    cols_meta = prof.get("columns", {})
    col_overview = []
    for col in df.columns:
        cm = cols_meta.get(str(col), {})
        col_overview.append(
            {
                "name": str(col),
                "semantic_type": cm.get("semantic_type", "unknown"),
                "dtype": cm.get("dtype", str(df[col].dtype)),
                "null_count": cm.get("null_count", int(df[col].isnull().sum())),
                "null_percentage": cm.get("null_percentage", 0.0),
                "unique_count": cm.get("unique_count", int(df[col].nunique(dropna=True))),
            }
        )
    return preview_rows, col_overview


def run_dataset_upload_stage(
    workspace_id: str, config: dict[str, Any], store: PlatformStore
) -> dict[str, Any]:
    """Stage runner for dataset_upload verifying the active uploaded raw dataset."""
    ver = store.get_active_dataset_version(workspace_id)
    if not ver:
        raise ValueError("No dataset uploaded yet. Upload a CSV, Excel, or JSON file.")
    df = load_version_dataframe(ver)
    prof = profile_dataframe(
        df,
        dataset_name=ver.get("original_filename", ver["version_tag"]),
        dataset_path=ver["file_path"],
    )
    preview_rows, col_overview = _build_local_preview(df, prof)

    return {
        "status": "completed",
        "summary": f"{ver['version_tag']}: {ver['row_count']} rows x {ver['col_count']} cols",
        "outputs": {
            "actual_results": {
                "version_id": ver["id"],
                "version_tag": ver["version_tag"],
                "filename": ver["original_filename"],
                "row_count": len(df),
                "col_count": len(df.columns),
                "numeric_columns": prof.get("numeric_columns", []),
                "categorical_columns": prof.get("categorical_columns", []),
                "datetime_columns": prof.get("datetime_columns", []),
                "id_columns": prof.get("id_columns", []),
                "column_overview": col_overview,
                "preview_rows": preview_rows,
            }
        },
        "interpretation": (
            f"Loaded `{ver['original_filename']}` as immutable version `{ver['version_tag']}` "
            f"with {len(df)} rows and {len(df.columns)} columns."
        ),
    }


def run_data_profiling_stage(
    workspace_id: str, config: dict[str, Any], store: PlatformStore
) -> dict[str, Any]:
    """Stage runner for data_profiling."""
    df, ver = load_active_dataframe(store, workspace_id)
    iqr_mult = float((config or {}).get("iqr_multiplier", 1.5))
    high_card = int((config or {}).get("high_cardinality_threshold", 50))
    prof = profile_dataframe(df, dataset_name=ver.get("original_filename", ver["version_tag"]), dataset_path=ver["file_path"])
    diag = compute_quality_diagnostics(
        df, prof, iqr_multiplier=iqr_mult, high_cardinality_threshold=high_card
    )
    warn_text = "; ".join(diag["warnings"]) if diag["warnings"] else "No critical quality warnings detected."
    return {
        "status": "completed",
        "summary": f"{diag['row_count']} rows, {diag['missing_cell_pct']}% missing, {diag['duplicate_rows']} dups",
        "outputs": {
            "actual_results": diag,
        },
        "interpretation": (
            f"Deterministic quality audit of `{ver['version_tag']}` ({diag['row_count']} rows x "
            f"{diag['column_count']} cols): {diag['missing_cell_pct']}% missing cells, "
            f"{diag['duplicate_rows']} duplicates, {len(diag['outlier_summary'])} column(s) with IQR outliers. {warn_text}"
        ),
    }
