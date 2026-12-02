"""Interactive Exploratory Data Analysis (EDA) engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from backend.engines.dataset_manager import load_active_dataframe
from backend.storage.database import PlatformStore


def _compute_numeric_histogram(series: pd.Series, bins: int = 12) -> dict[str, Any]:
    clean = series.dropna().astype(float)
    if len(clean) == 0:
        return {"labels": [], "counts": [], "summary": {}}
    counts, edges = np.histogram(clean, bins=min(max(bins, 4), max(len(clean.unique()), 4)))
    labels = [f"{round(float(edges[i]), 2)}–{round(float(edges[i + 1]), 2)}" for i in range(len(counts))]
    return {
        "labels": labels,
        "counts": [int(c) for c in counts],
        "summary": {
            "count": int(len(clean)),
            "mean": round(float(clean.mean()), 4),
            "median": round(float(clean.median()), 4),
            "std": round(float(clean.std()), 4) if len(clean) > 1 else 0.0,
            "skew": round(float(clean.skew()), 4) if len(clean) > 2 else 0.0,
            "min": round(float(clean.min()), 4),
            "max": round(float(clean.max()), 4),
        },
    }


def _compute_categorical_bars(series: pd.Series, top_n: int = 12) -> dict[str, Any]:
    vc = series.fillna("Missing").astype(str).value_counts().head(top_n)
    return {
        "labels": [str(k) for k in vc.index.tolist()],
        "counts": [int(v) for v in vc.values.tolist()],
        "unique_total": int(series.nunique(dropna=True)),
    }


def compute_interactive_eda(
    df: pd.DataFrame,
    primary_column: str = "",
    secondary_column: str = "",
    group_by: str = "",
    corr_method: str = "pearson",
    bins: int = 12,
    target_column: str | None = None,
) -> dict[str, Any]:
    """Compute univariate, bivariate, group-by, correlation, and outlier EDA payloads."""
    num_cols = [
        str(c) for c in df.select_dtypes(include=[np.number]).columns
        if not pd.api.types.is_bool_dtype(df[c])
    ]
    cat_cols = [str(c) for c in df.select_dtypes(include=["object", "category", "bool"]).columns]

    if not primary_column or primary_column not in df.columns:
        primary_column = num_cols[0] if num_cols else (str(df.columns[0]) if len(df.columns) else "")
    if not secondary_column or secondary_column not in df.columns:
        other_nums = [c for c in num_cols if c != primary_column]
        secondary_column = target_column if (target_column and target_column in df.columns and target_column != primary_column) else (other_nums[0] if other_nums else "")
    if not group_by or group_by not in df.columns:
        group_candidates = [c for c in cat_cols if 2 <= df[c].nunique(dropna=True) <= 15]
        group_by = group_candidates[0] if group_candidates else ""

    # 1. Univariate distribution for primary_column
    univariate: dict[str, Any] = {"column": primary_column}
    if primary_column:
        if primary_column in num_cols:
            univariate["kind"] = "histogram"
            univariate.update(_compute_numeric_histogram(df[primary_column], bins=bins))
        else:
            univariate["kind"] = "bar"
            univariate.update(_compute_categorical_bars(df[primary_column]))

    # 2. Group-by aggregation
    groupby_table: list[dict[str, Any]] = []
    if group_by and primary_column and primary_column in num_cols and group_by != primary_column:
        grouped = (
            df.groupby(group_by, dropna=False)[primary_column]
            .agg(["count", "mean", "median", "sum"])
            .sort_values("mean", ascending=False)
            .head(12)
        )
        for idx, row in grouped.iterrows():
            groupby_table.append(
                {
                    "group": str(idx),
                    "count": int(row["count"]),
                    "mean": round(float(row["mean"]), 4) if pd.notna(row["mean"]) else 0.0,
                    "median": round(float(row["median"]), 4) if pd.notna(row["median"]) else 0.0,
                    "sum": round(float(row["sum"]), 4) if pd.notna(row["sum"]) else 0.0,
                }
            )

    # 3. Correlation matrix + ranked pairs
    method = "spearman" if corr_method == "spearman" else "pearson"
    corr_matrix: dict[str, dict[str, float]] = {}
    top_pairs: list[dict[str, Any]] = []
    target_correlations: list[dict[str, Any]] = []
    if len(num_cols) >= 2 and len(df) >= 3:
        corr_df = df[num_cols].corr(method=method).fillna(0.0)
        corr_matrix = {
            r: {c: round(float(corr_df.loc[r, c]), 4) for c in corr_df.columns}
            for r in corr_df.index
        }
        for i in range(len(num_cols)):
            for j in range(i + 1, len(num_cols)):
                r_val = float(corr_df.iloc[i, j])
                top_pairs.append(
                    {"col_a": num_cols[i], "col_b": num_cols[j], "r": round(r_val, 4), "abs_r": round(abs(r_val), 4)}
                )
        top_pairs.sort(key=lambda x: x["abs_r"], reverse=True)
        top_pairs = top_pairs[:12]

        if target_column and target_column in corr_df.columns:
            for c in num_cols:
                if c != target_column:
                    target_correlations.append(
                        {"feature": c, "correlation": round(float(corr_df.loc[c, target_column]), 4)}
                    )
            target_correlations.sort(key=lambda x: abs(x["correlation"]), reverse=True)

    # 4. Bivariate scatter sample (deterministic evenly spaced up to 150 points)
    bivariate: dict[str, Any] = {}
    if primary_column in num_cols and secondary_column in num_cols and primary_column != secondary_column:
        pair_df = df[[primary_column, secondary_column]].dropna()
        if len(pair_df) > 150:
            step = max(len(pair_df) // 150, 1)
            pair_df = pair_df.iloc[::step].head(150)
        bivariate = {
            "x_col": primary_column,
            "y_col": secondary_column,
            "points": [
                {"x": round(float(r[primary_column]), 4), "y": round(float(r[secondary_column]), 4)}
                for _, r in pair_df.iterrows()
            ],
            "correlation": corr_matrix.get(primary_column, {}).get(secondary_column, 0.0),
        }

    # 5. Summary stats table across numeric columns
    summary_stats: list[dict[str, Any]] = []
    for c in num_cols[:15]:
        s = df[c].dropna()
        if len(s) == 0:
            continue
        summary_stats.append(
            {
                "column": c,
                "count": int(len(s)),
                "mean": round(float(s.mean()), 4),
                "median": round(float(s.median()), 4),
                "std": round(float(s.std()), 4) if len(s) > 1 else 0.0,
                "min": round(float(s.min()), 4),
                "max": round(float(s.max()), 4),
            }
        )

    return {
        "primary_column": primary_column,
        "secondary_column": secondary_column,
        "group_by": group_by,
        "corr_method": method,
        "univariate": univariate,
        "bivariate": bivariate,
        "groupby_table": groupby_table,
        "correlation_matrix": corr_matrix,
        "top_correlation_pairs": top_pairs,
        "target_correlations": target_correlations,
        "summary_stats": summary_stats,
    }


def inspect_eda_stage(workspace_id: str, store: PlatformStore) -> dict[str, Any]:
    """Provide dynamic column choices for interactive EDA configuration."""
    ws = store.get_workspace(workspace_id)
    if not ws or not ws.get("active_version_id"):
        return {}
    df, _ = load_active_dataframe(store, workspace_id)
    cols = [str(c) for c in df.columns]
    num_cols = [str(c) for c in df.select_dtypes(include=[np.number]).columns]
    cat_cols = [str(c) for c in df.select_dtypes(include=["object", "category", "bool"]).columns]
    return {
        "config_schema": {
            "primary_column": {"type": "string", "enum": cols, "default": num_cols[0] if num_cols else (cols[0] if cols else "")},
            "secondary_column": {"type": "string", "enum": [""] + num_cols, "default": num_cols[1] if len(num_cols) > 1 else ""},
            "group_by": {"type": "string", "enum": [""] + cat_cols, "default": cat_cols[0] if cat_cols else ""},
            "corr_method": {"type": "string", "enum": ["pearson", "spearman"], "default": "pearson"},
            "bins": {"type": "integer", "default": 12, "min": 5, "max": 40},
        }
    }


def run_eda_stage(
    workspace_id: str, config: dict[str, Any], store: PlatformStore
) -> dict[str, Any]:
    """Stage runner for exploratory data analysis."""
    ws = store.get_workspace(workspace_id)
    if not ws:
        raise ValueError("Workspace not found.")
    df, ver = load_active_dataframe(store, workspace_id)
    eda_res = compute_interactive_eda(
        df,
        primary_column=(config or {}).get("primary_column", ""),
        secondary_column=(config or {}).get("secondary_column", ""),
        group_by=(config or {}).get("group_by", ""),
        corr_method=(config or {}).get("corr_method", "pearson"),
        bins=int((config or {}).get("bins", 12)),
        target_column=ws.get("target_column"),
    )
    top_pair = eda_res["top_correlation_pairs"][0] if eda_res["top_correlation_pairs"] else None
    top_txt = (
        f"Strongest {eda_res['corr_method']} correlation: `{top_pair['col_a']}` vs `{top_pair['col_b']}` (r={top_pair['r']})."
        if top_pair
        else "Computed univariate & summary diagnostics."
    )
    return {
        "status": "completed",
        "summary": f"{eda_res['corr_method']} EDA on {ver['version_tag']}",
        "outputs": {"actual_results": eda_res},
        "interpretation": f"Executed interactive {eda_res['corr_method']} EDA on `{ver['version_tag']}` ({len(df)} rows). {top_txt}",
    }


def compare_eda_stage(
    workspace_id: str, configs: list[dict[str, Any]], store: PlatformStore
) -> dict[str, Any]:
    """Compare Pearson vs Spearman correlation rankings cleanly."""
    ws = store.get_workspace(workspace_id)
    if not ws:
        raise ValueError("Workspace not found.")
    df, _ = load_active_dataframe(store, workspace_id)
    pearson = compute_interactive_eda(df, corr_method="pearson", target_column=ws.get("target_column"))
    spearman = compute_interactive_eda(df, corr_method="spearman", target_column=ws.get("target_column"))
    p_top = pearson["top_correlation_pairs"][:5]
    s_top = spearman["top_correlation_pairs"][:5]
    return {
        "pearson_top_pairs": p_top,
        "spearman_top_pairs": s_top,
        "interpretation": (
            f"Top Pearson pair: {p_top[0]['col_a']}-{p_top[0]['col_b']} ({p_top[0]['r']}); "
            f"Top Spearman pair: {s_top[0]['col_a']}-{s_top[0]['col_b']} ({s_top[0]['r']})."
            if p_top and s_top
            else "Insufficient numeric column pairs for correlation comparison."
        ),
    }
