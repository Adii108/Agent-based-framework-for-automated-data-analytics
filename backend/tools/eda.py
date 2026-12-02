"""EDA tools — statistics, correlations, and business metrics."""

import pandas as pd
import numpy as np

from backend.tools.ingestion import resolve_column


def calculate_statistics(df: pd.DataFrame) -> dict:
    """Descriptive statistics for numeric columns."""
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        return {}

    stats = {}
    for col in numeric_df.columns:
        series = numeric_df[col]
        stats[col] = {
            "mean": round(float(series.mean()), 2),
            "median": round(float(series.median()), 2),
            "std": round(float(series.std()), 2),
            "min": round(float(series.min()), 2),
            "max": round(float(series.max()), 2),
            "q25": round(float(series.quantile(0.25)), 2),
            "q75": round(float(series.quantile(0.75)), 2),
        }
    return stats


def calculate_correlations(df: pd.DataFrame) -> dict:
    """Correlation matrix for numeric columns."""
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        return {}

    corr = numeric_df.corr()
    # Convert to nested dict with rounded values
    result = {}
    for col in corr.columns:
        result[col] = {
            row: round(float(corr.loc[row, col]), 3)
            for row in corr.index
        }
    return result


def get_column_summaries(df: pd.DataFrame) -> dict:
    """Value counts for categoricals, distribution info for numerics."""
    summaries = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            summaries[col] = {
                "type": "numeric",
                "non_null": int(df[col].notna().sum()),
                "unique": int(df[col].nunique()),
            }
        else:
            value_counts = df[col].value_counts().head(10)
            summaries[col] = {
                "type": "categorical",
                "unique": int(df[col].nunique()),
                "top_values": {
                    str(k): int(v) for k, v in value_counts.items()
                },
            }
    return summaries


def calculate_business_metrics(df: pd.DataFrame) -> dict:
    """E-commerce and general business metrics computed from the dataset."""
    metrics = {}

    rev_col = resolve_column(df, ["revenue", "sales", "total_amount", "amount", "totalprice", "price"])
    order_col = resolve_column(df, ["order_id", "ordernumber", "order_number", "invoice_id", "transaction_id", "id"])
    cust_col = resolve_column(df, ["customer_id", "customername", "customer_name", "client_id", "customer", "user_id"])
    cat_col = resolve_column(df, ["product_category", "productline", "category", "product_line", "item_category"])
    region_col = resolve_column(df, ["region", "country", "territory", "state"])
    date_col = resolve_column(df, ["order_date", "orderdate", "date", "invoicedate", "timestamp"])
    pay_col = resolve_column(df, ["payment_method", "payment_type", "payment", "deal_size", "dealsize"])

    # Total revenue & AOV
    if rev_col:
        metrics["total_revenue"] = round(float(df[rev_col].sum()), 2)
        metrics["average_order_value"] = round(float(df[rev_col].mean()), 2)

    # Order count
    if order_col:
        metrics["total_orders"] = int(df[order_col].nunique())
    else:
        metrics["total_orders"] = len(df)

    # Customer count
    if cust_col:
        metrics["total_customers"] = int(df[cust_col].nunique())

    # Revenue by category
    if cat_col and rev_col:
        rev_by_cat = (
            df.groupby(cat_col)[rev_col]
            .sum()
            .sort_values(ascending=False)
        )
        metrics["revenue_by_category"] = {
            str(k): round(float(v), 2) for k, v in rev_by_cat.items()
        }

    # Revenue by region
    if region_col and rev_col:
        rev_by_region = (
            df.groupby(region_col)[rev_col]
            .sum()
            .sort_values(ascending=False)
        )
        metrics["revenue_by_region"] = {
            str(k): round(float(v), 2) for k, v in rev_by_region.items()
        }

    # Monthly revenue trend
    if date_col and rev_col:
        df_copy = df.copy()
        df_copy[date_col] = pd.to_datetime(df_copy[date_col], errors="coerce")
        df_copy["month"] = df_copy[date_col].dt.to_period("M")
        valid_months = df_copy.dropna(subset=["month"])
        if not valid_months.empty:
            monthly = (
                valid_months.groupby("month")[rev_col]
                .sum()
                .sort_index()
            )
            metrics["monthly_revenue"] = {
                str(k): round(float(v), 2) for k, v in monthly.items() if str(k) != "NaT"
            }

    # Top customers by revenue
    if cust_col and rev_col:
        top_cust = (
            df.groupby(cust_col)[rev_col]
            .sum()
            .sort_values(ascending=False)
            .head(10)
        )
        metrics["top_customers"] = {
            str(k): round(float(v), 2) for k, v in top_cust.items()
        }

    # Orders by payment method / segment
    if pay_col:
        pay_counts = df[pay_col].value_counts()
        metrics["orders_by_payment_method"] = {
            str(k): int(v) for k, v in pay_counts.items()
        }

    return metrics


def run_eda(df: pd.DataFrame) -> dict:
    """Run the full EDA pipeline. Returns combined results."""
    return {
        "statistics": calculate_statistics(df),
        "correlations": calculate_correlations(df),
        "column_summaries": get_column_summaries(df),
        "business_metrics": calculate_business_metrics(df),
    }
