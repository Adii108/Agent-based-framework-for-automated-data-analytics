"""Data ingestion tools — load datasets and detect schema."""

import csv
import os
import pandas as pd


def _read_csv_safe(file_path: str, encoding: str) -> pd.DataFrame:
    """Read CSV safely, handling irregular metadata first rows (e.g. sklearn dataset headers)
    where pd.read_csv would otherwise silently collapse leading columns into a MultiIndex.
    """
    with open(file_path, "r", encoding=encoding, errors="replace", newline="") as f:
        reader = csv.reader(f)
        sample_rows = []
        for _ in range(5):
            try:
                sample_rows.append(next(reader))
            except StopIteration:
                break

    if len(sample_rows) >= 2 and len(sample_rows[0]) < len(sample_rows[1]):
        ncols = len(sample_rows[1])
        first = [x.strip() for x in sample_rows[0]]
        # Sklearn-exported CSV format: first line has e.g. [n_samples, n_features, class0, class1, ...]
        if (
            len(first) >= 2
            and first[0].isdigit()
            and first[1].isdigit()
            and int(first[1]) in (ncols, ncols - 1)
        ):
            n_feat = int(first[1])
            df = pd.read_csv(file_path, encoding=encoding, skiprows=1, header=None)
            cols = [f"feature_{i + 1}" for i in range(min(n_feat, len(df.columns)))]
            if len(df.columns) > n_feat:
                cols.append("target")
                for j in range(n_feat + 1, len(df.columns)):
                    cols.append(f"col_{j + 1}")
            df.columns = cols[: len(df.columns)]
            return df
        df = pd.read_csv(file_path, encoding=encoding, skiprows=1, header=None)
        df.columns = [f"col_{i + 1}" for i in range(len(df.columns))]
        return df

    df = pd.read_csv(file_path, encoding=encoding)
    if isinstance(df.index, pd.MultiIndex):
        df = df.reset_index()
    return df


def load_dataset(file_path: str) -> pd.DataFrame:
    """Load a dataset from CSV, Excel, or JSON based on file extension."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".csv":
        try:
            df = _read_csv_safe(file_path, encoding="utf-8")
        except UnicodeDecodeError:
            try:
                df = _read_csv_safe(file_path, encoding="latin1")
            except UnicodeDecodeError:
                df = _read_csv_safe(file_path, encoding="cp1252")
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(file_path)
    elif ext == ".json":
        try:
            df = pd.read_json(file_path, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_json(file_path, encoding="latin1")
    else:
        raise ValueError(f"Unsupported file format: {ext}. Use CSV, Excel, or JSON.")

    df.columns = [str(c).strip() or f"col_{i + 1}" for i, c in enumerate(df.columns)]
    return df


def detect_schema(df: pd.DataFrame) -> dict:
    """Detect and return schema information for a DataFrame."""
    columns = []
    for col in df.columns:
        col_info = {
            "name": col,
            "dtype": str(df[col].dtype),
            "non_null_count": int(df[col].notna().sum()),
            "null_count": int(df[col].isna().sum()),
            "unique_count": int(df[col].nunique()),
            "sample_values": df[col].dropna().head(3).tolist(),
        }
        columns.append(col_info)

    return {
        "num_rows": len(df),
        "num_columns": len(df.columns),
        "columns": columns,
    }


def resolve_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Resolve a logical column name against DataFrame columns using normalized aliases."""
    col_map = {str(c).lower().replace("_", "").replace(" ", ""): c for c in df.columns}
    for cand in candidates:
        key = cand.lower().replace("_", "").replace(" ", "")
        if key in col_map:
            return col_map[key]
        if cand in df.columns:
            return cand
    return None


def get_dataset_info(df: pd.DataFrame) -> dict:
    """Return high-level dataset information."""
    info = {
        "num_rows": len(df),
        "num_columns": len(df.columns),
        "column_names": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "memory_usage_mb": round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2),
    }

    # Detect date columns and report range
    for col in df.columns:
        if df[col].dtype == "object":
            try:
                parsed = pd.to_datetime(df[col], errors="coerce")
                if parsed.notna().sum() > len(df) * 0.8:  # >80% parsed as dates
                    info["date_column"] = col
                    info["date_range"] = {
                        "min": str(parsed.min()),
                        "max": str(parsed.max()),
                    }
                    break
            except Exception:
                pass
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            info["date_column"] = col
            info["date_range"] = {
                "min": str(df[col].min()),
                "max": str(df[col].max()),
            }
            break

    return info
