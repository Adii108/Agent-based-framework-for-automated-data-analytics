"""Prediction tools — revenue forecasting (ARIMA) and customer churn (Logistic Regression)."""

import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from backend.tools.ingestion import resolve_column


def _aggregate_customer_features(df_window: pd.DataFrame, ref_date: pd.Timestamp, cols: dict[str, str | None]) -> pd.DataFrame:
    """Compute customer-level RFM and behavioral features relative to ref_date."""
    cust_col = cols["customer_id"]
    date_col = cols["order_date"]
    rev_col = cols["revenue"]
    order_col = cols["order_id"]
    qty_col = cols["quantity"]
    disc_col = cols["discount"]
    cat_col = cols["product_category"]

    agg_dict: dict[str, tuple[str, str]] = {
        "last_purchase": (date_col, "max"),
        "monetary": (rev_col, "sum"),
        "avg_order_value": (rev_col, "mean"),
    }
    if order_col:
        agg_dict["frequency"] = (order_col, "nunique")
    else:
        agg_dict["frequency"] = (date_col, "count")
    if qty_col:
        agg_dict["avg_quantity"] = (qty_col, "mean")
    if disc_col:
        agg_dict["avg_discount"] = (disc_col, "mean")
    if cat_col:
        agg_dict["distinct_categories"] = (cat_col, "nunique")

    customer_agg = df_window.groupby(cust_col).agg(**agg_dict).reset_index()
    customer_agg["recency"] = (ref_date - customer_agg["last_purchase"]).dt.days.clip(lower=0)

    if "avg_quantity" not in customer_agg:
        customer_agg["avg_quantity"] = 1.0
    if "avg_discount" not in customer_agg:
        customer_agg["avg_discount"] = 0.0
    if "distinct_categories" not in customer_agg:
        customer_agg["distinct_categories"] = 1

    customer_agg = customer_agg.rename(columns={cust_col: "customer_id"})
    return customer_agg


def prepare_churn_features(
    df: pd.DataFrame, prediction_horizon_days: int = 60
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Engineer leak-free customer RFM features using a temporal cutoff split.

    Observation window: dates <= (max_date - prediction_horizon_days).
    Target label: 1 if customer has zero purchases in (cutoff_date, max_date], else 0.
    """
    date_col = resolve_column(df, ["order_date", "orderdate", "date", "invoicedate", "timestamp"])
    cust_col = resolve_column(df, ["customer_id", "customername", "customer_name", "client_id", "customer", "user_id"])
    rev_col = resolve_column(df, ["revenue", "sales", "total_amount", "amount", "totalprice", "price"])

    if not date_col or not cust_col or not rev_col:
        raise ValueError("Dataset lacks required customer, date, or revenue columns for churn modeling.")

    cols = {
        "order_date": date_col,
        "customer_id": cust_col,
        "revenue": rev_col,
        "order_id": resolve_column(df, ["order_id", "ordernumber", "order_number", "invoice_id", "transaction_id"]),
        "quantity": resolve_column(df, ["quantity", "qty", "quantityordered"]),
        "discount": resolve_column(df, ["discount"]),
        "product_category": resolve_column(df, ["product_category", "productline", "category", "product_line"]),
    }

    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=[date_col, cust_col, rev_col])
    if work.empty:
        raise ValueError("No valid dated customer transactions found.")

    max_date = work[date_col].max()
    min_date = work[date_col].min()
    span_days = (max_date - min_date).days
    if span_days < prediction_horizon_days + 30:
        raise ValueError(
            f"Time span ({span_days} days) is too short for a leak-free {prediction_horizon_days}-day churn split."
        )

    cutoff_date = max_date - pd.Timedelta(days=prediction_horizon_days)
    obs_df = work[work[date_col] <= cutoff_date]
    pred_df = work[work[date_col] > cutoff_date]

    if obs_df.empty:
        raise ValueError("Observation window before cutoff date is empty.")

    obs_features = _aggregate_customer_features(obs_df, cutoff_date, cols)
    active_in_pred = set(pred_df[cust_col].astype(str).unique())
    obs_features["churned"] = (~obs_features["customer_id"].astype(str).isin(active_in_pred)).astype(int)

    feature_names = [
        "recency",
        "frequency",
        "monetary",
        "avg_order_value",
        "avg_quantity",
        "avg_discount",
        "distinct_categories",
    ]
    X = obs_features[feature_names].fillna(0.0).copy()
    y = obs_features["churned"]
    X.index = obs_features["customer_id"].astype(str).values
    return X, y, feature_names


def _prepare_live_scoring_features(df: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    """Compute current RFM feature matrix across all customers up to max_date for live risk scoring."""
    date_col = resolve_column(df, ["order_date", "orderdate", "date", "invoicedate", "timestamp"])
    cust_col = resolve_column(df, ["customer_id", "customername", "customer_name", "client_id", "customer", "user_id"])
    rev_col = resolve_column(df, ["revenue", "sales", "total_amount", "amount", "totalprice", "price"])
    cols = {
        "order_date": date_col,
        "customer_id": cust_col,
        "revenue": rev_col,
        "order_id": resolve_column(df, ["order_id", "ordernumber", "order_number", "invoice_id", "transaction_id"]),
        "quantity": resolve_column(df, ["quantity", "qty", "quantityordered"]),
        "discount": resolve_column(df, ["discount"]),
        "product_category": resolve_column(df, ["product_category", "productline", "category", "product_line"]),
    }
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=[date_col, cust_col, rev_col])
    max_date = work[date_col].max()
    live_agg = _aggregate_customer_features(work, max_date, cols)
    X_live = live_agg[feature_names].fillna(0.0).copy()
    X_live.index = live_agg["customer_id"].astype(str).values
    return X_live


def predict_churn(df: pd.DataFrame) -> dict:
    """Train a leak-free churn prediction model and return per-customer risk predictions."""
    try:
        X_train_full, y, feature_names = prepare_churn_features(df)
    except ValueError as e:
        return {"error": str(e)}

    if len(X_train_full) < 20:
        return {"error": "Not enough customers for churn prediction (need at least 20)"}

    if y.nunique() < 2:
        return {"error": "Cannot train churn model: all customers are in the same class"}

    X_train, X_test, y_train, y_test = train_test_split(
        X_train_full, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), index=X_train.index, columns=feature_names
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), index=X_test.index, columns=feature_names
    )

    model = LogisticRegression(max_iter=5000, random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = classification_report(y_test, y_pred, zero_division=0)
        report_dict = classification_report(y_test, y_pred, zero_division=0, output_dict=True)

    # Score current customers using full history up to max_date
    X_live = _prepare_live_scoring_features(df, feature_names)
    X_live_scaled = pd.DataFrame(
        scaler.transform(X_live), index=X_live.index, columns=feature_names
    )

    probabilities = model.predict_proba(X_live_scaled)
    churn_probs = probabilities[:, 1] if probabilities.shape[1] > 1 else probabilities[:, 0]

    predictions = []
    for i, cust_id in enumerate(X_live.index):
        predictions.append({
            "customer_id": str(cust_id),
            "churn_probability": round(float(churn_probs[i]), 4),
            "churned_predicted": bool(churn_probs[i] >= 0.5),
        })

    predictions.sort(key=lambda x: x["churn_probability"], reverse=True)

    weighted = report_dict.get("weighted avg", {})
    return {
        "predictions": predictions,
        "model_accuracy": round(float(accuracy), 4),
        "precision": round(float(weighted.get("precision", 0.0)), 4),
        "recall": round(float(weighted.get("recall", 0.0)), 4),
        "f1_score": round(float(weighted.get("f1-score", 0.0)), 4),
        "classification_report": report,
        "feature_names": feature_names,
        "total_customers": len(predictions),
        "predicted_churned": sum(1 for p in predictions if p["churned_predicted"]),
        "predicted_retained": sum(1 for p in predictions if not p["churned_predicted"]),
        "model": model,
        "feature_data": X_live_scaled,
    }


def generate_forecast(
    df: pd.DataFrame,
    date_col: str | None = None,
    value_col: str | None = None,
    periods: int = 90,
) -> dict:
    """Generate a revenue/metric forecast using ARIMA with holdout validation."""
    resolved_date = date_col if (date_col and date_col in df.columns) else resolve_column(
        df, ["order_date", "orderdate", "date", "invoicedate", "timestamp"]
    )
    resolved_val = value_col if (value_col and value_col in df.columns) else resolve_column(
        df, ["revenue", "sales", "total_amount", "amount", "totalprice", "price"]
    )
    if not resolved_date or not resolved_val:
        return {"error": "Dataset lacks required date or numeric value columns for forecasting."}

    work = df.copy()
    work[resolved_date] = pd.to_datetime(work[resolved_date], errors="coerce")
    work[resolved_val] = pd.to_numeric(work[resolved_val], errors="coerce")
    work = work.dropna(subset=[resolved_date, resolved_val])
    if work.empty:
        return {"error": "No valid dated values available for forecasting."}

    daily = work.groupby(work[resolved_date].dt.date)[resolved_val].sum().reset_index()
    daily.columns = ["date", "value"]
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values("date").set_index("date")

    full_range = pd.date_range(start=daily.index.min(), end=daily.index.max(), freq="D")
    daily = daily.reindex(full_range, fill_value=0.0)
    daily.index.name = "date"

    if len(daily) < 30:
        return {"error": "Not enough data points for forecasting (need at least 30 days)"}

    # Optional 14-day holdout validation when series is long enough
    holdout_mae = None
    holdout_rmse = None
    if len(daily) >= 45:
        try:
            from statsmodels.tsa.arima.model import ARIMA
            train_s = daily["value"].iloc[:-14]
            test_s = daily["value"].iloc[-14:]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                val_fit = ARIMA(train_s, order=(1, 1, 1)).fit()
                val_pred = np.maximum(0.0, val_fit.forecast(steps=14).values)
            holdout_mae = round(float(mean_absolute_error(test_s.values, val_pred)), 2)
            holdout_rmse = round(float(np.sqrt(mean_squared_error(test_s.values, val_pred))), 2)
        except Exception:
            pass

    fitted = None
    try:
        from statsmodels.tsa.arima.model import ARIMA
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fitted = ARIMA(daily["value"], order=(5, 1, 2)).fit()
            except Exception:
                try:
                    fitted = ARIMA(daily["value"], order=(1, 1, 1)).fit()
                except Exception:
                    fitted = None
    except Exception:
        fitted = None

    if fitted is not None:
        forecast_result = fitted.get_forecast(steps=periods)
        forecast_mean = forecast_result.predicted_mean
        forecast_ci = forecast_result.conf_int()
        order_str = str(fitted.specification["order"])
        aic_val = round(float(fitted.aic), 2)
    else:
        x = np.arange(len(daily))
        y = daily["value"].values
        slope, intercept = np.polyfit(x, y, 1)
        future_x = np.arange(len(daily), len(daily) + periods)
        pred_vals = np.maximum(0, slope * future_x + intercept)
        res_std = np.std(y - (slope * x + intercept))
        future_dates = pd.date_range(start=daily.index.max() + pd.Timedelta(days=1), periods=periods, freq="D")
        forecast_mean = pd.Series(pred_vals, index=future_dates)
        forecast_ci = pd.DataFrame({
            0: np.maximum(0, pred_vals - 1.96 * res_std),
            1: np.maximum(0, pred_vals + 1.96 * res_std),
        }, index=future_dates)
        order_str = "LinearTrendFallback"
        aic_val = 0.0

    historical = [
        {"date": date.strftime("%Y-%m-%d"), "value": round(float(row["value"]), 2)}
        for date, row in daily.tail(90).iterrows()
    ]

    forecast = []
    for i, (date, value) in enumerate(forecast_mean.items()):
        lower = float(forecast_ci.iloc[i, 0]) if len(forecast_ci.columns) >= 2 else float(value) * 0.8
        upper = float(forecast_ci.iloc[i, 1]) if len(forecast_ci.columns) >= 2 else float(value) * 1.2
        forecast.append({
            "date": date.strftime("%Y-%m-%d"),
            "value": round(max(0.0, float(value)), 2),
            "lower": round(max(0.0, lower), 2),
            "upper": round(max(0.0, upper), 2),
        })

    last_30 = daily.tail(30)["value"].mean()
    forecast_avg = np.mean([f["value"] for f in forecast])
    trend = "increasing" if forecast_avg > last_30 else "decreasing" if forecast_avg < last_30 else "stable"

    return {
        "historical": historical,
        "forecast": forecast,
        "model_info": {
            "order": order_str,
            "aic": aic_val,
            "holdout_mae_14d": holdout_mae,
            "holdout_rmse_14d": holdout_rmse,
        },
        "summary": {
            "last_30_days_avg": round(float(last_30), 2),
            "forecast_avg": round(float(forecast_avg), 2),
            "trend": trend,
            "forecast_periods": periods,
        },
    }
