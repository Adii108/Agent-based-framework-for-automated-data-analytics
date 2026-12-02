"""Controlled experiment training engine with anti-leakage pipelines, CV, and artifact saving."""

from __future__ import annotations

import os
import pickle
import time
import uuid
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from xgboost import XGBClassifier, XGBRegressor

from backend.engines.dataset_manager import load_active_dataframe
from backend.storage.database import PlatformStore

EXPERIMENTS_ROOT = os.environ.get(
    "AUTOANALYTICS_EXPERIMENTS_DIR",
    os.path.join("data", "experiments"),
)


def _prepare_feature_matrix(
    df: pd.DataFrame, target_column: str | None = None
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Select clean tabular predictor columns (excluding target and unique ID-like text)."""
    drop_cols: list[str] = []
    if target_column and target_column in df.columns:
        drop_cols.append(target_column)

    for col in df.columns:
        if col == target_column:
            continue
        col_l = str(col).lower()
        s = df[col]
        # Drop pure identifier / high-cardinality raw text / raw datetime strings
        if pd.api.types.is_datetime64_any_dtype(s):
            drop_cols.append(col)
        elif not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            nunique = int(s.nunique(dropna=True))
            if nunique > 30 or ("id" in col_l and nunique >= max(len(df) * 0.8, 5)):
                drop_cols.append(col)
            elif "date" in col_l or "time" in col_l:
                drop_cols.append(col)

    X = df.drop(columns=list(dict.fromkeys(drop_cols)), errors="ignore").copy()
    num_cols = [str(c) for c in X.select_dtypes(include=[np.number, "bool"]).columns]
    for bcol in X.select_dtypes(include=["bool"]).columns:
        X[bcol] = X[bcol].astype(int)
    cat_cols = [str(c) for c in X.select_dtypes(include=["object", "category"]).columns]
    if X.shape[1] == 0:
        raise ValueError("No usable predictor features found after excluding target/identifier columns.")
    return X, num_cols, cat_cols


def _build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _build_estimator(algorithm: str, hyperparameters: dict[str, Any], seed: int, n_classes: int = 2) -> Any:
    hp = dict(hyperparameters or {})
    if algorithm == "LogisticRegression":
        return LogisticRegression(C=float(hp.get("C", 1.0)), max_iter=int(hp.get("max_iter", 1000)), random_state=seed)
    if algorithm == "DecisionTreeClassifier":
        return DecisionTreeClassifier(
            max_depth=int(hp.get("max_depth", 5)),
            min_samples_leaf=int(hp.get("min_samples_leaf", 3)),
            random_state=seed,
        )
    if algorithm == "RandomForestClassifier":
        return RandomForestClassifier(
            n_estimators=int(hp.get("n_estimators", 120)),
            max_depth=int(hp.get("max_depth", 8)),
            random_state=seed,
        )
    if algorithm == "XGBClassifier":
        return XGBClassifier(
            n_estimators=int(hp.get("n_estimators", 100)),
            max_depth=int(hp.get("max_depth", 4)),
            learning_rate=float(hp.get("learning_rate", 0.08)),
            random_state=seed,
            eval_metric="logloss" if n_classes == 2 else "mlogloss",
        )
    if algorithm == "LinearRegression":
        return LinearRegression()
    if algorithm == "Ridge":
        return Ridge(alpha=float(hp.get("alpha", 1.0)), random_state=seed)
    if algorithm == "DecisionTreeRegressor":
        return DecisionTreeRegressor(
            max_depth=int(hp.get("max_depth", 5)),
            min_samples_leaf=int(hp.get("min_samples_leaf", 3)),
            random_state=seed,
        )
    if algorithm == "RandomForestRegressor":
        return RandomForestRegressor(
            n_estimators=int(hp.get("n_estimators", 120)),
            max_depth=int(hp.get("max_depth", 8)),
            random_state=seed,
        )
    if algorithm == "XGBRegressor":
        return XGBRegressor(
            n_estimators=int(hp.get("n_estimators", 100)),
            max_depth=int(hp.get("max_depth", 4)),
            learning_rate=float(hp.get("learning_rate", 0.08)),
            random_state=seed,
        )
    raise ValueError(f"Unsupported supervised algorithm: {algorithm}")


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None, n_classes: int) -> dict[str, Any]:
    avg = "binary" if n_classes == 2 else "weighted"
    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, average=avg, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, average=avg, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, average=avg, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_prob is not None and len(np.unique(y_true)) >= 2:
        try:
            if n_classes == 2:
                pos_prob = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
                metrics["roc_auc"] = round(float(roc_auc_score(y_true, pos_prob)), 4)
                metrics["pr_auc"] = round(float(average_precision_score(y_true, pos_prob)), 4)
            else:
                metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")), 4)
        except Exception:
            pass
    return metrics


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "mse": round(mse, 4),
        "rmse": round(float(np.sqrt(mse)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def _train_forecasting(
    df: pd.DataFrame,
    date_column: str,
    target_column: str,
    algorithm: str,
    hyperparameters: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    work = df[[date_column, target_column]].copy()
    work[date_column] = pd.to_datetime(work[date_column], errors="coerce")
    work = work.dropna().sort_values(date_column)
    series = work.groupby(work[date_column].dt.to_period("D"))[target_column].sum().astype(float)
    series.index = series.index.to_timestamp()
    if len(series) < 8:
        raise ValueError(f"Forecasting requires at least 8 chronological periods; found {len(series)}.")

    horizon = min(int((hyperparameters or {}).get("horizon", 14)), max(2, len(series) // 3))
    train_s = series.iloc[:-horizon]
    test_s = series.iloc[-horizon:]

    if algorithm == "ARIMA":
        p = int((hyperparameters or {}).get("p", 2))
        d = int((hyperparameters or {}).get("d", 1))
        q = int((hyperparameters or {}).get("q", 1))
        fitted = ARIMA(train_s, order=(p, d, q)).fit()
        preds = np.asarray(fitted.forecast(steps=len(test_s)), dtype=float)
        fitted_values = np.asarray(fitted.fittedvalues, dtype=float)
    elif algorithm == "ExponentialSmoothing":
        trend = (hyperparameters or {}).get("trend", "add")
        fitted = ExponentialSmoothing(train_s, trend=trend).fit(optimized=True)
        preds = np.asarray(fitted.forecast(steps=len(test_s)), dtype=float)
        fitted_values = np.asarray(fitted.fittedvalues, dtype=float)
    else:
        raise ValueError(f"Unsupported forecasting algorithm: {algorithm}")

    train_metrics = _regression_metrics(train_s.values, fitted_values)
    val_metrics = _regression_metrics(test_s.values, preds)
    nonzero = np.abs(test_s.values) > 1e-9
    if nonzero.any():
        val_metrics["mape"] = round(
            float(np.mean(np.abs((test_s.values[nonzero] - preds[nonzero]) / test_s.values[nonzero])) * 100.0), 2
        )

    residuals = (test_s.values - preds).tolist()
    bundle = {
        "task_type": "forecasting",
        "algorithm": algorithm,
        "date_column": date_column,
        "target_column": target_column,
        "test_dates": [str(idx.date()) for idx in test_s.index],
        "y_test": test_s.values.tolist(),
        "y_pred": preds.tolist(),
        "residuals": residuals,
        "train_length": int(len(train_s)),
        "horizon": int(len(test_s)),
    }
    return train_metrics, val_metrics, bundle


def _train_clustering(
    df: pd.DataFrame,
    algorithm: str,
    hyperparameters: dict[str, Any],
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    X, num_cols, cat_cols = _prepare_feature_matrix(df, target_column=None)
    prep = _build_preprocessor(num_cols, cat_cols)
    X_mat = prep.fit_transform(X)
    hp = dict(hyperparameters or {})

    if algorithm == "KMeans":
        k = min(int(hp.get("n_clusters", 3)), max(2, len(X_mat) - 1))
        model = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = model.fit_predict(X_mat)
    elif algorithm == "DBSCAN":
        model = DBSCAN(eps=float(hp.get("eps", 0.8)), min_samples=int(hp.get("min_samples", 5)))
        labels = model.fit_predict(X_mat)
    elif algorithm == "AgglomerativeClustering":
        k = min(int(hp.get("n_clusters", 3)), max(2, len(X_mat) - 1))
        model = AgglomerativeClustering(n_clusters=k, linkage=str(hp.get("linkage", "ward")))
        labels = model.fit_predict(X_mat)
    else:
        raise ValueError(f"Unsupported clustering algorithm: {algorithm}")

    unique_labels = [l for l in np.unique(labels) if l != -1]
    metrics: dict[str, Any] = {
        "n_clusters_found": int(len(unique_labels)),
        "noise_points": int((labels == -1).sum()),
        "cluster_sizes": {str(int(k)): int(v) for k, v in zip(*np.unique(labels, return_counts=True))},
    }
    if len(unique_labels) >= 2 and len(X_mat) > len(unique_labels):
        valid_mask = labels != -1
        if len(np.unique(labels[valid_mask])) >= 2 and valid_mask.sum() > len(unique_labels):
            metrics["silhouette"] = round(float(silhouette_score(X_mat[valid_mask], labels[valid_mask])), 4)
            metrics["davies_bouldin"] = round(float(davies_bouldin_score(X_mat[valid_mask], labels[valid_mask])), 4)
            metrics["calinski_harabasz"] = round(float(calinski_harabasz_score(X_mat[valid_mask], labels[valid_mask])), 4)

    bundle = {
        "task_type": "clustering",
        "algorithm": algorithm,
        "preprocessor": prep,
        "model": model,
        "X_matrix": X_mat,
        "feature_names": list(prep.get_feature_names_out()),
        "labels": labels.tolist(),
    }
    return metrics, metrics, bundle


def train_and_log_experiment(
    store: PlatformStore,
    workspace_id: str,
    algorithm: str,
    hyperparameters: dict[str, Any] | None = None,
    random_seed: int = 42,
    test_size: float = 0.2,
    cv_folds: int = 5,
    date_column: str | None = None,
) -> dict[str, Any]:
    """Train a single controlled experiment, save its artifact, and persist to SQLite."""
    ws = store.get_workspace(workspace_id)
    if not ws:
        raise ValueError("Workspace not found.")
    df, ver = load_active_dataframe(store, workspace_id)
    task_type = ws.get("task_type", "descriptive")
    target_column = ws.get("target_column")
    exp_id = f"exp_{uuid.uuid4().hex[:10]}"
    t0 = time.perf_counter()

    os.makedirs(os.path.join(EXPERIMENTS_ROOT, workspace_id), exist_ok=True)
    artifact_path = os.path.join(EXPERIMENTS_ROOT, workspace_id, f"{exp_id}.pkl")

    try:
        cv_metrics: dict[str, Any] = {}
        if task_type == "forecasting":
            dt_col = date_column
            if not dt_col:
                dt_candidates = (ver.get("profile") or {}).get("datetime_columns", [])
                dt_col = dt_candidates[0] if dt_candidates else ""
            if not dt_col or not target_column:
                raise ValueError("Forecasting requires both datetime column and target_column.")
            train_metrics, val_metrics, bundle = _train_forecasting(
                df, dt_col, target_column, algorithm, hyperparameters or {}
            )
        elif task_type == "clustering":
            train_metrics, val_metrics, bundle = _train_clustering(
                df, algorithm, hyperparameters or {}, seed=random_seed
            )
        elif task_type in ("classification", "regression"):
            if not target_column or target_column not in df.columns:
                raise ValueError(f"Target column '{target_column}' not found in active dataset version.")
            clean_df = df.dropna(subset=[target_column]).copy()
            X, num_cols, cat_cols = _prepare_feature_matrix(clean_df, target_column=target_column)
            y_raw = clean_df[target_column]

            label_encoder: LabelEncoder | None = None
            n_classes = 0
            if task_type == "classification":
                label_encoder = LabelEncoder()
                y = label_encoder.fit_transform(y_raw.astype(str))
                n_classes = len(label_encoder.classes_)
                strat = y if pd.Series(y).value_counts().min() >= 2 else None
            else:
                y = y_raw.astype(float).values
                strat = None

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_seed, stratify=strat
            )
            prep = _build_preprocessor(num_cols, cat_cols)
            est = _build_estimator(algorithm, hyperparameters or {}, seed=random_seed, n_classes=max(n_classes, 2))
            pipeline = Pipeline([("preprocessor", prep), ("model", est)])
            pipeline.fit(X_train, y_train)

            y_train_pred = pipeline.predict(X_train)
            y_test_pred = pipeline.predict(X_test)

            if task_type == "classification":
                y_train_prob = pipeline.predict_proba(X_train) if hasattr(pipeline, "predict_proba") else None
                y_test_prob = pipeline.predict_proba(X_test) if hasattr(pipeline, "predict_proba") else None
                train_metrics = _classification_metrics(y_train, y_train_pred, y_train_prob, n_classes)
                val_metrics = _classification_metrics(y_test, y_test_pred, y_test_prob, n_classes)

                min_cls = int(pd.Series(y_train).value_counts().min())
                actual_folds = min(cv_folds, min_cls, len(y_train))
                if actual_folds >= 2:
                    cv = StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=random_seed)
                    scoring = "f1" if n_classes == 2 else "f1_weighted"
                    scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring=scoring)
                    cv_metrics = {
                        "metric": scoring,
                        "folds": actual_folds,
                        "mean": round(float(np.mean(scores)), 4),
                        "std": round(float(np.std(scores)), 4),
                    }
            else:
                train_metrics = _regression_metrics(y_train, y_train_pred)
                val_metrics = _regression_metrics(y_test, y_test_pred)
                actual_folds = min(cv_folds, len(y_train))
                if actual_folds >= 2:
                    cv = KFold(n_splits=actual_folds, shuffle=True, random_state=random_seed)
                    scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="r2")
                    cv_metrics = {
                        "metric": "r2",
                        "folds": actual_folds,
                        "mean": round(float(np.mean(scores)), 4),
                        "std": round(float(np.std(scores)), 4),
                    }

            bundle = {
                "task_type": task_type,
                "algorithm": algorithm,
                "pipeline": pipeline,
                "target_column": target_column,
                "feature_names_raw": list(X.columns),
                "feature_names_transformed": list(pipeline.named_steps["preprocessor"].get_feature_names_out()),
                "label_classes": label_encoder.classes_.tolist() if label_encoder else None,
                "X_train": X_train,
                "X_test": X_test,
                "y_test": y_test.tolist(),
                "y_pred": y_test_pred.tolist(),
                "test_indices": X_test.index.tolist(),
            }
        else:
            raise ValueError(f"Task type '{task_type}' does not run supervised/unsupervised model training.")

        with open(artifact_path, "wb") as f:
            pickle.dump(bundle, f)

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        record = store.save_experiment(
            {
                "id": exp_id,
                "workspace_id": workspace_id,
                "dataset_version_id": ver["id"],
                "task_type": task_type,
                "target_column": target_column or "",
                "algorithm": algorithm,
                "preprocessing_config": ver.get("config", {}),
                "feature_config": {},
                "hyperparameters": hyperparameters or {},
                "random_seed": random_seed,
                "cv_folds": cv_folds,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "cv_metrics": cv_metrics,
                "artifact_path": artifact_path,
                "duration_ms": duration_ms,
                "status": "completed",
            }
        )
        return record
    except Exception as exc:
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return store.save_experiment(
            {
                "id": exp_id,
                "workspace_id": workspace_id,
                "dataset_version_id": ver["id"],
                "task_type": task_type,
                "target_column": target_column or "",
                "algorithm": algorithm,
                "hyperparameters": hyperparameters or {},
                "random_seed": random_seed,
                "cv_folds": cv_folds,
                "duration_ms": duration_ms,
                "status": "failed",
                "error_message": str(exc),
            }
        )


def run_model_training_stage(
    workspace_id: str, config: dict[str, Any], store: PlatformStore
) -> dict[str, Any]:
    """Stage runner for model_training: executes all approved candidate algorithms."""
    ws = store.get_workspace(workspace_id)
    if not ws:
        raise ValueError("Workspace not found.")
    task_type = ws.get("task_type", "descriptive")

    sel_exec = store.get_stage_execution(workspace_id, "algorithm_selection")
    sel_res = (sel_exec or {}).get("outputs", {}).get("actual_results", {})

    algos = (config or {}).get("algorithms") or sel_res.get("selected_algorithms")
    if not algos:
        from backend.engines.recommender_engine import ALGORITHM_CATALOG
        algos = [c["id"] for c in ALGORITHM_CATALOG.get(task_type, [])[:2]]
    if not algos:
        raise ValueError(f"No algorithms selected or available for task_type '{task_type}'.")

    seed = int((config or {}).get("random_seed") or sel_res.get("random_seed", 42))
    test_size = float((config or {}).get("test_size") or sel_res.get("test_size", 0.2))
    cv_folds = int((config or {}).get("cv_folds") or sel_res.get("cv_folds", 5))
    hp_map = (config or {}).get("hyperparameters_by_algo") or sel_res.get("hyperparameters_by_algo") or {}

    pf_exec = store.get_stage_execution(workspace_id, "problem_formulation")
    date_col = (config or {}).get("date_column") or (
        (pf_exec or {}).get("outputs", {}).get("actual_results", {}).get("date_column")
    )

    records: list[dict[str, Any]] = []
    for algo in algos:
        rec = train_and_log_experiment(
            store=store,
            workspace_id=workspace_id,
            algorithm=algo,
            hyperparameters=hp_map.get(algo, {}),
            random_seed=seed,
            test_size=test_size,
            cv_folds=cv_folds,
            date_column=date_col,
        )
        records.append(rec)

    ok_count = sum(1 for r in records if r["status"] == "completed")
    if ok_count == 0:
        errs = "; ".join(r.get("error_message", "unknown error") for r in records)
        raise RuntimeError(f"All training runs failed: {errs}")

    return {
        "status": "completed",
        "summary": f"{ok_count}/{len(records)} models trained (seed={seed})",
        "outputs": {
            "actual_results": {
                "experiments": records,
                "random_seed": seed,
                "test_size": test_size,
                "cv_folds": cv_folds,
            }
        },
        "interpretation": f"Executed {ok_count}/{len(records)} controlled experiment(s) with random_seed={seed} on identical data splits.",
    }
