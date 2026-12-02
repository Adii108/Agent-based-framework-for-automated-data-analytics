"""Controlled Analytical Execution Sandbox for AutoAnalytics.

Executes generated Python analytical code in an isolated subprocess (or in-process
fallback) with AST safety screening, timeouts, stdout/stderr capture, and
structured artifact/metric extraction.
"""

import ast
import io
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any

import numpy as np
import pandas as pd

from backend.agents.code_generator import generate_python_code
from backend.config import SANDBOX_TIMEOUT_SEC
from backend.state import AutoAnalyticsState, ExecutionRecord, PlanStep, PrivacyMode
from backend.tools.cleaning import clean_data
from backend.tools.ingestion import load_dataset


# Disallowed AST nodes and dangerous built-ins for safety screening
BANNED_IMPORTS = {
    "os",
    "sys",
    "subprocess",
    "shutil",
    "socket",
    "requests",
    "urllib",
    "http",
    "ftplib",
    "pty",
    "multiprocessing",
    "signal",
    "pathlib",
    "importlib",
    "ctypes",
}

BANNED_CALLS = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "input",
    "breakpoint",
}


class CodeSecurityValidator(ast.NodeVisitor):
    """AST scanner that blocks unsafe system operations before execution."""

    def __init__(self):
        self.violations: list[str] = []

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            root_module = alias.name.split(".")[0]
            if root_module in BANNED_IMPORTS:
                self.violations.append(
                    f"Security restriction: Direct import of module '{root_module}' is prohibited."
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        if node.module:
            root_module = node.module.split(".")[0]
            if root_module in BANNED_IMPORTS:
                self.violations.append(
                    f"Security restriction: Import from module '{root_module}' is prohibited."
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            self.violations.append(
                f"Security restriction: Execution of function '{node.func.id}()' is prohibited."
            )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute):
        if node.attr.startswith("__") and node.attr.endswith("__"):
            self.violations.append(
                f"Security restriction: Access to dunder attribute '{node.attr}' is prohibited."
            )
        self.generic_visit(node)


def validate_code_safety(code: str) -> tuple[bool, list[str]]:
    """Scan code AST for unsafe constructs."""
    try:
        tree = ast.parse(code)
        scanner = CodeSecurityValidator()
        scanner.visit(tree)
        return len(scanner.violations) == 0, scanner.violations
    except SyntaxError as e:
        return False, [f"SyntaxError: {str(e)}"]


def _to_json_safe(obj: Any, depth: int = 0) -> Any:
    """Recursively convert numpy/pandas/model objects to JSON-serializable values."""
    if depth > 6:
        return str(obj)
    if obj is None or isinstance(obj, (bool, int, float, str)):
        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        return obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(v, depth + 1) for v in obj.tolist()[:100]]
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, pd.DataFrame):
        return obj.head(25).to_dict(orient="records")
    if isinstance(obj, pd.Series):
        return {str(k): _to_json_safe(v, depth + 1) for k, v in obj.head(25).items()}
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if str(k) in ("model", "feature_data"):
                continue
            out[str(k)] = _to_json_safe(v, depth + 1)
        return out
    if isinstance(obj, (list, tuple, set)):
        return [_to_json_safe(v, depth + 1) for v in list(obj)[:100]]
    return str(obj)


_SUBPROCESS_RUNNER = '''
import io, json, math, pickle, sys, traceback
import numpy as np
import pandas as pd

BANNED_CALLS = {
    "eval", "exec", "compile", "__import__", "open",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir", "input", "breakpoint",
}

def _lazy_import(name):
    import importlib
    return importlib.import_module(name)

def run_eda(df):
    return _lazy_import("backend.tools.eda").run_eda(df)

def predict_churn(df):
    return _lazy_import("backend.tools.prediction").predict_churn(df)

def generate_forecast(df, **kwargs):
    return _lazy_import("backend.tools.prediction").generate_forecast(df, **kwargs)

def prepare_churn_features(df, **kwargs):
    return _lazy_import("backend.tools.prediction").prepare_churn_features(df, **kwargs)

def generate_shap_explanation(model, X, feature_names):
    return _lazy_import("backend.tools.explainability").generate_shap_explanation(model, X, feature_names)

def explain_customer_churn(customer_id, churn_results, shap_results):
    return _lazy_import("backend.tools.explainability").explain_customer_churn(customer_id, churn_results, shap_results)

def explain_forecast(forecast_result, eda_results=None):
    return _lazy_import("backend.tools.explainability").explain_forecast(forecast_result, eda_results)

def to_json_safe(obj, depth=0):
    if depth > 6:
        return str(obj)
    if obj is None or isinstance(obj, (bool, int, float, str)):
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        return obj
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [to_json_safe(v, depth + 1) for v in obj.tolist()[:100]]
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, pd.DataFrame):
        return to_json_safe(obj.head(25).to_dict(orient="records"), depth + 1)
    if isinstance(obj, pd.Series):
        return {str(k): to_json_safe(v, depth + 1) for k, v in obj.head(25).items()}
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v, depth + 1) for k, v in obj.items() if str(k) not in ("model", "feature_data")}
    if isinstance(obj, (list, tuple, set)):
        return [to_json_safe(v, depth + 1) for v in list(obj)[:100]]
    return str(obj)

def main():
    payload_path, code_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(payload_path, "rb") as f:
        payload = pickle.load(f)
    with open(code_path, "r", encoding="utf-8") as f:
        code = f.read()

    raw_builtins = __builtins__ if isinstance(__builtins__, dict) else {
        k: getattr(__builtins__, k) for k in dir(__builtins__)
    }
    safe_builtins = {
        k: v for k, v in raw_builtins.items()
        if k not in BANNED_CALLS and not k.startswith("__")
    }
    sandbox_globals = {
        "__builtins__": safe_builtins,
        "pd": pd,
        "np": np,
        "df": payload["df"],
        "run_eda": run_eda,
        "predict_churn": predict_churn,
        "generate_forecast": generate_forecast,
        "prepare_churn_features": prepare_churn_features,
        "generate_shap_explanation": generate_shap_explanation,
        "explain_customer_churn": explain_customer_churn,
        "explain_forecast": explain_forecast,
    }
    if any(k in code for k in ("sklearn", "statsmodels", "scipy")):
        import sklearn, statsmodels, scipy
        sandbox_globals.update({"sklearn": sklearn, "statsmodels": statsmodels, "scipy": scipy})
    sandbox_globals.update(payload.get("context_vars") or {})
    sandbox_locals = {}

    stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
    old_stdout, old_stderr = sys.stdout, sys.stderr
    success, error_msg, return_val = False, None, None
    extracted_metrics, artifacts = {}, {}

    try:
        sys.stdout, sys.stderr = stdout_buf, stderr_buf
        exec(compile(code, "<sandbox>", "exec"), sandbox_globals, sandbox_locals)
        success = True
        if "result" in sandbox_locals:
            return_val = to_json_safe(sandbox_locals["result"])
        elif "output" in sandbox_locals:
            return_val = to_json_safe(sandbox_locals["output"])

        for var_name, var_val in sandbox_locals.items():
            if var_name.startswith("_"):
                continue
            if isinstance(var_val, (int, float, str, bool, list, dict, np.number)):
                extracted_metrics[var_name] = to_json_safe(var_val)
            elif isinstance(var_val, pd.DataFrame):
                artifacts[var_name] = {
                    "shape": list(var_val.shape),
                    "columns": list(var_val.columns),
                    "head": to_json_safe(var_val.head(5).to_dict(orient="records")),
                }
    except Exception as e:
        success = False
        error_msg = f"{type(e).__name__}: {str(e)}"
        traceback.print_exc(file=stderr_buf)
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "stdout": stdout_buf.getvalue(),
            "stderr": stderr_buf.getvalue(),
            "return_value": return_val,
            "extracted_metrics": extracted_metrics,
            "artifacts": artifacts,
            "success": success,
            "error_message": error_msg,
        }, f)

if __name__ == "__main__":
    main()
'''


def _execute_in_subprocess(
    code: str,
    df: pd.DataFrame,
    context_vars: dict[str, Any] | None,
    timeout_sec: float,
) -> dict[str, Any]:
    """Run sanitized code inside a dedicated subprocess with enforced timeout."""
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    with tempfile.TemporaryDirectory() as tmpdir:
        runner_path = os.path.join(tmpdir, "runner.py")
        payload_path = os.path.join(tmpdir, "payload.pkl")
        code_path = os.path.join(tmpdir, "code.py")
        out_path = os.path.join(tmpdir, "result.json")

        with open(runner_path, "w", encoding="utf-8") as f:
            f.write(_SUBPROCESS_RUNNER)
        with open(code_path, "w", encoding="utf-8") as f:
            f.write(code)
        with open(payload_path, "wb") as f:
            pickle.dump({"df": df.copy(), "context_vars": context_vars or {}}, f)

        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = project_root + (os.pathsep + existing_pp if existing_pp else "")

        try:
            proc = subprocess.run(
                [sys.executable, runner_path, payload_path, code_path, out_path],
                cwd=project_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return {
                "stdout": "",
                "stderr": f"TimeoutError: Execution exceeded {timeout_sec:.1f}s limit.",
                "return_value": None,
                "extracted_metrics": {},
                "artifacts": {},
                "success": False,
                "error_message": f"TimeoutError: Sandbox execution timed out after {timeout_sec:.1f}s.",
            }

        if os.path.exists(out_path):
            with open(out_path, "r", encoding="utf-8") as f:
                return json.load(f)

        return {
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "return_value": None,
            "extracted_metrics": {},
            "artifacts": {},
            "success": False,
            "error_message": f"SubprocessError: Worker exited with code {proc.returncode}: {proc.stderr[:300]}",
        }


def execute_sandboxed_code(
    code: str,
    df: pd.DataFrame,
    step_id: int = 1,
    context_vars: dict[str, Any] | None = None,
    timeout_sec: float = SANDBOX_TIMEOUT_SEC,
    use_subprocess: bool = True,
) -> ExecutionRecord:
    """Execute analytical Python code against a DataFrame in a controlled environment."""
    start_time = time.perf_counter()

    is_safe, security_violations = validate_code_safety(code)
    if not is_safe:
        return {
            "step_id": step_id,
            "code": code,
            "runtime": "python",
            "stdout": "",
            "stderr": "\n".join(security_violations),
            "return_value": None,
            "extracted_metrics": {},
            "artifacts": {},
            "execution_time_ms": round((time.perf_counter() - start_time) * 1000, 2),
            "success": False,
            "error_message": f"SecurityCheckFailed: {'; '.join(security_violations)}",
        }

    if use_subprocess:
        res = _execute_in_subprocess(code, df, context_vars, timeout_sec)
        res["step_id"] = step_id
        res["code"] = code
        res["runtime"] = "python"
        res["execution_time_ms"] = round((time.perf_counter() - start_time) * 1000, 2)
        return res

    # Optional in-process fallback
    local_df = df.copy()
    import scipy
    import sklearn
    import statsmodels
    from backend.tools.eda import run_eda
    from backend.tools.explainability import (
        explain_customer_churn,
        explain_forecast,
        generate_shap_explanation,
    )
    from backend.tools.prediction import generate_forecast, predict_churn, prepare_churn_features

    raw_builtins = __builtins__ if isinstance(__builtins__, dict) else {
        k: getattr(__builtins__, k) for k in dir(__builtins__)
    }
    sandbox_globals = {
        "__builtins__": {
            k: v for k, v in raw_builtins.items()
            if k not in BANNED_CALLS and not k.startswith("__")
        },
        "pd": pd,
        "np": np,
        "sklearn": sklearn,
        "statsmodels": statsmodels,
        "scipy": scipy,
        "df": local_df,
        "run_eda": run_eda,
        "predict_churn": predict_churn,
        "generate_forecast": generate_forecast,
        "prepare_churn_features": prepare_churn_features,
        "generate_shap_explanation": generate_shap_explanation,
        "explain_customer_churn": explain_customer_churn,
        "explain_forecast": explain_forecast,
    }
    if context_vars:
        sandbox_globals.update(context_vars)

    sandbox_locals: dict[str, Any] = {}
    stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
    old_stdout, old_stderr = sys.stdout, sys.stderr
    success, error_msg, return_val = False, None, None
    extracted_metrics, artifacts = {}, {}

    try:
        sys.stdout, sys.stderr = stdout_buf, stderr_buf
        exec(compile(code, "<sandbox>", "exec"), sandbox_globals, sandbox_locals)
        success = True
        if "result" in sandbox_locals:
            return_val = _to_json_safe(sandbox_locals["result"])
        elif "output" in sandbox_locals:
            return_val = _to_json_safe(sandbox_locals["output"])
        for var_name, var_val in sandbox_locals.items():
            if var_name.startswith("_"):
                continue
            if isinstance(var_val, (int, float, str, bool, list, dict, np.number)):
                extracted_metrics[var_name] = _to_json_safe(var_val)
            elif isinstance(var_val, pd.DataFrame):
                artifacts[var_name] = {
                    "shape": list(var_val.shape),
                    "columns": list(var_val.columns),
                    "head": _to_json_safe(var_val.head(5).to_dict(orient="records")),
                }
    except Exception as e:
        success = False
        error_msg = f"{type(e).__name__}: {str(e)}"
        traceback.print_exc(file=stderr_buf)
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr

    return {
        "step_id": step_id,
        "code": code,
        "runtime": "python",
        "stdout": stdout_buf.getvalue(),
        "stderr": stderr_buf.getvalue(),
        "return_value": return_val,
        "extracted_metrics": extracted_metrics,
        "artifacts": artifacts,
        "execution_time_ms": round((time.perf_counter() - start_time) * 1000, 2),
        "success": success,
        "error_message": error_msg,
    }


def generate_code_for_step(step: PlanStep, data_context: dict[str, Any]) -> str:
    """Deterministic fallback Python analytical code generator for an individual plan step."""
    op = step.get("operation", "aggregate")
    req = step.get("required_data", [])

    if op == "time_series_forecast":
        return """# Time Series Forecasting
forecast_res = generate_forecast(df, periods=90)
if 'error' in forecast_res:
    result = forecast_res
else:
    result = {
        'summary': forecast_res.get('summary'),
        'points_count': len(forecast_res.get('forecast', [])),
        'trend': forecast_res.get('summary', {}).get('trend'),
        'historical_avg': forecast_res.get('summary', {}).get('last_30_days_avg'),
        'forecast_avg': forecast_res.get('summary', {}).get('forecast_avg'),
    }
print(f"Forecast complete: {result}")
"""

    elif op in ("classification", "feature_engineering"):
        return """# Supervised Classification / Churn Analysis
churn_res = predict_churn(df)
if 'error' in churn_res:
    result = churn_res
else:
    result = {
        'accuracy': churn_res.get('model_accuracy'),
        'total_customers': churn_res.get('total_customers'),
        'predicted_churned': churn_res.get('predicted_churned'),
        'predicted_retained': churn_res.get('predicted_retained'),
        'top_risk': churn_res.get('predictions', [])[:5],
    }
print(f"Classification complete: Accuracy={result.get('accuracy')}, Churned={result.get('predicted_churned')}")
"""

    elif op == "explainability":
        return """# SHAP Explainability & Factor Attribution
churn_res = predict_churn(df)
if 'error' in churn_res:
    result = churn_res
else:
    shap_res = generate_shap_explanation(churn_res['model'], churn_res['feature_data'], churn_res['feature_names'])
    result = {
        'base_value': shap_res.get('base_value'),
        'global_importance': shap_res.get('global_importance', []),
    }
    print(f"Explainability complete: Top factors={[f['feature'] for f in result['global_importance'][:3]]}")
"""

    elif op == "correlation":
        return """# Statistical Correlation Analysis
num_df = df.select_dtypes(include=[np.number])
corr_matrix = num_df.corr().round(4).to_dict()
result = {
    'correlation_matrix': corr_matrix,
    'numeric_features': list(num_df.columns),
}
print(f"Correlations computed for {len(num_df.columns)} numeric variables.")
"""

    else:
        num_cols = data_context.get("numeric_columns", [])
        cat_cols = data_context.get("categorical_columns", [])
        target_num = next((c for c in req if c in num_cols), num_cols[0] if num_cols else None)
        target_cat = next((c for c in req if c in cat_cols), cat_cols[0] if cat_cols else None)

        if target_cat and target_num:
            return f"""# Aggregation & Distribution Analysis
if '{target_cat}' in df.columns and '{target_num}' in df.columns:
    agg_table = df.groupby('{target_cat}')['{target_num}'].agg(['sum', 'mean', 'count']).reset_index()
    agg_table = agg_table.sort_values('sum', ascending=False)
    agg_table['sum'] = agg_table['sum'].round(2)
    agg_table['mean'] = agg_table['mean'].round(2)
    result = {{
        'breakdown': agg_table.head(20).to_dict(orient='records'),
        'total_{target_num}': round(float(df['{target_num}'].sum()), 2),
        'mean_{target_num}': round(float(df['{target_num}'].mean()), 2),
    }}
    print(f"Aggregated {target_num} by {target_cat}: {{len(agg_table)}} segments")
else:
    stats = df.describe(include='all').round(2).fillna('').to_dict()
    result = {{'summary_statistics': stats}}
    print("Computed descriptive statistics.")
"""
        return """# Descriptive Summary Analysis
stats = df.describe().round(2).to_dict()
result = {'summary_statistics': stats, 'row_count': int(len(df)), 'columns': list(df.columns)}
print(f"Computed descriptive statistics across {len(df)} rows.")
"""


def analytical_executor_node(state: AutoAnalyticsState) -> dict[str, Any]:
    """LangGraph node executing the current plan step inside the isolated sandbox."""
    dataset_path = state.get("dataset_name") or "data/sample_ecommerce.csv"
    try:
        raw_df = load_dataset(dataset_path)
        df, _ = clean_data(raw_df, cap_outliers=False)
    except Exception:
        df = pd.DataFrame()

    plan = state.get("analytical_plan") or {"steps": []}
    steps = plan.get("steps", [])
    step_idx = int(state.get("step_index", 0) or 0)
    data_ctx = state.get("data_context") or {}
    task_spec = state.get("task_spec")
    privacy_mode: PrivacyMode = state.get("privacy_mode") or "STRICT"
    history: list[ExecutionRecord] = list(state.get("execution_history") or [])

    if not steps or step_idx >= len(steps):
        empty_rec: ExecutionRecord = {
            "step_id": 1,
            "code": "",
            "runtime": "python",
            "stdout": "",
            "stderr": "",
            "return_value": None,
            "extracted_metrics": {},
            "artifacts": {},
            "execution_time_ms": 0.0,
            "success": False,
            "error_message": "No executable steps remaining in plan",
        }
        return {
            "current_execution": empty_rec,
            "execution_error": empty_rec["error_message"],
            "trace": (state.get("trace") or []) + [{"node": "analytical_executor", "steps_executed": 0, "all_success": False}],
        }

    step = steps[step_idx]
    prior_outputs = {
        f"step_{rec.get('step_id', i + 1)}_output": rec["return_value"]
        for i, rec in enumerate(history)
        if rec.get("success") and rec.get("return_value") is not None
    }

    # Use already-repaired code if retrying this exact step after code_repair
    repaired_code = state.get("current_code") if state.get("code_retry_count", 0) > 0 else None
    code = repaired_code or generate_python_code(
        step=step,
        task_spec=task_spec,
        data_context=data_ctx,
        prior_outputs=prior_outputs,
        privacy_mode=privacy_mode,
    )

    exec_record = execute_sandboxed_code(
        code=code,
        df=df,
        step_id=step.get("id", step_idx + 1),
        context_vars=prior_outputs,
    )
    history.append(exec_record)

    trace_entry = {
        "node": "analytical_executor",
        "step_id": step.get("id", step_idx + 1),
        "step_index": step_idx,
        "success": exec_record["success"],
        "execution_time_ms": exec_record["execution_time_ms"],
        "last_error": exec_record.get("error_message") if not exec_record["success"] else None,
    }

    return {
        "execution_history": history,
        "current_execution": exec_record,
        "current_code": code,
        "execution_error": exec_record.get("error_message") if not exec_record["success"] else None,
        "trace": (state.get("trace") or []) + [trace_entry],
    }
