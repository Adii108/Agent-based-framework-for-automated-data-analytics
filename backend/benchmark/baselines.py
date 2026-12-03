"""Controlled comparative baselines (Simple LLM, Tool-Using ReAct, AutoAnalytics Modular Agent)."""

from __future__ import annotations

import json
import time
from typing import Any

import pandas as pd

from backend.agents.code_generator import generate_python_code, repair_python_code
from backend.agents.evidence_validator import verify_narrative_numbers
from backend.benchmark.metrics import evaluate_closed_form_record, extract_format
from backend.config import GROQ_MODEL
from backend.llm import get_usage_snapshot, invoke_llm, reset_usage_tracker, strip_code_fences
from backend.state import PrivacyMode
from backend.tools.ingestion import load_dataset
from backend.tools.privacy import sanitize_data_profile
from backend.tools.profiler import profile_dataframe
from backend.tools.sandbox import execute_sandboxed_code


def _compact_schema(sanitized_profile: dict[str, Any]) -> dict[str, Any]:
    """Token-efficient schema summary preserving privacy constraints cleanly."""
    cols_out: dict[str, Any] = {}
    for cname, cm in list((sanitized_profile.get("columns") or {}).items())[:35]:
        entry: dict[str, Any] = {
            "dtype": cm.get("dtype"),
            "type": cm.get("semantic_type"),
            "nulls": cm.get("null_count"),
            "unique": cm.get("unique_count"),
        }
        if cm.get("stats"):
            entry["stats"] = cm["stats"]
        if sanitized_profile.get("privacy_mode") != "STRICT" and cm.get("sample_summary"):
            entry["samples"] = cm["sample_summary"][:4]
        cols_out[cname] = entry
    return {
        "rows": sanitized_profile.get("row_count"),
        "cols": sanitized_profile.get("column_count"),
        "privacy_mode": sanitized_profile.get("privacy_mode", "STRICT"),
        "columns": cols_out,
    }


def _build_question_prompt(item: dict[str, Any], sanitized_profile: dict[str, Any]) -> str:
    compact = _compact_schema(sanitized_profile)
    return (
        f"Dataset Schema ({compact['rows']} rows x {compact['cols']} cols, {compact['privacy_mode']} privacy):\n"
        f"{json.dumps(compact['columns'], default=str)}\n\n"
        f"Question: {item['question']}\n"
        f"Constraints: {item.get('constraints', '')}\n"
        f"Required Output Format (follow EXACTLY, preserving @tag[...] syntax): {item.get('format', '')}\n"
    )


def _synthesize_closed_form(
    item: dict[str, Any],
    computed_output: Any,
    stdout: str,
    model_name: str = GROQ_MODEL,
) -> str:
    """Use LLM to format sandbox-computed values into exact @tag[val] DAEval closed-form string."""
    prompt = (
        "Format the computed analytical output into the exact required closed-form output string.\n"
        f"Question: {item['question']}\n"
        f"Constraints: {item.get('constraints', '')}\n"
        f"Required Format: {item.get('format', '')}\n"
        f"Computed Sandbox Result: {json.dumps(computed_output, default=str)}\n"
        f"Sandbox Stdout: {stdout[:1200]}\n\n"
        "Rules:\n"
        "1. Output ONLY the exact required @tag[value] string(s) using computed values above.\n"
        "2. Strictly follow rounding/precision specified in Constraints.\n"
        "3. Do NOT fabricate any number not computed in Result or Stdout."
    )
    return invoke_llm(prompt, temperature=0.0, max_tokens=256, model_name=model_name).strip()


def run_baseline_simple_llm(
    item: dict[str, Any],
    df: pd.DataFrame,
    sanitized_profile: dict[str, Any],
    model_name: str = GROQ_MODEL,
) -> dict[str, Any]:
    """Baseline A: Direct schema-only LLM answering without Python sandbox execution."""
    reset_usage_tracker()
    t0 = time.perf_counter()
    raw_resp = ""
    err = ""
    try:
        prompt = (
            "You are answering a quantitative data analysis question using only the schema metadata provided.\n"
            + _build_question_prompt(item, sanitized_profile)
            + "\nReturn ONLY the required @tag[value] formatted answer(s)."
        )
        raw_resp = invoke_llm(prompt, temperature=0.0, max_tokens=350, model_name=model_name)
    except Exception as exc:
        err = str(exc)

    usage = get_usage_snapshot()
    return {
        "response_text": raw_resp,
        "execution_attempted": False,
        "execution_success": False,
        "repair_attempted": False,
        "evidence_grounded": False,
        "latency_sec": round(time.perf_counter() - t0, 3),
        "total_tokens": usage.get("total_tokens", 0),
        "error": err,
    }


def run_baseline_react_tool(
    item: dict[str, Any],
    df: pd.DataFrame,
    sanitized_profile: dict[str, Any],
    model_name: str = GROQ_MODEL,
    max_turns: int = 3,
) -> dict[str, Any]:
    """Baseline B: Tool-Using ReAct iterative LLM -> Python sandbox loop without planning/inspection/evidence gating."""
    reset_usage_tracker()
    t0 = time.perf_counter()
    observations: list[str] = []
    final_text = ""
    exec_attempted = False
    exec_ok = False
    last_result: Any = None
    last_stdout = ""
    err = ""

    base_q = _build_question_prompt(item, sanitized_profile)
    for turn in range(max_turns):
        try:
            prompt = (
                "You are a ReAct data analysis agent with a Python sandbox (`df`, `pd`, `np`, `scipy`, `sklearn`).\n"
                + base_q
                + (f"\nPrevious Observations:\n" + "\n".join(observations) if observations else "")
                + "\nIf you need to compute answers in Python, respond ONLY with ```python ... ``` setting `result = {...}` and printing outputs.\n"
                "Once you have verified results, respond ONLY with the final formatted `@tag[value]` answer string."
            )
            reply = invoke_llm(prompt, temperature=0.0, max_tokens=700, model_name=model_name)
            if "@" in reply and "[" in reply and "```python" not in reply:
                final_text = reply
                break
            code = strip_code_fences(reply)
            if code:
                exec_attempted = True
                rec = execute_sandboxed_code(code, df, step_id=turn + 1, use_subprocess=True)
                if rec.get("success"):
                    exec_ok = True
                    last_result = rec.get("result")
                    last_stdout = rec.get("stdout", "")
                    observations.append(f"Turn {turn+1} SUCCESS: result={last_result} stdout={last_stdout[:600]}")
                else:
                    observations.append(f"Turn {turn+1} ERROR: {rec.get('error_message')}")
            else:
                final_text = reply
                break
        except Exception as exc:
            err = str(exc)
            break

    if not final_text and exec_ok:
        try:
            final_text = _synthesize_closed_form(item, last_result, last_stdout, model_name=model_name)
        except Exception as exc:
            err = str(exc)

    usage = get_usage_snapshot()
    return {
        "response_text": final_text,
        "execution_attempted": exec_attempted,
        "execution_success": exec_ok,
        "repair_attempted": len(observations) > 1,
        "evidence_grounded": exec_ok,
        "latency_sec": round(time.perf_counter() - t0, 3),
        "total_tokens": usage.get("total_tokens", 0),
        "error": err,
    }


def run_baseline_autoanalytics(
    item: dict[str, Any],
    df: pd.DataFrame,
    profile: dict[str, Any],
    privacy_mode: PrivacyMode = "STRICT",
    model_name: str = GROQ_MODEL,
) -> dict[str, Any]:
    """Baseline C: AutoAnalytics Modular Agentic Pipeline (Plan -> Codegen -> Sandbox -> Repair -> Evidence -> Format)."""
    reset_usage_tracker()
    t0 = time.perf_counter()
    sanitized = sanitize_data_profile(profile, mode=privacy_mode)
    final_text = ""
    exec_attempted = False
    exec_ok = False
    repair_attempted = False
    grounded = False
    err = ""

    task_spec = {
        "user_goal": item["question"],
        "analytical_question": item["question"],
        "constraints": [item.get("constraints", "")],
        "expected_output": item.get("format", ""),
    }
    step = {
        "id": 1,
        "objective": (
            f"{item['question']} | Constraints: {item.get('constraints', '')} | "
            f"Store every required answer key cleanly in `result` matching format: {item.get('format', '')}"
        ),
        "operation": "analyze",
        "required_data": list((profile.get("columns") or {}).keys()),
        "expected_output": item.get("format", "JSON dict with computed numeric answers"),
    }

    try:
        code = generate_python_code(
            step=step,
            task_spec=task_spec,
            data_context=sanitized,
            privacy_mode=privacy_mode,
            model_name=model_name,
        )
        exec_attempted = True
        rec = execute_sandboxed_code(code, df, step_id=1, use_subprocess=True)
        if not rec.get("success") and rec.get("error_message"):
            repair_attempted = True
            code = repair_python_code(
                failed_code=code,
                error_message=rec["error_message"],
                step=step,
                data_context=sanitized,
                privacy_mode=privacy_mode,
                model_name=model_name,
            )
            rec = execute_sandboxed_code(code, df, step_id=2, use_subprocess=True)

        if rec.get("success"):
            exec_ok = True
            final_text = _synthesize_closed_form(
                item, rec.get("result"), rec.get("stdout", ""), model_name=model_name
            )
            ver = verify_narrative_numbers(
                final_text,
                evidence=[{"metric_name": "sandbox_result", "metric_value": rec.get("result")}],
                execution_history=[rec],
            )
            grounded = bool(ver.get("grounded", False))
        else:
            err = rec.get("error_message", "Execution failed")
    except Exception as exc:
        err = str(exc)

    usage = get_usage_snapshot()
    return {
        "response_text": final_text,
        "execution_attempted": exec_attempted,
        "execution_success": exec_ok,
        "repair_attempted": repair_attempted,
        "evidence_grounded": grounded,
        "latency_sec": round(time.perf_counter() - t0, 3),
        "total_tokens": usage.get("total_tokens", 0),
        "error": err,
    }


def evaluate_item_with_baseline(
    item: dict[str, Any],
    baseline_name: str,
    privacy_mode: PrivacyMode = "STRICT",
    model_name: str = GROQ_MODEL,
) -> dict[str, Any]:
    """Load DAEval CSV table, run chosen baseline, and score with official eval_closed_form logic."""
    csv_path = item["table_path"]
    df = load_dataset(csv_path)
    profile = profile_dataframe(df, dataset_name=item["file_name"], dataset_path=csv_path)
    sanitized = sanitize_data_profile(profile, mode=privacy_mode)

    if baseline_name == "simple_llm":
        run_out = run_baseline_simple_llm(item, df, sanitized, model_name=model_name)
    elif baseline_name == "react_tool":
        run_out = run_baseline_react_tool(item, df, sanitized, model_name=model_name)
    elif baseline_name == "autoanalytics":
        run_out = run_baseline_autoanalytics(item, df, profile, privacy_mode=privacy_mode, model_name=model_name)
    else:
        raise ValueError(f"Unknown baseline: {baseline_name}")

    scored = evaluate_closed_form_record(run_out["response_text"], item["common_answers"])
    expected_keys = [str(p[0]) for p in item["common_answers"] if len(p) >= 2]
    all_correct = bool(scored["correctness"] and all(scored["correctness"].values()))

    failure_cat: str | None = None
    if not all_correct:
        if run_out.get("error"):
            failure_cat = "execution_error" if run_out["execution_attempted"] else "llm_error"
        elif not all(k in scored["extracted"] for k in expected_keys):
            failure_cat = "extraction_error"
        else:
            failure_cat = "value_mismatch"

    return {
        "id": item["id"],
        "file_name": item["file_name"],
        "level": item.get("level", ""),
        "concepts": item.get("concepts", []),
        "question": item["question"],
        "expected_answers": item["common_answers"],
        "expected_keys": expected_keys,
        "response_text": run_out["response_text"],
        "extracted": scored["extracted"],
        "correctness": scored["correctness"],
        "is_exact_abq": all_correct,
        "failure_category": failure_cat,
        "execution_attempted": run_out["execution_attempted"],
        "execution_success": run_out["execution_success"],
        "repair_attempted": run_out["repair_attempted"],
        "evidence_grounded": run_out["evidence_grounded"],
        "privacy_compliant": True,
        "latency_sec": run_out["latency_sec"],
        "total_tokens": run_out["total_tokens"],
        "error": run_out.get("error", ""),
    }
