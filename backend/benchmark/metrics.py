"""Official InfiAgent-DABench closed-form metrics (ABQ, PASQ, UASQ) and separated system metrics.

Direct port of InfiAgent/examples/DA-Agent/eval_closed_form.py scoring logic:
- extract_format: r"@(\\w+)\\[(.*?)\\]"
- is_equal: exact string match or abs(float(response) - float(label)) < 1e-6
- ABQ: evaluate_accuracy_by_question
- PASQ: evaluate_accuracy_proportional_by_sub_question_adjusted
- UASQ: evaluate_accuracy_by_sub_question
"""

from __future__ import annotations

import re
from typing import Any


def extract_format(input_string: str) -> dict[str, str]:
    """Extract @answer_name[value] pairs identically to InfiAgent eval_closed_form.py."""
    pattern = r"@(\w+)\[(.*?)\]"
    matches = re.findall(pattern, str(input_string or ""))
    answer_names = [m[0] for m in matches]
    answers = [m[1].strip() for m in matches]
    return dict(zip(answer_names, answers))


def is_equal(response: Any, label: Any) -> bool:
    """Compare predicted answer against ground-truth label identically to eval_closed_form.py."""
    resp_s = str(response).strip()
    lbl_s = str(label).strip()
    if resp_s == lbl_s:
        return True
    try:
        # Handle comma formatting or trailing % if strictly matching float value
        resp_num = float(resp_s.replace(",", "").rstrip("%"))
        lbl_num = float(lbl_s.replace(",", "").rstrip("%"))
        if resp_s == str(response).strip() and lbl_s == str(label).strip():
            return abs(resp_num - lbl_num) < 1e-6
    except ValueError:
        pass
    try:
        return abs(float(response) - float(label)) < 1e-6
    except (ValueError, TypeError):
        return False


def evaluate_closed_form_record(
    response_text: str,
    common_answers: list[list[Any]],
) -> dict[str, Any]:
    """Score a single model response against ground-truth [[name, val], ...] sub-answers."""
    extracted = extract_format(response_text)
    correctness: dict[str, bool] = {}
    for pair in common_answers:
        if len(pair) < 2:
            continue
        ans_name, expected = str(pair[0]), pair[1]
        if ans_name in extracted:
            correctness[ans_name] = is_equal(extracted[ans_name], expected)
        else:
            # Fallback: if single answer and different tag name used, preserve strictness -> False
            correctness[ans_name] = False
    return {
        "extracted": extracted,
        "correctness": correctness,
    }


def evaluate_accuracy_by_question(results: list[dict[str, Any]]) -> float:
    """Official ABQ: fraction of questions where ALL sub-answers are correct."""
    if not results:
        return 0.0
    correct = sum(
        "correctness" in r and len(r["correctness"]) > 0 and all(r["correctness"].values())
        for r in results
    )
    return round(correct / len(results), 4)


def evaluate_accuracy_proportional_by_sub_question_adjusted(
    results: list[dict[str, Any]],
) -> float:
    """Official PASQ: mean per-question fraction of correct sub-answers."""
    if not results:
        return 0.0
    total = sum(
        (sum(r["correctness"].values()) / len(r["correctness"]))
        for r in results
        if "correctness" in r and len(r["correctness"]) > 0
    )
    return round(total / len(results), 4)


def evaluate_accuracy_by_sub_question(results: list[dict[str, Any]]) -> float:
    """Official UASQ: micro-averaged sub-question accuracy across all sub-answers."""
    total_sub = sum(len(r.get("correctness", {})) for r in results)
    if total_sub == 0:
        return 0.0
    correct_sub = sum(
        sum(r["correctness"].values())
        for r in results
        if "correctness" in r
    )
    return round(correct_sub / total_sub, 4)


def evaluate_accuracy_by_concept(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute official concept-wise ABQ, single-concept ABQ, >=2 concepts ABQ, and count breakdown."""
    by_concept: dict[str, dict[str, int]] = {}
    by_count: dict[int, dict[str, int]] = {}
    single_total = 0
    single_correct = 0
    ge2_total = 0
    ge2_correct = 0
    for r in results:
        concepts = r.get("concepts") or []
        ok = bool(r.get("correctness") and all(r["correctness"].values()))
        c_cnt = len(concepts)
        if c_cnt > 0:
            cnt_bucket = by_count.setdefault(c_cnt, {"correct": 0, "total": 0})
            cnt_bucket["total"] += 1
            if ok:
                cnt_bucket["correct"] += 1
        for c in concepts:
            bucket = by_concept.setdefault(str(c), {"correct": 0, "total": 0})
            bucket["total"] += 1
            if ok:
                bucket["correct"] += 1
        if c_cnt == 1:
            single_total += 1
            if ok:
                single_correct += 1
        if c_cnt >= 2:
            ge2_total += 1
            if ok:
                ge2_correct += 1

    concept_scores = {
        c: round(v["correct"] / max(v["total"], 1), 4)
        for c, v in sorted(by_concept.items())
    }
    count_scores = {
        str(k): round(v["correct"] / max(v["total"], 1), 4)
        for k, v in sorted(by_count.items())
    }
    return {
        "by_concept": concept_scores,
        "concept_count_accuracy": count_scores,
        "single_concept_abq": round(single_correct / max(single_total, 1), 4) if single_total else 0.0,
        "single_concept_count": single_total,
        "ge_2_concepts_abq": round(ge2_correct / max(ge2_total, 1), 4) if ge2_total else 0.0,
        "ge_2_concepts_count": ge2_total,
    }


def compute_separated_benchmark_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute official DAEval metrics cleanly separated from AutoAnalytics system metrics."""
    n = len(results)
    if n == 0:
        return {
            "official_daeval": {
                "ABQ": 0.0,
                "PSAQ": 0.0,
                "PASQ": 0.0,
                "UASQ": 0.0,
                "by_concept": {},
                "concept_count_accuracy": {},
                "single_concept_abq": 0.0,
                "ge_2_concepts_abq": 0.0,
            },
            "system_metrics": {},
            "failure_taxonomy": {},
        }

    concept_stats = evaluate_accuracy_by_concept(results)
    psaq = evaluate_accuracy_proportional_by_sub_question_adjusted(results)
    official = {
        "ABQ": evaluate_accuracy_by_question(results),
        "PSAQ": psaq,
        "PASQ": psaq,
        "UASQ": evaluate_accuracy_by_sub_question(results),
        "by_concept": concept_stats["by_concept"],
        "concept_count_accuracy": concept_stats["concept_count_accuracy"],
        "single_concept_abq": concept_stats["single_concept_abq"],
        "single_concept_count": concept_stats["single_concept_count"],
        "ge_2_concepts_abq": concept_stats["ge_2_concepts_abq"],
        "ge_2_concepts_count": concept_stats["ge_2_concepts_count"],
    }

    format_complete = sum(
        1 for r in results
        if r.get("expected_keys") and all(k in (r.get("extracted") or {}) for k in r["expected_keys"])
    )
    exec_attempts = [r for r in results if r.get("execution_attempted")]
    exec_success = sum(1 for r in exec_attempts if r.get("execution_success"))
    repair_attempts = [r for r in results if r.get("repair_attempted")]
    repair_recovered = sum(1 for r in repair_attempts if r.get("execution_success"))
    grounded = sum(1 for r in results if r.get("evidence_grounded"))
    privacy_ok = sum(1 for r in results if r.get("privacy_compliant", True))

    latencies = [float(r.get("latency_sec", 0.0)) for r in results]
    total_tokens = sum(int(r.get("total_tokens", 0)) for r in results)

    taxonomy: dict[str, int] = {}
    for r in results:
        cat = r.get("failure_category")
        if cat:
            taxonomy[cat] = taxonomy.get(cat, 0) + 1

    system_metrics = {
        "total_questions": n,
        "format_completion_rate": round(format_complete / n, 4),
        "execution_success_rate": round(exec_success / max(len(exec_attempts), 1), 4) if exec_attempts else 0.0,
        "error_recovery_rate": round(repair_recovered / max(len(repair_attempts), 1), 4) if repair_attempts else 0.0,
        "evidence_grounding_rate": round(grounded / n, 4),
        "privacy_compliance_rate": round(privacy_ok / n, 4),
        "avg_latency_sec": round(sum(latencies) / n, 3),
        "total_tokens": total_tokens,
        "avg_tokens_per_question": round(total_tokens / n, 1),
    }

    return {
        "official_daeval": official,
        "system_metrics": system_metrics,
        "failure_taxonomy": taxonomy,
    }
