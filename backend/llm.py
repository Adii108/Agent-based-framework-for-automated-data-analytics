"""Resilient LLM client with exponential backoff, rate-limit model fallback, and token telemetry."""

import contextvars
import json
import logging
import re
import time
from typing import Any

from groq import APIConnectionError, APITimeoutError, BadRequestError, InternalServerError, RateLimitError
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from backend.config import GROQ_API_KEY, GROQ_FALLBACK_MODELS, GROQ_MODEL, LLM_TIMEOUT_SEC

logger = logging.getLogger("autoanalytics.llm")

_usage_tracker_var: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "autoanalytics_llm_usage", default=None
)


def reset_usage_tracker() -> dict[str, Any]:
    """Initialize a fresh per-request token and latency tracker."""
    tracker = {
        "llm_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "total_llm_latency_ms": 0.0,
        "model": GROQ_MODEL,
        "models_used": [],
    }
    _usage_tracker_var.set(tracker)
    return tracker


def get_usage_snapshot() -> dict[str, Any]:
    """Return a copy of the current request's token/latency telemetry."""
    tracker = _usage_tracker_var.get()
    if not tracker:
        return {
            "llm_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "total_llm_latency_ms": 0.0,
            "model": GROQ_MODEL,
            "models_used": [],
        }
    return dict(tracker)


def _record_usage(response: Any, elapsed_ms: float, model_used: str) -> None:
    """Extract token counts from LangChain AIMessage metadata and accumulate."""
    tracker = _usage_tracker_var.get()
    if tracker is None:
        return

    prompt_toks = 0
    completion_toks = 0
    total_toks = 0

    usage_meta = getattr(response, "usage_metadata", None) or {}
    if isinstance(usage_meta, dict) and usage_meta:
        prompt_toks = int(usage_meta.get("input_tokens", 0) or 0)
        completion_toks = int(usage_meta.get("output_tokens", 0) or 0)
        total_toks = int(usage_meta.get("total_tokens", prompt_toks + completion_toks) or 0)
    else:
        resp_meta = getattr(response, "response_metadata", None) or {}
        tok_usage = resp_meta.get("token_usage") or {}
        if isinstance(tok_usage, dict):
            prompt_toks = int(tok_usage.get("prompt_tokens", 0) or 0)
            completion_toks = int(tok_usage.get("completion_tokens", 0) or 0)
            total_toks = int(tok_usage.get("total_tokens", prompt_toks + completion_toks) or 0)

    tracker["llm_calls"] += 1
    tracker["prompt_tokens"] += prompt_toks
    tracker["completion_tokens"] += completion_toks
    tracker["total_tokens"] += total_toks
    tracker["total_llm_latency_ms"] = round(tracker["total_llm_latency_ms"] + elapsed_ms, 2)
    tracker["model"] = model_used
    if model_used not in tracker["models_used"]:
        tracker["models_used"].append(model_used)


def get_llm(temperature: float = 0.0, max_tokens: int = 1024, model_name: str | None = None) -> ChatGroq:
    """Create a configured ChatGroq client."""
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not configured in environment.")
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model=model_name or GROQ_MODEL,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=min(LLM_TIMEOUT_SEC, 25.0),
        max_retries=0,
    )


def _log_retry(retry_state) -> None:
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    logger.warning("Groq transient retry #%s: %s", retry_state.attempt_number, exc)


@retry(
    reraise=True,
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=1, min=1, max=3),
    retry=retry_if_exception_type((APITimeoutError, APIConnectionError, InternalServerError)),
    before_sleep=_log_retry,
)
def _invoke_with_transient_retry(llm: ChatGroq, payload: Any) -> Any:
    return llm.invoke(payload)


_PLAIN_TEXT_SYSTEM_GUARD = (
    "Respond strictly in plain text and standard markdown formatting (for example ```python ... ``` code blocks). "
    "NEVER invoke native API tool_calls, function schemas, or Harmony tool tags."
)


def _with_plain_text_guard(payload: Any) -> Any:
    """Wrap or prepend a plain-text SystemMessage guard so Groq tool-tuned weights do not trigger tool_use_failed."""
    if isinstance(payload, str):
        return [SystemMessage(content=_PLAIN_TEXT_SYSTEM_GUARD), HumanMessage(content=payload)]
    if isinstance(payload, list):
        has_guard = any(
            isinstance(m, SystemMessage) and "tool_calls" in str(getattr(m, "content", "")).lower()
            for m in payload
        )
        if has_guard:
            return payload
        return [SystemMessage(content=_PLAIN_TEXT_SYSTEM_GUARD)] + list(payload)
    return payload


def _extract_code_from_tool_use_error(exc: Exception) -> str | None:
    """Recover generated Python/content if Groq 400 tool_use_failed returned valid code in failed_generation."""
    body = getattr(exc, "body", None)
    failed = ""
    if isinstance(body, dict):
        err_obj = body.get("error") if isinstance(body.get("error"), dict) else body
        failed = str(err_obj.get("failed_generation") or "")
    if not failed:
        m = re.search(r"'failed_generation'\s*:\s*(['\"])(.*?)\1\s*[,}]", str(exc), flags=re.DOTALL)
        if m:
            failed = m.group(2)
    if not failed:
        return None
    # Try parsing {"name": "python", "arguments": ...}
    m_arg = re.search(r'"arguments"\s*:\s*(.*)\}\s*$', failed, flags=re.DOTALL)
    if m_arg:
        raw_arg = m_arg.group(1).strip()
        try:
            parsed = json.loads(raw_arg)
            if isinstance(parsed, dict) and "code" in parsed:
                raw_arg = str(parsed["code"])
            elif isinstance(parsed, str):
                raw_arg = parsed
        except Exception:
            raw_arg = raw_arg.strip('"').replace("\\n", "\n")
        if raw_arg.strip():
            return f"```python\n{raw_arg.strip()}\n```"
    return None


def invoke_llm(
    messages_or_prompt: list[BaseMessage] | Any,
    variables: dict[str, Any] | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    model_name: str | None = None,
) -> str:
    """Invoke Groq LLM with transient retry, tool_use_failed self-healing, rate-limit fallback, and token tracking."""
    payload = (
        messages_or_prompt.format_messages(**(variables or {}))
        if hasattr(messages_or_prompt, "format_messages")
        else messages_or_prompt
    )
    primary = model_name or GROQ_MODEL
    candidates = [primary] + [m for m in GROQ_FALLBACK_MODELS if m != primary]

    last_exc: Exception | None = None
    for round_idx in range(2):
        for idx, candidate in enumerate(candidates):
            llm = get_llm(temperature=temperature, max_tokens=max_tokens, model_name=candidate)
            start = time.perf_counter()
            try:
                response = _invoke_with_transient_retry(llm, payload)
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                _record_usage(response, elapsed_ms, candidate)
                content = getattr(response, "content", response)
                return str(content).strip()
            except BadRequestError as exc:
                last_exc = exc
                if "tool_use_failed" in str(exc).lower():
                    logger.warning("Model '%s' hit tool_use_failed; retrying with plain-text guard.", candidate)
                    guarded = _with_plain_text_guard(payload)
                    try:
                        start_g = time.perf_counter()
                        resp_g = _invoke_with_transient_retry(llm, guarded)
                        _record_usage(resp_g, (time.perf_counter() - start_g) * 1000.0, candidate)
                        content_g = getattr(resp_g, "content", resp_g)
                        return str(content_g).strip()
                    except Exception as exc_g:
                        last_exc = exc_g
                        recovered = _extract_code_from_tool_use_error(exc_g) or _extract_code_from_tool_use_error(exc)
                        if recovered:
                            logger.warning("Recovered generated Python directly from failed_generation on '%s'.", candidate)
                            return recovered
                        if idx + 1 < len(candidates):
                            continue
                raise
            except RateLimitError as exc:
                last_exc = exc
                logger.warning("Model '%s' rate-limited (429); failing over (%s/%s, round %s)", candidate, idx + 1, len(candidates), round_idx + 1)
                continue
            except Exception as exc:
                last_exc = exc
                if (idx + 1 < len(candidates) or round_idx == 0) and "rate_limit" in str(exc).lower():
                    continue
                raise
        if round_idx == 0:
            time.sleep(9.0)

    assert last_exc is not None
    raise last_exc


def strip_code_fences(text: str) -> str:
    """Remove leading/trailing markdown code fences."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    return cleaned.strip()


def parse_json_response(text: str) -> dict[str, Any]:
    """Parse JSON from an LLM response, stripping fences or surrounding prose."""
    cleaned = strip_code_fences(text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return json.loads(cleaned[start : end + 1])
    raise ValueError("LLM response did not contain a valid JSON object.")
