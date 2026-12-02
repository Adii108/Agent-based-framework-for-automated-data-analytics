"""Chat orchestrator — classifies intent and formats privacy-aware responses."""

from langchain_core.prompts import ChatPromptTemplate

from backend.llm import invoke_llm
from backend.state import PrivacyMode
from backend.tools.privacy import mask_pii_in_text


CLASSIFY_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an intent classifier for an autonomous data analytics assistant.
Given a user question about their uploaded dataset, classify it into exactly ONE of these categories:

- sql_query: Simple factual lookups, counts, rankings, totals, filtering, or comparisons answerable directly with a single SQL query (e.g. "What is total revenue?", "Top 5 products by sales", "How many orders in West?")
- python_analysis: Multi-step statistical analysis, correlations, hypothesis tests, distributions, percentiles/quantiles, anomaly/unusual pattern detection, custom Python/Pandas transformations, or complex multi-step questions
- prediction: Questions about forecasting future revenue, predicting churn, or customer churn risk
- insight: Questions asking for business insights, key findings, or dataset summaries
- recommendation: Questions asking for business recommendations, action plans, or opportunities
- explain: Questions asking WHY a customer is at risk, why a prediction was made, or requesting SHAP/feature explanations
- general_chat: Greetings, thanks, help requests, or questions not about the data

Return ONLY the category name, nothing else.""",
    ),
    (
        "human",
        """Conversation context:
{history}

User question: {question}

Category:""",
    ),
])


FORMAT_RESPONSE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a helpful data analyst. The user asked a question and you have the SQL query result.
Provide a clear, concise answer based ONLY on the data provided. Never invent numbers.
If the data is empty, say you found no results.
Keep responses conversational, accurate, and data-driven.""",
    ),
    (
        "human",
        """User question: {question}

SQL query used:
{sql}

Query result:
{result}

Provide a helpful answer:""",
    ),
])


CHAT_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are AutoAnalytics Assistant, an evidence-grounded, privacy-aware autonomous data analytics assistant.
If the user greets you, greet them back concisely. If they ask what you can do, explain your capabilities:
- Answer natural language questions via safe SQL and sandboxed Python/Pandas execution
- Profile datasets and detect unusual patterns, correlations, and distributions
- Predict customer churn and forecast revenue with ARIMA + SHAP explanations
- Generate evidence-backed business insights and recommendations
- Enforce STRICT, STANDARD, or FULL privacy policies.""",
    ),
    (
        "human",
        "{question}",
    ),
])


PREDICTION_RESPONSE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a data analyst presenting prediction results.
Summarize the prediction data clearly and concisely using ONLY the actual numbers provided.
Never invent numbers. Keep it actionable.""",
    ),
    (
        "human",
        """User question: {question}

Prediction Results:
{prediction_data}

Provide a helpful summary:""",
    ),
])


EXPLAIN_RESPONSE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a data analyst explaining a model's prediction.
Use the SHAP/explainability data provided to give a clear explanation referencing the actual feature values and contributions. Never invent data.""",
    ),
    (
        "human",
        """User question: {question}

Explanation Data:
{explanation}

Provide a clear explanation:""",
    ),
])


def _sanitize_rows_for_llm(rows: list[dict], privacy_mode: PrivacyMode) -> list[dict]:
    """Redact PII/identifier fields in SQL result rows when STRICT or STANDARD privacy is active."""
    if privacy_mode == "FULL":
        return rows
    sensitive_tokens = ("email", "phone", "address", "postal", "ssn", "card", "password")
    if privacy_mode == "STRICT":
        sensitive_tokens = sensitive_tokens + ("customer_name", "contact", "name")
    sanitized = []
    for row in rows:
        clean_row = {}
        for k, v in row.items():
            kl = str(k).lower()
            if any(tok in kl for tok in sensitive_tokens) and not isinstance(v, (int, float)):
                clean_row[k] = "[REDACTED]"
            elif isinstance(v, str):
                clean_row[k] = mask_pii_in_text(v)
            else:
                clean_row[k] = v
        sanitized.append(clean_row)
    return sanitized


def classify_intent(
    question: str, conversation_history: list[dict] | None = None
) -> str:
    """Classify the user's question into an intent category."""
    history_text = ""
    if conversation_history:
        recent = conversation_history[-4:]
        history_text = "\n".join(f"{msg['role'].upper()}: {msg['content']}" for msg in recent)

    intent = invoke_llm(
        CLASSIFY_PROMPT,
        {"history": history_text or "No previous context.", "question": question},
        temperature=0.0,
        max_tokens=32,
    ).lower().replace(" ", "_")

    valid_intents = {
        "sql_query",
        "python_analysis",
        "prediction",
        "insight",
        "recommendation",
        "explain",
        "general_chat",
    }
    if intent not in valid_intents:
        intent = "python_analysis"
    return intent


def format_sql_response(
    question: str,
    sql: str,
    result: dict,
    privacy_mode: PrivacyMode = "STRICT",
) -> str:
    """Use the LLM to format a SQL result into a natural language answer."""
    data = result.get("data", [])
    safe_data = _sanitize_rows_for_llm(data[:20], privacy_mode)
    if len(data) > 20:
        result_text = str(safe_data) + f"\n... and {len(data) - 20} more rows (total {len(data)} rows)"
    else:
        result_text = str(safe_data)

    return invoke_llm(
        FORMAT_RESPONSE_PROMPT,
        {"question": question, "sql": sql, "result": result_text},
        temperature=0.1,
        max_tokens=1024,
    )


def format_prediction_response(question: str, prediction_data: str) -> str:
    """Use the LLM to format prediction results into a natural language answer."""
    return invoke_llm(
        PREDICTION_RESPONSE_PROMPT,
        {"question": question, "prediction_data": prediction_data},
        temperature=0.2,
        max_tokens=1024,
    )


def format_explain_response(question: str, explanation: str) -> str:
    """Use the LLM to format SHAP explanation into a natural language answer."""
    return invoke_llm(
        EXPLAIN_RESPONSE_PROMPT,
        {"question": question, "explanation": explanation},
        temperature=0.2,
        max_tokens=1024,
    )


def general_chat(question: str) -> str:
    """Handle general/non-data questions."""
    return invoke_llm(
        CHAT_PROMPT,
        {"question": question},
        temperature=0.3,
        max_tokens=512,
    )
