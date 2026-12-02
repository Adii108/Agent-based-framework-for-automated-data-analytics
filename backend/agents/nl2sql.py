"""NL-to-SQL agent — converts natural language questions to SQL using Groq LLM with privacy awareness."""

from langchain_core.prompts import ChatPromptTemplate

from backend.llm import invoke_llm, strip_code_fences
from backend.state import PrivacyMode
from backend.tools.privacy import mask_pii_in_text


def _build_schema_text(schema: dict, privacy_mode: PrivacyMode = "STRICT") -> str:
    """Format database schema respecting the active privacy tier."""
    parts = []
    for table_name, info in schema.items():
        cols = ", ".join(f"{c['name']} ({c['type']})" for c in info["columns"])
        parts.append(f"Table: {table_name}\n  Columns: {cols}")

        if privacy_mode == "FULL" and info.get("sample_rows"):
            sample = info["sample_rows"][0]
            sample_str = ", ".join(f"{k}={v!r}" for k, v in sample.items())
            parts.append(f"  Sample row: {sample_str}")
        elif privacy_mode == "STANDARD" and info.get("sample_rows"):
            sample = info["sample_rows"][0]
            masked = {
                k: ("[REDACTED_ID]" if any(tag in k.lower() for tag in ("id", "phone", "email", "address", "name", "postal")) else mask_pii_in_text(str(v)))
                for k, v in sample.items()
            }
            sample_str = ", ".join(f"{k}={v!r}" for k, v in masked.items())
            parts.append(f"  Sanitized sample: {sample_str}")
        else:
            parts.append("  Sample rows: [REDACTED_UNDER_STRICT_PRIVACY]")

        parts.append(f"  Row count: {info.get('row_count', '?')}")
        parts.append("")

    return "\n".join(parts)


NL2SQL_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a SQL expert. Convert the user's question into a SQLite SQL query.

Rules:
- Use ONLY the tables and columns listed in the schema below. Never invent columns or tables.
- Return ONLY the SQL query, nothing else. No markdown, no explanation, no code fences.
- Use appropriate aggregations (SUM, COUNT, AVG) when the question asks for totals or averages.
- For date filtering, inspect the date column name from the schema (dates may be ISO 'YYYY-MM-DD' or string timestamps).
- Use LIKE for partial text matching if needed.
- Always include ORDER BY when ranking results.
- LIMIT results to 20 unless the user asks for all.

Database schema:
{schema}""",
    ),
    (
        "human",
        """Conversation context:
{history}

Current question: {question}

SQL query:""",
    ),
])


def generate_sql(
    question: str,
    schema: dict,
    conversation_history: list[dict] | None = None,
    privacy_mode: PrivacyMode = "STRICT",
) -> str:
    """Generate a SQL query from a natural language question."""
    schema_text = _build_schema_text(schema, privacy_mode=privacy_mode)

    history_text = ""
    if conversation_history:
        recent = conversation_history[-6:]
        history_text = "\n".join(f"{msg['role'].upper()}: {msg['content']}" for msg in recent)

    sql = invoke_llm(
        NL2SQL_PROMPT,
        {
            "schema": schema_text,
            "history": history_text or "No previous context.",
            "question": question,
        },
        temperature=0.0,
        max_tokens=512,
    )
    return strip_code_fences(sql)


def correct_sql(
    original_sql: str,
    error_message: str,
    schema: dict,
    question: str,
    privacy_mode: PrivacyMode = "STRICT",
) -> str:
    """Ask the LLM to fix a SQL query that produced an error."""
    schema_text = _build_schema_text(schema, privacy_mode=privacy_mode)
    safe_error = mask_pii_in_text(error_message) if privacy_mode != "FULL" else error_message

    correction_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are a SQL expert. Fix the SQL query that produced an error.

Rules:
- Use ONLY the tables and columns in the schema. Never invent columns.
- Return ONLY the corrected SQL query. No explanation, no markdown.

Database schema:
{schema}""",
        ),
        (
            "human",
            """Original question: {question}

Failed SQL:
{original_sql}

Error:
{error}

Corrected SQL:""",
        ),
    ])

    sql = invoke_llm(
        correction_prompt,
        {
            "schema": schema_text,
            "question": question,
            "original_sql": original_sql,
            "error": safe_error,
        },
        temperature=0.0,
        max_tokens=512,
    )
    return strip_code_fences(sql)
