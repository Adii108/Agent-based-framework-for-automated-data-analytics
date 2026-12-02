"""Recommendation agent — generates evidence-backed business recommendations."""

from langchain_core.prompts import ChatPromptTemplate

from backend.agents.insight import (
    _format_eda_summary,
    _format_prediction_summary,
    _format_xai_summary,
)
from backend.llm import invoke_llm


RECOMMENDATION_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a strategic business advisor. Generate practical, actionable recommendations based strictly on the provided analysis.

Rules:
- Base every recommendation on the evidence provided. Never invent metrics.
- Each recommendation must include: the action, why (evidence), expected impact, and timeframe.
- Prioritize recommendations by expected impact.
- Keep to 3-5 recommendations maximum.
- Be specific — avoid generic advice like "improve marketing".""",
    ),
    (
        "human",
        """Business Insights:
{insights}

Prediction & Explainability Data:
{prediction_data}

EDA Summary:
{eda_summary}

Generate prioritized recommendations:""",
    ),
])


def generate_recommendations(
    insights: str,
    eda_results: dict | None = None,
    prediction_results: dict | None = None,
    xai_results: dict | None = None,
) -> dict:
    """Generate evidence-backed business recommendations."""
    pred_summary = _format_prediction_summary(prediction_results or {})
    xai_summary = _format_xai_summary(xai_results or {})
    combined_pred = f"{pred_summary}\n\n{xai_summary}".strip()
    eda_summary = _format_eda_summary(eda_results or {})

    recommendations = invoke_llm(
        RECOMMENDATION_PROMPT,
        {
            "insights": insights or "No insights generated.",
            "prediction_data": combined_pred or "No prediction data available.",
            "eda_summary": eda_summary or "No EDA data available.",
        },
        temperature=0.3,
        max_tokens=500,
    )

    sources = ["insights"]
    if prediction_results:
        sources.append("prediction_results")
    if xai_results:
        sources.append("xai_results")
    if eda_results:
        sources.append("eda_results")

    return {
        "recommendations": recommendations,
        "data_sources": sources,
    }
