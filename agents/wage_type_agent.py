"""Agent 4: Wage Type Analysis Agent."""

from __future__ import annotations

from typing import Any

from agents.base import run_specialist_llm
from agents.schemas import AgentAnalysisOutput
from tools.analytics_tools import load_payroll_dataframe
from tools.document_tools import query_sap_docs


def run_wage_type_agent(
    user_query: str,
    wage_type: str | None = None,
    provider_override: str | None = None,
) -> tuple[AgentAnalysisOutput, dict[str, Any]]:
    """Explain wage types, processing/cumulation/evaluation classes, and technical wage types."""
    docs = query_sap_docs(
        query=f"wage type processing class cumulation class evaluation class T512W {wage_type or ''} {user_query}",
        top_k=4,
    )
    df = load_payroll_dataframe()
    wt_matches = []
    if wage_type:
        sub = df[df["wage_type"].str.contains(wage_type.strip(), case=False, na=False)]
        wt_matches = sub[
            ["employee_id", "wage_type", "wage_type_description", "previous_period_amount", "current_period_amount"]
        ].to_dict(orient="records")

    evidence = {"docs": docs, "wage_type_matches": wt_matches}
    output = run_specialist_llm(
        agent_name="Wage Type Analysis Agent",
        system_prompt=(
            "You are an SAP HCM US Payroll Wage Type Specialist. Explain dialog vs technical wage types, "
            "T512W, Processing Classes, Cumulation Classes, and Evaluation Classes, and how wage types flow "
            "through U000 into IT/OT/RT/CRT."
        ),
        user_query=user_query,
        tool_evidence=evidence,
        provider_override=provider_override,
    )
    return output, evidence
