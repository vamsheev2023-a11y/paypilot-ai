"""Agent 3: Tax Analysis Agent."""

from __future__ import annotations

from typing import Any

from agents.base import run_specialist_llm
from agents.schemas import AgentAnalysisOutput
from tools.document_tools import query_sap_docs


def run_tax_agent(
    user_query: str,
    provider_override: str | None = None,
) -> tuple[AgentAnalysisOutput, dict[str, Any]]:
    """Explain US federal/state/local taxes, BSI TaxFactory, W-2/W-4/941, and UTX0/USTAX."""
    docs = query_sap_docs(
        query=f"US tax BSI TaxFactory UTX0 USTAX IT0207 IT0210 W-2 W-4 941 {user_query}",
        top_k=4,
    )
    evidence = {"docs": docs}
    output = run_specialist_llm(
        agent_name="Tax Analysis Agent",
        system_prompt=(
            "You are an SAP HCM US Payroll Tax Specialist. Explain US federal, state, and local tax "
            "processing in SAP (UTX0, USTAX, BSI TaxFactory, IT0207-IT0210, PC 71, W-2, W-4, Form 941). "
            "NEVER invent current statutory tax rates, brackets, or wage base thresholds."
        ),
        user_query=user_query,
        tool_evidence=evidence,
        provider_override=provider_override,
    )
    return output, evidence
