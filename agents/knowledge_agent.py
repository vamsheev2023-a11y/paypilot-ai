"""Agent 1: Payroll Knowledge Agent."""

from __future__ import annotations

from typing import Any

from agents.base import run_specialist_llm
from agents.schemas import AgentAnalysisOutput
from tools.document_tools import query_sap_docs


def run_knowledge_agent(
    user_query: str,
    provider_override: str | None = None,
    source_filter: str | None = None,
) -> tuple[AgentAnalysisOutput, dict[str, Any]]:
    """Answer SAP HCM US Payroll concepts, U000 schema, functions, operations, and PCR questions."""
    docs = query_sap_docs(query=user_query, top_k=4, source_filter=source_filter)
    evidence = {"docs": docs}
    output = run_specialist_llm(
        agent_name="Payroll Knowledge Agent",
        system_prompt=(
            "You are an SAP HCM US Payroll Principal Consultant. Explain U000 schema, subschemas, "
            "payroll functions, operations, PCRs, and retroactive accounting clearly and accurately "
            "using only the retrieved documentation."
        ),
        user_query=user_query,
        tool_evidence=evidence,
        provider_override=provider_override,
    )
    return output, evidence
