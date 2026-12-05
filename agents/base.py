"""Shared execution helper for specialist agents (live LLM + graceful Demo Mode)."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agents.schemas import AgentAnalysisOutput, ApprovalProposal
from utils.config import get_llm
from utils.logging_config import logger


def run_specialist_llm(
    agent_name: str,
    system_prompt: str,
    user_query: str,
    tool_evidence: dict[str, Any],
    provider_override: str | None = None,
    propose_approval: ApprovalProposal | None = None,
) -> AgentAnalysisOutput:
    """Invoke the configured LLM with structured output, or fall back cleanly to Demo Mode."""
    llm = get_llm(temperature=0.0, max_tokens=1600, provider_override=provider_override)
    evidence_json = json.dumps(tool_evidence, indent=2, default=str)[:8000]

    if llm is not None:
        try:
            structured_llm = llm.with_structured_output(AgentAnalysisOutput)
            messages = [
                SystemMessage(
                    content=(
                        f"{system_prompt}\n\n"
                        "CRITICAL RULES:\n"
                        "1. Clearly separate documented_facts, calculated_results, assumptions, and recommendations.\n"
                        "2. Never invent SAP schema lines, PCR logic, wage types, or current statutory tax rates.\n"
                        "3. Only cite sources and page numbers present in the provided tool_evidence.\n"
                        "4. If evidence is missing, state that limitation explicitly."
                    )
                ),
                HumanMessage(
                    content=(
                        f"User Question: {user_query}\n\n"
                        f"Retrieved Tool Evidence (JSON):\n{evidence_json}"
                    )
                ),
            ]
            result: AgentAnalysisOutput = structured_llm.invoke(messages)
            result.agent_name = agent_name
            if propose_approval and result.approval_proposal is None:
                result.approval_proposal = propose_approval
            return result
        except Exception as exc:
            logger.warning("%s LLM call failed (%s); falling back to structured evidence summary.", agent_name, exc)

    # Demo / Fallback structured synthesis directly from verified tool evidence
    return _build_demo_output(agent_name, user_query, tool_evidence, propose_approval)


def _build_demo_output(
    agent_name: str,
    user_query: str,
    tool_evidence: dict[str, Any],
    propose_approval: ApprovalProposal | None = None,
) -> AgentAnalysisOutput:
    """Build a deterministic, evidence-backed response when no live LLM key is active or API fails."""
    docs = tool_evidence.get("docs", {})
    passages = docs.get("passages", []) if isinstance(docs, dict) else []
    citations = docs.get("citations", []) if isinstance(docs, dict) else []

    documented_facts = [
        f"[{p.get('source')} p.{p.get('page')}] {p.get('text', '')[:320].strip()}"
        for p in passages[:3]
    ]
    if not documented_facts:
        documented_facts = [
            "No matching passages were returned from the indexed SAP documentation for this specific query."
        ]

    calculated_results: list[str] = []
    for key in ("comparison", "variance", "deductions", "report", "wage_type_matches"):
        if key in tool_evidence and tool_evidence[key]:
            calculated_results.append(f"{key}: {json.dumps(tool_evidence[key], default=str)[:450]}")

    if not calculated_results:
        calculated_results = ["No payroll dataset calculation was required for this query."]

    summary_parts = [f"**{agent_name} (Demo / Evidence-Backed Mode)**"]
    if passages:
        summary_parts.append(
            "Based on the indexed SAP US Payroll documentation:\n\n"
            + "\n\n".join(f"- {p.get('text', '')[:420].strip()} *(Source: {p.get('source')}, p.{p.get('page')})*" for p in passages[:2])
        )
    if calculated_results and "No payroll dataset" not in calculated_results[0]:
        summary_parts.append("**Calculated Results (Synthetic Dataset):**\n" + "\n".join(f"- {c}" for c in calculated_results))

    return AgentAnalysisOutput(
        agent_name=agent_name,
        documented_facts=documented_facts,
        calculated_results=calculated_results,
        assumptions=[
            "Response synthesized in Demo Mode from local RAG passages and synthetic payroll data (configure DEEPSEEK_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY for full LLM synthesis)."
        ],
        recommendations=[
            "Review the cited SAP documentation passages and verify configuration in your SAP development/QA system (e.g., PE01, PE02, SM30/V_512W_O, PC_PAYRESULT)."
        ],
        summary="\n\n".join(summary_parts),
        citations=citations,
        approval_proposal=propose_approval,
    )
