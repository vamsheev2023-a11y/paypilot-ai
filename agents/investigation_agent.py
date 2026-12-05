"""Agent 2: Payroll Investigation Agent."""

from __future__ import annotations

from typing import Any

from agents.base import run_specialist_llm
from agents.schemas import AgentAnalysisOutput, ApprovalProposal
from tools.analytics_tools import (
    analyze_employee_comparison,
    analyze_unusual_deductions,
    load_payroll_dataframe,
)
from tools.document_tools import query_sap_docs


def run_investigation_agent(
    user_query: str,
    employee_id: str | None = None,
    requires_human_approval: bool = False,
    provider_override: str | None = None,
) -> tuple[AgentAnalysisOutput, dict[str, Any]]:
    """Investigate payroll discrepancies, net pay drops, unusual deductions, and retro differences."""
    df = load_payroll_dataframe()
    # If user mentions $850 net pay decrease without an ID, highlight E1002 in synthetic data
    target_emp = employee_id
    if not target_emp and "850" in user_query:
        target_emp = "E1002"

    comparison = analyze_employee_comparison(employee_id=target_emp, df=df)
    deductions = analyze_unusual_deductions(threshold_ratio=0.20, df=df)
    docs = query_sap_docs(query=f"SAP US Payroll discrepancy retroactive accounting {user_query}", top_k=3)

    evidence = {
        "docs": docs,
        "comparison": comparison,
        "deductions": deductions,
    }

    proposal: ApprovalProposal | None = None
    if requires_human_approval or target_emp is not None:
        emp_label = target_emp or "flagged employees"
        proposal = ApprovalProposal(
            proposed_action=f"Create payroll adjustment/investigation ticket for {emp_label} (advisory only; no live SAP write).",
            reason="Payroll variance or net pay discrepancy detected in synthetic period comparison.",
            supporting_evidence=f"Synthetic comparison records={comparison.get('count', 0)}; unusual deductions={deductions.get('count', 0)}.",
            risk_level="Medium",
        )

    output = run_specialist_llm(
        agent_name="Payroll Investigation Agent",
        system_prompt=(
            "You are an SAP HCM US Payroll Investigation Specialist. Compare previous vs current payroll "
            "results, identify gross/tax/deduction/net pay variances and retro flags, and recommend "
            "SAP verification steps (e.g. PC_PAYRESULT, IT0003, IT0210, IT0194). Clearly label all numbers "
            "as synthetic demonstration data."
        ),
        user_query=user_query,
        tool_evidence=evidence,
        provider_override=provider_override,
        propose_approval=proposal if requires_human_approval else None,
    )
    return output, evidence
