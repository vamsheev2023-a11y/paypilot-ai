"""Agent 5: Payroll Report Agent."""

from __future__ import annotations

from typing import Any

from agents.base import run_specialist_llm
from agents.schemas import AgentAnalysisOutput, ApprovalProposal
from tools.analytics_tools import (
    analyze_unusual_deductions,
    compute_payroll_summary,
    load_payroll_dataframe,
)
from tools.document_tools import query_sap_docs


def run_report_agent(
    user_query: str,
    requires_human_approval: bool = False,
    provider_override: str | None = None,
) -> tuple[AgentAnalysisOutput, dict[str, Any]]:
    """Generate gross-to-net, payroll variance, and risk summary reports."""
    df = load_payroll_dataframe()
    summary = compute_payroll_summary(df)
    deductions = analyze_unusual_deductions(threshold_ratio=0.20, df=df)
    top_var = (
        df.reindex(df["variance"].abs().sort_values(ascending=False).index)
        .head(6)[["employee_id", "employee_name", "wage_type_description", "variance", "net_pay", "retro_flag", "notes"]]
        .to_dict(orient="records")
    )
    docs = query_sap_docs(query="payroll variance gross to net retroactive accounting", top_k=2)

    evidence = {
        "docs": docs,
        "report": {
            "summary": summary,
            "top_variances": top_var,
            "unusual_deductions_count": deductions["count"],
        },
    }

    proposal = (
        ApprovalProposal(
            proposed_action="Approve distribution of payroll variance & risk report for period 2026-11.",
            reason="User requested payroll report sign-off.",
            supporting_evidence=f"{summary['discrepancies_count']} discrepancies and {summary['retro_count']} retro items identified in synthetic data.",
            risk_level="Low",
        )
        if requires_human_approval
        else None
    )

    output = run_specialist_llm(
        agent_name="Payroll Report Agent",
        system_prompt=(
            "You are an SAP HCM US Payroll Reporting Lead. Produce an executive-ready gross-to-net "
            "comparison and payroll variance summary highlighting major risks, retro cases, and actionable "
            "next steps. Clearly note that metrics are from synthetic demonstration data."
        ),
        user_query=user_query,
        tool_evidence=evidence,
        provider_override=provider_override,
        propose_approval=proposal,
    )
    return output, evidence
