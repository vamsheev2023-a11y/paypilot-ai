"""LangGraph-compatible @tool definitions for PayPilot AI."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from tools.analytics_tools import (
    analyze_employee_comparison,
    analyze_unusual_deductions,
    compute_payroll_summary,
    load_payroll_dataframe,
)
from tools.document_tools import query_sap_docs


@tool
def search_sap_documentation(query: str, source_filter: str | None = None) -> dict[str, Any]:
    """Search indexed SAP US Payroll PDF/Markdown documentation using semantic RAG."""
    return query_sap_docs(query=query, top_k=4, source_filter=source_filter)


@tool
def explain_schema(schema_name: str = "U000") -> dict[str, Any]:
    """Retrieve documented SAP US Payroll schema and subschema details (e.g. U000, UBD0, UTX0, UNN0)."""
    return query_sap_docs(query=f"SAP US Payroll schema {schema_name} subschemas functions", top_k=4)


@tool
def explain_pcr(rule_or_operation: str) -> dict[str, Any]:
    """Retrieve documented SAP Payroll PCR, function, or operation details."""
    return query_sap_docs(query=f"SAP Payroll PCR function operation {rule_or_operation}", top_k=4)


@tool
def get_wage_type_details(wage_type: str) -> dict[str, Any]:
    """Retrieve documented wage type concepts and any matching synthetic payroll records."""
    doc_result = query_sap_docs(
        query=f"wage type {wage_type} processing class cumulation class evaluation class",
        top_k=4,
    )
    df = load_payroll_dataframe()
    matches = df[df["wage_type"].str.contains(wage_type.strip(), case=False, na=False)]
    return {
        "documentation": doc_result,
        "synthetic_dataset_matches": matches[
            ["employee_id", "employee_name", "wage_type", "wage_type_description", "previous_period_amount", "current_period_amount", "notes"]
        ].to_dict(orient="records"),
        "synthetic_data": True,
    }


@tool
def compare_payroll_results(employee_id: str | None = None) -> dict[str, Any]:
    """Compare previous vs current payroll results for an employee ID or top variances (synthetic data)."""
    return analyze_employee_comparison(employee_id=employee_id)


@tool
def calculate_payroll_variance(personnel_area: str | None = None) -> dict[str, Any]:
    """Calculate payroll variance summary across the synthetic dataset, optionally filtered by personnel area."""
    df = load_payroll_dataframe()
    if personnel_area:
        df = df[df["personnel_area"].str.upper() == personnel_area.strip().upper()]
        if df.empty:
            return {"found": False, "message": f"No records for Personnel Area '{personnel_area}'."}
    summary = compute_payroll_summary(df)
    top = df.reindex(df["variance"].abs().sort_values(ascending=False).index).head(5)
    summary["top_variances"] = top[
        ["employee_id", "employee_name", "wage_type", "wage_type_description", "variance", "net_pay", "retro_flag"]
    ].to_dict(orient="records")
    return summary


@tool
def identify_unusual_deductions(threshold_ratio: float = 0.25) -> dict[str, Any]:
    """Identify employees with high deduction ratios, garnishments, or arrears in synthetic payroll data."""
    return analyze_unusual_deductions(threshold_ratio=threshold_ratio)


@tool
def generate_payroll_report(report_scope: str = "full") -> dict[str, Any]:
    """Generate a structured payroll variance and risk summary from synthetic payroll data."""
    df = load_payroll_dataframe()
    summary = compute_payroll_summary(df)
    deductions = analyze_unusual_deductions(df=df)
    retro_rows = df[df["retro_flag"]][
        ["employee_id", "employee_name", "wage_type_description", "previous_period_amount", "current_period_amount", "net_pay", "notes"]
    ].to_dict(orient="records")
    return {
        "report_scope": report_scope,
        "summary": summary,
        "unusual_deductions_count": deductions["count"],
        "retroactive_cases": retro_rows,
        "synthetic_data": True,
    }


ALL_TOOLS = [
    search_sap_documentation,
    explain_schema,
    explain_pcr,
    get_wage_type_details,
    compare_payroll_results,
    calculate_payroll_variance,
    identify_unusual_deductions,
    generate_payroll_report,
]
