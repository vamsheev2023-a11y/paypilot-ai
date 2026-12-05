"""Enterprise Dashboard page with KPIs and interactive Plotly charts."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from rag.ingestion import list_indexed_documents
from tools.analytics_tools import compute_payroll_summary
from utils.helpers import format_currency


def render_dashboard(df: pd.DataFrame) -> None:
    """Render KPI metrics and 5 interactive Plotly charts."""
    summary = compute_payroll_summary(df)
    docs = list_indexed_documents()
    pending_count = len(st.session_state.get("pending_approvals", []))
    open_investigations = len(st.session_state.get("conversations", {}))

    st.info(
        "**Demonstration Notice:** Payroll figures shown below are synthetic demonstration data "
        "for SAP HCM US Payroll analysis and do not represent official US tax calculations."
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Employees Analysed", summary["total_employees"])
    c2.metric("Discrepancies Flagged", summary["discrepancies_count"])
    c3.metric("Open Investigations", open_investigations)
    c4.metric("Pending Approvals", pending_count)
    c5.metric("Knowledge Docs Indexed", len(docs))

    st.divider()

    col_left, col_right = st.columns(2)
    with col_left:
        fig_gn = px.bar(
            df.sort_values("gross_pay", ascending=False).head(12),
            x="employee_id",
            y=["gross_pay", "net_pay"],
            barmode="group",
            title="Gross Pay vs Net Pay (Top 12 Employees)",
            labels={"value": "Amount ($)", "employee_id": "Employee ID", "variable": "Component"},
        )
        st.plotly_chart(fig_gn, use_container_width=True)

    with col_right:
        var_df = df[df["variance"] != 0].sort_values("variance")
        if var_df.empty:
            var_df = df.head(10)
        fig_var = px.bar(
            var_df,
            x="employee_id",
            y="variance",
            color="retro_flag",
            title="Period-over-Period Wage Type Variance ($)",
            labels={"variance": "Variance ($)", "employee_id": "Employee ID", "retro_flag": "Retro Flag"},
        )
        st.plotly_chart(fig_var, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        wt_counts = df.groupby("wage_type_description", as_index=False)["current_period_amount"].sum()
        fig_wt = px.pie(
            wt_counts,
            names="wage_type_description",
            values="current_period_amount",
            title="Wage Type Distribution (Current Period)",
            hole=0.4,
        )
        st.plotly_chart(fig_wt, use_container_width=True)

    with col4:
        ded_totals = pd.DataFrame(
            {
                "Category": ["Federal Tax", "State Tax", "Social Security", "Medicare", "Benefits", "Other Deductions"],
                "Amount": [
                    df["federal_tax"].sum(),
                    df["state_tax"].sum(),
                    df["social_security"].sum(),
                    df["medicare"].sum(),
                    df["benefit_deductions"].sum(),
                    df["other_deductions"].sum(),
                ],
            }
        )
        fig_ded = px.bar(
            ded_totals,
            x="Category",
            y="Amount",
            color="Category",
            title=f"Total Taxes & Deductions Breakdown (Gross: {format_currency(summary['total_gross'])})",
        )
        fig_ded.update_layout(showlegend=False)
        st.plotly_chart(fig_ded, use_container_width=True)

    # Chart 5: Payroll Issue Categories
    issue_counts = pd.DataFrame(
        {
            "Issue Category": [
                "Retroactive Adjustments",
                "High Variance (>= $400)",
                "Other Deductions / Garnishments",
                "Normal / No Variance",
            ],
            "Count": [
                int(df["retro_flag"].sum()),
                int((df["variance"].abs() >= 400).sum()),
                int((df["other_deductions"] > 0).sum()),
                int(((df["variance"] == 0) & (~df["retro_flag"]) & (df["other_deductions"] == 0)).sum()),
            ],
        }
    )
    fig_issues = px.bar(
        issue_counts,
        x="Issue Category",
        y="Count",
        color="Issue Category",
        title="Payroll Issue Categories Across Synthetic Dataset",
    )
    fig_issues.update_layout(showlegend=False)
    st.plotly_chart(fig_issues, use_container_width=True)
