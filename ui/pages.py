"""Specialized Streamlit pages for PayPilot AI."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from rag.ingestion import (
    delete_document,
    ingest_pdf_bytes,
    ingest_sample_knowledge_base,
    list_indexed_documents,
)
from rag.retriever import INSUFFICIENT_DOCS_MSG, retrieve_documents
from tools.analytics_tools import (
    analyze_employee_comparison,
    analyze_unusual_deductions,
    compute_payroll_summary,
)
from ui.chat import execute_graph_turn
from ui.components import render_approval_card
from utils.config import get_provider_status, load_config
from utils.helpers import dataframe_to_csv_bytes, format_currency, text_to_pdf_bytes


def render_knowledge_explorer() -> None:
    """SAP Knowledge Explorer page for direct semantic search over indexed docs."""
    st.subheader("SAP Knowledge Explorer")
    docs = list_indexed_documents()
    sources = ["All Documents"] + [d["source"] for d in docs]

    c1, c2 = st.columns([3, 1])
    with c1:
        query = st.text_input("Search indexed SAP US Payroll documentation", value="U000 schema subschemas")
    with c2:
        selected_src = st.selectbox("Filter by Document", sources)

    if st.button("Search Knowledge Base", type="primary"):
        src_filter = None if selected_src == "All Documents" else selected_src
        passages = retrieve_documents(query=query, top_k=5, source_filter=src_filter)
        if not passages:
            st.warning(INSUFFICIENT_DOCS_MSG)
        else:
            for p in passages:
                with st.container(border=True):
                    st.markdown(f"**{p['source']}** · Page {p['page']} · Section: *{p['section']}* · Relevance: `{p['score']}`")
                    st.write(p["text"])


def render_u000_assistant(graph: Any, provider_override: str | None) -> None:
    """U000 Schema Assistant page."""
    st.subheader("U000 Schema Assistant")
    subschemas = {
        "UIN0": "Initialization (control record PA03, parameters)",
        "UBD0": "Basic Data (WPBP, IT0000-IT0008)",
        "UT00": "Gross Time & Valuation (ZL, P0014, P0015)",
        "UAL0": "Factoring & Storage (XPPF/UPPF proration)",
        "UDD0": "Deductions, Arrears & Priorities (ARRRS, DDNTK, IT0194)",
        "UTX0": "US Tax Calculation (USTAX + BSI TaxFactory)",
        "UNN0": "Net Pay & Retroactive Accounting (/551, /552, /559, /560)",
        "UEND": "Final Processing (PCL2 Cluster RU)",
    }
    selected = st.selectbox("Select U000 Subschema to Inspect", list(subschemas.keys()), format_func=lambda k: f"{k} — {subschemas[k]}")
    if st.button(f"Explain {selected} with PayPilot AI", type="primary"):
        thread_id = st.session_state.get("active_thread_id", "thread-1")
        with st.spinner(f"Analyzing {selected}..."):
            res = execute_graph_turn(
                graph,
                f"Explain SAP US Payroll subschema {selected} in schema U000.",
                thread_id,
                provider_override=provider_override,
            )
        st.markdown(res.get("final_response", ""))


def render_pcr_wage_type_explorer(graph: Any, df: pd.DataFrame, provider_override: str | None) -> None:
    """PCR & Wage Type Explorer page."""
    st.subheader("PCR & Wage Type Explorer")
    wt_list = sorted(df["wage_type"].unique().tolist())
    c1, c2 = st.columns(2)
    with c1:
        selected_wt = st.selectbox("Synthetic Dataset Wage Types", wt_list)
        sub = df[df["wage_type"] == selected_wt][
            ["employee_id", "employee_name", "wage_type_description", "previous_period_amount", "current_period_amount", "variance"]
        ]
        st.dataframe(sub, use_container_width=True, hide_index=True)
    with c2:
        topic = st.text_input("Ask about a Wage Type, PCR, or Class", value=f"Explain wage type {selected_wt} and processing, cumulation, evaluation classes")
        if st.button("Analyze Wage Type / PCR", type="primary"):
            thread_id = st.session_state.get("active_thread_id", "thread-1")
            with st.spinner("Running Wage Type Analysis Agent..."):
                res = execute_graph_turn(graph, topic, thread_id, provider_override=provider_override)
            st.markdown(res.get("final_response", ""))


def render_investigation_page(graph: Any, df: pd.DataFrame, provider_override: str | None) -> None:
    """Payroll Investigation page with employee comparison and HITL proposal."""
    st.subheader("Payroll Investigation")
    emp_ids = df["employee_id"].tolist()
    default_idx = emp_ids.index("E1002") if "E1002" in emp_ids else 0
    selected_emp = st.selectbox("Select Employee ID (Synthetic Data)", emp_ids, index=default_idx)

    comp = analyze_employee_comparison(employee_id=selected_emp, df=df)
    if comp.get("found"):
        st.dataframe(pd.DataFrame(comp["records"]), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    thread_id = st.session_state.get("active_thread_id", "thread-1")
    with c1:
        if st.button("Investigate Discrepancy", type="primary", use_container_width=True):
            with st.spinner(f"Investigating {selected_emp}..."):
                res = execute_graph_turn(
                    graph,
                    f"Investigate payroll discrepancy for employee {selected_emp} and compare previous vs current period.",
                    thread_id,
                    provider_override=provider_override,
                )
            st.markdown(res.get("final_response", ""))
    with c2:
        if st.button("Propose Correction (Trigger HITL Approval)", use_container_width=True):
            with st.spinner(f"Preparing HITL proposal for {selected_emp}..."):
                execute_graph_turn(
                    graph,
                    f"Investigate employee {selected_emp} and propose a payroll correction for human approval.",
                    thread_id,
                    provider_override=provider_override,
                    force_approval=True,
                )
            st.info("Approval request created! Review it in the **Human Approval Centre** or below.")
            st.rerun()

    for item in [p for p in st.session_state.get("pending_approvals", []) if p.get("thread_id") == thread_id]:
        render_approval_card(item, graph, key_prefix="inv_hitl")


def render_tax_analysis_page(graph: Any, df: pd.DataFrame, provider_override: str | None) -> None:
    """Tax Analysis page."""
    st.subheader("US Tax & BSI Analysis")
    st.caption("Synthetic demonstration tax totals — not official US statutory tax calculations.")
    tax_df = df[["employee_id", "federal_tax", "state_tax", "social_security", "medicare"]].head(12)
    fig = px.bar(
        tax_df,
        x="employee_id",
        y=["federal_tax", "state_tax", "social_security", "medicare"],
        title="Tax Breakdown by Employee (Top 12, Synthetic)",
    )
    st.plotly_chart(fig, use_container_width=True)

    tax_q = st.text_input("Ask Tax Analysis Agent", value="Explain how BSI TaxFactory integrates with SAP US Payroll subschema UTX0.")
    if st.button("Run Tax Analysis", type="primary"):
        thread_id = st.session_state.get("active_thread_id", "thread-1")
        with st.spinner("Running Tax Analysis Agent..."):
            res = execute_graph_turn(graph, tax_q, thread_id, provider_override=provider_override)
        st.markdown(res.get("final_response", ""))


def render_analytics_page(df: pd.DataFrame) -> None:
    """Payroll Analytics page with CSV upload, outlier filter, and CSV/PDF downloads."""
    st.subheader("Payroll Analytics & Reporting")
    uploaded = st.file_uploader("Upload Custom Payroll CSV (optional)", type=["csv"])
    active_df = df
    if uploaded is not None:
        try:
            custom_df = pd.read_csv(uploaded)
            from tools.analytics_tools import REQUIRED_COLUMNS

            missing = REQUIRED_COLUMNS - set(custom_df.columns)
            if missing:
                st.error(f"Uploaded CSV missing required columns: {sorted(missing)}")
            else:
                active_df = custom_df
                active_df["variance"] = (active_df["current_period_amount"] - active_df["previous_period_amount"]).round(2)
                st.success(f"Loaded custom CSV with {len(active_df)} rows.")
        except Exception as exc:
            st.error(f"Could not parse CSV: {exc}")

    only_outliers = st.checkbox("Show Only Discrepancies / Retro / High Variance", value=False)
    view_df = active_df
    if only_outliers:
        view_df = active_df[(active_df["variance"].abs() >= 400) | (active_df["other_deductions"] > 0) | (active_df["retro_flag"])]

    st.dataframe(view_df, use_container_width=True, hide_index=True)

    summary = compute_payroll_summary(active_df)
    deductions = analyze_unusual_deductions(df=active_df)
    report_text = (
        f"# PayPilot AI - Payroll Variance & Risk Report\n\n"
        f"Employees Analysed: {summary['total_employees']}\n"
        f"Total Gross Pay: {format_currency(summary['total_gross'])}\n"
        f"Total Taxes: {format_currency(summary['total_taxes'])}\n"
        f"Total Deductions: {format_currency(summary['total_deductions'])}\n"
        f"Total Net Pay: {format_currency(summary['total_net'])}\n"
        f"Discrepancies Flagged: {summary['discrepancies_count']}\n"
        f"Retroactive Cases: {summary['retro_count']}\n"
        f"Unusual Deductions Flagged: {deductions['count']}\n\n"
        f"Flagged Employee IDs: {', '.join(summary['outlier_ids'])}\n\n"
        f"Disclaimer: {summary['demo_disclaimer']}"
    )

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download Payroll Data (CSV)",
            data=dataframe_to_csv_bytes(view_df),
            file_name="paypilot_payroll_variance.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c2:
        st.download_button(
            "Download Variance Report (PDF)",
            data=text_to_pdf_bytes("PayPilot AI - Payroll Variance Report", report_text),
            file_name="paypilot_variance_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )


def render_approval_centre(graph: Any) -> None:
    """Human Approval Centre page."""
    st.subheader("Human Approval Centre")
    st.caption("PayPilot AI never executes live SAP payroll changes without explicit human sign-off.")
    pending = st.session_state.get("pending_approvals", [])
    if not pending:
        st.success("No pending approvals. Trigger an investigation correction or check 'Require Approval' in Chat to test HITL.")
    else:
        for item in list(pending):
            render_approval_card(item, graph, key_prefix="centre_hitl")

    history = st.session_state.get("approval_history", [])
    if history:
        st.markdown("#### Approval Audit Log")
        st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)


def render_knowledge_base_page() -> None:
    """Document Knowledge Base page for PDF upload, chunking config, and ChromaDB management."""
    st.subheader("Document Knowledge Base (ChromaDB RAG)")
    cfg = load_config()

    c1, c2 = st.columns(2)
    with c1:
        chunk_size = st.number_input("Chunk Size (chars)", min_value=200, max_value=2000, value=cfg.chunk_size, step=100)
    with c2:
        chunk_overlap = st.number_input("Chunk Overlap (chars)", min_value=0, max_value=500, value=cfg.chunk_overlap, step=50)

    uploaded_pdfs = st.file_uploader("Upload SAP US Payroll PDF Documents", type=["pdf"], accept_multiple_files=True)
    if uploaded_pdfs and st.button("Index Uploaded PDFs", type="primary"):
        total_chunks = 0
        for pdf_file in uploaded_pdfs:
            with st.spinner(f"Extracting and indexing {pdf_file.name}..."):
                count = ingest_pdf_bytes(
                    filename=pdf_file.name,
                    file_bytes=pdf_file.read(),
                    chunk_size=int(chunk_size),
                    chunk_overlap=int(chunk_overlap),
                )
                total_chunks += count
        st.success(f"Indexed {total_chunks} chunk(s) from {len(uploaded_pdfs)} PDF(s).")

    if st.button("Re-Index Built-in Sample SAP Reference Guide"):
        count = ingest_sample_knowledge_base(force=True)
        st.success(f"Indexed {count} chunks from sap_us_payroll_reference.md.")

    st.markdown("#### Indexed Documents")
    docs = list_indexed_documents()
    if not docs:
        st.info("No documents indexed yet.")
    else:
        for d in docs:
            col_a, col_b, col_c = st.columns([4, 2, 1])
            col_a.write(f"**{d['source']}**")
            col_b.write(f"{d['chunks']} chunks · {d['pages']} page(s)")
            if col_c.button("Delete", key=f"del_doc_{d['source']}"):
                delete_document(d["source"])
                st.rerun()


def render_conversation_history_page(graph: Any) -> None:
    """Conversation History & Thread Checkpoint inspector."""
    st.subheader("Conversation History & Checkpoints")
    convs = st.session_state.get("conversations", {})
    if st.button("Start New Investigation Thread", type="primary"):
        new_id = f"thread-{len(convs) + 1}"
        st.session_state.active_thread_id = new_id
        st.session_state.conversations[new_id] = []
        st.success(f"Switched to new thread `{new_id}`.")

    if not convs:
        st.info("No conversation threads recorded yet.")
        return

    selected_thread = st.selectbox("Select Thread", list(convs.keys()))
    if st.button("Set as Active Thread"):
        st.session_state.active_thread_id = selected_thread
        st.success(f"Active thread set to `{selected_thread}`.")

    try:
        state_snap = graph.get_state({"configurable": {"thread_id": selected_thread}})
        if state_snap and state_snap.values:
            with st.expander("LangGraph Checkpoint State Snapshot", expanded=False):
                st.json(
                    {
                        "selected_agent": state_snap.values.get("selected_agent"),
                        "requires_approval": state_snap.values.get("requires_approval"),
                        "approval_decision": state_snap.values.get("approval_decision"),
                        "activity_log": state_snap.values.get("activity_log", []),
                    }
                )
    except Exception:
        pass

    for msg in convs.get(selected_thread, []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])


def render_system_config_page() -> None:
    """System Configuration page (never exposes raw API keys)."""
    st.subheader("System Configuration")
    override = st.session_state.get("provider_override")
    status = get_provider_status(provider_override=override)
    cfg = load_config()

    st.json(
        {
            "active_provider": status["provider"],
            "active_model": status["model"],
            "live_llm_available": status["live_llm"],
            "configured_providers": status["available_providers"],
            "embedding_model": cfg.embedding_model,
            "chunk_size": cfg.chunk_size,
            "chunk_overlap": cfg.chunk_overlap,
        }
    )

    options = ["auto"] + status["available_providers"] + ["demo"]
    chosen = st.selectbox("Session LLM Provider Override", options)
    if st.button("Apply Provider Override"):
        st.session_state.provider_override = None if chosen == "auto" else chosen
        st.success(f"Session provider set to `{chosen}`.")
        st.rerun()

    st.info(
        "API keys are loaded exclusively from local `.env` or Streamlit Cloud `st.secrets` "
        "and are never displayed in the UI or logs."
    )
