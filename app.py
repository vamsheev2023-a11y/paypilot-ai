"""PayPilot AI - Main Streamlit Application Entry Point."""

from __future__ import annotations

import streamlit as st

from graph.workflow import build_paypilot_graph
from rag.ingestion import ingest_sample_knowledge_base
from tools.analytics_tools import load_payroll_dataframe
from ui.chat import render_chat_page
from ui.components import inject_custom_css, render_header
from ui.dashboard import render_dashboard
from ui.pages import (
    render_analytics_page,
    render_approval_centre,
    render_conversation_history_page,
    render_investigation_page,
    render_knowledge_base_page,
    render_knowledge_explorer,
    render_pcr_wage_type_explorer,
    render_system_config_page,
    render_tax_analysis_page,
    render_u000_assistant,
)
from utils.config import get_provider_status

st.set_page_config(
    page_title="PayPilot AI – SAP US Payroll Intelligence",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_compiled_graph():
    """Compile and cache the LangGraph StateGraph with MemorySaver checkpointer."""
    return build_paypilot_graph()


@st.cache_resource
def ensure_initial_knowledge_base() -> int:
    """Seed ChromaDB with the built-in SAP US Payroll reference guide on first run."""
    return ingest_sample_knowledge_base(force=False)


def main() -> None:
    inject_custom_css()
    ensure_initial_knowledge_base()

    st.session_state.setdefault("active_thread_id", "thread-1")
    st.session_state.setdefault("conversations", {"thread-1": []})
    st.session_state.setdefault("pending_approvals", [])
    st.session_state.setdefault("approval_history", [])
    st.session_state.setdefault("provider_override", None)

    graph = get_compiled_graph()
    df = load_payroll_dataframe()
    provider_override = st.session_state.get("provider_override")
    provider_status = get_provider_status(provider_override=provider_override)

    render_header(provider_status)

    pages = [
        "Dashboard",
        "AI Payroll Chat",
        "SAP Knowledge Explorer",
        "U000 Schema Assistant",
        "PCR & Wage Type Explorer",
        "Payroll Investigation",
        "Tax Analysis",
        "Payroll Analytics",
        "Human Approval Centre",
        "Document Knowledge Base",
        "Conversation History",
        "System Configuration",
    ]

    with st.sidebar:
        st.markdown("### PayPilot AI Navigation")
        pending_count = len(st.session_state.get("pending_approvals", []))
        if pending_count:
            st.warning(f"{pending_count} pending human approval(s)")
        selected_page = st.radio("Go to", pages, label_visibility="collapsed")
        st.divider()
        st.caption(f"Thread: `{st.session_state['active_thread_id']}`")
        st.caption(f"Provider: `{provider_status['provider']}`")

    if selected_page == "Dashboard":
        render_dashboard(df)
    elif selected_page == "AI Payroll Chat":
        render_chat_page(graph, provider_override=provider_override)
    elif selected_page == "SAP Knowledge Explorer":
        render_knowledge_explorer()
    elif selected_page == "U000 Schema Assistant":
        render_u000_assistant(graph, provider_override=provider_override)
    elif selected_page == "PCR & Wage Type Explorer":
        render_pcr_wage_type_explorer(graph, df, provider_override=provider_override)
    elif selected_page == "Payroll Investigation":
        render_investigation_page(graph, df, provider_override=provider_override)
    elif selected_page == "Tax Analysis":
        render_tax_analysis_page(graph, df, provider_override=provider_override)
    elif selected_page == "Payroll Analytics":
        render_analytics_page(df)
    elif selected_page == "Human Approval Centre":
        render_approval_centre(graph)
    elif selected_page == "Document Knowledge Base":
        render_knowledge_base_page()
    elif selected_page == "Conversation History":
        render_conversation_history_page(graph)
    elif selected_page == "System Configuration":
        render_system_config_page()


if __name__ == "__main__":
    main()
