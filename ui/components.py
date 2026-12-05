"""Shared UI components, styling, and HITL approval cards for PayPilot AI."""

from __future__ import annotations

from typing import Any

import streamlit as st
from langgraph.types import Command

DEMO_QUESTIONS = [
    "Explain the SAP US Payroll U000 schema.",
    "Explain the difference between processing classes, cumulation classes and evaluation classes.",
    "Explain how a wage type is processed in payroll.",
    "An employee's net pay decreased by $850. Investigate the possible reasons.",
    "Explain retroactive accounting in SAP US Payroll.",
    "Explain the role of BSI in US Payroll.",
    "Explain the relationship between payroll functions, operations and PCRs.",
    "Compare two payroll periods and identify unusual differences.",
    "Explain a payroll error using the indexed documentation.",
    "Generate a payroll variance report.",
]


def inject_custom_css() -> None:
    """Apply clean enterprise dashboard styling."""
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        .paypilot-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
            color: #FFFFFF;
            padding: 1.15rem 1.5rem;
            border-radius: 12px;
            margin-bottom: 1.25rem;
        }
        .paypilot-banner h1 { margin: 0; font-size: 1.6rem; color: #FFFFFF; }
        .paypilot-banner p { margin: 0.25rem 0 0 0; opacity: 0.9; font-size: 0.92rem; }
        .risk-badge-High { background:#FEE2E2; color:#991B1B; padding:2px 8px; border-radius:6px; font-weight:600; }
        .risk-badge-Medium { background:#FEF3C7; color:#92400E; padding:2px 8px; border-radius:6px; font-weight:600; }
        .risk-badge-Low { background:#DCFCE7; color:#166534; padding:2px 8px; border-radius:6px; font-weight:600; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(provider_status: dict[str, Any]) -> None:
    """Render top application banner with safe provider badge."""
    mode_label = (
        f"Live LLM: {provider_status['provider'].upper()} ({provider_status['model']})"
        if provider_status.get("live_llm")
        else "Demo Mode (Synthetic Data + Local RAG)"
    )
    st.markdown(
        f"""
        <div class="paypilot-banner">
            <h1>PayPilot AI – SAP US Payroll Intelligence</h1>
            <p>Multi-Agent LangGraph Orchestration · RAG Knowledge Base · Human-in-the-Loop Governance · <strong>{mode_label}</strong></p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_approval_card(
    approval_item: dict[str, Any],
    graph: Any,
    key_prefix: str = "hitl",
) -> bool:
    """Render an interactive Approve / Reject card for a pending LangGraph interrupt."""
    payload = approval_item.get("payload") or {}
    thread_id = approval_item.get("thread_id", "default")
    risk = payload.get("risk_level", "Medium")

    with st.container(border=True):
        st.markdown(f"#### Pending Human Approval (`Thread: {thread_id}`)")
        st.markdown(f"**Proposed Action:** {payload.get('proposed_action', 'N/A')}")
        st.markdown(f"**Reason:** {payload.get('reason', 'N/A')}")
        st.markdown(f"**Supporting Evidence:** {payload.get('supporting_evidence', 'N/A')}")
        st.markdown(
            f"**Risk Level:** <span class='risk-badge-{risk}'>{risk}</span>",
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Approve", key=f"{key_prefix}_approve_{thread_id}", type="primary", use_container_width=True):
                _resume_interrupt(graph, thread_id, "Approved by Human Reviewer", approval_item)
                return True
        with col2:
            if st.button("Reject", key=f"{key_prefix}_reject_{thread_id}", use_container_width=True):
                _resume_interrupt(graph, thread_id, "Rejected by Human Reviewer", approval_item)
                return True
    return False


def _resume_interrupt(graph: Any, thread_id: str, decision: str, approval_item: dict[str, Any]) -> None:
    """Resume an interrupted LangGraph workflow using Command(resume=decision)."""
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(Command(resume=decision), config=config)

    st.session_state.pending_approvals = [
        p for p in st.session_state.get("pending_approvals", []) if p.get("thread_id") != thread_id
    ]
    st.session_state.setdefault("approval_history", []).append(
        {
            "thread_id": thread_id,
            "action": (approval_item.get("payload") or {}).get("proposed_action", ""),
            "decision": decision,
        }
    )

    final_resp = result.get("final_response", "")
    if final_resp:
        hist = st.session_state.setdefault("conversations", {}).setdefault(thread_id, [])
        hist.append({"role": "assistant", "content": final_resp, "meta": result})
    st.rerun()
