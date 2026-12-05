"""AI Payroll Chat page with LangGraph execution, citations, and inline HITL approval."""

from __future__ import annotations

from typing import Any

import streamlit as st

from ui.components import DEMO_QUESTIONS, render_approval_card


def execute_graph_turn(
    graph: Any,
    user_query: str,
    thread_id: str,
    provider_override: str | None = None,
    source_filter: str | None = None,
    force_approval: bool = False,
) -> dict[str, Any]:
    """Invoke the compiled LangGraph workflow and handle interrupt() if triggered."""
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(
        {
            "user_query": user_query,
            "provider_override": provider_override,
            "source_filter": source_filter,
            "force_approval": force_approval,
        },
        config=config,
    )

    hist = st.session_state.setdefault("conversations", {}).setdefault(thread_id, [])
    hist.append({"role": "user", "content": user_query})

    interrupts = result.get("__interrupt__")
    if interrupts:
        payload = interrupts[0].value if hasattr(interrupts[0], "value") else interrupts[0]
        st.session_state.setdefault("pending_approvals", [])
        # Avoid duplicate pending entries for same thread
        st.session_state.pending_approvals = [
            p for p in st.session_state.pending_approvals if p.get("thread_id") != thread_id
        ]
        st.session_state.pending_approvals.append({"thread_id": thread_id, "payload": payload})
        hist.append(
            {
                "role": "assistant",
                "content": result.get("final_response", "Awaiting human approval..."),
                "meta": result,
            }
        )
    else:
        hist.append(
            {
                "role": "assistant",
                "content": result.get("final_response", "No response generated."),
                "meta": result,
            }
        )
    return result


def render_chat_page(graph: Any, provider_override: str | None = None) -> None:
    """Render the interactive AI Payroll Chat workspace."""
    thread_id = st.session_state.get("active_thread_id", "thread-1")
    st.caption(f"Active Investigation Thread: `{thread_id}`")

    with st.expander("Quick Demo Scenarios (Click to Run)", expanded=False):
        cols = st.columns(2)
        for idx, q in enumerate(DEMO_QUESTIONS):
            with cols[idx % 2]:
                if st.button(q, key=f"demo_q_{idx}", use_container_width=True):
                    with st.spinner("Running PayPilot AI multi-agent workflow..."):
                        execute_graph_turn(graph, q, thread_id, provider_override=provider_override)
                    st.rerun()

    # Show any pending HITL approval for current thread
    pending = [p for p in st.session_state.get("pending_approvals", []) if p.get("thread_id") == thread_id]
    for item in pending:
        render_approval_card(item, graph, key_prefix="chat_hitl")

    history = st.session_state.get("conversations", {}).get(thread_id, [])
    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            meta = msg.get("meta")
            if msg["role"] == "assistant" and meta:
                _render_message_details(meta)

    col_opt1, col_opt2 = st.columns([3, 1])
    with col_opt2:
        force_hitl = st.checkbox("Require Approval", value=False, help="Trigger LangGraph interrupt() for HITL sign-off")

    user_input = st.chat_input("Ask about SAP US Payroll U000, wage types, BSI taxes, or employee discrepancies...")
    if user_input:
        with st.spinner("Orchestrating LangGraph agents..."):
            execute_graph_turn(
                graph,
                user_input,
                thread_id,
                provider_override=provider_override,
                force_approval=force_hitl,
            )
        st.rerun()


def _render_message_details(meta: dict[str, Any]) -> None:
    """Render expandable agent activity, citations, and retrieved passages."""
    activity = meta.get("activity_log") or []
    evidence = meta.get("tool_evidence") or {}
    passages = (evidence.get("docs") or {}).get("passages") or []
    intent = meta.get("intent") or {}

    if activity or intent:
        with st.expander("Agent Activity & Routing Trace", expanded=False):
            if intent:
                st.write(f"**Selected Agent:** `{intent.get('route', 'unknown')}` | **Confidence:** {intent.get('confidence', 0):.2f}")
                st.write(f"**Routing Reason:** {intent.get('reasoning', '')}")
            for step in activity:
                st.markdown(f"- {step}")

    if passages:
        with st.expander(f"Retrieved Source Passages ({len(passages)})", expanded=False):
            for p in passages:
                st.markdown(
                    f"**{p.get('source')}** (Page {p.get('page')}, Section: *{p.get('section')}*, Score: {p.get('score')})\n\n"
                    f"> {p.get('text')}"
                )
