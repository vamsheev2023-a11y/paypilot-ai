"""Conditional routing functions for the PayPilot AI workflow."""

from __future__ import annotations

from graph.state import PayPilotState

VALID_AGENTS = {
    "knowledge_agent",
    "investigation_agent",
    "tax_agent",
    "wage_type_agent",
    "report_agent",
}


def route_to_specialist(state: PayPilotState) -> str:
    """Route to the classified specialist agent node."""
    selected = state.get("selected_agent", "knowledge_agent")
    return selected if selected in VALID_AGENTS else "knowledge_agent"


def route_after_response(state: PayPilotState) -> str:
    """Route to human_approval when required, otherwise proceed to final_response."""
    if state.get("requires_approval") and state.get("approval_payload"):
        return "human_approval"
    return "final_response"
