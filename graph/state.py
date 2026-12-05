"""TypedDict state definition for the PayPilot AI LangGraph workflow."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class PayPilotState(TypedDict, total=False):
    """Shared state passed through the PayPilot AI StateGraph."""

    messages: Annotated[list[AnyMessage], add_messages]
    user_query: str
    normalized_query: str
    provider_override: str | None
    source_filter: str | None
    force_approval: bool

    intent: dict[str, Any]
    selected_agent: str
    agent_output: dict[str, Any]
    tool_evidence: dict[str, Any]
    validation: dict[str, Any]

    requires_approval: bool
    approval_payload: dict[str, Any] | None
    approval_decision: str | None

    final_response: str
    activity_log: list[str]
    error: str | None
