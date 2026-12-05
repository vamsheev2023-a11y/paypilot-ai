"""LangGraph StateGraph construction with subgraph and checkpointing."""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from graph.nodes import (
    evidence_validation_node,
    final_response_node,
    human_approval_node,
    input_understanding_node,
    intent_classification_node,
    investigation_agent_node,
    knowledge_agent_node,
    report_agent_node,
    response_generation_node,
    tax_agent_node,
    wage_type_agent_node,
)
from graph.routing import route_after_response, route_to_specialist
from graph.state import PayPilotState


def build_investigation_subgraph():
    """Dedicated subgraph for payroll discrepancy investigation and evidence validation."""
    sub = StateGraph(PayPilotState)
    sub.add_node("run_investigation", investigation_agent_node)
    sub.add_node("validate_investigation", evidence_validation_node)
    sub.add_edge(START, "run_investigation")
    sub.add_edge("run_investigation", "validate_investigation")
    sub.add_edge("validate_investigation", END)
    return sub.compile()


def build_paypilot_graph(checkpointer=None):
    """Build and compile the main PayPilot AI StateGraph."""
    builder = StateGraph(PayPilotState)

    builder.add_node("input_understanding", input_understanding_node)
    builder.add_node("intent_classification", intent_classification_node)

    builder.add_node("knowledge_agent", knowledge_agent_node)
    builder.add_node("investigation_agent", build_investigation_subgraph())
    builder.add_node("tax_agent", tax_agent_node)
    builder.add_node("wage_type_agent", wage_type_agent_node)
    builder.add_node("report_agent", report_agent_node)

    builder.add_node("evidence_validation", evidence_validation_node)
    builder.add_node("response_generation", response_generation_node)
    builder.add_node("human_approval", human_approval_node)
    builder.add_node("final_response", final_response_node)

    builder.add_edge(START, "input_understanding")
    builder.add_edge("input_understanding", "intent_classification")

    builder.add_conditional_edges(
        "intent_classification",
        route_to_specialist,
        {
            "knowledge_agent": "knowledge_agent",
            "investigation_agent": "investigation_agent",
            "tax_agent": "tax_agent",
            "wage_type_agent": "wage_type_agent",
            "report_agent": "report_agent",
        },
    )

    builder.add_edge("knowledge_agent", "evidence_validation")
    builder.add_edge("tax_agent", "evidence_validation")
    builder.add_edge("wage_type_agent", "evidence_validation")
    builder.add_edge("report_agent", "evidence_validation")
    # investigation_agent subgraph already runs evidence_validation internally
    builder.add_edge("investigation_agent", "response_generation")

    builder.add_edge("evidence_validation", "response_generation")

    builder.add_conditional_edges(
        "response_generation",
        route_after_response,
        {
            "human_approval": "human_approval",
            "final_response": "final_response",
        },
    )

    builder.add_edge("human_approval", "final_response")
    builder.add_edge("final_response", END)

    cp = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=cp)
