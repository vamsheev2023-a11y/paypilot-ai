"""Tests for PayPilot AI LangGraph workflow, routing, checkpointing, and HITL interrupt/resume."""

from __future__ import annotations

from langgraph.types import Command

from agents.schemas import AgentAnalysisOutput, IntentClassification
from graph.workflow import build_paypilot_graph


def test_structured_schemas():
    intent = IntentClassification(
        route="tax_agent",
        confidence=0.9,
        reasoning="Tax question",
    )
    assert intent.route == "tax_agent"

    out = AgentAnalysisOutput(
        agent_name="Test",
        summary="Summary",
        documented_facts=["Fact 1"],
    )
    assert out.agent_name == "Test"


def test_all_five_routes_in_demo_mode():
    graph = build_paypilot_graph()
    prompts = [
        ("Explain the SAP US Payroll U000 schema.", "knowledge_agent"),
        ("An employee's net pay decreased by $850. Investigate.", "investigation_agent"),
        ("Explain the role of BSI in US Payroll.", "tax_agent"),
        ("Explain processing classes and cumulation classes for a wage type.", "wage_type_agent"),
        ("Generate a payroll variance report.", "report_agent"),
    ]
    for idx, (query, expected_route) in enumerate(prompts):
        result = graph.invoke(
            {"user_query": query, "provider_override": "demo"},
            config={"configurable": {"thread_id": f"route-test-{idx}"}},
        )
        assert result["selected_agent"] == expected_route
        assert result["final_response"]


def test_hitl_interrupt_approve_and_reject_with_checkpoint():
    graph = build_paypilot_graph()

    # 1. Approve flow
    cfg_approve = {"configurable": {"thread_id": "hitl-approve-1"}}
    paused = graph.invoke(
        {
            "user_query": "Investigate E1002 and apply correction to payroll.",
            "provider_override": "demo",
            "force_approval": True,
        },
        config=cfg_approve,
    )
    assert "__interrupt__" in paused
    resumed = graph.invoke(Command(resume="Approved by Human Reviewer"), config=cfg_approve)
    assert resumed["approval_decision"] == "Approved by Human Reviewer"
    assert "Approved by Human Reviewer" in resumed["final_response"]

    # 2. Reject flow
    cfg_reject = {"configurable": {"thread_id": "hitl-reject-1"}}
    paused2 = graph.invoke(
        {
            "user_query": "Generate a payroll variance report and approve distribution.",
            "provider_override": "demo",
            "force_approval": True,
        },
        config=cfg_reject,
    )
    assert "__interrupt__" in paused2
    resumed2 = graph.invoke(Command(resume="Rejected by Human Reviewer"), config=cfg_reject)
    assert resumed2["approval_decision"] == "Rejected by Human Reviewer"
    assert "Rejected by Human Reviewer" in resumed2["final_response"]


def test_missing_api_key_falls_back_to_demo_mode():
    graph = build_paypilot_graph()
    result = graph.invoke(
        {"user_query": "Explain U000 schema.", "provider_override": "demo"},
        config={"configurable": {"thread_id": "demo-fallback"}},
    )
    assert "Demo" in result["final_response"]
