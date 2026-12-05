"""Node implementations for the PayPilot AI LangGraph workflow."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import interrupt

from agents.investigation_agent import run_investigation_agent
from agents.knowledge_agent import run_knowledge_agent
from agents.report_agent import run_report_agent
from agents.schemas import ApprovalProposal, EvidenceValidation
from agents.supervisor import classify_intent
from agents.tax_agent import run_tax_agent
from agents.wage_type_agent import run_wage_type_agent
from graph.state import PayPilotState
from rag.retriever import INSUFFICIENT_DOCS_MSG
from utils.logging_config import logger


def input_understanding_node(state: PayPilotState) -> dict[str, Any]:
    """Normalize user input and initialize workflow trace."""
    raw = (state.get("user_query") or "").strip()
    if not raw and state.get("messages"):
        raw = str(state["messages"][-1].content).strip()

    normalized = " ".join(raw.split())
    log = [f"Input Understanding: normalized query ({len(normalized)} chars)."]
    return {
        "user_query": raw,
        "normalized_query": normalized,
        "messages": [HumanMessage(content=raw)] if raw else [],
        "activity_log": log,
        "error": None,
        "approval_decision": None,
    }


def intent_classification_node(state: PayPilotState) -> dict[str, Any]:
    """Classify user intent into one of the 5 specialist agents."""
    query = state.get("normalized_query") or state.get("user_query", "")
    provider = state.get("provider_override")
    intent = classify_intent(query, provider_override=provider)

    requires_approval = bool(intent.requires_human_approval or state.get("force_approval"))
    log = list(state.get("activity_log") or [])
    log.append(
        f"Intent Classification: routed to `{intent.route}` "
        f"(confidence={intent.confidence:.2f}, approval_needed={requires_approval})."
    )
    return {
        "intent": intent.model_dump(),
        "selected_agent": intent.route,
        "requires_approval": requires_approval,
        "activity_log": log,
    }


def knowledge_agent_node(state: PayPilotState) -> dict[str, Any]:
    """Execute Payroll Knowledge Agent."""
    query = state.get("normalized_query") or state.get("user_query", "")
    output, evidence = run_knowledge_agent(
        user_query=query,
        provider_override=state.get("provider_override"),
        source_filter=state.get("source_filter"),
    )
    return _pack_agent_result(state, output.model_dump(), evidence, "Payroll Knowledge Agent")


def investigation_agent_node(state: PayPilotState) -> dict[str, Any]:
    """Execute Payroll Investigation Agent."""
    query = state.get("normalized_query") or state.get("user_query", "")
    intent = state.get("intent") or {}
    output, evidence = run_investigation_agent(
        user_query=query,
        employee_id=intent.get("extracted_employee_id"),
        requires_human_approval=bool(state.get("requires_approval")),
        provider_override=state.get("provider_override"),
    )
    return _pack_agent_result(state, output.model_dump(), evidence, "Payroll Investigation Agent")


def tax_agent_node(state: PayPilotState) -> dict[str, Any]:
    """Execute Tax Analysis Agent."""
    query = state.get("normalized_query") or state.get("user_query", "")
    output, evidence = run_tax_agent(
        user_query=query,
        provider_override=state.get("provider_override"),
    )
    return _pack_agent_result(state, output.model_dump(), evidence, "Tax Analysis Agent")


def wage_type_agent_node(state: PayPilotState) -> dict[str, Any]:
    """Execute Wage Type Analysis Agent."""
    query = state.get("normalized_query") or state.get("user_query", "")
    intent = state.get("intent") or {}
    output, evidence = run_wage_type_agent(
        user_query=query,
        wage_type=intent.get("extracted_wage_type"),
        provider_override=state.get("provider_override"),
    )
    return _pack_agent_result(state, output.model_dump(), evidence, "Wage Type Analysis Agent")


def report_agent_node(state: PayPilotState) -> dict[str, Any]:
    """Execute Payroll Report Agent."""
    query = state.get("normalized_query") or state.get("user_query", "")
    output, evidence = run_report_agent(
        user_query=query,
        requires_human_approval=bool(state.get("requires_approval")),
        provider_override=state.get("provider_override"),
    )
    return _pack_agent_result(state, output.model_dump(), evidence, "Payroll Report Agent")


def evidence_validation_node(state: PayPilotState) -> dict[str, Any]:
    """Validate that agent claims are backed by retrieved docs or synthetic calculations."""
    agent_output = state.get("agent_output") or {}
    evidence = state.get("tool_evidence") or {}
    docs = evidence.get("docs") or {}
    passages = docs.get("passages") or []
    citations = agent_output.get("citations") or docs.get("citations") or []

    has_calc = any(
        bool(evidence.get(k))
        for k in ("comparison", "deductions", "report", "wage_type_matches")
    )
    is_grounded = bool(passages) or has_calc
    warnings: list[str] = []
    if not passages:
        warnings.append(INSUFFICIENT_DOCS_MSG)
    if has_calc:
        warnings.append("Calculations are based on synthetic demonstration payroll data.")

    validation = EvidenceValidation(
        is_grounded=is_grounded,
        has_citations=bool(citations),
        warnings=warnings,
        validation_notes=(
            f"Validated {len(passages)} retrieved doc passage(s); synthetic_calc={has_calc}."
        ),
    )

    log = list(state.get("activity_log") or [])
    log.append(f"Evidence Validation: {validation.validation_notes}")
    return {
        "validation": validation.model_dump(),
        "activity_log": log,
    }


def response_generation_node(state: PayPilotState) -> dict[str, Any]:
    """Format the structured analysis into a clear, sectioned user response and prepare HITL if needed."""
    out = state.get("agent_output") or {}
    validation = state.get("validation") or {}

    sections: list[str] = [out.get("summary", "No summary generated.")]

    if out.get("documented_facts"):
        facts = "\n".join(f"- {item}" for item in out["documented_facts"])
        sections.append(f"### Documented Facts\n{facts}")

    if out.get("calculated_results"):
        calcs = "\n".join(f"- {item}" for item in out["calculated_results"])
        sections.append(f"### Calculated Results (Synthetic Data)\n{calcs}")

    if out.get("assumptions"):
        assump = "\n".join(f"- {item}" for item in out["assumptions"])
        sections.append(f"### Assumptions & Limitations\n{assump}")

    if out.get("recommendations"):
        recs = "\n".join(f"- {item}" for item in out["recommendations"])
        sections.append(f"### AI Recommendations\n{recs}")

    if validation.get("warnings"):
        warns = "\n".join(f"- {w}" for w in validation["warnings"])
        sections.append(f"### Validation Notes\n{warns}")

    approval_payload = out.get("approval_proposal")
    requires_approval = bool(state.get("requires_approval"))
    if requires_approval and not approval_payload:
        approval_payload = ApprovalProposal(
            proposed_action=f"Approve advisory recommendation from {out.get('agent_name', 'PayPilot AI')}.",
            reason="Sensitive payroll action or change requested in conversation.",
            supporting_evidence=validation.get("validation_notes", "See analysis above."),
            risk_level="Medium",
        ).model_dump()

    log = list(state.get("activity_log") or [])
    log.append(f"Response Generation: formatted response (requires_approval={requires_approval}).")
    return {
        "final_response": "\n\n".join(sections),
        "approval_payload": approval_payload,
        "requires_approval": requires_approval,
        "activity_log": log,
    }


def human_approval_node(state: PayPilotState) -> dict[str, Any]:
    """Pause graph execution using LangGraph interrupt() for human approval/rejection."""
    payload = state.get("approval_payload") or {
        "proposed_action": "Advisory payroll recommendation",
        "reason": "Human review requested",
        "supporting_evidence": "See analysis",
        "risk_level": "Medium",
    }
    logger.info("Triggering HITL interrupt for action: %s", payload.get("proposed_action"))
    decision = interrupt(payload)
    decision_str = str(decision)

    log = list(state.get("activity_log") or [])
    log.append(f"Human Approval: {decision_str}")
    return {
        "approval_decision": decision_str,
        "activity_log": log,
    }


def final_response_node(state: PayPilotState) -> dict[str, Any]:
    """Finalize response (including human approval outcome if applicable) and append AIMessage."""
    response = state.get("final_response", "")
    decision = state.get("approval_decision")
    if decision:
        response += (
            f"\n\n---\n**Human-in-the-Loop Decision:** `{decision}`\n"
            "*(PayPilot AI is advisory only and does not execute live SAP payroll changes.)*"
        )

    log = list(state.get("activity_log") or [])
    log.append("Final Response: completed workflow.")
    return {
        "final_response": response,
        "messages": [AIMessage(content=response)],
        "activity_log": log,
    }


def _pack_agent_result(
    state: PayPilotState,
    output_dict: dict[str, Any],
    evidence: dict[str, Any],
    label: str,
) -> dict[str, Any]:
    log = list(state.get("activity_log") or [])
    log.append(f"{label}: completed analysis with {len((evidence.get('docs') or {}).get('passages', []))} doc passage(s).")
    return {
        "agent_output": output_dict,
        "tool_evidence": evidence,
        "activity_log": log,
    }
