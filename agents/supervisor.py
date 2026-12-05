"""Supervisor / Intent Classification agent for PayPilot AI."""

from __future__ import annotations

import re

from langchain_core.messages import HumanMessage, SystemMessage

from agents.schemas import AgentRoute, IntentClassification
from utils.config import get_llm
from utils.logging_config import logger

_EMP_RE = re.compile(r"\b(E\d{4})\b", re.IGNORECASE)
_WT_RE = re.compile(r"(/\d{3}|\b\d{4}\b)")


def classify_intent(user_query: str, provider_override: str | None = None) -> IntentClassification:
    """Classify user intent into one of the 5 specialist agents."""
    emp_match = _EMP_RE.search(user_query)
    wt_match = _WT_RE.search(user_query)
    q_lower = user_query.lower()
    needs_approval = any(
        kw in q_lower
        for kw in (
            "approve",
            "apply correction",
            "fix payroll",
            "update master data",
            "change wage type",
            "correct",
            "adjust",
            "authorize",
            "execute",
        )
    )

    llm = get_llm(temperature=0.0, max_tokens=400, provider_override=provider_override)
    if llm is not None:
        try:
            structured = llm.with_structured_output(IntentClassification)
            result: IntentClassification = structured.invoke(
                [
                    SystemMessage(
                        content=(
                            "Route the SAP HCM US Payroll user query to exactly one specialist agent:\n"
                            "- knowledge_agent: U000 schema, subschemas, functions, operations, PCRs, general SAP payroll concepts, retro concepts.\n"
                            "- investigation_agent: employee pay discrepancies, net pay decrease, period comparisons, retro differences in results.\n"
                            "- tax_agent: US federal/state/local taxes, BSI TaxFactory, W-2, W-4, 941, withholding.\n"
                            "- wage_type_agent: wage types, /1xx /4xx /5xx, processing/cumulation/evaluation classes.\n"
                            "- report_agent: generate payroll variance report, summary report, risk report, CSV/PDF export."
                        )
                    ),
                    HumanMessage(content=user_query),
                ]
            )
            if not result.extracted_employee_id and emp_match:
                result.extracted_employee_id = emp_match.group(1).upper()
            if not result.extracted_wage_type and wt_match:
                result.extracted_wage_type = wt_match.group(1)
            if needs_approval:
                result.requires_human_approval = True
            return result
        except Exception as exc:
            logger.warning("Supervisor LLM routing failed (%s); using deterministic router.", exc)

    route = _deterministic_route(q_lower)
    return IntentClassification(
        route=route,
        confidence=0.85,
        reasoning=f"Routed to {route} based on SAP US Payroll domain keywords.",
        extracted_employee_id=emp_match.group(1).upper() if emp_match else None,
        extracted_wage_type=wt_match.group(1) if wt_match else None,
        requires_human_approval=needs_approval,
    )


def _deterministic_route(q_lower: str) -> AgentRoute:
    if any(k in q_lower for k in ("report", "variance report", "summary report", "export", "csv", "pdf")):
        return "report_agent"
    if any(k in q_lower for k in ("tax", "bsi", "w-2", "w2", "w-4", "w4", "941", "withholding", "oasdi", "medicare")):
        return "tax_agent"
    if any(k in q_lower for k in ("wage type", "processing class", "cumulation class", "evaluation class", "/55", "/10", "/40")):
        return "wage_type_agent"
    if any(
        k in q_lower
        for k in ("decreased", "discrepancy", "investigate", "compare", "net pay", "unusual", "deduction", "e100")
    ):
        return "investigation_agent"
    return "knowledge_agent"
