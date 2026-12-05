"""Pydantic schemas for structured agent outputs, routing, and HITL approvals."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

AgentRoute = Literal[
    "knowledge_agent",
    "investigation_agent",
    "tax_agent",
    "wage_type_agent",
    "report_agent",
]


class IntentClassification(BaseModel):
    """Structured intent classification for routing user requests."""

    route: AgentRoute = Field(description="The specialist agent best suited to handle the request.")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score between 0 and 1.")
    reasoning: str = Field(description="Brief explanation of why this route was selected.")
    extracted_employee_id: str | None = Field(
        default=None,
        description="Employee ID mentioned in the query (e.g. E1002), if any.",
    )
    extracted_wage_type: str | None = Field(
        default=None,
        description="SAP wage type mentioned in the query (e.g. /551, 1000), if any.",
    )
    requires_human_approval: bool = Field(
        default=False,
        description="True if the user asks to apply/correct/modify payroll data, master data, or wage type config.",
    )


class ApprovalProposal(BaseModel):
    """Structured proposal for Human-in-the-Loop approval."""

    proposed_action: str = Field(description="Specific advisory action awaiting human approval.")
    reason: str = Field(description="Why this action is recommended.")
    supporting_evidence: str = Field(description="Data or documentation supporting the recommendation.")
    risk_level: Literal["Low", "Medium", "High"] = Field(description="Operational/compliance risk level.")


class AgentAnalysisOutput(BaseModel):
    """Structured output returned by specialist agents."""

    agent_name: str
    documented_facts: list[str] = Field(default_factory=list)
    calculated_results: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    summary: str
    citations: list[str] = Field(default_factory=list)
    approval_proposal: ApprovalProposal | None = None


class EvidenceValidation(BaseModel):
    """Result of validating agent output against retrieved evidence and guardrails."""

    is_grounded: bool
    has_citations: bool
    warnings: list[str] = Field(default_factory=list)
    validation_notes: str
