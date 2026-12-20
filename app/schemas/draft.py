"""
Draft-reply response shape.

WHY THIS FILE EXISTS
  Fixes the draft format (docs/API_CONTRACT.md, flow 6): body, citations (policy
  document IDs), recommended actions and run_id. Extras: `blocked_actions` (what
  the rulebook refused, and why) and `guardrails` (what the safety checks did).
"""

from typing import Any

from pydantic import BaseModel


class RecommendedActionOut(BaseModel):
    tool_name: str
    requires_human_approval: bool
    reason: str
    payload: dict[str, Any]  # ready to send to the action endpoint (includes the idempotency key)


class BlockedActionOut(BaseModel):
    tool_name: str
    reason: str
    blocked_by: list[str]


class GuardrailOut(BaseModel):
    result: str  # clean | input_flagged | output_violation | no_policy_support
    mode: str  # model | safe_template
    template_kind: str | None
    input_flags: list[str]
    output_violations: list[str]
    escalation_reasons: list[str]


class DraftOut(BaseModel):
    draft_id: str
    ticket_id: str
    status: str
    body: str
    citations: list[str]
    recommended_actions: list[RecommendedActionOut]
    blocked_actions: list[BlockedActionOut]
    should_escalate: bool
    guardrails: GuardrailOut
    run_id: str
