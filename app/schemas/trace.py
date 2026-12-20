"""
Agent-run trace shape.

WHY THIS FILE EXISTS
  The minimal trace the brief asks for: ticket ID, run type, retrieved document
  IDs, tool actions, guardrail result, final status (plus a few cheap extras).
"""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ActionSummary(BaseModel):
    """One action that came out of a run, with where it stands now."""

    action_id: str
    tool_name: str
    status: str
    requested_by: str
    approvals: list[dict[str, Any]] = Field(default_factory=list)  # reviewer_id, decision, reason, decided_at


class TraceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    run_id: str
    ticket_id: str
    run_type: str
    status: str
    created_at: datetime
    latency_ms: int
    model_provider: str
    model_name: str
    prompt_version: str
    retrieved_doc_ids: list[str]
    tool_calls: list[dict[str, Any]]
    guardrail_results: dict[str, Any]
    token_usage: dict[str, Any] | None
    error_code: str | None
    # Step 7: the actions requested from this run and their approvals (empty for triage runs).
    actions: list[ActionSummary] = Field(default_factory=list)
