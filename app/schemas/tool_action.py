"""
Request and response shapes for tool actions (docs/API_CONTRACT.md, flows 8 and 9).

Requests refuse unknown fields (extra="forbid"). The `payload` the client sends is only a
HINT: the server rebuilds the real payload from the rulebook and stores that one.
"""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ActionRequestIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(min_length=1, max_length=64)
    tool_name: str = Field(min_length=1, max_length=64)
    payload: dict[str, Any] = Field(default_factory=dict)
    run_id: str | None = Field(default=None, max_length=64)  # the draft run that recommended it
    requested_by: str = Field(default="demo-user", min_length=1, max_length=64)


class ReviewIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer_id: str = Field(min_length=1, max_length=64)
    reason: str = Field(default="", max_length=500)


class RejectIn(ReviewIn):
    reason: str = Field(min_length=1, max_length=500)  # a rejection must say why


class ApprovalOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    approval_id: str
    reviewer_id: str
    decision: str
    reason: str
    decided_at: datetime


class ActionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    action_id: str
    ticket_id: str
    tool_name: str
    status: str
    requires_human_approval: bool
    payload: dict[str, Any]
    idempotency_key: str
    run_id: str | None  # the draft run that recommended it (links to GET /agent-runs/{run_id})
    requested_by: str
    result: dict[str, Any] | None
    error_code: str | None
    created_at: datetime
    updated_at: datetime
    approvals: list[ApprovalOut] = []
    replayed: bool = False  # True when this call returned something that already existed
