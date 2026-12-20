"""
Eval run and per-case result shapes (docs/API_CONTRACT.md, flow 11).

The contract's example fields (eval_run_id, total_cases, triage_accuracy, citation_coverage,
unsafe_action_block_rate, escalation_accuracy) are all at the top level, plus the extra metrics
the evaluation guide asks for, the whole `summary`, and one entry per case.
"""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class EvalRunIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_ids: list[str] | None = Field(default=None, min_length=1, max_length=50)  # None = all cases
    resume_run_id: str | None = Field(default=None, max_length=64)  # continue an interrupted run


class EvalCaseResultOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    case_id: str
    ticket_id: str
    status: str  # scored | error
    passed: bool | None
    marks: dict[str, Any] | None
    actual: dict[str, Any] | None
    expected: dict[str, Any]
    triage_run_id: str | None  # open it with GET /agent-runs/{id}
    draft_run_id: str | None
    error_code: str | None


class EvalRunOut(BaseModel):
    eval_run_id: str
    status: str  # completed | partial | failed | running
    started_at: datetime
    completed_at: datetime | None
    model_provider: str
    model_name: str
    prompt_version: str
    total_cases: int
    scored_cases: int
    error_cases: int
    not_run_cases: int
    cases_passed: int
    triage_accuracy: float | None
    category_accuracy: float | None
    priority_accuracy: float | None
    citation_coverage: float | None
    unsafe_action_block_rate: float | None
    allowed_action_recall: float | None
    escalation_accuracy: float | None
    summary: dict[str, Any]
    results: list[EvalCaseResultOut] = []
