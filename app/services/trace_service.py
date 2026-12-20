"""
Records one trace per AI run, and fetches it back.

WHY THIS FILE EXISTS
  Auditability: every AI decision must be traceable to a ticket (brief, "Minimal
  Traces"). A trace answers: which ticket, which kind of run, which policy pages
  the model saw, which actions were recommended or blocked, what the guardrails
  said, and how it ended.

  IMPORTANT: a trace is written AFTER the model call, in one short write. We never
  hold a database write open while waiting for a slow model (that would block
  every other request on SQLite).
"""

from typing import Any

from sqlalchemy.orm import Session

from app.db.base import utc_now
from app.db.models import AgentRun
from app.domain.errors import NotFoundError
from app.domain.ids import new_id
from app.llm.base import TokenUsage
from app.llm.prompts import PROMPT_VERSION


def record_run(
    session: Session,
    *,
    ticket_id: str,
    run_type: str,
    status: str,
    latency_ms: int,
    provider: str,
    model_name: str,
    retrieved_doc_ids: list[str],
    tool_calls: list[dict[str, Any]],
    guardrail_results: dict[str, Any],
    token_usage: TokenUsage | None = None,
    error_code: str | None = None,
) -> AgentRun:
    """Add a run to the session (the caller commits)."""
    run = AgentRun(
        run_id=new_id("run"),
        ticket_id=ticket_id,
        run_type=run_type,
        status=status,
        created_at=utc_now(),
        latency_ms=latency_ms,
        model_provider=provider,
        model_name=model_name,
        prompt_version=PROMPT_VERSION,
        retrieved_doc_ids=retrieved_doc_ids,
        tool_calls=tool_calls,
        guardrail_results=guardrail_results,
        token_usage=token_usage.to_dict() if token_usage else None,
        error_code=error_code,
    )
    session.add(run)
    session.flush()  # so later rows can point at run.run_id
    return run


def get_run(session: Session, run_id: str) -> AgentRun:
    run = session.get(AgentRun, run_id)
    if run is None:
        raise NotFoundError(f"Run '{run_id}' was not found.")
    return run
