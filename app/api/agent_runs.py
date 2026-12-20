"""
Trace route: fetch what an AI run did.

WHY THIS FILE EXISTS
  Must Have: a minimal trace per AI run, so a human can see how a decision was made.
"""

from fastapi import APIRouter, Depends, Path
from sqlalchemy.orm import Session

from app.api.deps import get_db, require_demo_token
from app.schemas.common import ErrorResponse
from app.schemas.trace import ActionSummary, TraceOut
from app.services import action_service, trace_service

router = APIRouter(
    prefix="/agent-runs",
    tags=["traces"],
    dependencies=[Depends(require_demo_token)],
    responses={401: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)


@router.get(
    "/{run_id}",
    response_model=TraceOut,
    summary="The trace of one triage or draft run",
    responses={404: {"model": ErrorResponse}},
)
def get_agent_run(run_id: str = Path(min_length=1, max_length=64), session: Session = Depends(get_db)) -> TraceOut:
    trace = TraceOut.model_validate(trace_service.get_run(session, run_id))
    trace.actions = [
        ActionSummary(
            action_id=a.action_id, tool_name=a.tool_name, status=a.status, requested_by=a.requested_by,
            approvals=[
                {"reviewer_id": x.reviewer_id, "decision": x.decision, "reason": x.reason,
                 "decided_at": x.decided_at.isoformat()}
                for x in action_service.approvals_for(session, a.action_id)
            ],
        )
        for a in action_service.actions_for_run(session, run_id)
    ]
    return trace
