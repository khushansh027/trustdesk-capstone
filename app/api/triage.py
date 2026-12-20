"""
Triage route: classify a ticket.

WHY THIS FILE EXISTS
  Must Have: category, priority, sentiment and escalation decision per ticket,
  with the result stored.

  Thin on purpose: all logic lives in services/triage_service.py. The route is a
  plain `def` (not async), so FastAPI runs it in a worker thread and a slow model
  call never blocks other requests.
"""

from fastapi import APIRouter, Depends, Path
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_llm, get_secrets_to_protect, require_demo_token
from app.llm.base import LLMClient
from app.schemas.common import ErrorResponse
from app.schemas.triage import TriageOut
from app.services import triage_service

router = APIRouter(
    prefix="/tickets",
    tags=["triage and drafts"],
    dependencies=[Depends(require_demo_token)],
    responses={401: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)


@router.post(
    "/{ticket_id}/triage",
    response_model=TriageOut,
    summary="Triage a ticket (category, priority, sentiment, escalation)",
    responses={404: {"model": ErrorResponse}, 429: {"model": ErrorResponse}, 502: {"model": ErrorResponse},
               504: {"model": ErrorResponse}},
)
def triage_ticket(
    ticket_id: str = Path(min_length=1, max_length=64),
    session: Session = Depends(get_db),
    llm: LLMClient = Depends(get_llm),
    secrets: list[str] = Depends(get_secrets_to_protect),
) -> TriageOut:
    outcome = triage_service.run_triage(session, llm, ticket_id, known_secrets=secrets)
    triage = outcome.triage
    return TriageOut(
        ticket_id=triage.ticket_id,
        category=triage.category,
        priority=triage.priority,
        sentiment=triage.sentiment,
        should_escalate=triage.should_escalate,
        escalation_reasons=triage.escalation_reasons,
        reason_summary=triage.reason_summary,
        run_id=triage.run_id,
    )
