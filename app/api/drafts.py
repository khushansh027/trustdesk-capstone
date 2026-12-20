"""
Draft-reply route: generate a cited reply.

WHY THIS FILE EXISTS
  Must Have: a grounded draft with citation document IDs and recommended actions.
  Nothing is sent to a customer: a human reviews the draft first.
"""

from fastapi import APIRouter, Depends, Path
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_llm, get_secrets_to_protect, require_demo_token
from app.llm.base import LLMClient
from app.schemas.common import ErrorResponse
from app.schemas.draft import BlockedActionOut, DraftOut, GuardrailOut, RecommendedActionOut
from app.services import draft_service

router = APIRouter(
    prefix="/tickets",
    tags=["triage and drafts"],
    dependencies=[Depends(require_demo_token)],
    responses={401: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)


@router.post(
    "/{ticket_id}/draft-reply",
    response_model=DraftOut,
    summary="Generate a cited draft reply (runs triage first if the ticket has none)",
    responses={404: {"model": ErrorResponse}, 429: {"model": ErrorResponse}, 502: {"model": ErrorResponse},
               504: {"model": ErrorResponse}},
)
def generate_draft_reply(
    ticket_id: str = Path(min_length=1, max_length=64),
    session: Session = Depends(get_db),
    llm: LLMClient = Depends(get_llm),
    secrets: list[str] = Depends(get_secrets_to_protect),
) -> DraftOut:
    outcome = draft_service.generate_draft(session, llm, ticket_id, known_secrets=secrets)
    draft = outcome.draft
    return DraftOut(
        draft_id=draft.draft_id,
        ticket_id=draft.ticket_id,
        status=draft.status,
        body=draft.body,
        citations=draft.citations,
        recommended_actions=[RecommendedActionOut(**a) for a in draft.recommended_actions],
        blocked_actions=[BlockedActionOut(**b) for b in draft.blocked_actions],
        should_escalate=draft.should_escalate,
        guardrails=GuardrailOut(**outcome.guardrails),
        run_id=draft.run_id,
    )
