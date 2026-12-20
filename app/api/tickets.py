"""
Ticket routes: the support queue and one opened ticket.

WHY THIS FILE EXISTS
  Must Have: APIs to list tickets, fetch a ticket, and see its customer and
  order. The frontend queue is built on these.

  This file is deliberately thin: read the request, ask the service, shape the
  answer. No business logic lives here.

  Every route here requires the demo token (see api/deps.py).
"""

from fastapi import APIRouter, Depends, Path, Query
from sqlalchemy.orm import Session

from app.api.deps import get_db, require_demo_token
from app.schemas.common import ErrorResponse
from app.schemas.ticket import CustomerOut, OrderOut, TicketDetailOut, TicketListOut, TicketSummaryOut
from app.services import ticket_service

router = APIRouter(
    prefix="/tickets",
    tags=["tickets"],
    dependencies=[Depends(require_demo_token)],  # the pass check guards EVERY route below
    responses={401: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)


@router.get("", response_model=TicketListOut, summary="List tickets (newest first)")
def list_tickets(
    status: str | None = Query(None, max_length=32, description="Only tickets with this status, e.g. open"),
    limit: int = Query(50, ge=1, le=100, description="Page size"),
    offset: int = Query(0, ge=0, description="How many tickets to skip"),
    session: Session = Depends(get_db),
) -> TicketListOut:
    tickets, total = ticket_service.list_tickets(session, status=status, limit=limit, offset=offset)
    return TicketListOut(
        items=[TicketSummaryOut.model_validate(t) for t in tickets],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{ticket_id}",
    response_model=TicketDetailOut,
    summary="One ticket with its customer and order",
    responses={404: {"model": ErrorResponse}},
)
def get_ticket(
    ticket_id: str = Path(min_length=1, max_length=64),
    session: Session = Depends(get_db),
) -> TicketDetailOut:
    context = ticket_service.get_ticket_context(session, ticket_id)
    summary = TicketSummaryOut.model_validate(context.ticket)
    return TicketDetailOut(
        **summary.model_dump(),
        body=context.ticket.body,
        customer=CustomerOut.model_validate(context.customer),
        order=OrderOut.model_validate(context.order) if context.order else None,
    )
