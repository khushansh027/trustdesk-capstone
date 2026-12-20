"""
Ticket service: finds tickets and gathers their context.

WHY THIS FILE EXISTS
  Routes must stay thin, and several later steps (triage, drafts) also need
  "this ticket plus its customer and its order". This is the ONE place that
  assembles that bundle.

  It reads only the tickets, customers and orders tables. It never touches the
  answer key.
"""

from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Customer, Order, Ticket
from app.domain.errors import NotFoundError, TrustDeskError


@dataclass(frozen=True)
class TicketContext:
    """A ticket together with who sent it and what they bought."""

    ticket: Ticket
    customer: Customer
    order: Order | None


def list_tickets(
    session: Session, *, status: str | None = None, limit: int = 50, offset: int = 0
) -> tuple[list[Ticket], int]:
    """Return (one page of tickets, total number of matching tickets). Newest first."""
    query = select(Ticket)
    if status:
        query = query.where(Ticket.status == status)

    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0

    # The ticket_id tie-breaker keeps the order stable when two times are equal.
    # Note: created_at is sorted as stored text, which is right while all times share
    # one UTC offset (true for the whole data pack).
    page = query.order_by(Ticket.created_at.desc(), Ticket.ticket_id).limit(limit).offset(offset)
    return list(session.scalars(page)), total


def get_ticket_context(session: Session, ticket_id: str) -> TicketContext:
    """Load one ticket with its customer and order. Raises NotFoundError if unknown."""
    ticket = session.get(Ticket, ticket_id)
    if ticket is None:
        raise NotFoundError(f"Ticket '{ticket_id}' was not found.")

    customer = session.get(Customer, ticket.customer_id)
    if customer is None:
        # The database forbids this, so reaching here means corrupted data: a real bug.
        raise TrustDeskError(f"Ticket {ticket_id} points to missing customer {ticket.customer_id}.")

    order = session.get(Order, ticket.order_id) if ticket.order_id else None
    return TicketContext(ticket=ticket, customer=customer, order=order)
