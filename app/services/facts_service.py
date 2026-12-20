"""
Facts service: turns database rows into the plain "facts" the rulebook reads.

WHY THIS FILE EXISTS
  domain/policy.py must stay free of the database (so it is trivial to test), but
  triage and drafts both need "this ticket's facts" and "the tool catalog as rules".
  This is the ONE place that builds them from the tables.

  Reads customers, orders, tickets and the tool catalog only. Never the answer key.
"""

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Order, ToolDefinition
from app.domain.policy import (
    CustomerFacts,
    OrderFacts,
    OrderItemFacts,
    TicketFacts,
    ToolRule,
)
from app.domain.types import Category
from app.services.ticket_service import TicketContext


def order_to_facts(order: Order | None) -> OrderFacts | None:
    if order is None:
        return None
    return OrderFacts(
        order_id=order.order_id,
        status=order.status,
        delivered_at=order.delivered_at,
        eligible_return_until=order.eligible_return_until,
        total=order.total,
        currency=order.currency,
        payment_status=order.payment_status,
        tracking_number=order.tracking_number,
        items=tuple(
            OrderItemFacts(
                sku=str(item["sku"]),
                name=str(item["name"]),
                category=str(item["category"]),
                final_sale=bool(item["final_sale"]),
            )
            for item in order.items
        ),
    )


def build_ticket_facts(session: Session, context: TicketContext, category: Category) -> TicketFacts:
    """Bundle everything the rules need about one ticket, for a given category."""
    ticket, customer = context.ticket, context.customer
    order_count = session.scalar(
        select(func.count()).select_from(Order).where(Order.customer_id == customer.customer_id)
    ) or 0
    return TicketFacts(
        ticket_id=ticket.ticket_id,
        created_at=ticket.created_at,
        text=f"{ticket.subject}\n{ticket.body}",
        category=category,
        customer=CustomerFacts(customer_id=customer.customer_id, tier=customer.tier, verified=customer.verified),
        order=order_to_facts(context.order),
        customer_order_count=order_count,
    )


def load_tool_rules(session: Session) -> dict[str, ToolRule]:
    """The tool catalog as rules, keyed by tool name."""
    rules: dict[str, ToolRule] = {}
    for tool in session.scalars(select(ToolDefinition)):
        cap = tool.extra.get("max_amount_inr") if tool.extra else None
        rules[tool.tool_name] = ToolRule(
            tool_name=tool.tool_name,
            risk_level=tool.risk_level,
            requires_human_approval=tool.requires_human_approval,
            allowed_categories=tuple(tool.allowed_categories),
            required_fields=tuple(tool.required_fields),
            max_amount_inr=int(cap) if cap is not None else None,
        )
    return rules
