"""
What the ticket endpoints send back (response shapes).

WHY THIS FILE EXISTS
  A response shape is a whitelist: only the fields written here can ever leave
  the API. There are NO `expected_*` fields here, so even a bug elsewhere cannot
  leak the answer key through a ticket response.
"""

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict


class CustomerOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)  # allow building from database rows

    customer_id: str
    name: str
    email: str
    tier: str
    country: str
    verified: bool
    tags: list[str]
    created_at: date


class OrderItemOut(BaseModel):
    sku: str
    name: str
    quantity: int
    category: str
    final_sale: bool


class OrderOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    order_id: str
    customer_id: str
    status: str
    placed_at: date
    delivered_at: date | None
    eligible_return_until: date | None
    total: int
    currency: str
    payment_status: str
    tracking_number: str | None
    items: list[OrderItemOut]


class TicketSummaryOut(BaseModel):
    """One line of the ticket queue (no message body, to keep lists light)."""

    model_config = ConfigDict(from_attributes=True)

    ticket_id: str
    customer_id: str
    order_id: str | None
    channel: str
    subject: str
    status: str
    created_at: datetime


class TicketListOut(BaseModel):
    items: list[TicketSummaryOut]
    total: int  # how many tickets match, ignoring limit/offset
    limit: int
    offset: int


class TicketDetailOut(TicketSummaryOut):
    """A ticket opened up: the customer's message plus customer and order context."""

    body: str
    customer: CustomerOut
    order: OrderOut | None
