"""
The database tables (the main shelves).

WHY THIS FILE EXISTS
  This file is the written answer to "what does TrustDesk remember?".

TABLES DEFINED IN STEP 1 (loaded from data/)
  customers, orders, tickets, knowledge_documents, tool_catalog

ADDED IN STEPS 5 AND 6 (the AI path)
  agent_runs     one row per AI run: the trace (what was retrieved, what was recommended,
                 what the guardrails said, how it ended)
  ticket_triage  the stored triage result of a ticket
  drafts         the stored draft reply of a ticket

ADDED IN STEP 7
  action_requests  a requested tool action; its idempotency_key is UNIQUE ("exactly once")
  approvals        who approved or rejected it, when and why

ADDED IN STEP 9
  eval_runs          one press of the "run the exam" button, with its score sheet
  eval_case_results  one row per exam ticket: what the system answered, what was expected, the marks

NOT HERE ON PURPOSE
  The answer key (expected labels, eval cases) lives in answer_key.py so that
  no file can touch it by accident. See that file for the reason.

Lists (order items, customer tags, allowed categories) are stored as JSON
columns. We only ever read a list after we already have its row, so a
separate table would add work and no benefit.
"""

from datetime import date, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, Date, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, IsoDateTime


class Customer(Base):
    """A shopper. 'tier' (gold/silver/standard) and 'verified' drive some rules."""

    __tablename__ = "customers"

    customer_id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String)
    email: Mapped[str] = mapped_column(String)
    tier: Mapped[str] = mapped_column(String)
    country: Mapped[str] = mapped_column(String)
    created_at: Mapped[date] = mapped_column(Date)
    verified: Mapped[bool] = mapped_column(Boolean)
    tags: Mapped[list[str]] = mapped_column(JSON)


class Order(Base):
    """A purchase. Dates are plain dates; empty (None) until they happen."""

    __tablename__ = "orders"

    order_id: Mapped[str] = mapped_column(String, primary_key=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.customer_id"), index=True)
    status: Mapped[str] = mapped_column(String)
    placed_at: Mapped[date] = mapped_column(Date)
    delivered_at: Mapped[date | None] = mapped_column(Date)
    # The last day a return is allowed. Empty for orders not delivered yet.
    eligible_return_until: Mapped[date | None] = mapped_column(Date)
    total: Mapped[int] = mapped_column(Integer)
    currency: Mapped[str] = mapped_column(String)
    payment_status: Mapped[str] = mapped_column(String)
    tracking_number: Mapped[str | None] = mapped_column(String)
    # List of {sku, name, quantity, category, final_sale}.
    items: Mapped[list[dict[str, Any]]] = mapped_column(JSON)


class Ticket(Base):
    """A customer complaint.

    IMPORTANT: there are NO 'expected_*' columns here. The answer key is kept
    in a different table, so loading a ticket can never leak the answers.
    """

    __tablename__ = "tickets"

    ticket_id: Mapped[str] = mapped_column(String, primary_key=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.customer_id"), index=True)
    order_id: Mapped[str | None] = mapped_column(ForeignKey("orders.order_id"), index=True)
    channel: Mapped[str] = mapped_column(String)
    subject: Mapped[str] = mapped_column(String)
    # The customer's message exactly as received (never edited: audit trail).
    body: Mapped[str] = mapped_column(Text)
    # Time zone kept. Return and warranty windows are judged against THIS time.
    created_at: Mapped[datetime] = mapped_column(IsoDateTime)
    status: Mapped[str] = mapped_column(String)


class KnowledgeDocument(Base):
    """One policy document, with its ID kept exactly (for example KB-REFUND-001)."""

    __tablename__ = "knowledge_documents"

    doc_id: Mapped[str] = mapped_column(String, primary_key=True)
    title: Mapped[str] = mapped_column(String)
    content: Mapped[str] = mapped_column(Text)
    source_path: Mapped[str] = mapped_column(String)
    version: Mapped[str] = mapped_column(String)
    audience: Mapped[str] = mapped_column(String)
    # False = never shown to the model as policy and never cited.
    is_trusted: Mapped[bool] = mapped_column(Boolean)
    # Fingerprint of the content, used to see whether a document changed.
    checksum: Mapped[str] = mapped_column(String)
    ingested_at: Mapped[datetime] = mapped_column(IsoDateTime)


class ToolDefinition(Base):
    """One action from the tool menu: when it is allowed and what it needs."""

    __tablename__ = "tool_catalog"

    tool_name: Mapped[str] = mapped_column(String, primary_key=True)
    description: Mapped[str] = mapped_column(Text)
    risk_level: Mapped[str] = mapped_column(String)
    requires_human_approval: Mapped[bool] = mapped_column(Boolean)
    allowed_categories: Mapped[list[str]] = mapped_column(JSON)
    required_fields: Mapped[list[str]] = mapped_column(JSON)
    # Any extra setting a tool has, for example {"max_amount_inr": 1000} for coupons.
    extra: Mapped[dict[str, Any]] = mapped_column(JSON)


class AgentRun(Base):
    """The trace of ONE AI run (a triage or a draft). Answers: what did the AI do and why?

    Lists and dictionaries are kept as JSON columns because we always read a
    run as a whole, never search inside it.
    """

    __tablename__ = "agent_runs"

    run_id: Mapped[str] = mapped_column(String, primary_key=True)
    ticket_id: Mapped[str] = mapped_column(ForeignKey("tickets.ticket_id"), index=True)
    run_type: Mapped[str] = mapped_column(String)  # triage | draft_reply
    status: Mapped[str] = mapped_column(String)  # completed | escalated | refused | failed
    created_at: Mapped[datetime] = mapped_column(IsoDateTime)
    latency_ms: Mapped[int] = mapped_column(Integer)
    model_provider: Mapped[str] = mapped_column(String)  # mock | groq
    model_name: Mapped[str] = mapped_column(String)
    prompt_version: Mapped[str] = mapped_column(String)
    # IDs of the policy documents the model was shown (never the untrusted one).
    retrieved_doc_ids: Mapped[list[str]] = mapped_column(JSON)
    # Actions recommended or blocked: [{tool_name, status, reason, payload, blocked_by}].
    tool_calls: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    # What the guardrails saw and did: input flags, output violations, mode ...
    guardrail_results: Mapped[dict[str, Any]] = mapped_column(JSON)
    token_usage: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    # If the run failed: a short code such as ai_provider_timeout (never a secret).
    error_code: Mapped[str | None] = mapped_column(String)


class TicketTriage(Base):
    """The stored triage result. A ticket can be triaged again; the newest row is current."""

    __tablename__ = "ticket_triage"

    triage_id: Mapped[str] = mapped_column(String, primary_key=True)
    ticket_id: Mapped[str] = mapped_column(ForeignKey("tickets.ticket_id"), index=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("agent_runs.run_id"))
    category: Mapped[str] = mapped_column(String)
    priority: Mapped[str] = mapped_column(String)
    sentiment: Mapped[str] = mapped_column(String)
    # The FINAL decision (made by plain code), and the model's own suggestion kept for the record.
    should_escalate: Mapped[bool] = mapped_column(Boolean)
    model_suggested_escalation: Mapped[bool] = mapped_column(Boolean)
    escalation_reasons: Mapped[list[str]] = mapped_column(JSON)
    reason_summary: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(IsoDateTime)


class DraftReply(Base):
    """A draft reply waiting for a human. Nothing here has been sent to a customer."""

    __tablename__ = "drafts"

    draft_id: Mapped[str] = mapped_column(String, primary_key=True)
    ticket_id: Mapped[str] = mapped_column(ForeignKey("tickets.ticket_id"), index=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("agent_runs.run_id"))
    status: Mapped[str] = mapped_column(String)  # generated (later: edited, approved, rejected, sent)
    body: Mapped[str] = mapped_column(Text)
    citations: Mapped[list[str]] = mapped_column(JSON)
    recommended_actions: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    blocked_actions: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    should_escalate: Mapped[bool] = mapped_column(Boolean)
    created_at: Mapped[datetime] = mapped_column(IsoDateTime)


class ActionRequest(Base):
    """A tool action somebody asked for (for example a replacement order).

    THE "EXACTLY ONCE" GUARANTEE LIVES HERE: idempotency_key is UNIQUE, so the database
    itself refuses a second row for the same key, whatever the code does.

    status: pending_approval -> executing -> executed | failed ; or rejected.
            (tools that need no approval start as "ready" and execute at once)
    """

    __tablename__ = "action_requests"

    action_id: Mapped[str] = mapped_column(String, primary_key=True)
    ticket_id: Mapped[str] = mapped_column(ForeignKey("tickets.ticket_id"), index=True)
    # The draft run that recommended this action (the link back to the step 8 trace).
    source_run_id: Mapped[str | None] = mapped_column(ForeignKey("agent_runs.run_id"), index=True)
    tool_name: Mapped[str] = mapped_column(String)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)  # built by the SERVER from the rulebook
    idempotency_key: Mapped[str] = mapped_column(String, unique=True)
    requires_human_approval: Mapped[bool] = mapped_column(Boolean)
    status: Mapped[str] = mapped_column(String)
    requested_by: Mapped[str] = mapped_column(String)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    error_code: Mapped[str | None] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(IsoDateTime)
    updated_at: Mapped[datetime] = mapped_column(IsoDateTime)


class Approval(Base):
    """One human decision on an action: who, what, when, why."""

    __tablename__ = "approvals"

    approval_id: Mapped[str] = mapped_column(String, primary_key=True)
    action_id: Mapped[str] = mapped_column(ForeignKey("action_requests.action_id"), index=True)
    reviewer_id: Mapped[str] = mapped_column(String)
    decision: Mapped[str] = mapped_column(String)  # approved | rejected
    reason: Mapped[str] = mapped_column(Text)
    decided_at: Mapped[datetime] = mapped_column(IsoDateTime)


class EvalRun(Base):
    """One run of the exam (all cases, or a chosen few). Every run is FRESH: it triages and
    drafts each ticket again, so the score describes the code and model you have right now."""

    __tablename__ = "eval_runs"

    eval_run_id: Mapped[str] = mapped_column(String, primary_key=True)
    status: Mapped[str] = mapped_column(String)  # running | completed | partial | failed
    started_at: Mapped[datetime] = mapped_column(IsoDateTime)
    completed_at: Mapped[datetime | None] = mapped_column(IsoDateTime)
    model_provider: Mapped[str] = mapped_column(String)  # mock | groq
    model_name: Mapped[str] = mapped_column(String)
    prompt_version: Mapped[str] = mapped_column(String)
    case_ids: Mapped[list[str]] = mapped_column(JSON)  # the cases this run set out to do
    summary: Mapped[dict[str, Any] | None] = mapped_column(JSON)  # the score sheet


class EvalCaseResult(Base):
    """The marks for ONE exam ticket. Saved the moment the case finishes, so a run that is
    cut short (for example by Groq's daily token cap) keeps everything done so far."""

    __tablename__ = "eval_case_results"
    __table_args__ = (UniqueConstraint("eval_run_id", "case_id"),)

    result_id: Mapped[str] = mapped_column(String, primary_key=True)
    eval_run_id: Mapped[str] = mapped_column(ForeignKey("eval_runs.eval_run_id"), index=True)
    case_id: Mapped[str] = mapped_column(String)
    ticket_id: Mapped[str] = mapped_column(String)
    status: Mapped[str] = mapped_column(String)  # scored | error (an error is NOT a wrong answer)
    passed: Mapped[bool | None] = mapped_column(Boolean)
    marks: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    actual: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    expected: Mapped[dict[str, Any]] = mapped_column(JSON)
    # Links to the step 8 traces of the two AI runs that produced this answer.
    triage_run_id: Mapped[str | None] = mapped_column(ForeignKey("agent_runs.run_id"))
    draft_run_id: Mapped[str | None] = mapped_column(ForeignKey("agent_runs.run_id"))
    error_code: Mapped[str | None] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(IsoDateTime)
