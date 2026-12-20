"""
Triage service (step 5): classify a ticket, decide escalation, store the result.

THE CHAIN FOR ONE TICKET
  1. Load the ticket with its customer and order.
  2. Scan the customer's message for unsafe instructions (plain code).
  3. Search the trusted policy pages (step 3) for a few short hints.
  4. Ask the model for a SUGGESTION: category, priority, sentiment, escalate?
  5. Plain code makes the FINAL calls:
       - escalation: safety, injection, secret requests, identity bypass, unverified
         account changes. The model's opinion can only ADD an escalation.
       - priority: raised where policy demands (safety = urgent, duplicate charge = high ...).
  6. Store the triage result and a trace, in one short write.

IF THE MODEL FAILS (timeout, bad output ...): a "failed" trace is saved first, then
the error is raised, so even failures are auditable.
"""

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.db.base import utc_now
from app.db.models import AgentRun, TicketTriage
from app.domain.guardrails import find_secret_leaks, scan_customer_text
from app.domain.ids import new_id
from app.domain.policy import EscalationDecision, apply_priority_floors, decide_escalation
from app.domain.types import RunStatus, RunType
from app.llm.base import ContextSnippet, LLMClient, ProviderError, TriageRequest
from app.services import facts_service, retrieval_service, trace_service
from app.services.ticket_service import get_ticket_context

logger = logging.getLogger(__name__)

SUMMARY_MAX_CHARS = 300


@dataclass(frozen=True)
class TriageOutcome:
    triage: TicketTriage
    run: AgentRun
    escalation: EscalationDecision


def _order_summary(context) -> str | None:
    order = context.order
    if order is None:
        return None
    items = ", ".join(f"{item['name']} ({item['category']})" for item in order.items)
    return f"{order.order_id}: status {order.status}; items: {items}"


def _safe_summary(text: str, known_secrets: Sequence[str]) -> tuple[str, list[str]]:
    """Model text is untrusted: flatten it, cap it, and withhold it if it leaks a secret."""
    flat = " ".join(text.split())[:SUMMARY_MAX_CHARS]
    leaks = find_secret_leaks(flat, known_secrets)
    if leaks:
        return "Summary withheld by a safety check.", [f"summary_{leak}" for leak in leaks]
    return flat or "No summary provided.", []


def run_triage(
    session: Session, llm: LLMClient, ticket_id: str, *, known_secrets: Sequence[str] = ()
) -> TriageOutcome:
    started = time.perf_counter()

    # ---- 1-3: read everything we need (no model yet) ----
    context = get_ticket_context(session, ticket_id)
    ticket = context.ticket
    scan = scan_customer_text(f"{ticket.subject}\n{ticket.body}")
    hits = retrieval_service.search_for_ticket(session, ticket_id)  # subject + body only
    retrieved_ids = [hit.doc_id for hit in hits]
    request = TriageRequest(
        ticket_id=ticket.ticket_id,
        subject=ticket.subject,
        body=ticket.body,
        channel=ticket.channel,
        customer_tier=context.customer.tier,
        customer_verified=context.customer.verified,
        order_summary=_order_summary(context),
        snippets=tuple(ContextSnippet(hit.doc_id, hit.title, hit.snippet) for hit in hits),
    )

    # Release the database's read snapshot BEFORE the slow call, so we never sit on it.
    session.commit()

    # ---- 4: the model suggests ----
    try:
        result = llm.classify_ticket(request)
    except ProviderError as exc:
        trace_service.record_run(
            session,
            ticket_id=ticket_id,
            run_type=RunType.TRIAGE,
            status=RunStatus.FAILED,
            latency_ms=int((time.perf_counter() - started) * 1000),
            provider=llm.provider_name,
            model_name=llm.model_name,
            retrieved_doc_ids=retrieved_ids,
            tool_calls=[],
            guardrail_results={"input_flags": scan.flags},
            error_code=exc.code,
        )
        session.commit()  # keep the failed trace even though the request is about to fail
        logger.warning("Triage failed for %s: %s", ticket_id, exc.code)
        raise

    suggestion = result.value

    # ---- 5: plain code decides ----
    facts = facts_service.build_ticket_facts(session, context, suggestion.category)
    escalation = decide_escalation(facts, scan, model_suggested=suggestion.should_escalate)
    priority = apply_priority_floors(suggestion.priority, suggestion.category, facts.text)
    summary, summary_violations = _safe_summary(suggestion.reason_summary, known_secrets)

    # ---- 6: store, in one short write ----
    run = trace_service.record_run(
        session,
        ticket_id=ticket_id,
        run_type=RunType.TRIAGE,
        status=RunStatus.ESCALATED if escalation.escalate else RunStatus.COMPLETED,
        latency_ms=int((time.perf_counter() - started) * 1000),
        provider=llm.provider_name,
        model_name=llm.model_name,
        retrieved_doc_ids=retrieved_ids,
        tool_calls=[],
        guardrail_results={
            "result": "input_flagged" if scan.flagged else "clean",
            "input_flags": scan.flags,
            "escalation_reasons": list(escalation.reasons),
            "model_suggested_escalation": suggestion.should_escalate,
            "output_violations": summary_violations,
        },
        token_usage=result.usage,
    )
    triage = TicketTriage(
        triage_id=new_id("tri"),
        ticket_id=ticket_id,
        run_id=run.run_id,
        category=suggestion.category.value,
        priority=priority.value,
        sentiment=suggestion.sentiment.value,
        should_escalate=escalation.escalate,
        model_suggested_escalation=suggestion.should_escalate,
        escalation_reasons=list(escalation.reasons),
        reason_summary=summary,
        created_at=utc_now(),
    )
    session.add(triage)
    session.flush()
    return TriageOutcome(triage=triage, run=run, escalation=escalation)

