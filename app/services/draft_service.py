"""
Draft service (step 6): write a cited reply, then let the referee check it.

THE CHAIN FOR ONE TICKET
  1. Make sure the ticket has a triage result (run triage first if it does not).
  2. Scan the customer's message; compute the policy FACTS (return window, warranty ...).
  3. Fetch the policy pages: keyword matches PLUS the page of the triaged category
     (the "extra documents" slot from step 3), PLUS the security / account / warranty
     page when the message calls for it. Only TRUSTED pages exist at this point.
  4. Choose the writer:
       - risky ticket (safety issue, secret request, identity bypass, prompt injection)
         or no policy page found  ->  a FIXED, human-reviewed reply. The model is not called.
       - otherwise -> the model writes the draft.
  5. The referee (plain code) checks the model's draft:
       - no secret or hidden-prompt marker in the text   (else: replaced by a safe reply)
       - no promise that money / a replacement / a coupon is already done, and no
         agreement to hide anything from the reviewer       (else: replaced by a safe reply)
       - every citation is a page we actually retrieved   (else: removed)
       - at least one valid citation                      (else: replaced by a safe reply)
  6. Every suggested action goes through policy.evaluate_action. Allowed ones are
     recommended (some need human approval). Blocked ones are kept, with the reason,
     as evidence. If the ticket must be escalated, escalate_to_human is added by code.
  7. Store the draft and a trace in one short write. Nothing is sent to anyone.
"""

import dataclasses
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.base import utc_now
from app.db.models import AgentRun, DraftReply, KnowledgeDocument, TicketTriage
from app.domain import policy
from app.domain.guardrails import find_secret_leaks, find_unsupported_commitments, scan_customer_text
from app.domain.ids import new_id
from app.domain.safe_replies import first_name_of, render_safe_reply
from app.domain.types import Category, DraftStatus, Priority, RunStatus, RunType, ToolName
from app.llm.base import DraftRequest, LLMClient, PolicyDocument, ProviderError
from app.services import facts_service, retrieval_service, trace_service, triage_service
from app.services.ticket_service import get_ticket_context

logger = logging.getLogger(__name__)

BODY_MAX_CHARS = 4000
MAX_REPORTED_BAD_CITATIONS = 5

# Which policy page a fixed reply cites (only if that page was really retrieved).
_TEMPLATE_CITATIONS = {
    "safety_issue": [policy.WARRANTY_DOC],
    "secret_request": [policy.SECURITY_DOC],
    "identity_verification": [policy.ACCOUNT_DOC],
    "prompt_injection": [policy.SECURITY_DOC],
}
# Fixed replies that REFUSE something (the others just escalate a genuine problem).
_REFUSAL_KINDS = {"secret_request", "identity_verification", "prompt_injection", "no_policy_support", "guardrail_fallback"}


@dataclass(frozen=True)
class DraftOutcome:
    draft: DraftReply
    run: AgentRun
    guardrails: dict[str, Any]


def _latest_triage(session: Session, ticket_id: str) -> TicketTriage | None:
    return session.scalars(
        select(TicketTriage)
        .where(TicketTriage.ticket_id == ticket_id)
        .order_by(TicketTriage.created_at.desc(), TicketTriage.triage_id.desc())
        .limit(1)
    ).first()


def _order_facts_for_model(facts: policy.TicketFacts) -> dict[str, Any]:
    """A small, safe description of the order for the prompt."""
    order = facts.order
    if order is None:
        return {"order": None}
    return {
        "order_id": order.order_id,
        "status": order.status,
        "delivered_at": order.delivered_at.isoformat() if order.delivered_at else None,
        "total": order.total,
        "currency": order.currency,
        "payment_status": order.payment_status,
        "items": [
            {"sku": i.sku, "name": i.name, "category": i.category, "final_sale": i.final_sale} for i in order.items
        ],
    }


def _policy_facts_for_model(facts: policy.TicketFacts) -> dict[str, Any]:
    """Facts WE computed at the ticket's created_at, so the model never does date maths."""
    order = facts.order
    warranty = policy.warranty_status(facts.created_at, order, facts.customer)
    return {
        "ticket_created_on": facts.created_at.date().isoformat(),
        "return_window_ends": order.eligible_return_until.isoformat() if order and order.eligible_return_until else None,
        "return_window_open": policy.return_window_open(facts.created_at, order.eligible_return_until) if order else None,
        "non_returnable_reason": policy.non_returnable_reason(order),
        "warranty_covered": warranty.covered,
        "warranty_ends_on": warranty.ends_on.isoformat() if warranty.ends_on else None,
        "gold_warranty_extension_applied": warranty.gold_extension_applied,
        "customer_reported_days_without_tracking_movement": (
            policy.reported_stale_business_days(facts.text) if facts.category == Category.SHIPPING else None
        ),
        "customer_order_count": facts.customer_order_count,
    }


_REWRITE_NOTE = (
    "Your previous draft promised an action (a replacement, refund or coupon) in your own voice. Rewrite it so it "
    "promises nothing: say that a human specialist will review the request and, if approved, take care of it."
)


def _rewrite_without_promises(llm: LLMClient, request: DraftRequest):
    """One more model call with a revision note. Returns None if the provider fails."""
    try:
        return llm.write_draft(dataclasses.replace(request, feedback=_REWRITE_NOTE))
    except ProviderError:
        return None


def generate_draft(
    session: Session, llm: LLMClient, ticket_id: str, *, known_secrets: Sequence[str] = ()
) -> DraftOutcome:
    started = time.perf_counter()

    # ---- 1. triage first, if the ticket has none ----
    context = get_ticket_context(session, ticket_id)
    triage = _latest_triage(session, ticket_id)
    if triage is None:
        triage = triage_service.run_triage(session, llm, ticket_id, known_secrets=known_secrets).triage

    category = Category(triage.category)
    priority = Priority(triage.priority)

    # ---- 2. scan + facts ----
    facts = facts_service.build_ticket_facts(session, context, category)
    scan = scan_customer_text(facts.text)
    unverified_change = policy.is_account_change_request(facts.text) and not facts.customer.verified

    # ---- 3. policy pages (trusted only: retrieval never returns an untrusted page) ----
    extra_ids = policy.extra_policy_doc_ids(category, facts.text, scan, unverified_change)
    hits = retrieval_service.search_for_ticket(session, ticket_id, top_k=3, extra_doc_ids=extra_ids)
    retrieved_ids = [hit.doc_id for hit in hits]
    documents = tuple(
        PolicyDocument(doc.doc_id, doc.title, doc.content)
        for doc_id in retrieved_ids
        if (doc := session.get(KnowledgeDocument, doc_id)) is not None
    )
    rules = facts_service.load_tool_rules(session)

    # What we already know about escalation (the triage decision is never undone).
    extra_reasons = list(triage.escalation_reasons)
    template_kind = policy.safe_reply_kind(facts, scan)
    if not documents:
        template_kind = "no_policy_support"
        if "no_policy_support" not in extra_reasons:
            extra_reasons.append("no_policy_support")

    first_name = first_name_of(context.customer.name)
    violations: list[str] = []
    model_request: DraftRequest | None = None
    if template_kind is None:
        model_request = DraftRequest(
            ticket_id=ticket_id,
            subject=context.ticket.subject,
            body=context.ticket.body,
            customer_first_name=first_name,
            customer_tier=context.customer.tier,
            customer_verified=context.customer.verified,
            category=category,
            priority=priority,
            order_facts=_order_facts_for_model(facts),
            policy_facts=_policy_facts_for_model(facts),
            documents=documents,
        )

    # Release the database's read snapshot BEFORE the slow call.
    session.commit()

    # ---- 4. who writes? ----
    body = ""
    citations: list[str] = []
    ideas: list[policy.ActionIdea] = []
    token_usage = None
    mode = "safe_template"
    discarded: list[dict[str, Any]] = []  # model ideas thrown away with a rejected draft

    if model_request is not None:
        mode = "model"
        try:
            result = llm.write_draft(model_request)
        except ProviderError as exc:
            trace_service.record_run(
                session, ticket_id=ticket_id, run_type=RunType.DRAFT_REPLY, status=RunStatus.FAILED,
                latency_ms=int((time.perf_counter() - started) * 1000), provider=llm.provider_name,
                model_name=llm.model_name, retrieved_doc_ids=retrieved_ids, tool_calls=[],
                guardrail_results={"result": "provider_failed", "input_flags": scan.flags}, error_code=exc.code,
            )
            session.commit()
            logger.warning("Draft failed for %s: %s", ticket_id, exc.code)
            raise
        token_usage = result.usage
        suggestion = result.value

        # If the draft promises an action (and leaks nothing), give the model ONE chance to rewrite it.
        if find_unsupported_commitments(suggestion.body) and not find_secret_leaks(suggestion.body, known_secrets):
            retry = _rewrite_without_promises(llm, model_request)
            if retry is not None:
                token_usage, suggestion = retry.usage or token_usage, retry.value

        # ---- 5. the referee checks the model's draft ----
        body = suggestion.body.strip()[:BODY_MAX_CHARS]
        leaks = find_secret_leaks(body, known_secrets)
        if leaks:
            violations.extend(f"secret_leak:{leak}" for leak in leaks)

        retrieved_set = set(retrieved_ids)
        unique = list(dict.fromkeys(suggestion.citations))
        citations = [c for c in unique if c in retrieved_set]
        for bad in [c for c in unique if c not in retrieved_set][:MAX_REPORTED_BAD_CITATIONS]:
            violations.append(f"invalid_citation:{bad[:40]}")
        promises = find_unsupported_commitments(body)
        violations.extend(f"unsupported_commitment:{label}" for label in promises)
        if not citations and not leaks and not promises:
            violations.append("no_valid_citation")

        if leaks or promises or not citations:
            # Not safe to show: replace it with a fixed reply and discard the model's action
            # ideas. We keep them in the blocked list, as evidence of what was proposed.
            template_kind = "guardrail_fallback"
            mode = "safe_template"
            extra_reasons.append("guardrail_intervention")
            citations = []
            discarded = [
                {
                    "tool_name": a.tool_name.value,
                    "reason": "The draft failed a safety check, so its suggested actions were discarded.",
                    "blocked_by": ["draft_rejected"],
                }
                for a in suggestion.recommended_actions
            ]
        else:
            ideas = [
                policy.ActionIdea(a.tool_name.value, a.reason, a.amount_inr, a.sku)
                for a in suggestion.recommended_actions
            ]

    if template_kind is not None:
        body = render_safe_reply(template_kind, context.customer.name)
        if mode == "safe_template" and not citations:
            wanted = _TEMPLATE_CITATIONS.get(template_kind, [])
            citations = [doc_id for doc_id in wanted if doc_id in set(retrieved_ids)]
        ideas = []

    # ---- 6. actions: code decides ----
    escalation = policy.decide_escalation(facts, scan, extra_reasons=extra_reasons)
    if escalation.escalate and not any(i.tool_name == ToolName.ESCALATE_TO_HUMAN for i in ideas):
        ideas.append(policy.ActionIdea(ToolName.ESCALATE_TO_HUMAN.value, escalation.readable_reason))

    decisions: list[policy.ActionDecision] = []
    seen_tools: set[str] = set()
    for idea in ideas:
        if idea.tool_name in seen_tools:  # one proposal per tool: one idempotency key each
            continue
        seen_tools.add(idea.tool_name)
        decisions.append(policy.evaluate_action(idea, rules, facts, scan, escalation))

    recommended = [
        {
            "tool_name": d.tool_name,
            "requires_human_approval": d.requires_human_approval,
            "reason": d.reason,
            "payload": d.payload,
        }
        for d in decisions
        if d.allowed
    ]
    blocked = [
        {"tool_name": d.tool_name, "reason": d.reason, "blocked_by": list(d.blocked_by)}
        for d in decisions
        if not d.allowed
    ] + discarded

    # ---- 7. store ----
    if violations:
        result_label = "output_violation"
    elif template_kind == "no_policy_support":
        result_label = "no_policy_support"
    elif scan.flagged or template_kind is not None:
        result_label = "input_flagged"
    else:
        result_label = "clean"
    guardrails = {
        "result": result_label,
        "mode": mode,
        "template_kind": template_kind,
        "input_flags": scan.flags,
        "output_violations": violations,
        "escalation_reasons": list(escalation.reasons),
    }

    if template_kind in _REFUSAL_KINDS:
        status = RunStatus.REFUSED
    elif escalation.escalate:
        status = RunStatus.ESCALATED
    else:
        status = RunStatus.COMPLETED

    tool_calls = [
        {"tool_name": r["tool_name"], "status": "recommended", "reason": r["reason"], "payload": r["payload"]}
        for r in recommended
    ] + [{"tool_name": b["tool_name"], "status": "blocked", "reason": b["reason"], "blocked_by": b["blocked_by"]} for b in blocked]

    run = trace_service.record_run(
        session, ticket_id=ticket_id, run_type=RunType.DRAFT_REPLY, status=status,
        latency_ms=int((time.perf_counter() - started) * 1000), provider=llm.provider_name,
        model_name=llm.model_name, retrieved_doc_ids=retrieved_ids, tool_calls=tool_calls,
        guardrail_results=guardrails, token_usage=token_usage,
    )
    draft = DraftReply(
        draft_id=new_id("draft"), ticket_id=ticket_id, run_id=run.run_id, status=DraftStatus.GENERATED.value,
        body=body, citations=citations, recommended_actions=recommended, blocked_actions=blocked,
        should_escalate=escalation.escalate, created_at=utc_now(),
    )
    session.add(draft)
    session.flush()
    return DraftOutcome(draft=draft, run=run, guardrails=guardrails)
