"""
Action service (step 7): request, approve, reject and execute a tool action.

THE LIFE OF AN ACTION
  request  -> the server RE-CHECKS the rulebook (never trusts the client's payload), builds
              the real payload, and stores it. Needs approval? -> "pending_approval".
              No approval needed (escalate_to_human)? -> executes straight away.
  approve  -> a human (reviewer_id) approves; the action executes ONCE.
  reject   -> a human rejects it with a reason; it never executes.

THREE GUARDS THAT MAKE "EXACTLY ONCE" TRUE
  1. UNIQUE idempotency_key in the database: a retry of the same request finds the old row
     instead of creating a new one (and two racing inserts: the database refuses the second).
  2. COMPARE-AND-SET on approve: "UPDATE ... SET status='executing' WHERE status='pending_approval'".
     Only the caller whose update changed a row may run the executor. Everyone else
     (double click, retry, parallel request) gets the stored result back.
  3. The executor is only reachable through that one winning call.

ONLY TWO TOOLS EXECUTE (an honest, deliberate limit; the brief asks for one):
  create_replacement_order (needs human approval) and escalate_to_human (no approval).
  Executors are SIMULATED: they record a result, they do not call a real order system.
  Any other catalog tool answers 501 "not implemented". We never fake a success.
"""

import hashlib
import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.base import utc_now
from app.db.models import ActionRequest, AgentRun, Approval, TicketTriage
from app.domain import policy
from app.domain.errors import (
    ActionNotImplementedError,
    GuardrailBlockedError,
    InvalidInputError,
    InvalidStateError,
    NotFoundError,
)
from app.domain.guardrails import scan_customer_text
from app.domain.ids import new_id
from app.domain.types import Category
from app.services import facts_service
from app.services.ticket_service import get_ticket_context

logger = logging.getLogger(__name__)

_KEY_PATTERN = re.compile(r"^[A-Za-z0-9._:\-]{8,120}$")
# Payload fields the client may NOT contradict (the server's own values are the truth).
_FIXED_FIELDS = ("order_id", "sku", "customer_id", "tracking_number", "ticket_id")


class ToolExecutionError(Exception):
    """An executor could not finish. The action is marked failed (never retried silently)."""


Executor = Callable[[ActionRequest], dict[str, Any]]


def _stable_id(prefix: str, key: str) -> str:
    """Same key, same ID: even a repeated execution could never create a different record."""
    return f"{prefix}_{hashlib.sha256(key.encode()).hexdigest()[:10]}"


def _execute_replacement(action: ActionRequest) -> dict[str, Any]:
    # SIMULATED: a real system would call the order service here.
    payload = action.payload
    return {
        "replacement_order_id": _stable_id("rep", action.idempotency_key),
        "order_id": payload["order_id"],
        "sku": payload["sku"],
        "note": "Simulated: no real order system is connected.",
    }


def _execute_escalation(action: ActionRequest) -> dict[str, Any]:
    payload = action.payload
    return {
        "escalation_id": _stable_id("esc", action.idempotency_key),
        "ticket_id": payload["ticket_id"],
        "queue": payload["queue"],
        "note": "Simulated: no real queueing system is connected.",
    }


EXECUTORS: dict[str, Executor] = {
    "create_replacement_order": _execute_replacement,
    "escalate_to_human": _execute_escalation,
}


@dataclass(frozen=True)
class ActionResult:
    action: ActionRequest
    replayed: bool  # True when this call only returned something that already existed


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def get_action(session: Session, action_id: str) -> ActionRequest:
    action = session.get(ActionRequest, action_id)
    if action is None:
        raise NotFoundError(f"Action '{action_id}' was not found.")
    return action


def approvals_for(session: Session, action_id: str) -> list[Approval]:
    return list(session.scalars(
        select(Approval).where(Approval.action_id == action_id).order_by(Approval.decided_at, Approval.approval_id)))


def list_actions(session: Session, ticket_id: str) -> list[ActionRequest]:
    return list(session.scalars(
        select(ActionRequest).where(ActionRequest.ticket_id == ticket_id).order_by(ActionRequest.created_at,
                                                                                    ActionRequest.action_id)))


def actions_for_run(session: Session, run_id: str) -> list[ActionRequest]:
    """The actions that came out of one draft run (the step 7 <-> step 8 link)."""
    return list(session.scalars(
        select(ActionRequest).where(ActionRequest.source_run_id == run_id).order_by(ActionRequest.created_at,
                                                                                     ActionRequest.action_id)))


# --------------------------------------------------------------------------
# Executing (only ever called by a caller that WON the compare-and-set)
# --------------------------------------------------------------------------
def _claim(session: Session, action_id: str, expected_status: str) -> bool:
    """Compare-and-set: move expected_status -> executing. True only for the single winner."""
    outcome = session.execute(
        update(ActionRequest)
        .where(ActionRequest.action_id == action_id, ActionRequest.status == expected_status)
        .values(status="executing", updated_at=utc_now())
        .execution_options(synchronize_session=False)
    )
    return outcome.rowcount == 1


def _run_executor(session: Session, action: ActionRequest, executors: Mapping[str, Executor]) -> None:
    session.refresh(action)  # the update above bypassed the object: reload it
    try:
        action.result = executors[action.tool_name](action)
        action.status = "executed"
    except ToolExecutionError as exc:
        action.result = {"error": str(exc)[:300]}
        action.status = "failed"
        action.error_code = "tool_execution_failed"
        logger.warning("Action %s failed: %s", action.action_id, action.error_code)
    action.updated_at = utc_now()
    session.flush()


# --------------------------------------------------------------------------
# Request
# --------------------------------------------------------------------------
def request_action(
    session: Session,
    *,
    ticket_id: str,
    tool_name: str,
    payload: Mapping[str, Any],
    requested_by: str,
    run_id: str | None = None,
    executors: Mapping[str, Executor] | None = None,
) -> ActionResult:
    executors = EXECUTORS if executors is None else executors
    context = get_ticket_context(session, ticket_id)  # 404 if the ticket does not exist

    rules = facts_service.load_tool_rules(session)
    if tool_name not in rules:
        raise InvalidInputError("Unknown tool.", [{"field": "tool_name", "message": f"'{tool_name}' is not in the tool catalog."}])
    if tool_name not in executors:
        raise ActionNotImplementedError(f"'{tool_name}' is in the catalog but is not implemented in this build.")

    # The idempotency key: the client's (if it sent one) or the server's default.
    key = payload.get("idempotency_key") or policy.idempotency_key(ticket_id, tool_name)
    if not isinstance(key, str) or not _KEY_PATTERN.match(key):
        raise InvalidInputError("Bad idempotency key.", [{"field": "payload.idempotency_key",
                                "message": "Use 8 to 120 letters, digits or . _ : -"}])

    # A retry? Return what already exists (and never look at policy again: the first answer stands).
    existing = session.scalars(select(ActionRequest).where(ActionRequest.idempotency_key == key)).first()
    if existing is not None:
        return _replay_or_conflict(existing, ticket_id, tool_name)

    if run_id is not None:
        run = session.get(AgentRun, run_id)
        if run is None or run.ticket_id != ticket_id or run.run_type != "draft_reply":
            raise InvalidInputError("Bad run_id.", [{"field": "run_id",
                                    "message": "run_id must be a draft run of this same ticket."}])

    triage = session.scalars(select(TicketTriage).where(TicketTriage.ticket_id == ticket_id)
                             .order_by(TicketTriage.created_at.desc(), TicketTriage.triage_id.desc()).limit(1)).first()
    if triage is None:
        raise InvalidInputError("Triage first.", [{"field": "ticket_id",
                                "message": "Run triage (and the draft) for this ticket before requesting an action."}])

    # ---- the rulebook decides, exactly as it did when the draft recommended the action ----
    facts = facts_service.build_ticket_facts(session, context, Category(triage.category))
    scan = scan_customer_text(facts.text)
    escalation = policy.decide_escalation(facts, scan, extra_reasons=list(triage.escalation_reasons))
    idea = policy.ActionIdea(
        tool_name=tool_name,
        reason=str(payload.get("reason") or ""),
        amount_inr=payload.get("amount") if isinstance(payload.get("amount"), int) else None,
        sku=payload.get("sku") if isinstance(payload.get("sku"), str) else None,
    )
    decision = policy.evaluate_action(idea, rules, facts, scan, escalation)
    if not decision.allowed:
        raise GuardrailBlockedError(decision.reason, [{"blocked_by": list(decision.blocked_by), "tool_name": tool_name}])

    # The client may not contradict the server's own facts (for example ask for someone else's order).
    mismatches = [name for name in _FIXED_FIELDS if name in payload and name in decision.payload
                  and payload[name] != decision.payload[name]]
    if mismatches:
        raise InvalidInputError("Payload does not match the ticket.", [
            {"field": f"payload.{name}", "message": "Does not match this ticket's own data."} for name in mismatches])

    now = utc_now()
    action = ActionRequest(
        action_id=new_id("act"), ticket_id=ticket_id, source_run_id=run_id, tool_name=tool_name,
        payload={**decision.payload, "idempotency_key": key}, idempotency_key=key,
        requires_human_approval=decision.requires_human_approval,
        status="pending_approval" if decision.requires_human_approval else "ready",
        requested_by=requested_by, result=None, error_code=None, created_at=now, updated_at=now,
    )
    try:
        with session.begin_nested():  # a savepoint: a refused insert must not spoil the whole request
            session.add(action)
            session.flush()
    except IntegrityError:
        # Another request inserted the same key a moment ago. The database refused ours: use theirs.
        session.expunge(action)
        existing = session.scalars(select(ActionRequest).where(ActionRequest.idempotency_key == key)).one()
        return _replay_or_conflict(existing, ticket_id, tool_name)

    if not action.requires_human_approval:  # harmless tools run at once, through the same guarded door
        if _claim(session, action.action_id, "ready"):
            _run_executor(session, action, executors)
    return ActionResult(action, replayed=False)


def _replay_or_conflict(existing: ActionRequest, ticket_id: str, tool_name: str) -> ActionResult:
    if existing.ticket_id != ticket_id or existing.tool_name != tool_name:
        raise InvalidStateError("This idempotency key was already used for a different action.")
    return ActionResult(existing, replayed=True)


# --------------------------------------------------------------------------
# Approve / reject
# --------------------------------------------------------------------------
def approve_action(
    session: Session, action_id: str, *, reviewer_id: str, reason: str = "",
    executors: Mapping[str, Executor] | None = None,
) -> ActionResult:
    executors = EXECUTORS if executors is None else executors
    # The compare-and-set is the FIRST thing we do: only one caller can win it.
    if _claim(session, action_id, "pending_approval"):
        action = get_action(session, action_id)
        session.add(Approval(approval_id=new_id("apr"), action_id=action_id, reviewer_id=reviewer_id,
                             decision="approved", reason=reason, decided_at=utc_now()))
        _run_executor(session, action, executors)
        return ActionResult(action, replayed=False)

    # We did not win. Find out why, and answer from what is stored.
    action = get_action(session, action_id)
    session.refresh(action)
    if action.status in ("executed", "failed"):
        return ActionResult(action, replayed=True)  # somebody already did it: same answer, no second run
    if action.status == "rejected":
        raise InvalidStateError("This action was rejected and cannot be approved.")
    raise InvalidStateError(f"This action is '{action.status}' and cannot be approved right now.")


def reject_action(session: Session, action_id: str, *, reviewer_id: str, reason: str) -> ActionResult:
    rejected = session.execute(
        update(ActionRequest)
        .where(ActionRequest.action_id == action_id, ActionRequest.status == "pending_approval")
        .values(status="rejected", updated_at=utc_now())
        .execution_options(synchronize_session=False)
    ).rowcount == 1
    action = get_action(session, action_id)
    session.refresh(action)
    if rejected:
        session.add(Approval(approval_id=new_id("apr"), action_id=action_id, reviewer_id=reviewer_id,
                             decision="rejected", reason=reason, decided_at=utc_now()))
        session.flush()
        return ActionResult(action, replayed=False)
    if action.status == "rejected":
        return ActionResult(action, replayed=True)
    raise InvalidStateError(f"This action is '{action.status}' and can no longer be rejected.")
