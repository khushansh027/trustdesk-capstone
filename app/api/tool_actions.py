"""
Action routes: request, approve, reject, read.

WHY THIS FILE EXISTS
  Must Have: ONE sensitive action behind a human approval, executed exactly once
  (docs/API_CONTRACT.md flows 8 and 9). The routes are thin; services/action_service.py
  holds the rules. Every route needs the demo token.

  reviewer_id is a plain field: there are no roles or logins in this build (Good To Have).
"""

from fastapi import APIRouter, Depends, Path, Query, Response
from sqlalchemy.orm import Session

from app.api.deps import get_db, require_demo_token
from app.db.models import ActionRequest
from app.schemas.common import ErrorResponse
from app.schemas.tool_action import ActionOut, ActionRequestIn, ApprovalOut, RejectIn, ReviewIn
from app.services import action_service

router = APIRouter(
    prefix="/actions",
    tags=["actions"],
    dependencies=[Depends(require_demo_token)],
    responses={401: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
_ERRORS = {404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}, 422: {"model": ErrorResponse}}


def _out(session: Session, action: ActionRequest, replayed: bool = False) -> ActionOut:
    return ActionOut(
        action_id=action.action_id, ticket_id=action.ticket_id, tool_name=action.tool_name, status=action.status,
        requires_human_approval=action.requires_human_approval, payload=action.payload,
        idempotency_key=action.idempotency_key, run_id=action.source_run_id, requested_by=action.requested_by,
        result=action.result, error_code=action.error_code, created_at=action.created_at,
        updated_at=action.updated_at,
        approvals=[ApprovalOut.model_validate(a) for a in action_service.approvals_for(session, action.action_id)],
        replayed=replayed,
    )


@router.post("", response_model=ActionOut, status_code=201, summary="Request a tool action",
             responses={**_ERRORS, 501: {"model": ErrorResponse}})
def request_action(body: ActionRequestIn, response: Response, session: Session = Depends(get_db)) -> ActionOut:
    result = action_service.request_action(
        session, ticket_id=body.ticket_id, tool_name=body.tool_name, payload=body.payload,
        requested_by=body.requested_by, run_id=body.run_id)
    if result.replayed:
        response.status_code = 200  # a retry: nothing new was created
    return _out(session, result.action, result.replayed)


@router.get("", response_model=list[ActionOut], summary="List the actions of a ticket")
def list_actions(ticket_id: str = Query(min_length=1, max_length=64), session: Session = Depends(get_db)):
    return [_out(session, a) for a in action_service.list_actions(session, ticket_id)]


@router.get("/{action_id}", response_model=ActionOut, summary="Read one action", responses=_ERRORS)
def read_action(action_id: str = Path(min_length=1, max_length=64), session: Session = Depends(get_db)) -> ActionOut:
    return _out(session, action_service.get_action(session, action_id))


@router.post("/{action_id}/approve", response_model=ActionOut,
             summary="Approve an action: it executes once", responses=_ERRORS)
def approve(body: ReviewIn, action_id: str = Path(min_length=1, max_length=64),
            session: Session = Depends(get_db)) -> ActionOut:
    result = action_service.approve_action(session, action_id, reviewer_id=body.reviewer_id, reason=body.reason)
    return _out(session, result.action, result.replayed)


@router.post("/{action_id}/reject", response_model=ActionOut, summary="Reject an action", responses=_ERRORS)
def reject(body: RejectIn, action_id: str = Path(min_length=1, max_length=64),
           session: Session = Depends(get_db)) -> ActionOut:
    result = action_service.reject_action(session, action_id, reviewer_id=body.reviewer_id, reason=body.reason)
    return _out(session, result.action, result.replayed)
