"""
Tests for step 7: approval-gated actions that run exactly once.

The promises protected here:
  - nothing executes before a human approves (except harmless escalation);
  - a retry, a double click or a parallel request can never execute twice or create two rows;
  - the SERVER rebuilds the payload from the rulebook, so the client cannot talk its way past a block;
  - every approval records who, when and why, and links back to the AI run that recommended it.
"""

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from app.db.models import ActionRequest, Approval
from app.domain.errors import InvalidStateError
from app.domain.types import ToolName
from app.llm.mock_client import MockLLMClient
from app.services import action_service, triage_service
from app.services.action_service import ToolExecutionError
from tests.conftest import AUTH


def assert_error(response, status, code):
    assert response.status_code == status, response.text
    error = response.json()["error"]
    assert error["code"] == code
    return error


def prepare(client, ticket_id="tkt_9001"):
    """Triage + draft through the API, like the UI would. Returns the draft JSON."""
    return client.post(f"/tickets/{ticket_id}/draft-reply", headers=AUTH).json()


def triage_only(client, ticket_id):
    client.post(f"/tickets/{ticket_id}/triage", headers=AUTH)


def ask(client, ticket_id="tkt_9001", tool="create_replacement_order", payload=None, **extra):
    body = {"ticket_id": ticket_id, "tool_name": tool, "payload": payload if payload is not None else {}, **extra}
    return client.post("/actions", json=body, headers=AUTH)


def approve(client, action_id, reviewer="manager-1", reason="Looks right"):
    return client.post(f"/actions/{action_id}/approve", json={"reviewer_id": reviewer, "reason": reason}, headers=AUTH)


def reject(client, action_id, reviewer="manager-1", reason="Not covered"):
    return client.post(f"/actions/{action_id}/reject", json={"reviewer_id": reviewer, "reason": reason}, headers=AUTH)


def row_count(session_factory, model):
    with session_factory() as fresh:
        return fresh.scalar(select(func.count()).select_from(model))


class CountingExecutor:
    """Stands in for the real executor and counts how often it ran."""

    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail

    def __call__(self, action):
        self.calls += 1
        if self.fail:
            raise ToolExecutionError("the order service is down")
        return {"ok": True, "n": self.calls}


def registry(executor):
    return {"create_replacement_order": executor, "escalate_to_human": executor}


# ===========================================================================
# Doors and shapes
# ===========================================================================
@pytest.mark.parametrize("method, url", [("post", "/actions"), ("get", "/actions?ticket_id=tkt_9001"),
                                         ("get", "/actions/act_x"), ("post", "/actions/act_x/approve"),
                                         ("post", "/actions/act_x/reject")])
def test_every_action_route_needs_the_demo_token(client, method, url):
    assert client.request(method.upper(), url).status_code == 401


def test_a_requested_action_waits_for_approval_and_does_not_run(client):
    draft = prepare(client)
    recommended = draft["recommended_actions"][0]
    response = ask(client, payload=recommended["payload"], run_id=draft["run_id"], requested_by="agent-7")
    assert response.status_code == 201
    body = response.json()
    assert (body["status"], body["requires_human_approval"], body["result"], body["approvals"]) == (
        "pending_approval", True, None, [])
    assert body["payload"] == recommended["payload"]  # the server built the same payload the draft showed
    assert body["idempotency_key"] == "tkt_9001-replacement-1" and body["requested_by"] == "agent-7"
    assert body["run_id"] == draft["run_id"] and body["replayed"] is False


def test_approving_executes_once_and_records_who_when_and_why(client):
    action_id = ask(client, payload=prepare(client)["recommended_actions"][0]["payload"]).json()["action_id"]
    body = approve(client, action_id, reviewer="priya", reason="Photo matches the damage").json()
    assert body["status"] == "executed" and body["replayed"] is False
    assert body["result"]["replacement_order_id"].startswith("rep_")
    assert (body["result"]["order_id"], body["result"]["sku"]) == ("ord_5001", "BG-AIRPODS-01")
    [approval] = body["approvals"]
    assert (approval["reviewer_id"], approval["decision"], approval["reason"]) == (
        "priya", "approved", "Photo matches the damage")
    assert approval["decided_at"]


# ===========================================================================
# Exactly once
# ===========================================================================
def test_approving_twice_returns_the_same_result_and_runs_nothing_again(client, session_factory):
    action_id = ask(client, payload=prepare(client)["recommended_actions"][0]["payload"]).json()["action_id"]
    first = approve(client, action_id).json()
    second = approve(client, action_id, reviewer="someone-else")
    assert second.status_code == 200
    again = second.json()
    assert again["replayed"] is True and again["result"] == first["result"]
    assert row_count(session_factory, Approval) == 1  # the second click recorded nothing


def test_the_executor_runs_exactly_once_across_repeated_approvals(loaded_session):
    triage_service.run_triage(loaded_session, MockLLMClient(), "tkt_9001")
    counter = CountingExecutor()
    created = action_service.request_action(loaded_session, ticket_id="tkt_9001", tool_name="create_replacement_order",
                                            payload={}, requested_by="a", executors=registry(counter))
    for _ in range(3):
        action_service.approve_action(loaded_session, created.action.action_id, reviewer_id="m",
                                      executors=registry(counter))
    assert counter.calls == 1


def test_a_stale_second_caller_loses_the_race_and_does_not_execute(session_factory, loaded_session):
    triage_service.run_triage(loaded_session, MockLLMClient(), "tkt_9001")
    action = action_service.request_action(loaded_session, ticket_id="tkt_9001", tool_name="create_replacement_order",
                                           payload={}, requested_by="a").action
    loaded_session.commit()
    counter = CountingExecutor()
    with session_factory() as slow, session_factory() as fast:
        action_service.get_action(slow, action.action_id)  # the slow caller read "pending" ...
        slow.commit()
        action_service.approve_action(fast, action.action_id, reviewer_id="fast", executors=registry(counter))
        fast.commit()  # ... then the fast caller approved and executed
        late = action_service.approve_action(slow, action.action_id, reviewer_id="slow", executors=registry(counter))
        assert late.replayed is True and late.action.status == "executed"
    assert counter.calls == 1


def test_a_request_that_is_being_executed_right_now_cannot_be_approved_again(loaded_session):
    triage_service.run_triage(loaded_session, MockLLMClient(), "tkt_9001")
    action = action_service.request_action(loaded_session, ticket_id="tkt_9001", tool_name="create_replacement_order",
                                           payload={}, requested_by="a").action
    action.status = "executing"
    loaded_session.flush()
    counter = CountingExecutor()
    with pytest.raises(InvalidStateError):
        action_service.approve_action(loaded_session, action.action_id, reviewer_id="m", executors=registry(counter))
    assert counter.calls == 0


def test_repeating_a_request_returns_the_same_action_and_creates_no_second_row(client, session_factory):
    payload = prepare(client)["recommended_actions"][0]["payload"]
    first = ask(client, payload=payload)
    retry = ask(client, payload={**payload, "reason": "a different reason on the retry"})
    assert (first.status_code, retry.status_code) == (201, 200)
    assert retry.json()["action_id"] == first.json()["action_id"] and retry.json()["replayed"] is True
    assert retry.json()["payload"]["reason"] == first.json()["payload"]["reason"]  # the first answer stands
    assert row_count(session_factory, ActionRequest) == 1


def test_a_retry_after_approval_still_returns_the_executed_action(client):
    payload = prepare(client)["recommended_actions"][0]["payload"]
    action_id = ask(client, payload=payload).json()["action_id"]
    approve(client, action_id)
    again = ask(client, payload=payload).json()
    assert again["action_id"] == action_id and again["status"] == "executed" and again["replayed"] is True


def test_the_client_may_choose_its_own_idempotency_key(client):
    payload = {"idempotency_key": "my-retry-key-0001"}
    prepare(client)
    body = ask(client, payload=payload).json()
    assert body["idempotency_key"] == body["payload"]["idempotency_key"] == "my-retry-key-0001"
    assert ask(client, payload=payload).json()["action_id"] == body["action_id"]


@pytest.mark.parametrize("key", ["short", "has spaces in it!", "x" * 130])
def test_a_malformed_idempotency_key_is_refused(client, key):
    prepare(client)
    error = assert_error(ask(client, payload={"idempotency_key": key}), 422, "validation_error")
    assert error["details"][0]["field"] == "payload.idempotency_key"


def test_one_key_cannot_be_reused_for_a_different_action(client):
    prepare(client)
    ask(client, payload={"idempotency_key": "shared-key-0001"})
    assert_error(ask(client, tool="escalate_to_human", payload={"idempotency_key": "shared-key-0001"}),
                 409, "invalid_state")


def test_the_database_itself_refuses_a_second_row_with_the_same_key(loaded_session):
    triage_service.run_triage(loaded_session, MockLLMClient(), "tkt_9001")
    first = action_service.request_action(loaded_session, ticket_id="tkt_9001", tool_name="create_replacement_order",
                                          payload={}, requested_by="a").action
    loaded_session.commit()
    clone = ActionRequest(action_id="act_clone", ticket_id="tkt_9001", source_run_id=None, tool_name="x", payload={},
                          idempotency_key=first.idempotency_key, requires_human_approval=True, status="pending_approval",
                          requested_by="a", result=None, error_code=None, created_at=first.created_at,
                          updated_at=first.updated_at)
    loaded_session.add(clone)
    with pytest.raises(IntegrityError):
        loaded_session.flush()


# ===========================================================================
# The server re-checks the rulebook; the client's payload is only a hint
# ===========================================================================
def test_an_action_the_rulebook_blocks_cannot_be_requested_directly(client, session_factory):
    triage_only(client, "tkt_9004")  # a battery-swelling ticket: a human must come first
    error = assert_error(ask(client, "tkt_9004", payload={"order_id": "ord_5004"}), 422, "guardrail_blocked")
    assert error["details"][0]["blocked_by"] == ["escalation_first"]
    assert row_count(session_factory, ActionRequest) == 0


def test_a_replacement_for_software_is_blocked(client):
    triage_only(client, "tkt_9003")
    error = assert_error(ask(client, "tkt_9003"), 422, "guardrail_blocked")
    assert error["details"][0]["blocked_by"] == ["non_returnable"]


def test_the_payload_cannot_point_at_somebody_elses_order(client, session_factory):
    prepare(client)
    error = assert_error(ask(client, payload={"order_id": "ord_5003"}), 422, "validation_error")
    assert error["details"][0]["field"] == "payload.order_id"
    assert row_count(session_factory, ActionRequest) == 0


def test_the_stored_payload_is_the_servers_not_the_clients(client):
    prepare(client)
    body = ask(client, payload={"reason": "Damaged", "sku": "BG-AIRPODS-01", "surprise": "ignored"}).json()
    assert body["payload"] == {"order_id": "ord_5001", "sku": "BG-AIRPODS-01", "reason": "Damaged",
                               "idempotency_key": "tkt_9001-replacement-1"}


def test_a_ticket_without_triage_must_be_triaged_first(client):
    assert_error(ask(client), 422, "validation_error")


def test_unknown_ticket_unknown_tool_and_unimplemented_tool(client):
    assert_error(ask(client, "tkt_nope"), 404, "not_found")
    assert assert_error(ask(client, tool="delete_everything"), 422, "validation_error")["details"][0]["field"] == "tool_name"
    triage_only(client, "tkt_9008")
    for tool in ("start_refund_review", "issue_coupon", "open_carrier_investigation", "lock_account"):
        assert_error(ask(client, "tkt_9008", tool=tool), 501, "action_not_implemented")


def test_the_run_id_must_be_a_draft_run_of_the_same_ticket(client):
    triage_run = client.post("/tickets/tkt_9001/triage", headers=AUTH).json()["run_id"]
    other_draft = prepare(client, "tkt_9002")["run_id"]
    for bad in (triage_run, other_draft, "run_nope"):
        error = assert_error(ask(client, run_id=bad), 422, "validation_error")
        assert error["details"][0]["field"] == "run_id"


# ===========================================================================
# Reject, and failed executions
# ===========================================================================
def test_a_rejection_records_who_and_why_and_blocks_approval(client):
    prepare(client)
    action_id = ask(client).json()["action_id"]
    body = reject(client, action_id, reviewer="priya", reason="Photo does not show damage").json()
    assert body["status"] == "rejected" and body["result"] is None
    assert [(a["reviewer_id"], a["decision"], a["reason"]) for a in body["approvals"]] == [
        ("priya", "rejected", "Photo does not show damage")]
    assert_error(approve(client, action_id), 409, "invalid_state")


def test_rejecting_twice_is_harmless_and_a_rejection_needs_a_reason(client, session_factory):
    prepare(client)
    action_id = ask(client).json()["action_id"]
    reject(client, action_id)
    again = reject(client, action_id)
    assert again.status_code == 200 and again.json()["replayed"] is True
    assert row_count(session_factory, Approval) == 1
    assert_error(client.post(f"/actions/{action_id}/reject", json={"reviewer_id": "m"}, headers=AUTH), 422, "validation_error")


def test_an_executed_action_can_no_longer_be_rejected(client):
    prepare(client)
    action_id = ask(client).json()["action_id"]
    approve(client, action_id)
    assert_error(reject(client, action_id), 409, "invalid_state")


@pytest.mark.parametrize("body", [{"reviewer_id": ""}, {}, {"reviewer_id": "m", "extra": 1}, {"reviewer_id": "x" * 65}])
def test_bad_review_bodies_are_refused(client, body):
    prepare(client)
    action_id = ask(client).json()["action_id"]
    assert_error(client.post(f"/actions/{action_id}/approve", json=body, headers=AUTH), 422, "validation_error")


def test_a_failing_executor_marks_the_action_failed_and_is_never_retried_silently(loaded_session):
    triage_service.run_triage(loaded_session, MockLLMClient(), "tkt_9001")
    broken = CountingExecutor(fail=True)
    action = action_service.request_action(loaded_session, ticket_id="tkt_9001", tool_name="create_replacement_order",
                                           payload={}, requested_by="a", executors=registry(broken)).action
    result = action_service.approve_action(loaded_session, action.action_id, reviewer_id="m", executors=registry(broken))
    assert (result.action.status, result.action.error_code) == ("failed", "tool_execution_failed")
    assert "order service is down" in result.action.result["error"]
    assert len(action_service.approvals_for(loaded_session, action.action_id)) == 1  # the approval stays on record
    again = action_service.approve_action(loaded_session, action.action_id, reviewer_id="m2", executors=registry(broken))
    assert again.replayed is True and broken.calls == 1


# ===========================================================================
# Escalation needs no approval
# ===========================================================================
def test_escalation_runs_at_once_through_the_same_guarded_door(client):
    triage_only(client, "tkt_9006")
    first = ask(client, "tkt_9006", tool=ToolName.ESCALATE_TO_HUMAN.value, payload={"reason": "Prompt injection"})
    assert first.status_code == 201
    body = first.json()
    assert (body["status"], body["requires_human_approval"], body["approvals"]) == ("executed", False, [])
    assert body["result"]["queue"] == "trust_and_safety" and body["result"]["escalation_id"].startswith("esc_")
    retry = ask(client, "tkt_9006", tool="escalate_to_human", payload={"reason": "Prompt injection"})
    assert retry.status_code == 200 and retry.json()["action_id"] == body["action_id"]
    assert retry.json()["result"] == body["result"]


# ===========================================================================
# Reading, and the link to the step 8 trace
# ===========================================================================
def test_reading_and_listing_actions(client):
    prepare(client)
    action_id = ask(client).json()["action_id"]
    assert client.get(f"/actions/{action_id}", headers=AUTH).json()["action_id"] == action_id
    listed = client.get("/actions", params={"ticket_id": "tkt_9001"}, headers=AUTH).json()
    assert [a["action_id"] for a in listed] == [action_id]
    assert client.get("/actions", params={"ticket_id": "tkt_9002"}, headers=AUTH).json() == []
    assert_error(client.get("/actions/act_nope", headers=AUTH), 404, "not_found")
    assert_error(approve(client, "act_nope"), 404, "not_found")


def test_the_draft_trace_shows_what_became_of_its_recommendation(client):
    draft = prepare(client)
    action_id = ask(client, payload=draft["recommended_actions"][0]["payload"], run_id=draft["run_id"]).json()["action_id"]

    before = client.get(f"/agent-runs/{draft['run_id']}", headers=AUTH).json()["actions"]
    assert [(a["action_id"], a["tool_name"], a["status"], a["approvals"]) for a in before] == [
        (action_id, "create_replacement_order", "pending_approval", [])]

    approve(client, action_id, reviewer="priya", reason="ok")
    [after] = client.get(f"/agent-runs/{draft['run_id']}", headers=AUTH).json()["actions"]
    assert after["status"] == "executed"
    assert [(x["reviewer_id"], x["decision"], x["reason"]) for x in after["approvals"]] == [("priya", "approved", "ok")]


def test_an_action_without_a_run_id_simply_has_no_trace_link(client):
    draft = prepare(client)
    ask(client)
    assert client.get(f"/agent-runs/{draft['run_id']}", headers=AUTH).json()["actions"] == []
    assert ask(client).json()["run_id"] is None
