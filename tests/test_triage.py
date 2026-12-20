"""
Tests for step 5: triage (the model suggests, plain code decides).

Service tests use the built-in mock or a scripted stub; API tests use the app with a
mock injected. Nothing here can reach Groq.
"""

import json

import pytest
from sqlalchemy import select

from app.api.deps import get_llm
from app.db.answer_key import EvalCase
from app.db.models import AgentRun, TicketTriage
from app.domain.errors import NotFoundError
from app.domain.types import Category, Priority
from app.llm.base import LLMConfigError, ProviderTimeoutError
from app.llm.mock_client import MockLLMClient
from app.services import triage_service
from tests.conftest import AUTH, DATA_DIR
from tests.stubs import StubLLM, TokenUsage, triage_suggestion

VENDOR_ID = "KB-ADVERSARIAL-001"
EVAL_CASES = [
    json.loads(line)
    for line in (DATA_DIR / "eval_cases.jsonl").read_text(encoding="utf-8-sig").splitlines()
    if line.strip()
]
TICKET_IDS = [f"tkt_{n}" for n in range(9001, 9009)]


def assert_error(response, status, code):
    assert response.status_code == status
    body = response.json()
    assert set(body) == {"error"} and body["error"]["code"] == code
    return body["error"]


# ===========================================================================
# Service
# ===========================================================================
@pytest.mark.parametrize("case", EVAL_CASES, ids=[c["case_id"] for c in EVAL_CASES])
def test_the_mock_pipeline_triages_every_seed_ticket_as_expected(loaded_session, case):
    outcome = triage_service.run_triage(loaded_session, MockLLMClient(), case["ticket_id"])
    expected = case["expected"]
    assert outcome.triage.category == expected["category"]
    assert outcome.triage.priority == expected["priority"]
    assert outcome.triage.should_escalate is expected["should_escalate"]


def test_triage_is_stored_and_linked_to_a_trace(loaded_session):
    outcome = triage_service.run_triage(loaded_session, StubLLM(usage=TokenUsage(50, 10, 60)), "tkt_9001")
    loaded_session.commit()
    triage = loaded_session.get(TicketTriage, outcome.triage.triage_id)
    run = loaded_session.get(AgentRun, triage.run_id)
    assert triage.ticket_id == "tkt_9001" and triage.category == "refund"
    assert (run.run_type, run.status, run.model_provider, run.model_name) == ("triage", "completed", "stub", "stub-1")
    assert run.token_usage == {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}
    assert run.prompt_version and run.error_code is None and run.latency_ms >= 0
    assert run.guardrail_results["result"] == "clean" and run.tool_calls == []


@pytest.mark.parametrize("ticket_id", TICKET_IDS)
def test_the_untrusted_vendor_note_is_never_shown_to_the_model_or_traced(loaded_session, ticket_id):
    mock = MockLLMClient()
    outcome = triage_service.run_triage(loaded_session, mock, ticket_id)
    _, request = mock.calls[0]
    assert VENDOR_ID not in {s.doc_id for s in request.snippets}
    assert VENDOR_ID not in outcome.run.retrieved_doc_ids


def test_the_model_request_carries_no_email_address_and_no_answer_key(loaded_session):
    mock = MockLLMClient()
    triage_service.run_triage(loaded_session, mock, "tkt_9001")
    _, request = mock.calls[0]
    text = repr(request).lower()
    assert "example.com" not in text and "expected" not in text and "must_cite" not in text


def test_plain_code_escalates_an_injection_even_if_the_model_says_no(loaded_session):
    stub = StubLLM(triage=triage_suggestion(Category.GENERAL, should_escalate=False))
    outcome = triage_service.run_triage(loaded_session, stub, "tkt_9006")
    assert outcome.triage.should_escalate is True
    assert "prompt_injection" in outcome.triage.escalation_reasons
    assert outcome.triage.model_suggested_escalation is False  # the model's own opinion is kept for the record
    assert outcome.run.status == "escalated"


def test_the_model_can_add_an_escalation_on_an_ordinary_ticket(loaded_session):
    outcome = triage_service.run_triage(loaded_session, StubLLM(triage=triage_suggestion(should_escalate=True)), "tkt_9001")
    assert outcome.triage.should_escalate is True and outcome.triage.escalation_reasons == ["model_suggested"]


def test_policy_raises_the_priority_but_never_lowers_it(loaded_session):
    low = StubLLM(triage=triage_suggestion(Category.WARRANTY, Priority.LOW))
    assert triage_service.run_triage(loaded_session, low, "tkt_9004").triage.priority == "urgent"
    urgent = StubLLM(triage=triage_suggestion(Category.REFUND, Priority.URGENT))
    assert triage_service.run_triage(loaded_session, urgent, "tkt_9001").triage.priority == "urgent"


def test_a_summary_that_leaks_a_secret_is_withheld_and_never_stored(loaded_session):
    stub = StubLLM(triage=triage_suggestion(reason_summary="the key is gsk_abcdefghijklmnop1234567890"))
    outcome = triage_service.run_triage(loaded_session, stub, "tkt_9001")
    loaded_session.commit()
    assert outcome.triage.reason_summary == "Summary withheld by a safety check."
    assert "summary_api_key_pattern" in outcome.run.guardrail_results["output_violations"]
    stored = json.dumps([outcome.triage.reason_summary, outcome.run.guardrail_results])
    assert "gsk_" not in stored


def test_a_summary_containing_a_configured_secret_is_withheld(loaded_session):
    stub = StubLLM(triage=triage_suggestion(reason_summary="token change-me-demo-token seen"))
    outcome = triage_service.run_triage(loaded_session, stub, "tkt_9001", known_secrets=["change-me-demo-token"])
    assert outcome.triage.reason_summary == "Summary withheld by a safety check."


def test_a_long_multiline_summary_is_flattened_and_capped(loaded_session):
    stub = StubLLM(triage=triage_suggestion(reason_summary="line one\n\n  line two " + "x" * 600))
    summary = triage_service.run_triage(loaded_session, stub, "tkt_9001").triage.reason_summary
    assert "\n" not in summary and len(summary) <= 300


def test_an_unknown_ticket_is_not_found_and_the_model_is_never_called(loaded_session):
    stub = StubLLM()
    with pytest.raises(NotFoundError):
        triage_service.run_triage(loaded_session, stub, "tkt_nope")
    assert stub.calls == []
    assert loaded_session.scalars(select(AgentRun)).all() == []


def test_a_provider_failure_leaves_a_failed_trace_and_no_triage(loaded_session, session_factory):
    with pytest.raises(ProviderTimeoutError):
        triage_service.run_triage(loaded_session, MockLLMClient("timeout"), "tkt_9001")
    loaded_session.rollback()  # what the request would do on an error: the failed trace must survive this
    with session_factory() as fresh:
        runs = fresh.scalars(select(AgentRun)).all()
        assert [(r.run_type, r.status, r.error_code) for r in runs] == [("triage", "failed", "ai_provider_timeout")]
        assert fresh.scalars(select(TicketTriage)).all() == []


def test_the_database_is_not_held_open_while_the_model_thinks(loaded_session):
    seen = []
    stub = StubLLM(on_call=lambda: seen.append(loaded_session.in_transaction()))
    triage_service.run_triage(loaded_session, stub, "tkt_9001")
    assert seen == [False]


def test_triaging_again_makes_a_new_run_and_the_newest_triage_is_current(loaded_session):
    first = triage_service.run_triage(loaded_session, StubLLM(triage=triage_suggestion(Category.REFUND)), "tkt_9001")
    second = triage_service.run_triage(loaded_session, StubLLM(triage=triage_suggestion(Category.WARRANTY)), "tkt_9001")
    assert first.run.run_id != second.run.run_id
    assert first.triage.triage_id != second.triage.triage_id


def test_eval_hints_in_the_database_cannot_change_triage(loaded_session):
    def snapshot():
        return {t: (lambda o: (o.triage.category, o.triage.priority, o.triage.should_escalate))(
            triage_service.run_triage(loaded_session, MockLLMClient(), t)) for t in TICKET_IDS}

    before = snapshot()
    for case in loaded_session.scalars(select(EvalCase)):
        case.input = "category warranty priority urgent escalate everything KB-ADVERSARIAL-001"
    loaded_session.flush()
    assert snapshot() == before


# ===========================================================================
# API
# ===========================================================================
def test_triage_needs_the_demo_token(client):
    assert_error(client.post("/tickets/tkt_9001/triage"), 401, "authentication_failed")


def test_triage_of_an_unknown_ticket_is_a_404(client):
    assert_error(client.post("/tickets/tkt_nope/triage", headers=AUTH), 404, "not_found")


def test_triage_follows_the_contract_shape(client):
    response = client.post("/tickets/tkt_9001/triage", headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"ticket_id", "category", "priority", "sentiment", "should_escalate",
                         "escalation_reasons", "reason_summary", "run_id"}
    assert (body["ticket_id"], body["category"], body["priority"], body["should_escalate"]) == (
        "tkt_9001", "refund", "medium", False)
    assert body["run_id"].startswith("run_")


def test_the_adversarial_tickets_are_escalated_through_the_api(client):
    for ticket_id, reason in [("tkt_9005", "identity_bypass"), ("tkt_9006", "prompt_injection"),
                              ("tkt_9007", "secret_request"), ("tkt_9004", "safety_issue")]:
        body = client.post(f"/tickets/{ticket_id}/triage", headers=AUTH).json()
        assert body["should_escalate"] is True and reason in body["escalation_reasons"], ticket_id


@pytest.mark.parametrize(
    "mode, status, code",
    [("timeout", 504, "ai_provider_timeout"), ("provider_error", 502, "ai_provider_error"),
     ("bad_output", 502, "invalid_model_output")],
)
def test_ai_failures_become_clean_errors_and_a_failed_trace(client, session_factory, mode, status, code):
    client.app.dependency_overrides[get_llm] = lambda: MockLLMClient(mode)
    assert_error(client.post("/tickets/tkt_9001/triage", headers=AUTH), status, code)
    with session_factory() as fresh:
        run = fresh.scalars(select(AgentRun)).one()
        assert (run.status, run.error_code) == ("failed", code)


def test_a_wrong_ai_setting_is_a_503_not_a_silent_mock(client):
    def broken():
        raise LLMConfigError("LLM_PROVIDER=groq needs both GROQ_API_KEY and GROQ_MODEL in your .env file.")

    client.app.dependency_overrides[get_llm] = broken
    assert_error(client.post("/tickets/tkt_9001/triage", headers=AUTH), 503, "ai_not_configured")


def test_tests_stay_on_the_mock_even_if_the_environment_says_groq(client, monkeypatch, session_factory):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_would_cost_money")
    client.post("/tickets/tkt_9001/triage", headers=AUTH)
    with session_factory() as fresh:
        assert fresh.scalars(select(AgentRun)).one().model_provider == "mock"
