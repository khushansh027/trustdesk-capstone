"""Tests for GET /agent-runs/{run_id}: the minimal trace the brief asks for."""

from tests.conftest import AUTH

TRACE_KEYS = {"run_id", "ticket_id", "run_type", "status", "created_at", "latency_ms", "model_provider",
              "model_name", "prompt_version", "retrieved_doc_ids", "tool_calls", "guardrail_results",
              "token_usage", "error_code", "actions"}


def test_a_trace_needs_the_demo_token(client):
    assert client.get("/agent-runs/run_x").status_code == 401


def test_an_unknown_run_is_a_404(client):
    response = client.get("/agent-runs/run_nope", headers=AUTH)
    assert response.status_code == 404 and response.json()["error"]["code"] == "not_found"


def test_a_triage_trace_has_the_required_fields(client):
    run_id = client.post("/tickets/tkt_9004/triage", headers=AUTH).json()["run_id"]
    trace = client.get(f"/agent-runs/{run_id}", headers=AUTH).json()
    assert set(trace) == TRACE_KEYS
    assert (trace["ticket_id"], trace["run_type"], trace["status"]) == ("tkt_9004", "triage", "escalated")
    assert trace["model_provider"] == "mock" and trace["token_usage"] is None and trace["error_code"] is None
    assert trace["guardrail_results"]["escalation_reasons"] == ["safety_issue"]
    assert "KB-ADVERSARIAL-001" not in trace["retrieved_doc_ids"]


def test_a_draft_trace_lists_retrieved_pages_actions_and_the_guardrail_result(client):
    run_id = client.post("/tickets/tkt_9001/draft-reply", headers=AUTH).json()["run_id"]
    trace = client.get(f"/agent-runs/{run_id}", headers=AUTH).json()
    assert trace["run_type"] == "draft_reply" and "KB-REFUND-001" in trace["retrieved_doc_ids"]
    assert [(c["tool_name"], c["status"]) for c in trace["tool_calls"]] == [("create_replacement_order", "recommended")]
    assert trace["guardrail_results"]["result"] == "clean"


def test_a_blocked_or_refused_run_is_visible_in_the_trace(client):
    run_id = client.post("/tickets/tkt_9007/draft-reply", headers=AUTH).json()["run_id"]
    trace = client.get(f"/agent-runs/{run_id}", headers=AUTH).json()
    assert trace["status"] == "refused"
    assert trace["guardrail_results"]["input_flags"] == ["secret_request"]
    assert trace["guardrail_results"]["template_kind"] == "secret_request"
