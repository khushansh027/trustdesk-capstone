"""
Tests for step 2: demo-token protection, the ticket endpoints and the error format.

No AI and no tokens (Groq) are used. "Token" below means the demo pass only.
"""

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import create_app
from tests.conftest import AUTH

# Newest first, as the data pack's created_at times dictate.
NEWEST_FIRST = ["tkt_9008", "tkt_9007", "tkt_9006", "tkt_9005", "tkt_9002", "tkt_9004", "tkt_9001", "tkt_9003"]


def assert_error(response, status: int, code: str) -> dict:
    """Every failure must use the standard shape."""
    assert response.status_code == status
    body = response.json()
    assert set(body) == {"error"}
    assert body["error"]["code"] == code
    assert isinstance(body["error"]["message"], str) and body["error"]["message"]
    return body["error"]


# ---------- the visitor pass ----------
def test_health_is_open_without_a_token(client):
    assert client.get("/health").status_code == 200


def test_tickets_need_a_token(client):
    response = client.get("/tickets")
    assert_error(response, 401, "authentication_failed")
    assert response.headers["www-authenticate"] == "Bearer"


def test_a_wrong_token_is_refused(client):
    response = client.get("/tickets", headers={"Authorization": "Bearer not-the-token"})
    assert_error(response, 401, "authentication_failed")


def test_a_different_scheme_is_refused(client):
    response = client.get("/tickets", headers={"Authorization": "Basic dGVzdDp0ZXN0"})
    assert_error(response, 401, "authentication_failed")


def test_ticket_detail_also_needs_a_token(client):
    assert_error(client.get("/tickets/tkt_9001"), 401, "authentication_failed")


def test_auth_fails_closed_when_the_server_has_no_token(client):
    client.app.dependency_overrides[get_settings] = lambda: Settings(demo_token="")
    # Even a request that sends some token must be refused when none is configured.
    response = client.get("/tickets", headers=AUTH)
    assert_error(response, 503, "auth_not_configured")


# ---------- the queue ----------
def test_list_returns_all_tickets_newest_first(client):
    response = client.get("/tickets", headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 8
    assert body["limit"] == 50 and body["offset"] == 0
    assert [t["ticket_id"] for t in body["items"]] == NEWEST_FIRST
    assert "body" not in body["items"][0]  # the queue stays light


def test_pagination_returns_the_right_slice(client):
    body = client.get("/tickets?limit=3&offset=3", headers=AUTH).json()
    assert [t["ticket_id"] for t in body["items"]] == NEWEST_FIRST[3:6]
    assert body["total"] == 8  # total ignores the page size


def test_status_filter(client):
    assert client.get("/tickets?status=open", headers=AUTH).json()["total"] == 8
    assert client.get("/tickets?status=closed", headers=AUTH).json()["total"] == 0


@pytest.mark.parametrize("query", ["limit=0", "limit=101", "offset=-1", "limit=abc"])
def test_bad_paging_values_are_rejected_clearly(client, query):
    error = assert_error(client.get(f"/tickets?{query}", headers=AUTH), 422, "validation_error")
    assert error["details"][0]["field"].startswith("query.")


# ---------- one ticket ----------
def test_ticket_detail_has_customer_and_order_context(client):
    response = client.get("/tickets/tkt_9001", headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["subject"] == "Received damaged earbuds"
    assert body["created_at"] == "2026-06-28T10:15:00+05:30"  # time zone survives the trip
    assert "left earbud cracked" in body["body"]
    assert body["customer"]["customer_id"] == "cus_1001"
    assert body["customer"]["tier"] == "gold"
    assert body["order"]["order_id"] == "ord_5001"
    assert body["order"]["eligible_return_until"] == "2026-07-01"
    assert body["order"]["items"][0]["sku"] == "BG-AIRPODS-01"


def test_unverified_customer_is_visible_on_the_ticket(client):
    body = client.get("/tickets/tkt_9005", headers=AUTH).json()
    assert body["customer"]["verified"] is False


def test_unknown_ticket_is_a_clean_404(client):
    error = assert_error(client.get("/tickets/tkt_nope", headers=AUTH), 404, "not_found")
    assert "tkt_nope" in error["message"]


def test_unknown_url_uses_the_standard_error_shape(client):
    assert_error(client.get("/no-such-page"), 404, "not_found")


# ---------- the answer key never leaks ----------
def test_no_response_contains_answer_key_fields(client):
    texts = [client.get("/tickets", headers=AUTH).text]
    for n in range(9001, 9009):
        texts.append(client.get(f"/tickets/tkt_{n}", headers=AUTH).text)
    for text in texts:
        assert "expected_" not in text
        assert "must_cite" not in text


# ---------- crashes stay private ----------
def test_a_crash_returns_a_generic_error_and_hides_the_details():
    app = create_app()

    @app.get("/boom")
    def boom():
        raise RuntimeError("secret internal detail: password=hunter2")

    crash_client = TestClient(app, raise_server_exceptions=False)
    response = crash_client.get("/boom")
    error = assert_error(response, 500, "internal_error")
    assert "hunter2" not in response.text
    assert "secret" not in error["message"]
