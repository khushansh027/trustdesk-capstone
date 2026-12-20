"""The web page is served at /ui/ and carries no secrets."""

from tests.conftest import TEST_TOKEN


def test_the_page_is_served_at_ui_without_a_token(client):
    response = client.get("/ui/")
    assert response.status_code == 200 and "text/html" in response.headers["content-type"]
    assert "TrustDesk" in response.text and TEST_TOKEN not in response.text


def test_the_data_routes_still_need_the_token(client):
    assert client.get("/tickets").status_code == 401
