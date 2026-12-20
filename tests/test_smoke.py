"""Smoke test: the app starts and /health answers.

If this passes, Python, the packages and the project layout are wired correctly.
"""
from fastapi.testclient import TestClient

from app.main import app


def test_health_returns_ok():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
