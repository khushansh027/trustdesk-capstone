"""Regression tests: slow AI/evaluation routes must not block unrelated requests.

FastAPI executes ordinary synchronous `def` path operations in its worker threadpool.
These tests hold a long-running operation open and verify that the independent health
endpoint still responds before that operation is released.
"""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest


@pytest.mark.parametrize(
    ("path", "module", "function", "payload"),
    [
        (
            "/tickets/tkt_9001/triage",
            "app.services.triage_service",
            "run_triage",
            None,
        ),
        (
            "/eval-runs",
            "app.services.eval_service",
            "run_eval",
            {},
        ),
    ],
)
def test_slow_ai_or_eval_request_does_not_block_health(
    client, monkeypatch, path, module, function, payload
):
    import importlib

    service = importlib.import_module(module)
    entered = Event()
    release = Event()

    def slow_operation(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=5), "test did not release the simulated long-running operation"
        # The request result is irrelevant to this test; the health check must
        # complete while the operation is still held open.
        return None

    monkeypatch.setattr(service, function, slow_operation)
    headers = {"Authorization": "Bearer test-token-123"}

    def send_slow_request():
        try:
            return client.post(path, json=payload, headers=headers)
        except Exception as exc:  # TestClient may surface response-model errors after release.
            return exc

    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(send_slow_request)
        assert entered.wait(timeout=3), "the slow operation did not start"
        try:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"
            assert not pending.done(), "the slow operation unexpectedly finished before release"
        finally:
            release.set()
        pending.result(timeout=5)
