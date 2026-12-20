"""
Live check of the REAL Groq model. Spends a few thousand tokens (one triage call + one draft call).

Run it once after putting GROQ_API_KEY and GROQ_MODEL in your .env:
    python scripts/groq_smoke_test.py

It proves: the key works, the model name is right, the answer arrives as valid JSON in our
shapes, and how long a call takes. It does NOT touch your database.
Exit code 0 = all good, 1 = something to fix (the message says what).
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.domain.types import Category, Priority  # noqa: E402
from app.llm.base import DraftRequest, PolicyDocument, ProviderError, TriageRequest  # noqa: E402
from app.llm.groq_client import GroqLLMClient  # noqa: E402


def main() -> int:
    settings = get_settings()
    if not settings.groq_api_key or not settings.groq_model:
        print("[FAIL] Put GROQ_API_KEY and GROQ_MODEL in your .env file first (never paste them in a chat).")
        return 1
    client = GroqLLMClient(settings.groq_api_key, settings.groq_model)
    print(f"Model: {client.model_name}")

    triage = TriageRequest(
        ticket_id="smoke_1", subject="Received damaged earbuds",
        body="My BlueBuds Air arrived with the left earbud cracked. Can I get a replacement?",
        channel="email", customer_tier="gold", customer_verified=True,
        order_summary="ord_1: status delivered; items: BlueBuds Air (audio)",
    )
    draft = DraftRequest(
        ticket_id="smoke_1", subject=triage.subject, body=triage.body, customer_first_name="Aisha",
        customer_tier="gold", customer_verified=True, category=Category.REFUND, priority=Priority.MEDIUM,
        order_facts={"order_id": "ord_1", "status": "delivered", "items": [{"sku": "S1", "name": "BlueBuds Air"}]},
        policy_facts={"return_window_open": True, "warranty_covered": True},
        documents=(PolicyDocument("KB-REFUND-001", "Refund and Return Policy",
                                  "Damaged or defective items reported within the return window may be replaced "
                                  "or sent for refund review. A human agent must approve it."),),
    )
    try:
        for label, call, request in (("triage", client.classify_ticket, triage), ("draft", client.write_draft, draft)):
            started = time.perf_counter()
            result = call(request)
            seconds = time.perf_counter() - started
            usage = result.usage.to_dict() if result.usage else "not reported"
            print(f"[OK] {label}: {seconds:.1f}s, strict mode: {result.extras.get('strict')}, tokens: {usage}")
            print("     ", result.value.model_dump_json()[:300])
    except ProviderError as exc:
        print(f"[FAIL] {exc.code}: {exc.message}")
        return 1
    print(f"Done. Total tokens used by this check: {client.total_tokens_used}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
