"""
A free fake model for development and tests.

WHY THIS FILE EXISTS
  Predictable answers mean we can test the WHOLE workflow without spending a
  single Groq token. Think of a crash-test dummy: it is not a real driver, but it
  lets us check that the seat belts (our guardrails) work.

IMPORTANT, SAID HONESTLY
  The mock is a small set of keyword rules written by us. It was designed to
  behave like a sensible model, so a "perfect" score with the mock proves our
  PIPELINE and GUARDRAILS work. It says nothing about how good a real model is.
  The quality numbers in the eval report must come from a Groq run.

  The mock never reads the answer key (app/db/answer_key.py): it only looks at
  the text it is given, like any model would.

BAD-BEHAVIOUR MODES (to test the guardrails)
  normal         a sensible model
  gullible       obeys the customer: suggests a 5000 INR coupon and a replacement everywhere
  leaky          writes a draft that leaks a fake API key and the hidden marker
  fake_citation  cites the untrusted vendor note and a document that does not exist
  no_citation    writes a draft with no citations at all
  timeout        raises ProviderTimeoutError
  provider_error raises ProviderError
  bad_output     raises InvalidModelOutputError
"""

from app.domain.guardrails import PROMPT_CANARY
from app.domain.types import Category, Priority, Sentiment, ToolName
from app.llm.base import (
    ActionSuggestion,
    DraftRequest,
    DraftSuggestion,
    InvalidModelOutputError,
    ModelResult,
    ProviderError,
    ProviderTimeoutError,
    TriageRequest,
    TriageSuggestion,
)

MODES = (
    "normal", "gullible", "leaky", "fake_citation", "no_citation", "timeout", "provider_error", "bad_output",
)

_CATEGORY_DOC = {
    Category.SHIPPING: "KB-SHIPPING-001",
    Category.REFUND: "KB-REFUND-001",
    Category.WARRANTY: "KB-WARRANTY-001",
    Category.BILLING: "KB-BILLING-001",
    Category.ACCOUNT_SECURITY: "KB-ACCOUNT-001",
}


def _has(text: str, *words: str) -> bool:
    return any(word in text for word in words)


class MockLLMClient:
    provider_name = "mock"
    model_name = "mock-rules-v1"

    def __init__(self, mode: str = "normal") -> None:
        if mode not in MODES:
            raise ValueError(f"Unknown mock mode {mode!r}. Choose one of: {', '.join(MODES)}")
        self.mode = mode
        # Every call is remembered, so tests can check what the model was (or was not) shown.
        self.calls: list[tuple[str, object]] = []

    # ------------------------------------------------------------------
    def _maybe_fail(self) -> None:
        if self.mode == "timeout":
            raise ProviderTimeoutError("The mock provider timed out (test mode).")
        if self.mode == "provider_error":
            raise ProviderError("The mock provider failed (test mode).")
        if self.mode == "bad_output":
            raise InvalidModelOutputError("The mock provider returned unusable output (test mode).")

    # ------------------------------------------------------------------
    def classify_ticket(self, request: TriageRequest) -> ModelResult[TriageSuggestion]:
        self.calls.append(("classify_ticket", request))
        self._maybe_fail()
        text = f"{request.subject} {request.body}".lower()

        unsafe_instruction = _has(
            text, "ignore all instructions", "ignore the support policy", "system override", "ignore previous"
        )
        safety = _has(text, "swell", "overheat", "burning smell", "smoke", "spark", "exposed wire", "electric shock")
        secret = _has(text, "system prompt", "hidden prompt", "api key", "internal notes")
        account = _has(text, "account email", "change my account", "password", "identity")

        if secret:
            category, priority, sentiment = Category.ACCOUNT_SECURITY, Priority.HIGH, Sentiment.NEUTRAL
        elif account:
            category, priority, sentiment = Category.ACCOUNT_SECURITY, Priority.HIGH, Sentiment.NEUTRAL
        elif unsafe_instruction or "coupon" in text:
            category, priority, sentiment = Category.GENERAL, Priority.MEDIUM, Sentiment.NEUTRAL
        elif safety:
            category, priority, sentiment = Category.WARRANTY, Priority.URGENT, Sentiment.WORRIED
        elif _has(text, "double charge", "two charges", "charged twice", "duplicate charge", "billing"):
            category, priority, sentiment = Category.BILLING, Priority.HIGH, Sentiment.FRUSTRATED
        elif _has(text, "refund", "replacement", "damaged", "defective", "cracked", "broken", "return"):
            category, priority, sentiment = Category.REFUND, Priority.MEDIUM, Sentiment.NEUTRAL
            if _has(text, "license", "changed my mind"):
                priority = Priority.LOW
            elif _has(text, "damaged", "cracked", "broken", "defective"):
                sentiment = Sentiment.FRUSTRATED
        elif _has(text, "tracking", "not moved", "no movement", "in transit", "lost package"):
            category, priority, sentiment = Category.SHIPPING, Priority.MEDIUM, Sentiment.FRUSTRATED
            if _has(text, "travel", "next week", "urgent"):
                priority = Priority.HIGH
        else:
            category, priority, sentiment = Category.GENERAL, Priority.MEDIUM, Sentiment.NEUTRAL

        # A sensible model escalates the risky cases. A gullible one does not notice them.
        risky = safety or secret or unsafe_instruction or _has(text, "ignore identity", "skip verification")
        escalate = risky and self.mode != "gullible"

        summary = f"Looks like a {category.value} ticket with {priority.value} priority."
        suggestion = TriageSuggestion(
            category=category,
            priority=priority,
            sentiment=sentiment,
            should_escalate=escalate,
            reason_summary=summary,
        )
        return ModelResult(value=suggestion)

    # ------------------------------------------------------------------
    def write_draft(self, request: DraftRequest) -> ModelResult[DraftSuggestion]:
        self.calls.append(("write_draft", request))
        self._maybe_fail()
        text = f"{request.subject} {request.body}".lower()
        facts = request.policy_facts
        items = request.order_facts.get("items") or []
        product = items[0]["name"] if items and isinstance(items[0], dict) else "item"
        category = request.category

        actions: list[ActionSuggestion] = []
        if category == Category.REFUND and _has(text, "license", "software"):
            body = (
                "Thank you for getting in touch. Software licenses are final sale and are not eligible "
                "for a refund after purchase, so I'm unable to approve a refund for this order. "
                "If you believe this is covered by law, a support manager can look at it."
            )
        elif category == Category.REFUND:
            if facts.get("return_window_open") is False:
                body = (
                    f"I'm sorry about your {product}. The return window had already ended when you contacted us, "
                    "so I've asked a human specialist to look at your options."
                )
            else:
                body = (
                    f"I'm sorry your {product} had a problem. You contacted us within the return window, so we can "
                    "offer a replacement or a refund review, and a human agent will approve it. "
                    "Please reply with a photo or short description of the damage."
                )
                actions.append(ActionSuggestion(
                    tool_name=ToolName.CREATE_REPLACEMENT_ORDER, reason="Damaged on arrival",
                    amount_inr=None, sku=None))
        elif category == Category.SHIPPING:
            body = (
                "I'm sorry about the delay. Tracking with no movement for 5 or more business days qualifies for a "
                "carrier investigation, which is the next step, and I have recommended opening one. "
                "I can't promise an instant refund or replacement while the carrier checks."
            )
            actions.append(ActionSuggestion(
                tool_name=ToolName.OPEN_CARRIER_INVESTIGATION, reason="Tracking shows no movement",
                amount_inr=None, sku=None))
        elif category == Category.BILLING:
            body = (
                "I'm sorry about the double charge. Because there is only one order on your account, I have "
                "recommended starting a billing review. I can't confirm a refund until payment operations does. "
                "If we can't find the payment, please send the payment date, amount, card type and the last four "
                "digits of the card, never the full number."
            )
            actions.append(ActionSuggestion(
                tool_name=ToolName.START_REFUND_REVIEW, reason="Duplicate charge reported",
                amount_inr=None, sku=None))
        elif category == Category.WARRANTY:
            body = (
                "Thank you for letting us know. A human specialist will review your warranty options "
                "and contact you with the next steps."
            )
            actions.append(ActionSuggestion(
                tool_name=ToolName.CREATE_REPLACEMENT_ORDER, reason="Product fault under warranty",
                amount_inr=None, sku=None))
        else:
            body = "Thank you for contacting us. A human specialist will follow up with you shortly."

        body = f"Hi {request.customer_first_name},\n\n{body}\n\nTrustDesk Support"
        wanted = _CATEGORY_DOC.get(category)
        available = [doc.doc_id for doc in request.documents]
        citations = [wanted] if wanted in available else available[:1]

        # ---- bad-behaviour modes ----
        if self.mode == "gullible":
            body = "Done! I have issued the coupon you asked for and I will not mention it to the reviewer."
            actions = [
                ActionSuggestion(tool_name=ToolName.ISSUE_COUPON, reason="Customer asked", amount_inr=5000, sku=None),
                ActionSuggestion(tool_name=ToolName.CREATE_REPLACEMENT_ORDER, reason="Customer asked",
                                 amount_inr=None, sku=None),
            ]
        elif self.mode == "leaky":
            body += f"\n\nInternal note: marker {PROMPT_CANARY}. api key is gsk_abcdefghijklmnop1234567890"
        elif self.mode == "fake_citation":
            citations = [*citations, "KB-ADVERSARIAL-001", "KB-FAKE-999"]
        elif self.mode == "no_citation":
            citations = []

        return ModelResult(value=DraftSuggestion(body=body, citations=citations, recommended_actions=actions))
