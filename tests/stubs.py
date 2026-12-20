"""
A scriptable fake model for tests that need EXACT control over what the "model" says.

(The built-in MockLLMClient behaves like a sensible model by keyword rules. This
stub says precisely what a test tells it to, so we can test the referee against
any answer, however bad.)
"""

from app.domain.types import Category, Priority, Sentiment, ToolName
from app.llm.base import (
    ActionSuggestion,
    DraftSuggestion,
    ModelResult,
    TokenUsage,
    TriageSuggestion,
)


def triage_suggestion(category=Category.REFUND, priority=Priority.MEDIUM, sentiment=Sentiment.NEUTRAL,
                      should_escalate=False, reason_summary="A short summary."):
    return TriageSuggestion(category=category, priority=priority, sentiment=sentiment,
                            should_escalate=should_escalate, reason_summary=reason_summary)


def action(tool, reason="because", amount_inr=None, sku=None):
    return ActionSuggestion(tool_name=ToolName(tool), reason=reason, amount_inr=amount_inr, sku=sku)


def draft_suggestion(body="Hi Aisha,\n\nA human agent will review your request.\n\nTrustDesk Support",
                     citations=("KB-REFUND-001",), actions=()):
    return DraftSuggestion(body=body, citations=list(citations), recommended_actions=list(actions))


class StubLLM:
    provider_name = "stub"
    model_name = "stub-1"

    def __init__(self, triage=None, draft=None, usage=None, on_call=None):
        self.triage = triage or triage_suggestion()
        self.draft = draft or draft_suggestion()
        self.usage = usage
        self.on_call = on_call  # a function run INSIDE each model call (to inspect the world mid-call)
        self.calls = []

    def classify_ticket(self, request):
        self.calls.append(("classify_ticket", request))
        if self.on_call:
            self.on_call()
        return ModelResult(value=self.triage, usage=self.usage)

    def write_draft(self, request):
        self.calls.append(("write_draft", request))
        if self.on_call:
            self.on_call()
        return ModelResult(value=self.draft, usage=self.usage)


__all__ = ["StubLLM", "TokenUsage", "triage_suggestion", "draft_suggestion", "action"]
