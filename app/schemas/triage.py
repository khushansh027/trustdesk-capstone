"""
Triage response shape.

WHY THIS FILE EXISTS
  Fixes what a triage result looks like (docs/API_CONTRACT.md, flow 5):
  category, priority, sentiment, should_escalate, reason_summary, run_id.
  `escalation_reasons` is an extra: short codes saying WHY plain code escalated.
"""

from pydantic import BaseModel

from app.domain.types import Category, Priority, Sentiment


class TriageOut(BaseModel):
    ticket_id: str
    category: Category
    priority: Priority
    sentiment: Sentiment
    should_escalate: bool
    escalation_reasons: list[str]
    reason_summary: str
    run_id: str
