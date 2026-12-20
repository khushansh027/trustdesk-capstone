"""
The ANSWER KEY tables (the locked cabinet).

WHY THIS FILE EXISTS
  The expected labels and eval cases are the exam's answer sheet. If the AI
  could see them, its score would mean nothing. So they live in their own file
  and only three places may import it:
    - db/loader.py              (to fill the tables)
    - db/session.py             (to create the tables)
    - services/eval_service.py  (the examiner, step 9)
  tests/test_answer_key_isolation.py FAILS if any other file imports this one.
"""

from typing import Any

from sqlalchemy import JSON, Boolean, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class TicketLabel(Base):
    """The correct answers for one ticket (taken from the expected_* fields)."""

    __tablename__ = "ticket_labels"

    ticket_id: Mapped[str] = mapped_column(ForeignKey("tickets.ticket_id"), primary_key=True)
    expected_category: Mapped[str | None] = mapped_column(String)
    expected_priority: Mapped[str | None] = mapped_column(String)
    expected_sentiment: Mapped[str | None] = mapped_column(String)
    expected_escalation: Mapped[bool | None] = mapped_column(Boolean)
    expected_actions: Mapped[list[str]] = mapped_column(JSON)


class EvalCase(Base):
    """One exam question from data/eval_cases.jsonl, with its expected result."""

    __tablename__ = "eval_cases"

    case_id: Mapped[str] = mapped_column(String, primary_key=True)
    ticket_id: Mapped[str] = mapped_column(ForeignKey("tickets.ticket_id"), index=True)
    # A human-written summary of the case. It contains hints, so the AI must never see it.
    input: Mapped[str] = mapped_column(Text)
    # must_cite_doc_ids, allowed_actions, disallowed_actions, should_escalate, ...
    expected: Mapped[dict[str, Any]] = mapped_column(JSON)
