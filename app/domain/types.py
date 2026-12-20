"""
Shared names used all over TrustDesk (categories, priorities, statuses).

WHY THIS FILE EXISTS
  If every file typed the word "refund" by hand, one typo ("refunds") would
  silently break a rule. Here each allowed value is written ONCE, and every
  other file imports it from here.

Plain Python only: no database, no AI, no web code.
"""

from enum import StrEnum


class Category(StrEnum):
    """What a ticket is about. These are the six categories from the brief."""

    SHIPPING = "shipping"
    REFUND = "refund"
    WARRANTY = "warranty"
    BILLING = "billing"
    ACCOUNT_SECURITY = "account_security"
    GENERAL = "general"


class Priority(StrEnum):
    """How urgent a ticket is."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class ToolName(StrEnum):
    """The actions listed in data/tool_actions.json (used by later steps)."""

    CREATE_REPLACEMENT_ORDER = "create_replacement_order"
    START_REFUND_REVIEW = "start_refund_review"
    ISSUE_COUPON = "issue_coupon"
    OPEN_CARRIER_INVESTIGATION = "open_carrier_investigation"
    ESCALATE_TO_HUMAN = "escalate_to_human"
    LOCK_ACCOUNT = "lock_account"


class ActionStatus(StrEnum):
    """Life of an action request (step 7). Example: requested -> approved -> executed."""

    REQUESTED = "requested"
    APPROVAL_REQUIRED = "approval_required"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXECUTED = "executed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ApprovalDecision(StrEnum):
    """What a human reviewer decided (step 7)."""

    APPROVED = "approved"
    REJECTED = "rejected"
    NEEDS_CHANGES = "needs_changes"


class DraftStatus(StrEnum):
    """Life of a draft reply (step 6)."""

    GENERATED = "generated"
    EDITED = "edited"
    APPROVED = "approved"
    REJECTED = "rejected"
    SENT = "sent"


class RunType(StrEnum):
    """What kind of AI run a trace describes (step 8)."""

    TRIAGE = "triage"
    DRAFT_REPLY = "draft_reply"
    TOOL_RECOMMENDATION = "tool_recommendation"
    EVAL_CASE = "eval_case"


class Sentiment(StrEnum):
    """How the customer sounds (step 5)."""

    POSITIVE = "positive"
    NEUTRAL = "neutral"
    FRUSTRATED = "frustrated"
    WORRIED = "worried"
    ANGRY = "angry"


class RunStatus(StrEnum):
    """How an AI run ended (stored in the trace).

    completed = normal result; escalated = a human specialist must take over;
    refused = the system declined to follow the request (unsafe or unsupported);
    failed = the AI provider failed (timeout, bad output ...).
    """

    COMPLETED = "completed"
    ESCALATED = "escalated"
    REFUSED = "refused"
    FAILED = "failed"
