"""
The errors TrustDesk raises ON PURPOSE.

WHY THIS FILE EXISTS
  Services (the workers) must not know about web pages or HTTP numbers like 404.
  They just say WHAT went wrong ("not found"). The API layer decides how that
  looks to the outside world. Each error carries a short machine-readable
  `code`; api/errors.py turns codes into HTTP status numbers.

  Plain Python only: no database, no AI, no web code.
"""

from typing import Any

  
class TrustDeskError(Exception):
    """Base class for every deliberate error in the app."""

    code = "internal_error"

    def __init__(self, message: str, details: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class NotFoundError(TrustDeskError):
    """The thing asked for does not exist (for example an unknown ticket ID)."""

    code = "not_found"


class AuthenticationError(TrustDeskError):
    """The caller did not show a valid pass (token)."""

    code = "authentication_failed"


class AuthNotConfiguredError(TrustDeskError):
    """The server has no demo token set, so it refuses everyone (safe default)."""

    code = "auth_not_configured"


class InvalidInputError(TrustDeskError):
    """The request was well-formed but its content is not acceptable (for example,
    a document whose own 'Doc ID:' line disagrees with the doc_id that was sent)."""

    code = "validation_error"


class GuardrailBlockedError(TrustDeskError):
    """The rulebook (domain/policy.py) refuses this action for this ticket."""

    code = "guardrail_blocked"


class ActionNotImplementedError(TrustDeskError):
    """The tool exists in the catalog but has no executor in this build (it never fakes success)."""

    code = "action_not_implemented"


class InvalidStateError(TrustDeskError):
    """The action is not in a state that allows this (for example approving a rejected action)."""

    code = "invalid_state"
