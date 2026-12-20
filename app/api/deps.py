"""
Helpers that routes can ask for (FastAPI calls them "dependencies").

WHY THIS FILE EXISTS
  The visitor-pass check and the database session are needed by many routes.
  Writing them once here means no route can forget them or do them differently.

AUTH IN THIS PROJECT (Must Have: a simple demo token)
  The pass is the DEMO_TOKEN from .env. Callers send it as:
      Authorization: Bearer <token>
  FAIL-CLOSED: if the server has NO token configured, every protected route
  refuses (503) instead of letting everyone in.
"""

import secrets
from collections.abc import Iterator

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db.session import get_session_factory, session_scope
from app.domain.errors import AuthenticationError, AuthNotConfiguredError
from app.llm.base import LLMClient
from app.llm.factory import get_llm_client

# auto_error=False: WE produce the 401, in our standard error shape.
# Declaring the scheme also makes the "Authorize" button appear on /docs.
bearer_scheme = HTTPBearer(auto_error=False, description="The DEMO_TOKEN value from your .env file")


def require_demo_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    settings: Settings = Depends(get_settings),
) -> None:
    """Let the request through only if it carries the correct demo token."""
    expected = settings.demo_token
    if not expected:
        raise AuthNotConfiguredError("Authentication is not configured on the server (DEMO_TOKEN is empty).")

    provided = credentials.credentials if credentials else ""
    # compare_digest takes the same time however many characters match,
    # so an attacker cannot guess the token one letter at a time by timing.
    if not secrets.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        raise AuthenticationError("Missing or invalid bearer token.")


def get_db() -> Iterator[Session]:
    """Give a route one database session; save at the end, undo everything on error."""
    with session_scope(get_session_factory()) as session:
        yield session


def get_llm(settings: Settings = Depends(get_settings)) -> LLMClient:
    """The AI model client (mock or Groq), chosen by LLM_PROVIDER in the settings.

    Tests replace this dependency with a mock, so a test can never spend tokens.
    """
    return get_llm_client(settings)


def get_secrets_to_protect(settings: Settings = Depends(get_settings)) -> list[str]:
    """Values that must never appear in a draft (the guardrails look for them)."""
    return [value for value in (settings.demo_token, settings.groq_api_key) if value]
