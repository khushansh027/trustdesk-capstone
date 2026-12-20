"""
Picks the model plug from the settings.

WHY THIS FILE EXISTS
  One place decides "mock or Groq", so no other file ever checks LLM_PROVIDER.
  It FAILS CLOSED: LLM_PROVIDER=groq without a key or a model name is a clear error,
  never a silent fall-back to the mock (which would make a demo look real when it is not).
"""

from functools import lru_cache

from app.config import Settings
from app.llm.base import LLMClient, LLMConfigError
from app.llm.groq_client import GroqLLMClient
from app.llm.mock_client import MockLLMClient


@lru_cache(maxsize=8)
def _build(provider: str, api_key: str, model: str) -> LLMClient:
    if provider == "mock":
        return MockLLMClient()
    if provider == "groq":
        if not api_key or not model:
            raise LLMConfigError("LLM_PROVIDER=groq needs both GROQ_API_KEY and GROQ_MODEL in your .env file.")
        return GroqLLMClient(api_key=api_key, model=model)
    raise LLMConfigError(f"Unknown LLM_PROVIDER '{provider}'. Use 'mock' or 'groq'.")


def get_llm_client(settings: Settings) -> LLMClient:
    """The model client for these settings. Built once per setting combination."""
    return _build(settings.llm_provider.strip().lower(), settings.groq_api_key, settings.groq_model)
