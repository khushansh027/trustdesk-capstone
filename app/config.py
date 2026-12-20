"""Settings: every knob the app reads from the environment (.env file).

WHY: one place for configuration means no secret or file path is hardcoded in
business code, and tests can swap settings (for example, use the mock model).
Analogy: the fuse box of a house. Every circuit is switched from here.
"""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root = the folder that contains app/, data/, scripts/ ...
# (this file is app/config.py, so the root is two levels up).
ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Typed settings. Values come from environment variables or the .env file.

    Each field name maps to an UPPERCASE variable: llm_provider <- LLM_PROVIDER.
    """

    app_name: str = "TrustDesk"
    app_env: str = "development"

    # SQLite file in the project root by default. as_posix() keeps the path
    # valid on Windows (forward slashes work fine in SQLite URLs).
    database_url: str = f"sqlite:///{(ROOT / 'trustdesk.db').as_posix()}"

    # Simple demo auth (a Must Have): requests must present this token.
    # Empty by default on purpose: the auth step will refuse to start without one.
    demo_token: str = ""

    # "mock" = free fake model (default, so we never spend tokens by accident).
    llm_provider: str = "mock"
    groq_api_key: str = ""
    groq_model: str = ""

    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # ignore unrelated variables instead of crashing
    )

    @property
    def data_dir(self) -> Path:
        return ROOT / "data"


@lru_cache
def get_settings() -> Settings:
    """Build Settings once and reuse it (reading .env on every call would be wasteful)."""
    return Settings()
