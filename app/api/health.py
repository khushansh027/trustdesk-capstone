"""Health check: a tiny endpoint that proves the server is up.

WHY: the first thing to check after setup, and later a standard way for
monitoring tools to ask "is the app alive?". It never returns secrets.
"""
from fastapi import APIRouter

from app.config import get_settings

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict:
    settings = get_settings()
    return {
        "status": "ok",
        "app": settings.app_name,
        "environment": settings.app_env,
        "llm_provider": settings.llm_provider,
    }
