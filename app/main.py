"""
Application entry point: creates the FastAPI app and plugs the route files in.

WHY THIS FILE EXISTS
  This is the only file that knows about ALL the routers and handlers. Adding a
  feature means adding one line here.
  Run it with:  python -m uvicorn app.main:app --reload
"""

import logging
from pathlib import Path
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from fastapi.staticfiles import StaticFiles

from app.api import agent_runs, documents, drafts, eval_runs, health, tickets, tool_actions, triage
from app.api.errors import register_exception_handlers
from app.config import get_settings
from app.db.session import get_engine, init_db
from app.llm.factory import get_llm_client

logger = logging.getLogger(__name__)
FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Runs once when the server starts (before 'yield') and once when it stops (after)."""
    init_db(get_engine())  # create any missing tables; never deletes data
    settings = get_settings()
    if not settings.demo_token:
        logger.warning("DEMO_TOKEN is empty: protected routes will refuse every request until it is set.")
    # Fail closed: a wrong AI setting (for example groq without a key) stops the server
    # with a clear message instead of quietly falling back to the mock.
    llm = get_llm_client(settings)
    logger.info("AI provider: %s (model: %s)", llm.provider_name, llm.model_name)
    yield
    get_engine().dispose()  # close database connections cleanly


def create_app() -> FastAPI:
    """Application factory: builds a fresh app. Tests call this too."""
    settings = get_settings()
    app = FastAPI(
        title=f"{settings.app_name} API",
        version="1.0.0",
        description="AI support operations agent (AirTribe capstone).",
        lifespan=lifespan,
    )

    register_exception_handlers(app)

    # Routers are added here, one line each, as we build them:
    app.include_router(health.router)  # open: no token needed
    app.include_router(tickets.router)  # protected by the demo token
    app.include_router(documents.router)  # protected by the demo token
    app.include_router(triage.router)  # protected by the demo token
    app.include_router(drafts.router)  # protected by the demo token
    app.include_router(agent_runs.router)  # protected by the demo token
    app.include_router(tool_actions.router)  # protected by the demo token
    app.include_router(eval_runs.router)  # protected by the demo token
    # The web page (frontend/index.html) at /ui/. The page itself is public and holds no secrets;
    # every data call it makes still needs the demo token.
    if FRONTEND_DIR.is_dir():
        app.mount("/ui", StaticFiles(directory=FRONTEND_DIR, html=True), name="ui")

    return app


app = create_app()
