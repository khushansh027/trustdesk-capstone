"""
Shared test setup (called "fixtures" in pytest).

WHY THIS FILE EXISTS
  Every database test needs a clean, throwaway database so tests never touch
  your real trustdesk.db and never affect each other. pytest runs the fixtures
  below automatically when a test asks for them by name.
"""

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_db, get_llm
from app.config import ROOT, Settings, get_settings
from app.db.loader import load_all
from app.db.session import create_db_engine, get_session_factory, init_db, session_scope
from app.llm.mock_client import MockLLMClient
from app.main import create_app

# The real AirTribe data pack that ships with the project.
DATA_DIR = ROOT / "data"

# The pass used ONLY inside tests. It has nothing to do with your real .env token.
TEST_TOKEN = "test-token-123"
AUTH = {"Authorization": f"Bearer {TEST_TOKEN}"}


@pytest.fixture
def data_dir():
    return DATA_DIR


@pytest.fixture
def engine(tmp_path):
    """A brand-new SQLite file for ONE test, deleted afterwards by pytest."""
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    init_db(engine)
    yield engine
    engine.dispose()  # release the file (needed on Windows)


@pytest.fixture
def session_factory(engine):
    return get_session_factory(engine)


@pytest.fixture
def session(session_factory):
    """An open session. Anything not committed is undone when the test ends."""
    with session_factory() as session:
        yield session


@pytest.fixture
def loaded_session(session, data_dir):
    """A session whose database already contains the full data pack."""
    load_all(session, data_dir)
    session.commit()
    return session


@pytest.fixture
def client(loaded_session, session_factory):
    """A fake web browser talking to the real app, wired to the throwaway database.

    Two swaps are made, only for tests:
      - the database dependency points at the temporary database;
      - the settings use TEST_TOKEN, so tests never depend on your .env file.
    We do NOT use `with TestClient(...)`, so the startup hook (lifespan) is skipped
    and your real trustdesk.db is never touched.
    """
    app = create_app()

    def override_db():
        with session_scope(session_factory) as session:
            yield session

    app.dependency_overrides[get_db] = override_db
    # llm_provider="mock" and no Groq key: even if your .env says groq, tests stay free.
    app.dependency_overrides[get_settings] = lambda: Settings(
        demo_token=TEST_TOKEN, llm_provider="mock", groq_api_key="", groq_model=""
    )
    # Same promise a second way: the model the routes receive is ALWAYS a fresh mock.
    app.dependency_overrides[get_llm] = lambda: MockLLMClient()
    return TestClient(app)
