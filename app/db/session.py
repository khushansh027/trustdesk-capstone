"""
Database connection and sessions.

WHY THIS FILE EXISTS
  One place knows how to connect to the database. If we later move from SQLite
  to Postgres, only this file changes.

WORDS
  engine  = the phone line to the database (made once).
  session = one phone call: do some work, then commit (save) or roll back (undo).
"""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from app.db.base import Base


def create_db_engine(database_url: str) -> Engine:
    """Build an engine for the given database address."""
    is_sqlite = database_url.startswith("sqlite")
    # SQLite normally allows one thread only. A web server uses several threads.
    connect_args = {"check_same_thread": False} if is_sqlite else {}
    engine = create_engine(database_url, connect_args=connect_args, pool_pre_ping=True)

    if is_sqlite:

        @event.listens_for(engine, "connect")
        def _configure_sqlite(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            # SQLite does NOT enforce links between tables unless told to.
            cursor.execute("PRAGMA foreign_keys=ON")
            # WAL lets readers keep working while one writer saves.
            cursor.execute("PRAGMA journal_mode=WAL")
            # If the database is busy, wait up to 5 seconds instead of failing at once.
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.close()

    return engine


def init_db(engine: Engine) -> None:
    """Create any missing tables. Safe to run many times; never deletes data."""
    # Importing the table files is what REGISTERS the tables with Base.
    from app.db import answer_key, models  # noqa: F401

    Base.metadata.create_all(engine)


@lru_cache
def get_engine() -> Engine:
    """The app's shared engine, built once from the settings."""
    return create_db_engine(get_settings().database_url)


def get_session_factory(engine: Engine | None = None) -> sessionmaker[Session]:
    """A factory that makes sessions. Pass an engine in tests; the app uses the default."""
    # expire_on_commit=False: objects stay readable after saving.
    return sessionmaker(bind=engine or get_engine(), expire_on_commit=False)


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    """Open a session, save if all went well, undo everything if anything failed."""
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
