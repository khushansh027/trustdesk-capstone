"""
Building blocks shared by every database table.

WHY THIS FILE EXISTS
  models.py and answer_key.py both need the same starting point (Base) and the
  same special date-time column type. Keeping them here avoids copy-paste and
  avoids files importing each other in circles.
"""

from datetime import datetime, timezone

from sqlalchemy import String
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.types import TypeDecorator


class Base(DeclarativeBase):
    """Every table class inherits from this. Think of it as the 'table' stamp."""


def utc_now() -> datetime:
    """Current time with the UTC time zone attached (never a 'naive' time)."""
    return datetime.now(timezone.utc)


class IsoDateTime(TypeDecorator[datetime]):
    """A date-time column that NEVER loses its time zone.

    Problem: SQLite's normal date-time type silently throws the time zone away.
    Our tickets look like "2026-06-28T10:15:00+05:30". Losing "+05:30" would
    make return-window checks guess the wrong day near midnight.

    Fix: store the value as an ISO text string (zone included) and turn it back
    into a real date-time when reading. Like a luggage label that remembers
    where the bag came from.
    """

    impl = String
    cache_ok = True  # tells SQLAlchemy it may reuse this type safely

    def process_bind_param(self, value: datetime | None, dialect) -> str | None:
        """Python -> database."""
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            # Refuse "naive" times: without a zone we cannot judge the day correctly.
            raise ValueError("IsoDateTime needs a timezone-aware datetime")
        return value.isoformat()

    def process_result_value(self, value: str | None, dialect) -> datetime | None:
        """Database -> Python."""
        if value is None:
            return None
        return datetime.fromisoformat(value)
