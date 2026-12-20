"""
Readable unique IDs such as run_3fa91c07b2d4 or draft_8e41...

WHY THIS FILE EXISTS
  Every AI run, triage result and draft needs its own ID. A short prefix tells
  a human what kind of thing the ID points to; the random part keeps it unique.

Plain Python only.
"""

import uuid


def new_id(prefix: str) -> str:
    """Return something like 'run_3fa91c07b2d4' (12 random hex characters)."""
    return f"{prefix}_{uuid.uuid4().hex[:12]}"
