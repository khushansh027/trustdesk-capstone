"""
Reading the "header" of a policy document (title, Doc ID, Audience, Version).

WHY THIS FILE EXISTS
  Two different doors let a policy document into TrustDesk:
    1. the data loader (reads the .md files in data/knowledge_base/), and
    2. the API ingest endpoint (POST /documents/ingest).
  Both MUST read the header in exactly the same way, because the header's
  "Audience:" line decides whether a document is trusted. If the two doors
  used different code, one of them could drift and let a bad document in.
  So the reading rule lives here, once.

THE RULE (important for safety)
  Only the TOP of the document counts: every line BEFORE the first "## "
  section heading. Anything written lower down is ignored. Without this, a
  sneaky document could add its own "Audience: Customer support agents" line
  lower down to pretend it is trusted.

Plain Python only: no database, no AI, no web code.
"""

import re
from dataclasses import dataclass

from app.domain.guardrails import is_trusted_audience

# Matches lines such as "Doc ID: KB-REFUND-001" or "audience: Customer support agents".
META_LINE = re.compile(r"^(doc id|audience|version)\s*:\s*(.+?)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class KnowledgeHeader:
    """What the top of a document says about itself."""

    title: str | None  # the first "# Title" line, if any
    doc_id: str | None  # None when the document has no "Doc ID:" line
    audience: str  # "unknown" when the document has no "Audience:" line
    version: str  # "unknown" when the document has no "Version:" line

    @property
    def is_trusted(self) -> bool:
        """Trusted only if the audience is on our allow-list (see guardrails.py)."""
        return is_trusted_audience(self.audience)


def read_header(text: str) -> KnowledgeHeader:
    """Read the header of a document. Never raises: missing parts come back as defaults."""
    meta: dict[str, str] = {}
    title: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("## "):
            break  # the header block is over; ignore everything below this line
        if title is None and line.startswith("# "):
            title = line[2:].strip()
        match = META_LINE.match(line)
        if match:
            # setdefault: if a label appears twice, the FIRST one wins.
            meta.setdefault(match.group(1).lower(), match.group(2))

    return KnowledgeHeader(
        title=title,
        doc_id=meta.get("doc id"),
        audience=meta.get("audience", "unknown"),
        version=meta.get("version", "unknown"),
    )
