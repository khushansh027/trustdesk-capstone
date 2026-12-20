"""
Knowledge service: puts policy documents INTO the knowledge base (ingest).

WHY THIS FILE EXISTS
  Searching and storing are different jobs, so they live in different files:
  retrieval_service.py reads, this file writes. It is the API's door for
  documents; the data loader (db/loader.py) is the other door, and both use the
  same header reader and the same save logic, so they behave identically.

HOW TRUST IS DECIDED
  Never by a flag in the request. The request model refuses fields such as
  "is_trusted". Trust comes from the document's own Audience line (top of the
  document only), checked against our allow-list in domain/guardrails.py.
  A document with no Audience line is untrusted.

  HONEST LIMIT: the Audience line is written by whoever sends the document.
  With one shared demo token, anyone who can call this endpoint is effectively
  the administrator. A production system would allow ingestion for admins only
  and would assign trust by the document's origin. The README lists this.

ALL OR NOTHING
  Every document is checked first. If any one is bad, nothing is saved.
"""

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.db.loader import upsert_knowledge_document
from app.domain.errors import InvalidInputError
from app.domain.knowledge import read_header

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DocumentToIngest:
    """One document as it arrives (already shape-checked by the API schema)."""

    doc_id: str
    title: str
    content: str
    source_path: str


@dataclass
class IngestResult:
    document_ids: list[str] = field(default_factory=list)
    created: int = 0
    updated: int = 0
    unchanged: int = 0
    untrusted_document_ids: list[str] = field(default_factory=list)


def _normalise(content: str) -> str:
    """Make text look the same whichever system sent it.

    The loader reads files with Python's text mode, which turns Windows line
    endings (\\r\\n) into \\n and drops a leading BOM. Doing the same here means
    the same document gets the same checksum through either door.
    """
    if content.startswith("\ufeff"):
        content = content[1:]
    return content.replace("\r\n", "\n").replace("\r", "\n")


def ingest_documents(session: Session, documents: Sequence[DocumentToIngest]) -> IngestResult:
    """Validate every document, then save them. The caller commits (or rolls back)."""
    problems: list[dict[str, str]] = []
    prepared: list[dict[str, object]] = []
    seen: set[str] = set()

    # ---- Step A: check everything. Nothing is written yet. ----
    for index, doc in enumerate(documents):
        if doc.doc_id in seen:
            problems.append({"field": f"documents.{index}.doc_id", "message": "Duplicate doc_id in this request."})
            continue
        seen.add(doc.doc_id)

        text = _normalise(doc.content)
        header = read_header(text)  # reads the TOP of the document only

        if header.doc_id and header.doc_id != doc.doc_id:
            problems.append(
                {
                    "field": f"documents.{index}.doc_id",
                    "message": f"The document's own 'Doc ID:' line does not match the doc_id sent ('{doc.doc_id}').",
                }
            )
            continue

        prepared.append(
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "content": text,
                "source_path": doc.source_path,
                "version": header.version,
                "audience": header.audience,
                "is_trusted": header.is_trusted,
                "checksum": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }
        )

    if problems:
        raise InvalidInputError("One or more documents are not acceptable. Nothing was saved.", problems)

    # ---- Step B: save. ----
    result = IngestResult()
    for values in prepared:
        outcome = upsert_knowledge_document(session, values)  # "created" / "updated" / "unchanged"
        setattr(result, outcome, getattr(result, outcome) + 1)
        result.document_ids.append(str(values["doc_id"]))
        if not values["is_trusted"]:
            result.untrusted_document_ids.append(str(values["doc_id"]))

    # Only IDs and counts are logged, never the document text.
    logger.info(
        "Ingested %d document(s): created=%d updated=%d unchanged=%d untrusted=%s",
        len(prepared), result.created, result.updated, result.unchanged, result.untrusted_document_ids,
    )
    return result
