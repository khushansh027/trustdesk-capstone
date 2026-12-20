"""
Retrieval service (the librarian): finds the policy pages that fit a complaint.

WHY THIS FILE EXISTS
  The AI must never answer from imagination. Before it writes a reply, this
  service hands it the right pages of the company rulebook. It only FETCHES.
  It never decides a category, an action or an escalation (those come later,
  in triage and in domain/policy.py).

THE FOUR RULES THIS FILE FOLLOWS
  1. THE QUERY IS THE CUSTOMER'S OWN WORDS. For a ticket, the search uses only
     its subject and body (see build_ticket_query). It never uses the eval
     case's hand-written "input" hint and never touches the answer key.
  2. UNTRUSTED DOCUMENTS ARE NEVER RETURNED. Documents flagged is_trusted=False
     (the vendor note) are dropped before ranking, so they can never be shown to
     the model or cited. The flag was set at load time from the Audience line.
  3. A SLOT FOR A BACKUP BOOK. `extra_doc_ids` lets a later step (triage,
     step 5/6) add the policy of the predicted category. Added documents must
     still be trusted, and they are marked `added_by_rule`.
  4. TIES BREAK THE SAME WAY EVERY TIME. Highest score first; equal scores are
     sorted by document ID. The ID has no meaning: it only makes results
     repeatable, so tests give the same answer on every run.

Reads only tickets and knowledge_documents. It never imports the answer key.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import KnowledgeDocument, Ticket
from app.domain.errors import NotFoundError
from app.domain.text_match import make_snippet, overlap_score, tokenize

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 3  # how many documents a normal search returns


@dataclass(frozen=True)
class SearchHit:
    """One document found by a search."""

    doc_id: str
    title: str
    snippet: str  # one readable line from the document
    score: float  # share of the question's words found in the document (0 to 1)
    added_by_rule: bool = False  # True if added through extra_doc_ids, not by keywords


def build_ticket_query(ticket: Ticket) -> str:
    """The text we search with for a ticket: ONLY its subject and body.

    This is rule 1 in one place. Triage and drafting both call search_for_ticket,
    so none of them can accidentally add hints to the query.
    """
    return f"{ticket.subject}\n{ticket.body}"


def _document_tokens(document: KnowledgeDocument) -> frozenset[str]:
    # Title and content both count. The doc ID is not part of the text.
    return tokenize(f"{document.title}\n{document.content}")


def _rank(
    documents: Sequence[KnowledgeDocument], query_tokens: frozenset[str]
) -> list[tuple[KnowledgeDocument, int]]:
    """Score every document and sort: best score first, then by doc ID (rule 4)."""
    scored = [(doc, overlap_score(query_tokens, _document_tokens(doc))) for doc in documents]
    scored.sort(key=lambda pair: (-pair[1], pair[0].doc_id))
    return scored


def _to_hit(
    document: KnowledgeDocument, raw_score: int, query_tokens: frozenset[str], added_by_rule: bool
) -> SearchHit:
    # Score as a share (0 to 1) of the question's words, e.g. 3 of 14 words -> 0.2143.
    share = raw_score / len(query_tokens) if query_tokens else 0.0
    return SearchHit(
        doc_id=document.doc_id,
        title=document.title,
        snippet=make_snippet(document.content, query_tokens),
        score=round(share, 4),
        added_by_rule=added_by_rule,
    )


def search(
    session: Session,
    query: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    extra_doc_ids: Sequence[str] = (),
) -> list[SearchHit]:
    """Search the trusted policy documents for the words in `query`.

    top_k          how many keyword matches to return at most (documents that
                   share no word with the question are never returned).
    extra_doc_ids  documents to add on top (rule 3). Unknown or untrusted IDs
                   are skipped, never returned.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    query_tokens = tokenize(query)

    # Rule 2: only trusted documents are even loaded. The untrusted one never
    # reaches the ranking code below.
    trusted = list(session.scalars(select(KnowledgeDocument).where(KnowledgeDocument.is_trusted.is_(True))))

    ranked = [(doc, score) for doc, score in _rank(trusted, query_tokens) if score > 0][:top_k]
    hits = [_to_hit(doc, score, query_tokens, added_by_rule=False) for doc, score in ranked]

    # Rule 3: add the backup documents, skipping any that are already in the list.
    by_id = {doc.doc_id: doc for doc in trusted}
    present = {hit.doc_id for hit in hits}
    for doc_id in extra_doc_ids:
        if doc_id in present:
            continue
        document = by_id.get(doc_id)
        if document is None:
            logger.warning("Extra document %s skipped: unknown or untrusted.", doc_id)
            continue
        score = overlap_score(query_tokens, _document_tokens(document))
        hits.append(_to_hit(document, score, query_tokens, added_by_rule=True))
        present.add(doc_id)

    return hits


def search_for_ticket(
    session: Session,
    ticket_id: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    extra_doc_ids: Sequence[str] = (),
) -> list[SearchHit]:
    """Search with a stored ticket's subject and body. Raises NotFoundError if unknown."""
    ticket = session.get(Ticket, ticket_id)
    if ticket is None:
        raise NotFoundError(f"Ticket '{ticket_id}' was not found.")
    return search(session, build_ticket_query(ticket), top_k=top_k, extra_doc_ids=extra_doc_ids)
