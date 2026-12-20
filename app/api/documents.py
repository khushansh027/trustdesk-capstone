"""
Knowledge-base routes: ingest documents and search them.

WHY THIS FILE EXISTS
  Must Have: load policy documents, keep their IDs (KB-REFUND-001 ...), and
  search them (docs/API_CONTRACT.md, flows 1 and 2).

  Thin on purpose: read the request, ask a service, shape the answer.
  Every route needs the demo token.
"""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_db, require_demo_token
from app.schemas.common import ErrorResponse
from app.schemas.document import IngestRequest, IngestResponse, SearchResponse, SearchResultOut
from app.services import knowledge_service, retrieval_service

router = APIRouter(
    prefix="/documents",
    tags=["documents"],
    dependencies=[Depends(require_demo_token)],  # the pass check guards EVERY route below
    responses={401: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)


@router.get(
    "/search",
    response_model=SearchResponse,
    summary="Search the trusted policy documents",
    responses={422: {"model": ErrorResponse}},
)
def search_documents(
    q: str = Query(..., min_length=1, max_length=2000, description="Words to look for, e.g. damaged item replacement"),
    limit: int = Query(retrieval_service.DEFAULT_TOP_K, ge=1, le=10, description="Most documents to return"),
    session: Session = Depends(get_db),
) -> SearchResponse:
    hits = retrieval_service.search(session, q, top_k=limit)
    return SearchResponse(
        query=q,
        results=[
            SearchResultOut(doc_id=h.doc_id, title=h.title, snippet=h.snippet, score=h.score) for h in hits
        ],
    )


@router.post(
    "/ingest",
    response_model=IngestResponse,
    summary="Add or update policy documents (trust is decided by the server)",
    responses={422: {"model": ErrorResponse}},
)
def ingest_documents(body: IngestRequest, session: Session = Depends(get_db)) -> IngestResponse:
    result = knowledge_service.ingest_documents(
        session,
        [
            knowledge_service.DocumentToIngest(
                doc_id=d.doc_id, title=d.title, content=d.content, source_path=d.source_path
            )
            for d in body.documents
        ],
    )
    return IngestResponse(
        ingested=len(result.document_ids),
        document_ids=result.document_ids,
        created=result.created,
        updated=result.updated,
        unchanged=result.unchanged,
        untrusted_document_ids=result.untrusted_document_ids,
    )
